"""Watches model API calls made through httpx2 or httpx, whichever SDK or framework makes them."""

from __future__ import annotations

import atexit
import contextlib
import functools
import hashlib
import json
import os
import re
import sys
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from pathlib import Path
from types import ModuleType
from typing import Any

from . import _explain, _for_agents, _keys, _pools, _record, _usage, _wire

_SECRET = _keys.SECRET
# The headers, and parts of an address, that hold a key or something else to sign in with. Gateways have names of their own.
_SIGN_IN = re.compile(r"auth|token|secret|cookie|password|credential|signature|(?:^|[-_])key$", re.I)
_DATA = re.compile(r"""[\s{}\[\]]{0,100}(?:"[^"]{0,100}"\s*:\s*)?"?[A-Za-z0-9+/\\]{2000,}={0,2}["\]}\s]*""")  # a picture in a piece of JSON
VERSION = "0.1.0"
_MAX_KEEP = 50_000_000  # bytes of one answer kept for the log and for replay
_MAX_SAVED = 2000  # answers kept for replay
_MAX_KEYS = 50  # that lookafter looks for at the same time
_CACHING = ("api.anthropic.com",)  # where one setting turns prompt caching on
_CACHE_FROM = 4096  # tokens. Shorter conversations aren't cached by every Claude model.
_CACHE_SECONDS = 300
_WAIT = 20.0  # seconds without an answer before saying so
from_command: dict[str, Any] | None = None  # the settings given to `lookafter run`
inside: ContextVar[bool] = ContextVar("inside", default=False)  # in an httpx call, which can use aiohttp underneath
program: list[str] = []  # and what it was told to run


class Stopped(BaseException):
    """lookafter stopped the run before the next paid call.

    Like KeyboardInterrupt, this is not an Exception: SDKs and agent loops retry on Exception, which would hide the stop.
    """

    # LangChain's async calls take anything that isn't an Exception for an answer, and read these before they raise it.
    generations: tuple[()] = ()
    llm_output = None


def _short(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else f"{text[:limit]}... ({len(text) - limit:,} more characters)"


def visible(text: str) -> str:
    """Without the hidden characters that can change a terminal or turn text around. Text from the web can hold them."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", "", text)


def _line(text: str, limit: int = 100) -> str:
    return _short(" ".join(text.split()), limit)


def _known(model: str, host: str, usage: dict[str, int]) -> Any:
    """What the price list says about this call, or None."""
    try:
        from genai_prices import Usage, calc_price

        u = Usage(input_tokens=usage["input"], output_tokens=usage["output"], cache_read_tokens=usage["cache_read"], cache_write_tokens=usage["cache_write"])
        try:
            return calc_price(u, model_ref=model, provider_api_url=f"https://{host}/")
        except LookupError:
            return calc_price(u, model_ref=model.rsplit("/", 1)[-1])
    except Exception:
        return None


def _price(model: str, host: str, usage: dict[str, int]) -> float | None:
    """An estimate in US dollars, or None if the price isn't known."""
    local = host.split(":")[0] in ("localhost", "127.0.0.1", "::1")
    if local and not re.match(r"(claude|gpt|gemini|o)-?\d|claude-", model.rsplit("/", 1)[-1]):
        return 0.0  # a model running on this computer; the names above are paid ones behind a local proxy
    known = _known(model, host, usage)
    return None if known is None else float(known.total_price)


def _window(model: str, host: str, usage: dict[str, int]) -> int:
    """How many tokens the model can read at once, or 0 if that isn't known."""
    return getattr(getattr(_known(model, host, usage), "model", None), "context_window", None) or 0


def _share(texts: list[str]) -> int:
    """How many characters all the texts start with, or end with."""

    def start(of: list[str]) -> int:
        a, b = min(of), max(of)  # what these two start with, all of them start with
        return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))

    return max(start(texts), start([t[::-1] for t in texts]))


def _pieces(text: str) -> str:
    """What this JSON says, but each part only once, because a stream repeats most of it in every piece, and without the data of pictures."""
    return ",".join(p for p in dict.fromkeys(text.split(",")) if len(p) < 2000 or not _DATA.fullmatch(p))


def _script() -> str:
    words = [a for a in program if a != "-m"] or sys.argv
    name = Path(words[0]).name
    return " ".join(["lookafter" if name == "__main__.py" else name, *words[1:]])


# Packages that call a model in a way lookafter can't watch, and what to call them.
_UNSEEN = {"claude_agent_sdk": "The Claude Agent SDK runs Claude Code as a separate program", "grpc": "gRPC makes its calls in its own way", "dspy": "DSPy makes its calls in its own way", "cohere": "Cohere's package makes its calls to an address that lookafter doesn't know"}


def _hidden_by() -> str:
    return next((text for name, text in _UNSEEN.items() if name in sys.modules), "")


def _unseen() -> str:
    """Why no call was seen, as far as that can be known. People count on the limits, so this has to be clear."""
    why = _hidden_by()
    if why:
        return f". {why}, which lookafter can't see. If your program called a model, the limits did not work for it."
    return ". If your program did call one, it did so in a way lookafter can't see, and the limits did not work for it. lookafter sees calls made with httpx, httpx2, aiohttp, requests and boto3."


def _setting(name: str, value: object) -> str:
    """How to change a setting, for the way this program was started."""
    if from_command is None:
        return f"lookafter.start({name}={value})"
    words = ["lookafter", "run"]
    for k, v in (from_command | {name: value}).items():
        words += [f"--{k.replace('_', '-')}"] + ([] if v is True else ["none" if v is None else str(v)])
    return typed(words + program)


def typed(words: list[str]) -> str:
    """A command as a person types it, on any system."""
    return " ".join(f'"{w}"' if not w or re.search(r"\s", w) else w for w in words)


def _dollars(usd: float) -> str:
    return f"${usd:.2f}" if usd >= 0.1 or usd == 0 else f"${usd:.4f}"


def _color(text: str, code: int) -> str:
    """Color for a terminal. Not in a file, and not in an old Windows console, which would print the codes."""
    env = os.environ
    plain = env.get("NO_COLOR") or env.get("TERM") == "dumb" or (sys.platform == "win32" and not env.get("WT_SESSION"))
    return text if plain or not getattr(sys.stderr, "isatty", lambda: False)() else f"\033[{code}m{text}\033[0m"


def read_spend(text: str) -> dict[str, float]:
    """Dollars for each day, from the lines in spend.txt."""
    days: dict[str, float] = {}
    for line in text.splitlines():
        day, _, usd = line.partition(" ")
        with contextlib.suppress(ValueError):
            days[day] = days.get(day, 0.0) + float(usd)
    return days


class Call:
    def __init__(self, run: Run, number: int, kind: str, model: str, host: str, key: str) -> None:
        self.run, self.number, self.kind, self.model, self.host, self.key = run, number, kind, model, host, key
        self.started, self.secrets, self.finished = time.monotonic(), [], False
        self.replay: dict[str, Any] | None = None
        self.models: list[str] = []
        self.tools: dict[str, list[str]] = {}
        self.forced = False
        self.turns: list[_wire.Turn] = []
        self.conversation = ""  # the name the service has for it, if it has one
        self.opening: tuple[str, int] = "", 0
        self.link: _record.Link | None = None  # the call whose conversation this one continues
        self.cache = False  # prompt caching is one setting away
        self.first: float | None = None  # seconds until a streamed answer began
        self.streamed = False

    def began(self) -> None:
        if self.first is None:
            self.first = time.monotonic() - self.started

    @contextlib.contextmanager
    def waiting(self) -> Iterator[None]:
        """Says so when an answer takes long, so nobody thinks the program hangs."""
        if self.run.quiet:
            yield
            return
        done = threading.Event()

        def tell() -> None:
            pause = _WAIT
            while not done.wait(pause):
                self.run.say(f"         ... step {self.number}: no answer from {self.model} yet after {time.monotonic() - self.started:.0f}s. Long answers can take minutes. Ctrl+C stops the program.")
                pause = _WAIT * 3

        threading.Thread(target=tell, daemon=True).start()
        try:
            yield
        finally:
            done.set()

    def signed(self, request: Callable[[], Any]) -> None:
        """Called with a way to get the request as it went out, because some programs add what signs it in at the last moment."""
        with contextlib.suppress(Exception):
            self.secrets += self.run.learn(self.run._auth_values(request()))

    def answered(self, status: int, content_type: str, raw: bytes, ended: bool = True) -> None:
        if not self.finished:
            self.finished = True
            try:
                self.run._answered(self, status, content_type, raw, ended)
            except Exception:  # never break the user's program because we couldn't read an answer
                self.run.unread(status)

    def failed(self, error: BaseException) -> None:
        if not self.finished:
            self.finished = True
            with contextlib.suppress(Exception):
                self.run._failed(self, error)


class Run:
    def __init__(self, max_usd: float | None, max_usd_per_day: float | None, max_calls: int | None, max_repeats: int | None, replay: bool, quiet: bool, folder: str | Path) -> None:
        self.max_usd, self.max_usd_per_day, self.max_calls, self.max_repeats = max_usd, max_usd_per_day, max_calls, max_repeats
        self.replay, self.quiet, self.folder = replay, quiet, Path(folder).absolute()
        self.calls = self.replayed = self.tokens = self.unknown = 0
        self.usd, self.seconds = 0.0, 0.0
        self.seen: Counter[str] = Counter()
        self.told: set[str] = set()
        self.used: Counter[str] = Counter()  # for the usage counts
        self.counted: Counter[str] = Counter()  # what is already in them
        self.days: dict[str, float] = {}  # dollars for each day, from spend.txt
        self.days_read = 0
        self.kept: dict[str, tuple[int, list[_wire.Turn]]] = {}  # conversations that the service remembers, by the ID of their last answer: its step, and the tool rounds
        self.in_text: dict[str, tuple[int, list[_wire.Turn]]] = {}  # the same for programs that write tool results as plain text, by how the conversation starts
        self.stopped = ""  # why lookafter stopped the run, until the person has seen it
        self.waiting: dict[str, str] = {}  # tool calls that have no result yet
        self.singles: list[str] = []  # what was asked in calls that held one message
        self.sent, self.sent_by_tool = 0, Counter[str]()  # characters sent, and how many were results of each tool
        self.caching, self.cacheable = False, 0.0  # dollars that prompt caching would have saved
        self.crashed = self.saved = self.stopped_run = self.interrupted = False
        self.advice = ""  # for the last call, if that one failed
        self.started, self.pid, self.copied_at = time.time(), os.getpid(), -1  # copied_at: in a copy made with fork, the calls before that
        self.secrets: dict[str, None] = {}  # the keys to keep out of everything, the newest last
        self.hint = True  # whether to say how to run it again for free
        self.finding: _for_agents.Finding | None = None  # for a coding agent that runs the program
        self.lock = threading.RLock()
        self.learn(_keys.typed([*program, *sys.argv]) + _keys.around())
        self.log_started = self.log_broken = self.closed = False
        self.step: int | None = None  # the call that notes are about
        limits = {"max_usd": max_usd, "max_usd_per_day": max_usd_per_day, "max_calls": max_calls, "max_repeats": max_repeats}
        self.recorder = _record.Recorder(self.folder, {"program": _script(), "lookafter": VERSION, "limits": limits, "replay": replay})

    # Output

    def say(self, text: str, color: int = 0) -> None:
        if not self.quiet:
            text = self._clean(text)
            try:
                print(_color(visible(text), color) if color else visible(text), file=sys.stderr, flush=True)
            except (OSError, ValueError):
                pass

    def learn(self, keys: list[str]) -> list[str]:
        """Keep these keys out of everything from now on. A server can meet new ones with every call, so the oldest ones go."""
        keys = [k for k in keys if len(k) > 7]
        with self.lock:
            for k in keys:
                if not k.startswith("AWS4-"):  # Amazon's signature is a new one for each call, and soon worth nothing
                    self.secrets.pop(k, None)
                    self.secrets[k] = None
            while len(self.secrets) > _MAX_KEYS:
                del self.secrets[next(iter(self.secrets))]
        return keys

    def _clean(self, text: str) -> str:
        return _record.hide(text, [*self.secrets])  # a list, because another thread can add one

    def log(self, text: str) -> None:
        if self.log_broken:
            return
        try:
            mode = "a"
            if not self.log_started:
                self.folder.mkdir(parents=True, exist_ok=True)
                (self.folder / ".gitignore").write_text("*\n")
                self.log_started, mode = True, "w"
                text = f"# Agent run on {time.strftime('%Y-%m-%d %H:%M:%S')}: {_script()}\n\n{text}"
            with open(self.folder / "last.md", mode, encoding="utf-8", errors="replace") as f:
                f.write(self._clean(text) + "\n")
        except OSError as e:
            self.log_broken = True
            self.say(f"lookafter: can't write the run log in {self.folder} ({e.strerror}). Everything else still works.")

    def warn(self, text: str, once: str = "") -> None:
        if once and once in self.told:
            return
        self.told.add(once)
        self.used["notes"] += 1
        self.say(f"         ! {text}", 33)
        self.log(f"**Note:** {text}\n")
        self.recorder.event("note", list(self.secrets), n=self.step, text=text)

    def stop(self, why: str, text: str) -> Stopped:
        text = self._clean(text)
        if text not in self.told:
            self.told.add(text)
            self.used[f"stopped_{why}"] = 1
            self.log(f"**Stopped:** {text}\n")
            self.recorder.event("stop", list(self.secrets), why=why, text=text)
            self.stopped, self.stopped_run = text, True
        error = Stopped(f"lookafter stopped this run. {text}")
        with contextlib.suppress(Exception):
            _pools.stopping(error)
        return error

    # One call

    def open(self, request: Any) -> Call | None:
        """Called before every HTTP request. Returns None for anything that isn't a model call."""
        if self.closed or request.method != "POST":
            return None
        kind, streamed = None, False
        try:
            path, host = request.url.path, request.url.netloc.decode("ascii", "replace")
            if not _wire.is_model_path(path):
                return None
            body = _wire.loads(request.content)
            kind = _wire.api_kind(path, body)
            if kind is None:
                return None
            model, streamed = _wire.request_model(kind, path, body), _wire.is_stream(kind, path, body)
            body = _wire.from_amazon(path, body)
            before, earlier = self.kept.get(_wire.continues(kind, body), (None, []))
            asked, turns = _wire.read_history(kind, body, earlier)
            opening = _wire.opening(kind, body)
            size, rounds = self.in_text.get(opening[0], (0, []))
            if not turns and rounds and opening[1] > size:
                turns = [*rounds[:-1], _wire.Turn(rounds[-1].calls, {c.id: asked for c in rounds[-1].calls})]
            digest = hashlib.sha256(json.dumps([host, path, body], sort_keys=True).encode()).hexdigest()[:32]
        except Exception:  # never break the user's program because we couldn't read a request
            if kind is None:
                return None
            # It is a model call, so it has to count for the limits, also when that is all we know about it.
            body = {"model": str(body.get("model") or "unknown model"), "messages": []}
            digest = hashlib.sha256(request.content).hexdigest()[:32]
            model, before, turns, opening, asked = body["model"], None, [], (digest, 0), "(lookafter couldn't read this request)"
        with self.lock:
            self.seen[digest] += 1
            key = f"{digest}-{self.seen[digest]}"
            saved = self._load(key) if self.replay else None
            if saved is None:
                self._check_limits(turns)
            self.calls += 1
            self.step = self.calls
            call = Call(self, self.calls, kind, model, host, key)
            call.replay, call.turns, call.opening = saved, turns, opening
            call.conversation = _wire.continues(kind, body) if kind == "responses" and body.get("conversation") else ""
            call.streamed = streamed
            own = self.learn(self._auth_values(request))
            with contextlib.suppress(Exception):  # an odd request
                own += self.learn(_keys.sent(_record._split(kind, body)[2:]))
            self.learn(_keys.around())  # now, because a program can read its .env file late
            call.secrets = [*dict.fromkeys([*self.secrets, *own])]  # a tool can find the key of another service
            with contextlib.suppress(Exception):  # an odd request
                call.link = self.recorder.call(call.number, kind, host, model, body, call.secrets, before)
            if kind == "anthropic" and host in _CACHING and not self.caching:
                call.cache, self.caching = True, "cache_control" in json.dumps(body)  # they may do it already
            if self.calls == 1:
                self._key_in_code(own)
            try:
                call.tools, call.forced = _wire.read_tools(kind, body), _wire.must_call_a_tool(kind, body)
                self._notice(kind, request.content.decode("utf-8", "replace"), asked, turns, _wire.is_single(kind, body))
            except Exception:
                call.tools, call.forced = {}, True  # an odd request gets no notes about its tools
            self._log_request(call, asked, turns)
            return call

    def unsaved(self, call: Call) -> None:
        """The saved answer can't be used after all, so this becomes a paid call."""
        with self.lock:
            call.replay = None
            self._check_limits([])

    def unread(self, status: int) -> None:
        with self.lock:
            self.unknown += status < 400
            self.warn("lookafter couldn't read one of the answers, so its cost can be missing. The call limit still works.", once="unread")

    def _notice(self, kind: str, sent: str, asked: str, turns: list[_wire.Turn], single: bool) -> None:
        """Remember what the notes at the end need."""
        if not self.used[kind]:
            self.used.update({kind: 1})
            self._count()  # now, because a server that is stopped by a signal never gets to close()
        self.waiting = {k: name for k, name in self.waiting.items() if k not in sent}
        self.sent += len(sent)
        for t in turns:
            for c in t.calls:
                self.sent_by_tool[c.name] += len(t.results.get(c.id, ""))
        if single and len(self.singles) < 50:
            self.singles.append(asked)

    def _key_in_code(self, keys: list[str]) -> None:
        """People share their first program, and the key in it goes along."""
        keys = [k for k in keys if _SECRET.fullmatch(k) or (len(k) >= 30 and re.search(r"\d", k))]
        main = getattr(sys.modules.get("__main__"), "__file__", None)
        try:
            files = [Path(main)] if main else []
            for folder in dict.fromkeys([*(f.absolute().parent for f in files), Path.cwd()]):
                files += sorted(folder.glob("*.py"))[:100]
            for f in dict.fromkeys(f.absolute() for f in files) if keys else ():
                text = f.read_text("utf-8", errors="replace") if f.stat().st_size < 1_000_000 else ""
                at = max(text.find(k) for k in keys)
                if at >= 0:
                    self.warn(f"Your API key is written in {f.name}, line {text.count(chr(10), 0, at) + 1}. Anyone who gets that file can use the key, and you pay. Move it to an environment variable or a .env file that you don't share. If you've already shared the file, make a new key.", once="key in code")
                    return
        except OSError:
            pass

    def _could_cache(self, call: Call, model: str, usage: dict[str, int], usd: float) -> None:
        if not call.cache or usage["cache_read"] or usage["cache_write"]:
            return
        before = call.link  # what was sent, and paid for, a moment ago
        read = before.tokens if before and before.tokens >= _CACHE_FROM and call.started - before.answered < _CACHE_SECONDS else 0
        write = usage["input"] - read if usage["input"] >= _CACHE_FROM else 0
        cached = _price(model, call.host, usage | {"cache_read": read, "cache_write": max(write, 0)})
        self.cacheable += usd - cached if cached is not None else 0.0

    @staticmethod
    def _auth_values(request: Any) -> list[str]:
        given = [*request.headers.items(), *request.url.params.items()]
        return [key for k, v in given if _SIGN_IN.search(str(k)) for key in _keys.signs(str(v))]

    def _check_limits(self, turns: list[_wire.Turn]) -> None:
        if self.max_calls is not None and self.calls - self.replayed >= self.max_calls:
            raise self.stop("calls", f"It made {self.max_calls} model calls, which is the limit. If that's normal for your agent, raise it: {_setting('max_calls', self.max_calls * 5 or 10)}")
        if self.max_usd is not None and self.usd >= self.max_usd:
            raise self.stop("money", f"It has spent about {_dollars(self.usd)}, and the limit is {_dollars(self.max_usd)}. If that's fine, raise it: {_setting('max_usd', f'{self.max_usd * 5 or 1:g}')}")
        if self.max_usd_per_day is not None and self._today() >= self.max_usd_per_day:
            raise self.stop("day", f"All runs in this folder have spent about {_dollars(self._today())} today, and the limit is {_dollars(self.max_usd_per_day)} a day. If that's fine, raise it: {_setting('max_usd_per_day', f'{self.max_usd_per_day * 5 or 10:g}')}")
        times, size = _wire.repeats(turns)
        if self.max_repeats is None or times < 3:
            return
        names = " then ".join(" and ".join(f"{c.name}({_line(_record.hide(c.args, self.secrets), 60)})" for c in t.calls) for t in turns[-size:])
        if times >= self.max_repeats:
            raise self.stop("loop", f"The model called {names} {times} times in a row and got the same result every time. It's stuck in a loop. Look at what the tool returns: if it's an error, say in the result what to do instead. If repeating is expected, allow more: {_setting('max_repeats', max(20, self.max_repeats * 3))}")
        self.warn(f"{names} has now run {times} times in a row with the same result. lookafter stops the run at {self.max_repeats}.", once=f"loop{names}")

    def _log_request(self, call: Call, asked: str, turns: list[_wire.Turn]) -> None:
        text = f"## Step {call.number}: {call.model}\n"
        if call.number == 1 or not turns:
            text += f"\nAsked: {_short(self._hide(call, asked), 2000)}\n"
        elif turns[-1].results:
            for c in turns[-1].calls:
                got = self._hide(call, turns[-1].results.get(c.id, "(no result was sent back)"))
                text += f"\nResult of {c.name}: {_short(got, 2000) or '(empty)'}\n"
                self.say(f"         <- {c.name}: {_line(got) or '(empty)'}")
        self.log(text)

    @staticmethod
    def _hide(call: Call, text: str) -> str:
        return _record.hide(text, call.secrets)

    def _answered(self, call: Call, status: int, content_type: str, raw: bytes, ended: bool) -> None:
        seconds = time.monotonic() - call.started
        with self.lock:
            self.step = call.number
            self.advice = ""
            if status >= 400:
                self._forget(call)
                self.used["errors"] += 1
                self.seconds += seconds
                body = self._hide(call, raw.decode("utf-8", "replace"))[:20_000]
                advice = _explain.explain(status, body, call.host)
                if _explain.is_missing_model(status, body):
                    advice = f'"{call.model}" isn\'t available. The name may be wrong or the model may be retired.'
                    has, get = ("This computer has: ", f" Get it with: ollama pull {call.model}.") if call.kind == "ollama" else ("Your key can use: ", "")
                    advice += get + (f" {has}{', '.join(call.models[:12])}." if call.models else "")
                message = self._hide(call, self._error_text(body))
                self.say(f"lookafter  step {call.number}  {call.model}  failed with error {status}: {_line(message, 200)}")
                self.log(f"Failed with error {status}: {_short(message, 2000)}\n")
                self.advice = advice
                self.recorder.event("error", call.secrets, n=call.number, seconds=round(seconds, 3), status=status, text=_short(message, 10_000), advice=advice)
                if advice:
                    self.warn(advice, once=f"{status}{advice}")
                return
            streamed = "event-stream" in content_type or "eventstream" in content_type or (call.kind == "gemini" and raw.lstrip()[:1] == b"[")
            reply = _wire.read_reply(call.kind, raw, streamed)
            model = reply.model or call.model
            free = call.replay is not None
            usd = 0.0 if free else (_price(model, call.host, reply.usage) if reply.usage else None)
            if free:
                self.replayed += 1
                note = "replayed, free"
            else:
                self.seconds += seconds
                used = (reply.usage["input"] + reply.usage["output"]) if reply.usage else 0
                self.tokens += used
                note = f"{seconds:.1f}s, {used:,} tokens" if reply.usage else f"{seconds:.1f}s, tokens not reported"
                if usd is None:
                    self.unknown += 1
                    note += ", cost unknown"
                else:
                    self.usd += usd
                    self._spend(usd)
                    if reply.usage:
                        self._could_cache(call, model, reply.usage, usd)
                    note += f", ${usd:.4f}"
            self.say(f"lookafter  step {call.number}  {model}  {note}")
            answer = {"model": model, "text": reply.text, "tools": [{"id": c.id, "name": c.name, "args": c.args} for c in reply.calls], "usage": reply.usage, "usd": usd}
            timing = {"seconds": round(seconds, 3), "first": None if call.first is None else round(call.first, 3), "status": status}
            self.recorder.event("answer", call.secrets, n=call.number, **timing, **answer, thinking=reply.thinking, cut_off=reply.cut_off, replayed=free)
            if reply.usage:
                self.recorder.answered(call.number, reply.usage["input"])
            text = f"({note})\n"
            if reply.text.strip():
                said = self._hide(call, reply.text)
                self.say(f"         says: {_line(said)}")
                text += f"\nSaid: {_short(said, 4000)}\n"
            for c in reply.calls:
                self.say(f"         -> {c.name}({_line(self._hide(call, c.args))})")
                text += f"\nCalled {c.name}({_short(self._hide(call, c.args), 2000)})\n"
            self.log(text)
            self._check_calls(call, reply)
            if reply.calls and len(self.in_text) < 1000:
                self.in_text[call.opening[0]] = call.opening[1], [*call.turns, _wire.Turn(reply.calls)]
            for name in (reply.id, call.conversation):
                if name:
                    self.kept[name] = call.number, [*call.turns, _wire.Turn(reply.calls)] if reply.calls else call.turns
                    if len(self.kept) > 1000:
                        del self.kept[next(iter(self.kept))]
            if reply.usage and not free:
                full, window = reply.usage["input"] + reply.usage["output"], _window(model, call.host, reply.usage)
                if window * 0.8 < full <= window:
                    self.warn(f"The conversation now fills {full * 100 // window}% of what {model} can read at once ({window:,} tokens). When it's full, calls fail. Drop or summarise old messages, and shorten long tool results.", once="full")
            if reply.cut_off:
                self.warn("The answer was cut off because it reached the length limit you set. Raise max_tokens (or max_output_tokens).")
            elif ended and reply.complete and not reply.calls and not reply.text.strip():
                self.warn("The model answered with nothing. Check the last message you sent it.")
            if usd is None and self.max_usd is not None:
                why = "this API didn't report tokens; for streams, add stream_options={'include_usage': True}" if not reply.usage else f"there is no known price for {model}"
                self.warn(f"The money limit can't count this call, because {why}. The call limit still works.", once=f"price{why}")
            if not free and ended and reply.complete:
                self._save(call, status, content_type, raw, reply)

    def _check_calls(self, call: Call, reply: _wire.Reply) -> None:
        self.waiting = {} if call.forced else {c.id or c.name: c.name for c in reply.calls}
        for c in reply.calls:
            if reply.cut_off or not call.tools:
                break  # a cut-off answer has its own note
            if c.name not in call.tools:
                names = ", ".join(list(call.tools)[:12])
                self.warn(f'The model called "{c.name}", which isn\'t one of the tools you gave it ({names}). Send an error back as the result, with the right names, so it can try again.', once=f"tool{c.name}")
                continue
            try:
                args = _wire.loads(c.args)
            except ValueError:
                self.warn(f"The model's arguments for {c.name} aren't valid JSON. Catch that in your code, and send an error back as the result so it can try again.", once=f"json{c.name}")
                continue
            missing = [a for a in call.tools[c.name] if isinstance(args, dict) and a not in args]
            if missing:
                self.warn(f"The model called {c.name} without {' and '.join(missing)}, which you marked as required. Check for that in your tool, and send an error back as the result so it can try again.", once=f"args{c.name}{missing}")

    def _last_notes(self) -> None:
        """Likely mistakes that only show when the program has ended."""
        self.step = None
        if self.waiting and not self.crashed and not any(k.startswith("stopped_") for k in self.used):
            names = " and ".join(dict.fromkeys(self.waiting.values()))
            self.warn(f"Your program ended while the model was still waiting for the result of {names}. Run the tool, add its result to the messages, and call the model again, until it stops asking for tools.")
        if len(self.singles) == self.calls >= 3 and max(map(len, self.singles)) < 500 and _share(self.singles) < 10 and len(set(self.singles)) == self.calls:
            self.warn(f"Each of the {self.calls} calls held only one message, so the model couldn't see the earlier ones. That's fine for separate questions. For a chat, keep a list, add every message and every answer to it, and send the whole list each time.")
        if self.cacheable > 0.01 and self.cacheable > self.usd * 0.2 and not self.caching:
            self.warn(f"Prompt caching would have cut the cost of this run from about ${self.usd:.2f} to ${self.usd - self.cacheable:.2f}. Every call sends the whole conversation again, and with caching the part that hasn't changed costs much less. With the anthropic package, add cache_control={{'type': 'ephemeral'}} to messages.create(...).")
        for name, size in self.sent_by_tool.most_common(1):
            if self.tokens > 20_000 and size > self.sent / 2:
                self.warn(f"About {min(size * 100 // self.sent, 99)}% of everything you sent was results of {name}, because the whole conversation goes out again with every call. Returning less from that tool would save the most.")

    # What today's runs cost, one line for each paid call

    def _spend(self, usd: float) -> None:
        if usd:
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                with open(self.folder / "spend.txt", "a", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%Y-%m-%d')} {usd:.6f}\n")
            except OSError:
                self.warn("Couldn't write down what this call cost, so the limit for the day can't count it.", once="spend")

    def _today(self) -> float:
        """Includes other programs in this folder that are running right now."""
        try:
            with open(self.folder / "spend.txt", "rb") as f:
                f.seek(self.days_read)
                new = f.read()
        except OSError:
            return 0.0
        new = new[: new.rfind(b"\n") + 1]
        self.days_read += len(new)
        for day, usd in read_spend(new.decode("utf-8", "replace")).items():
            self.days[day] = self.days.get(day, 0.0) + usd
        return self.days.get(time.strftime("%Y-%m-%d"), 0.0)

    @staticmethod
    def _error_text(body: str) -> str:
        try:
            data = _wire.loads(body)
            data = data[0] if isinstance(data, list) else data
            error = data.get("error", data)
            return str(error.get("message") or error) if isinstance(error, dict) else str(error)
        except (ValueError, AttributeError, IndexError, RecursionError):
            return body or "(no details)"

    def _failed(self, call: Call, error: BaseException) -> None:
        with self.lock:
            self._forget(call)
            self.used["errors"] += 1
            self.seconds += time.monotonic() - call.started
            what = f"{type(error).__name__}: {self._hide(call, str(error))}"
            self.say(f"lookafter  step {call.number}  {call.model}  no answer ({_line(what, 200)})")
            self.log(f"No answer: {_short(what, 2000)}\n")
            self.step = call.number
            advice = _explain.explain_connection(error, call.host)
            self.advice = advice
            self.recorder.event("error", call.secrets, n=call.number, seconds=round(time.monotonic() - call.started, 3), status=None, text=_short(what, 10_000), advice=advice)
            if advice:
                self.warn(advice, once=advice)

    # Replay

    def _forget(self, call: Call) -> None:
        """A failed try doesn't count as an answer, so the retry gets the same place in the saved answers."""
        self.seen[call.key.partition("-")[0]] -= 1

    def _load(self, key: str) -> dict[str, Any] | None:
        try:
            path = self.folder / "replay" / f"{key}.json"
            saved = _wire.loads(path.read_text("utf-8"))
            if not isinstance(saved["body"], str):
                return None
            path.touch()  # still in use, so keep it longer
            return saved
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _save(self, call: Call, status: int, content_type: str, raw: bytes, reply: _wire.Reply) -> None:
        amazon = "eventstream" in content_type  # a stream of theirs isn't text, but its events are
        try:
            body = raw.decode("utf-8", "surrogateescape" if amazon else "strict")
        except UnicodeDecodeError:
            return
        # A stream has a key in pieces, and JSON can write it in other letters.
        pieces = _pieces(body) + _pieces(json.dumps(_wire._events(raw), ensure_ascii=False))
        text = "\n".join([pieces, reply.text, reply.thinking, *(c.args for c in reply.calls)])
        if self._hide(call, text) != text:
            if self.replay:
                self.warn("This answer contains something that looks like a key, so it wasn't saved for replay.")
            return
        try:
            folder = self.folder / "replay"
            folder.mkdir(parents=True, exist_ok=True)
            (self.folder / ".gitignore").write_text("*\n")
            part = folder / f"{call.key}.{os.getpid()}.{threading.get_ident()}.part"
            part.write_text(json.dumps({"status": status, "type": content_type, "body": body}), "utf-8")
            part.replace(folder / f"{call.key}.json")
            self.saved = True
        except OSError:
            if self.replay:
                self.warn("Couldn't save this answer for replay.", once="save")

    def _drop_old_answers(self) -> None:
        try:
            for f in sorted((self.folder / "replay").glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[_MAX_SAVED:]:
                f.unlink()
        except OSError:
            pass  # another program is doing the same

    # The end

    def forked(self) -> None:
        """In a copy of the program, made with fork. It gets a file of its own, because two programs can't number their steps in one."""
        self.lock = threading.RLock()  # another thread may have held it, and that thread isn't in the copy
        self.recorder = _record.Recorder(self.folder, {**self.recorder.about, "parent": self.pid})
        self.kept, self.finding, self.copied_at = {}, None, self.calls  # what was kept points at steps in the other file
        if util := sys.modules.get("multiprocessing.util"):  # it ends its processes without the usual clean-up
            util.register_after_fork(self, lambda run: util.Finalize(None, run.close, exitpriority=0))

    def _in_copies(self) -> tuple[int, int, float]:
        """The copies of this program that called a model, how often, and the dollars. They count their own limits."""
        found, calls, usd = 0, 0, 0.0
        for path in _record.runs(self.folder):
            with contextlib.suppress(OSError):
                if path.stat().st_mtime < self.started - 2:
                    continue
                run = _record.read(path)
                if run.parent == self.pid and run.calls:
                    found, calls, usd = found + 1, calls + len(run.calls), usd + run.usd
        return found, calls, usd

    def summary(self) -> str:
        if not self.calls:
            copies, calls, usd = self._in_copies()
            if copies:
                return f"lookafter: {calls} model call{'s' * (calls != 1)} in {copies} process{'es' * (copies != 1)} that this program started, about ${usd:.4f}. Each process counts the limits for itself, except the one for the day."
            return f"lookafter: no model calls seen{_unseen()}"
        cost = f"about ${self.usd:.4f}"
        if self.unknown:
            cost = f"cost unknown for {self.unknown} of them" + (f", the rest about ${self.usd:.4f}" if self.usd else "")
        free = f", {self.replayed} replayed for free" if self.replayed else ""
        today = self._today()
        others = f" Today's runs in this folder: about ${today:.2f} together." if today - self.usd >= 0.005 else ""
        return f"lookafter: {self.calls} model call{'s' * (self.calls != 1)}{free}, {self.tokens:,} tokens, {cost}, {self.seconds:.1f}s waiting.{others}"

    def _count(self) -> None:
        """Add what is new to the usage counts."""
        self.used.update({k: 1 for k, yes in (("runs", True), ("run_command", from_command is not None), ("replay", self.replay)) if yes and not self.used[k]})
        _usage.count(self.used - self.counted)
        self.counted = self.used.copy()

    def recording(self) -> _record.Run | None:
        """This run as it was written down, to find out what went wrong."""
        try:
            return _record.read(self.recorder.path) if self.recorder.path else None
        except OSError:
            return None

    def _ended(self) -> None:
        self.recorder.event("end", calls=self.calls, usd=round(self.usd, 6), unknown=self.unknown, tokens=self.tokens, seconds=round(self.seconds, 3))

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if self.copied_at >= 0:  # the program that made this copy says how it went
                if self.calls > self.copied_at:
                    self._ended()
                return
            if not self.calls and (not self.crashed or _hidden_by()):
                self.say(self.summary())
            if self.crashed and not self.calls:
                self._ended()
            if self.calls:
                self._last_notes()
                if self.stopped:  # the program or its framework caught lookafter.Stopped, so nobody has seen why
                    print(_color(visible(f"\nlookafter stopped this run. {self.stopped}"), 31), file=sys.stderr)
                if self.saved:
                    self._drop_old_answers()
                self._count()
                self.log(f"## Summary\n\n{self.summary()}")
                self._ended()
                hint = "" if self.replay or not self.hint or not self.saved else f" Re-run without paying again: {_setting('replay', True)}"
                where = "" if self.folder == Path(".lookafter").absolute() else f' --folder "{self.folder}"'
                why = f"\n         What ended it, and what to try: lookafter why{where}" if self.hint and (self.crashed and not self.interrupted or self.stopped_run) else ""
                self.say(f"{self.summary()}\n         Full story: {self.folder / 'last.md'}.{hint}{why}")
                if why and (run := self.recording()):
                    from . import _why

                    with contextlib.suppress(Exception):  # it reads what models and tools said, and that can be anything
                        self.log(f"\n## What ended it\n\n{_why.text(run)}")
            if self.finding:
                if self.finding in _record.listeners:
                    _record.listeners.remove(self.finding)
                from . import _why

                run = self.recording()
                if found := self.finding.line(self.folder / "last.md", _why.at_end(run) if run else ""):
                    self.say(found)


# The hook

current: Run | None = None


def _collect(mod: ModuleType, response: Any, chunks: list[bytes]) -> bytes:
    keep = {k: v for k, v in response.headers.items() if k.lower() == "content-encoding"}
    try:
        return bytes(mod.Response(200, headers=keep, content=b"".join(chunks)).content)
    except Exception:
        return b""


def _put_back(mod: ModuleType, response: Any, raw: bytes) -> bytes:
    """For an answer that was read already. The program can still read it in every way, also as the bytes that came."""
    response.stream = mod.ByteStream(raw)
    response.is_stream_consumed = response.is_closed = False
    return _collect(mod, response, [raw])


def _watch_stream(mod: ModuleType, response: Any, call: Call, is_async: bool) -> None:
    inner, chunks, size = response.stream, [], 0
    status, kind = response.status_code, response.headers.get("content-type", "")

    def keep(chunk: bytes) -> bytes:
        nonlocal size
        call.began()
        size += len(chunk)
        if size <= _MAX_KEEP:
            chunks.append(chunk)
        return chunk

    def finish(ended: bool) -> None:
        if not call.finished:
            call.answered(status, kind, _collect(mod, response, chunks), ended and size <= _MAX_KEEP)

    if is_async:

        class AsyncTee(mod.AsyncByteStream):  # type: ignore[name-defined, misc]
            async def __aiter__(self) -> Any:
                try:
                    async for chunk in inner:
                        yield keep(chunk)
                except Exception as e:
                    call.failed(e)
                    raise
                finish(True)

            async def aclose(self) -> None:
                await inner.aclose()
                finish(b"[DONE]" in b"".join(chunks[-3:]) or b"message_stop" in b"".join(chunks[-3:]))

        response.stream = AsyncTee()
    else:

        class Tee(mod.SyncByteStream):  # type: ignore[name-defined, misc]
            def __iter__(self) -> Any:
                try:
                    for chunk in inner:
                        yield keep(chunk)
                except Exception as e:
                    call.failed(e)
                    raise
                finish(True)

            def close(self) -> None:
                inner.close()
                finish(b"[DONE]" in b"".join(chunks[-3:]) or b"message_stop" in b"".join(chunks[-3:]))

        response.stream = Tee()


def _replayed(mod: ModuleType, request: Any, call: Call, stream: bool) -> Any:
    saved = call.replay or {}
    raw = saved["body"].encode("utf-8", "surrogateescape")
    call.answered(saved["status"], saved["type"], raw)
    response = mod.Response(saved["status"], headers={"content-type": saved["type"], "x-lookafter": "replayed"}, content=raw, request=request)
    if stream:
        _put_back(mod, response, raw)
    return response


def models_path(path: str) -> str:
    path = re.sub(r"/(messages|chat/completions|responses|models/[^/]+)$", "/models", path)
    return re.sub(r"/api/(chat|generate)$", "/api/tags", path)


def _models_request(client: Any, request: Any) -> Any:
    """The provider's own list of models, asked with the same key, to suggest a name that works."""
    path = models_path(request.url.path)
    if path == request.url.path:
        raise ValueError("this service has no such list")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("content-length", "content-type", "accept-encoding", "transfer-encoding")}
    return client.build_request("GET", request.url.copy_with(path=path), headers=headers, timeout=5)


def model_names(data: Any) -> list[str]:
    items = data.get("data") or data.get("models") or []
    names = [(m.get("created") or m.get("created_at") or 0, str(m.get("id") or m.get("name", "")).removeprefix("models/")) for m in items]
    try:
        names.sort(key=lambda n: n[0], reverse=True)
    except TypeError:
        pass
    return [n for _, n in names if n]


def is_missing_model(status: int, raw: bytes) -> bool:
    return status in (400, 404) and _explain.is_missing_model(status, raw.decode("utf-8", "replace"))


def wrap_sync(mod: ModuleType, original: Any) -> Any:
    @functools.wraps(original)
    def send(self: Any, request: Any, *, stream: bool = False, **kw: Any) -> Any:
        run = current
        call = run.open(request) if run else None
        if call is None:
            return original(self, request, stream=stream, **kw)
        if call.replay:
            return _replayed(mod, request, call, stream)
        try:
            with call.waiting():
                response = original(self, request, stream=stream, **kw)
                call.signed(lambda: response.request)
                if stream and response.status_code < 400:
                    _watch_stream(mod, response, call, False)
                    return response
                content = _put_back(mod, response, b"".join(response.iter_raw())) if stream and not response.is_stream_consumed else response.read()
        except Exception as e:
            call.failed(e)
            raise
        if is_missing_model(response.status_code, content):
            try:
                call.models = model_names(original(self, _models_request(self, request)).json())
            except Exception:
                pass
        call.answered(response.status_code, response.headers.get("content-type", ""), content)
        return response

    return send


def wrap_async(mod: ModuleType, original: Any) -> Any:
    @functools.wraps(original)
    async def send(self: Any, request: Any, *, stream: bool = False, **kw: Any) -> Any:
        run = current
        call = run.open(request) if run else None
        if call is None:
            return await original(self, request, stream=stream, **kw)
        if call.replay:
            return _replayed(mod, request, call, stream)
        try:
            with call.waiting():
                token = inside.set(True)
                try:
                    response = await original(self, request, stream=stream, **kw)
                    call.signed(lambda: response.request)
                finally:
                    inside.reset(token)
                if stream and response.status_code < 400:
                    _watch_stream(mod, response, call, True)
                    return response
                content = _put_back(mod, response, b"".join([c async for c in response.aiter_raw()])) if stream and not response.is_stream_consumed else await response.aread()
        except Exception as e:
            call.failed(e)
            raise
        if is_missing_model(response.status_code, content):
            try:
                call.models = model_names((await original(self, _models_request(self, request))).json())
            except Exception:
                pass
        call.answered(response.status_code, response.headers.get("content-type", ""), content)
        return response

    return send


_old_hook: Any = None


def _from_program(trace: Any) -> Any:
    """The trace without the part that belongs to `lookafter run`."""
    start, step = trace, trace
    while step is not None:
        if Path(step.tb_frame.f_code.co_filename) == Path(__file__).with_name("_launch.py"):
            start = step.tb_next
        step = step.tb_next
    while start is not None and start.tb_frame.f_code.co_filename.endswith(("runpy.py", "<frozen runpy>")):
        start = start.tb_next
    return start


def _on_crash(kind: type[BaseException], error: BaseException, trace: Any) -> None:
    if from_command is not None:
        trace = _from_program(trace)
        error.__traceback__ = trace
    if current:
        current.crashed, current.interrupted = True, issubclass(kind, KeyboardInterrupt)
        shown = "".join(traceback.format_exception(kind, error, trace))
        for find in (_keys.around, lambda: _keys.in_code(shown), lambda: _keys.in_crash(error)):
            with contextlib.suppress(Exception):
                current.learn(find())
        shown = _short(_record.hide(shown, current.secrets), 50_000)
        # After a stop, a framework may raise an error of its own. That comes from the stop, so it isn't a second problem.
        if not current.stopped_run and not issubclass(kind, Stopped) and (current.calls or issubclass(kind, Exception)):
            current.recorder.event("crash", list(current.secrets), kind=kind.__name__, text=_short(_record.hide(str(error), current.secrets), 10_000), trace=shown)
    if issubclass(kind, Stopped):
        if current:
            current.stopped = ""
        print(_color(visible(f"\n{error}"), 31), file=sys.stderr)
        while trace is not None and trace.tb_next is not None and "site-packages" not in trace.tb_next.tb_frame.f_code.co_filename:
            if Path(trace.tb_next.tb_frame.f_code.co_filename).parent == Path(__file__).parent:
                break
            trace = trace.tb_next
        if trace is not None:
            print(f"Where: {trace.tb_frame.f_code.co_filename}, line {trace.tb_lineno}", file=sys.stderr)
        return
    (_old_hook or sys.__excepthook__)(kind, error, trace)
    if current is None or current.stopped_run or not issubclass(kind, Exception):
        return
    from . import _crash

    hint = _crash.explain(kind.__name__, _record.hide(str(error), current.secrets), shown, current.recording())
    text = f"{hint.why} {hint.fix}" if hint else current.advice and f"The last model call failed. {current.advice}"  # once more, because Python's own error is long
    if text:
        place = _for_agents.where(shown)
        print(_color(visible(f"\nlookafter: {text}" + (f"\nWhere: {place}" if place else "")), 33), file=sys.stderr)


def _before_copy() -> None:
    if current and not current.closed and not current.log_started:
        current.log("")  # so that the copies all add to one story, and none of them begins it again


def _in_copy() -> None:
    if current and not current.closed:
        current.forked()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_copy, after_in_child=_in_copy)


def begin(run: Run) -> None:
    global current, _old_hook
    if current is None and _old_hook is None:
        atexit.register(finish)
    if sys.excepthook is not _on_crash:
        _old_hook, sys.excepthook = sys.excepthook, _on_crash
    _pools.install()
    if current:
        current.close()
    current = run
    if _for_agents.driven():
        run.finding = _for_agents.Finding()
        _record.listeners.append(run.finding)
    _usage.send_if_due()
    from . import _hooks

    if not _hooks.install():
        run.say("lookafter: httpx isn't installed, so there is nothing to watch. It comes with the anthropic, openai and google-genai packages.")


def finish() -> str:
    global current, _old_hook
    from . import _hooks

    run, current = current, None
    _hooks.uninstall()
    if sys.excepthook is _on_crash:
        sys.excepthook, _old_hook = _old_hook, None
    _pools.uninstall()
    if run is None:
        return ""
    run.close()
    return run.summary()
