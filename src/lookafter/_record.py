"""Keeps every run in full, one file for each, and reads them back.

A file has one JSON object on each line and is only ever added to, so it can be read while the program runs. The events:
run, call, answer, error, note, stop, crash, end. A call holds only what is new: `after` and `keep` say that it starts
with the first `keep` messages of call `after`. `follows` is the call whose answer it goes on from, when the service keeps
the conversation and the program sends only the new part. read() puts everything back together, in one form for all APIs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import _wire
from ._keys import hide

JSON = dict[str, Any]
_MAX_RUNS = 100  # files kept in a folder
_MAX_TEXT = 200_000  # characters of one text
# Where each API puts the conversation, the system prompt and the tools.
_PLACES = {
    "anthropic": ("messages", ("system",)),
    "chat": ("messages", ()),
    "responses": ("input", ("instructions",)),
    "gemini": ("contents", ("systemInstruction", "system_instruction")),
    "ollama": ("messages", ("system",)),
}

listeners: list[Callable[[JSON], None]] = []  # each gets every event, live. One that raises is dropped.


# Writing


@dataclass
class Link:
    """Where a call fits in: the call it continues, and what was the same."""

    n: int
    length: int
    setup: str  # hash of the model, the system prompt and the tools
    tokens: int = 0
    answered: float = 0.0


class Recorder:
    """Writes the events of one run. The caller holds a lock."""

    def __init__(self, folder: Path, about: JSON) -> None:
        self.folder, self.about, self.path = folder / "runs", about, None
        self.broken = False
        self.whole: dict[bytes, Link] = {}  # the hash of all messages of a call
        self.parts: dict[bytes, tuple[int, int]] = {}  # the hash of the first messages, and the first call that had them
        self.setups: dict[int, str] = {}

    def event(self, kind: str, secrets: list[str] | None = None, /, **data: Any) -> None:
        if self.broken and not listeners:
            return
        line = {"type": kind, "at": round(time.time(), 3), **data}  # the time first, because a disk can be slow
        try:
            if self.path is None and not self.broken:
                self._start(line["at"], secrets or [])
            self._write(line, secrets or [])
        except Exception:
            self.broken = True  # a full or read-only disk: the program matters more

    def _start(self, at: float, secrets: list[str]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder.parent / ".gitignore").write_text("*\n")
        name = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(at))}-{os.getpid()}"
        taken = len(list(self.folder.glob(f"{name}*.jsonl")))
        self.path = self.folder / f"{name}{f'-{taken + 1}' if taken else ''}.jsonl"
        for old in runs(self.folder.parent)[_MAX_RUNS - 1 :]:
            old.unlink(missing_ok=True)
        python = "{}.{}.{}".format(*sys.version_info)
        self._write({"type": "run", "v": 1, "at": at, "id": self.path.stem, "python": python, **self.about}, secrets)

    def _write(self, event: JSON, secrets: list[str]) -> None:
        line = hide(json.dumps(event, ensure_ascii=False, default=str), [json.dumps(s, ensure_ascii=False)[1:-1] for s in secrets])
        if self.path is not None and not self.broken:
            with open(self.path, "a", encoding="utf-8", errors="replace", newline="\n") as f:
                f.write(line + "\n")
        for listen in listeners[:]:
            try:
                listen(_wire.loads(line))
            except Exception:
                listeners.remove(listen)

    def call(self, n: int, api: str, host: str, model: str, body: JSON, secrets: list[str], follows: int | None = None) -> Link | None:
        """Write a call down. Returns the call whose whole conversation this one continues, if there is one."""
        messages, system, tools, options = _split(api, body)
        setup = hashlib.sha256(json.dumps([model, system, tools], default=str).encode()).hexdigest()
        self.setups[n] = setup
        about = {"n": n, "api": api, "host": host, "model": model, "stream": bool(body.get("stream"))}
        if follows is not None:
            new = {} if self.setups.get(follows) == setup else {k: _trim(v, secrets) for k, v in (("system", system), ("tools", tools)) if v}
            self.event("call", secrets, **about, after=None, keep=0, follows=follows, messages=_trim(messages, secrets), **new, options=_trim(options, secrets))
            return None
        chain, so_far = [], b""
        for m in messages:
            so_far = hashlib.sha256(so_far + json.dumps(m, default=str).encode()).digest()
            chain.append(so_far)
        before = next((self.whole[c] for c in reversed(chain) if c in self.whole), None)
        after, keep = (before.n, before.length) if before else (None, 0)
        if before is None:
            # Not a whole conversation, but maybe a branch of one: they share at least one answer.
            for i in range(len(chain), 0, -1):
                if chain[i - 1] in self.parts:
                    if any(isinstance(m, dict) and m.get("role") in ("assistant", "model") for m in messages[:i]):
                        after, keep = self.parts[chain[i - 1]][0], i
                    break
        same = after is not None and self.setups.get(after) == setup
        extra = {} if same else {k: _trim(v, secrets) for k, v in (("system", system), ("tools", tools)) if v or after is not None}
        self.event("call", secrets, **about, after=after, keep=keep, messages=_trim(messages[keep:], secrets), **extra, options=_trim(options, secrets))
        for i, c in enumerate(chain):
            self.parts.setdefault(c, (n, i + 1))
        if chain:
            self.whole[chain[-1]] = Link(n, len(chain), setup)
        return before if before and before.setup == setup else None

    def answered(self, n: int, tokens: int) -> None:
        for link in reversed(self.whole.values()):
            if link.n == n:
                link.tokens, link.answered = tokens, time.monotonic()
                return


def _split(api: str, body: JSON) -> tuple[list[Any], Any, Any, JSON]:
    where, systems = _PLACES[api]
    messages = body.get(where)
    if api == "ollama" and "prompt" in body:
        where, messages = "prompt", body["prompt"]
    if not isinstance(messages, list):
        messages = [{"role": "user", "content": messages}] if messages else []
    system = next((body[s] for s in systems if body.get(s)), None)
    options = {k: v for k, v in body.items() if k not in (where, *systems, "tools", "model", "stream")}
    return messages, system, body.get("tools"), options


def _trim(value: Any, secrets: list[str]) -> Any:
    """Leaves out pictures and other data, which nobody reads as text, and the end of very long texts."""
    if isinstance(value, str):
        if len(value) > 2000 and not re.search(r"\s", value[:2000]):
            return f"[{len(value):,} characters of data]"
        return value if len(value) <= _MAX_TEXT else f"{hide(value, secrets)[:_MAX_TEXT]}... ({len(value) - _MAX_TEXT:,} more characters)"
    if isinstance(value, dict):
        return {k: _trim(v, secrets) for k, v in value.items()}
    return [_trim(v, secrets) for v in value] if isinstance(value, list) else value


# Reading


@dataclass
class Part:
    kind: str  # text, thinking, call, result or other
    text: str = ""  # for a call: its arguments, as JSON
    id: str = ""
    name: str = ""
    error: bool = False


@dataclass
class Message:
    role: str  # user, assistant, tool or system
    parts: list[Part] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.parts if p.kind == "text" and p.text)


@dataclass
class Call:
    n: int
    api: str = ""
    host: str = ""
    model: str = ""
    started: float = 0.0
    after: int | None = None
    new: int = 0  # messages[new:] weren't in call `after`
    kept: int = 0  # messages[:kept] weren't sent, because the service has them
    messages: list[Message] = field(default_factory=list)
    system: str = ""
    tools: list[Any] = field(default_factory=list)
    options: JSON = field(default_factory=dict)
    answer: Message | None = None
    seconds: float | None = None  # None: no answer yet
    first: float | None = None
    status: int | None = None
    usage: dict[str, int] | None = None
    usd: float | None = None
    cut_off: bool = False
    replayed: bool = False
    error: str = ""
    advice: str = ""
    notes: list[str] = field(default_factory=list)
    raw: list[Any] = field(default_factory=list, repr=False)  # the messages in the provider's own form


@dataclass
class ToolRun:
    name: str
    args: str
    asked_in: int
    id: str = ""
    result: str | None = None  # None: it was never sent back
    error: bool = False
    answered_in: int | None = None
    seconds: float | None = None  # an estimate: from the answer to the next call


@dataclass
class Run:
    id: str
    program: str = ""
    lookafter: str = ""
    python: str = ""
    started: float = 0.0
    ended: float | None = None  # None: still running, or killed
    replay: bool = False
    limits: JSON = field(default_factory=dict)
    calls: list[Call] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    stop: JSON | None = None  # why, text
    crash: JSON | None = None  # kind, text, trace
    parent: int | None = None  # the process that made this one as a copy of itself, with fork

    @property
    def usd(self) -> float:
        return sum(c.usd or 0.0 for c in self.calls)

    @property
    def unknown(self) -> int:
        """Answers that cost an unknown amount."""
        return sum(c.answer is not None and c.usd is None for c in self.calls)

    @property
    def tokens(self) -> int:
        return sum(c.usage["input"] + c.usage["output"] for c in self.calls if c.usage and not c.replayed)

    def tool_runs(self) -> list[ToolRun]:
        """Every tool the model asked for, with what came back."""
        by_id: dict[str, tuple[Part, Call]] = {}
        for c in self.calls:
            for m in c.messages[c.new :]:
                for p in m.parts:
                    if p.kind == "result" and p.id:
                        by_id.setdefault(p.id, (p, c))
        out = []
        for c in self.calls:
            asked = [p for p in c.answer.parts if p.kind == "call"] if c.answer else []
            later = next((d for d in self.calls if d.after == c.n and d.new == len(c.messages)), None)
            unnamed = [p for m in (later.messages[later.new :] if later else []) for p in m.parts if p.kind == "result" and not p.id]
            for p in asked:
                run = ToolRun(p.name, p.text, c.n, p.id)
                found = by_id.get(p.id) if p.id else None
                if found is None and unnamed and later:  # Gemini and Ollama: by name, or in the same order
                    match = next((u for u in unnamed if u.name == p.name), unnamed[0])
                    unnamed.remove(match)
                    found = match, later
                if found:
                    part, d = found
                    run.result, run.error, run.answered_in = part.text, part.error, d.n
                    run.seconds = max(0.0, d.started - c.started - (c.seconds or 0.0))
                out.append(run)
        return out


def runs(folder: str | Path = ".lookafter") -> list[Path]:
    """The recordings in a folder, newest first."""
    paths = list((Path(folder) / "runs").glob("*.jsonl"))
    second = {p: p.stem[:15] for p in paths}
    shared = Counter(second.values())
    return sorted(paths, key=lambda p: (second[p], _at(p) if shared[second[p]] > 1 else 0.0, [int(x) for x in re.findall(r"\d+", p.stem)]), reverse=True)


def _at(path: Path) -> float:
    """When a run started, more exactly than its name says. Process numbers don't show the order, on Windows least of all."""
    try:
        with open(path, "rb") as f:
            return float(_wire.loads(f.readline())["at"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0


def events(path: str | Path) -> Iterator[JSON]:
    """The lines that can be read. The last one can be half written."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                e = _wire.loads(line)
            except ValueError:
                continue
            if isinstance(e, dict):
                yield e


def read(path: str | Path) -> Run:
    """One run, put back together. Skips what it doesn't know. Raises OSError if there is no such file."""
    run = Run(Path(path).stem)
    calls: dict[Any, Call] = {}
    for e in events(path):
        try:
            _add(run, calls, e)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return run


def _add(run: Run, calls: dict[Any, Call], e: JSON) -> None:
    kind, at, call = e["type"], float(e["at"]), calls.get(e.get("n"))
    if kind == "run":
        run.started, run.limits, run.replay = at, e.get("limits") or {}, bool(e.get("replay"))
        run.program, run.lookafter, run.python = str(e.get("program", "")), str(e.get("lookafter", "")), str(e.get("python", ""))
        run.parent = e.get("parent")
    elif kind == "call":
        c = Call(int(e["n"]), e["api"], str(e.get("host", "")), str(e.get("model", "")), at, options=e.get("options") or {})
        before = calls.get(e.get("after"))
        if before:
            c.after, c.new = before.n, min(int(e["keep"]), len(before.messages))
            c.system, c.tools, c.messages, c.raw = before.system, before.tools, before.messages[: c.new], before.raw[: c.new]
        follows = calls.get(e.get("follows"))
        if follows:
            before = follows
            c.after, c.system, c.tools = before.n, before.system, before.tools
            c.messages = before.messages + ([before.answer] if before.answer else [])
            c.new = c.kept = len(c.messages)
        if "system" in e or not before:
            c.system = _wire.plain(e.get("system"))
        if "tools" in e or not before:
            c.tools = e["tools"] if isinstance(e.get("tools"), list) else []
        c.raw = c.raw + list(e["messages"])
        c.messages = c.messages + [read_message(c.api, m) for m in e["messages"]]
        calls[c.n] = c
        run.calls.append(c)
    elif kind == "answer" and call:
        call.seconds, call.first, call.status = float(e["seconds"]), e.get("first"), e.get("status")
        call.model, call.usage, call.usd = str(e.get("model") or call.model), e.get("usage"), e.get("usd")
        call.cut_off, call.replayed = bool(e.get("cut_off")), bool(e.get("replayed"))
        said = [Part(k, e[name]) for k, name in (("thinking", "thinking"), ("text", "text")) if e.get(name)]
        call.answer = Message("assistant", said + [Part("call", str(t["args"]), str(t.get("id") or ""), str(t["name"])) for t in e.get("tools") or []])
    elif kind == "error" and call:
        call.seconds, call.status, call.error, call.advice = float(e["seconds"]), e.get("status"), str(e["text"]), str(e.get("advice") or "")
    elif kind == "note":
        (call.notes if call else run.notes).append(str(e["text"]))
    elif kind == "stop":
        run.stop = {"why": str(e["why"]), "text": str(e["text"])}
    elif kind == "crash":
        run.crash = {"kind": str(e["kind"]), "text": str(e["text"]), "trace": str(e.get("trace", ""))}
    elif kind == "end":
        run.ended = at


def read_message(api: str, m: Any) -> Message:
    """One message, in the same form for every API. Never raises."""
    try:
        if not isinstance(m, dict):
            return Message("user", [Part("text", _wire.plain(m))])
        return _gemini(m) if api == "gemini" else _responses(m) if api == "responses" else _messages(m)
    except Exception:
        return Message("user", [Part("other", _wire.plain(m))])


def _blocks(content: Any) -> list[Part]:
    if not isinstance(content, list):
        return [Part("text", _wire.plain(content))] if content else []
    parts = []
    for b in content:
        kind = b.get("type", "text") if isinstance(b, dict) else "text"
        if kind in ("tool_use", "server_tool_use"):
            parts.append(Part("call", _wire.arguments(b.get("input")), str(b.get("id", "")), str(b.get("name", ""))))
        elif kind == "tool_result":
            parts.append(Part("result", _wire.plain(b.get("content")), str(b.get("tool_use_id", "")), error=bool(b.get("is_error"))))
        elif kind == "thinking":
            parts.append(Part("thinking", str(b.get("thinking", ""))))
        elif kind in ("text", "input_text", "output_text", "refusal"):
            parts.append(Part("text", _wire.plain(b)))
        else:
            parts.append(Part("other", _wire.plain(b)))
    return parts


def _messages(m: JSON) -> Message:
    """Anthropic, OpenAI chat and Ollama."""
    role = {"developer": "system", "function": "tool"}.get(str(m.get("role")), str(m.get("role") or "user"))
    if role == "tool":
        return Message("tool", [Part("result", _wire.plain(m.get("content")), str(m.get("tool_call_id", "")), str(m.get("tool_name") or m.get("name") or ""))])
    parts = [Part("thinking", str(m[k])) for k in ("reasoning_content", "reasoning", "thinking") if isinstance(m.get(k), str) and m[k]]
    parts += _blocks(m.get("content"))
    for c in m.get("tool_calls") or []:
        f = c.get("function") or c.get("custom") or {}
        parts.append(Part("call", _wire.arguments(f.get("arguments", f.get("input"))), str(c.get("id") or ""), str(f.get("name", ""))))
    parts += [Part("other", "[image]") for _ in m.get("images") or []]
    if parts and all(p.kind == "result" for p in parts):
        role = "tool"
    return Message(role, parts)


def _responses(m: JSON) -> Message:
    kind = m.get("type", "message")
    if kind == "function_call":
        return Message("assistant", [Part("call", _wire.arguments(m.get("arguments")), str(m.get("call_id", "")), str(m.get("name", "")))])
    if kind == "function_call_output":
        return Message("tool", [Part("result", _wire.plain(m.get("output")), str(m.get("call_id", "")))])
    if kind == "reasoning":
        return Message("assistant", [Part("thinking", _wire.plain(m.get("summary")))])
    return _messages(m) if "role" in m else Message("assistant", [Part("other", _wire.plain(m))])


def _gemini(m: JSON) -> Message:
    parts = []
    for p in m.get("parts") or []:
        call, result = p.get("functionCall") or p.get("function_call"), p.get("functionResponse") or p.get("function_response")
        if call:
            parts.append(Part("call", _wire.arguments(call.get("args")), str(call.get("id") or ""), str(call.get("name", ""))))
        elif result:
            got = result.get("response")
            parts.append(Part("result", _wire.plain(got), str(result.get("id") or ""), str(result.get("name", "")), isinstance(got, dict) and set(got) == {"error"}))
        elif "text" in p:
            parts.append(Part("thinking" if p.get("thought") else "text", str(p["text"])))
        else:
            parts.append(Part("other", "[data]" if "inlineData" in p or "inline_data" in p else _wire.plain(p)))
    role = "assistant" if m.get("role") == "model" else "tool" if parts and all(p.kind == "result" for p in parts) else "user"
    return Message(role, parts)
