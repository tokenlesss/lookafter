"""lookafter watch: a page in the browser that shows runs as they happen, and past ones.

It only reads the files in .lookafter/runs, so it can't slow down or break the program that is being watched.
The page has no data in it. The data needs the key that is in the printed address, and only this computer can ask for it.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import errno
import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections import OrderedDict
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from . import _compare, _record, _steps, _why

PORT = 2229  # "baby" on a phone's number keys
_MAX_RUNS = 300  # shown in the list
_MAX_OPEN = 8  # runs kept in memory with all their steps
_LONG = 6000  # characters of one text sent with a step; the rest comes when the person asks for it
_QUIET = 15  # seconds a file can be still before we check whether its program is alive
_GUESSES = False  # whether the page shows a step that lookafter only thinks went wrong. Off, because those are often another step than the one people pick
_LOCAL = re.compile(r"(127\.0\.0\.1|localhost|\[::1\])(:\d+)?", re.I)


def _alive(pid: int) -> bool:
    if not 0 < pid < 2**31:
        return False
    if sys.platform == "win32":  # os.kill would end the program there
        import ctypes

        kernel = ctypes.windll.kernel32
        handle, code = kernel.OpenProcess(0x1000, False, pid), ctypes.c_ulong()
        if not handle:
            return False
        kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return code.value == 259  # still active
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _cut(text: Any, limit: int | None = _LONG) -> dict[str, Any]:
    text = text if isinstance(text, str) else "" if text is None else json.dumps(text, ensure_ascii=False, default=str)
    return {"text": text} if limit is None or len(text) <= limit else {"text": text[:limit], "more": len(text) - limit}


def _parts(message: Any, limit: int | None = _LONG) -> list[dict[str, Any]]:
    return [{"kind": p.kind, "name": p.name, "error": p.error, **_cut(p.text, limit)} for p in message.parts]


def _tool(t: Any) -> dict[str, Any]:
    failed, empty = t.error, t.result == ""
    if t.result is not None:  # most APIs don't say that a tool failed, so the text has to
        try:
            failed, empty = _steps.judge(t.result, failed)[:2]
        except Exception:  # an odd result: then only what the API said counts
            pass
    return {"name": t.name, "args": _cut(t.args), "result": None if t.result is None else _cut(t.result), "error": failed, "empty": empty, "seconds": t.seconds, "back": t.answered_in}


def _reason(run: Any) -> dict[str, Any] | None:
    """What ended a run, if the recording shows it."""
    try:
        found = _why.why(run).found
        shown = found if found and (found.sure or _GUESSES) else None
        return {"found": dataclasses.asdict(shown) if shown else None, "own": _why.at_end(run)}
    except Exception:  # the page is still useful without it
        return None


def _last_words(run: Any) -> list[str]:
    return next((c.answer.text.split() for c in reversed(run.calls) if c.answer), [])


def _against(run: Any, good: Any) -> dict[str, Any]:
    found = dataclasses.asdict(_compare.compare(run, good))
    if found["kind"] == "answer" and _last_words(run) == _last_words(good):
        found |= {"step": None, "what": "Both runs called the same tools and gave the same answer."}
    return {**found, "good_text": found["good"], "good": good.id, "at": good.started}


def _step(call: Any, tools: list[Any]) -> dict[str, Any]:
    """What the page shows for one call to the model."""
    said = []  # what the program added since the last call, without the model's own words and tool results, which have their place already
    for m in call.messages[call.new :]:
        if m.role != "assistant":
            said += [{"role": m.role, **p} for p in _parts(m) if p["kind"] != "result" and (p["text"] or p["kind"] != "text")]
    answer = _parts(call.answer) if call.answer else []
    return {
        "n": call.n,
        "at": call.started,
        "seconds": call.seconds,
        "first": call.first,
        "model": call.model,
        "after": call.after,
        "before": call.new,
        "sent": said[-6:],
        "answered": call.answer is not None,
        "said": [p for p in answer if p["kind"] != "call"],
        "tools": [_tool(t) for t in tools],
        "usage": call.usage,
        "usd": call.usd,
        "replayed": call.replayed,
        "error": {"status": call.status, "text": call.error[:_LONG], "advice": call.advice} if call.error else None,
        "notes": [n for n in call.notes if n != call.advice],
    }


def _tool_names(tools: list[Any]) -> list[str]:
    """What the program offered the model. Each API lists them in its own form, and Gemini puts many in one."""
    names = []
    for t in tools if isinstance(tools, list) else []:
        if not isinstance(t, dict):
            continue
        many = t.get("functionDeclarations") or t.get("function_declarations")
        for f in many if isinstance(many, list) else [t.get("function") or t]:
            if isinstance(f, dict):
                names.append(str(f.get("name") or f.get("type") or "?"))
    return names


def _whole(call: Any) -> dict[str, Any]:
    """Everything that was sent in one call, for the person who asks to see it."""
    return {
        "n": call.n,
        "model": call.model,
        "host": call.host,
        "system": _cut(call.system, None)["text"],
        "tools": _tool_names(call.tools),
        "options": _cut(call.options, None)["text"],
        "messages": [{"role": m.role, "new": i >= call.new, "kept": i < call.kept, "parts": _parts(m, None)} for i, m in enumerate(call.messages)],
        "answer": _parts(call.answer, None) if call.answer else [],
        "usage": call.usage,
    }


def _runs_on(path: Path, still: float) -> bool:
    """Whether the program that writes this file is probably still there. Its process id is the third part of the name."""
    pid = "".join(path.stem.split("-")[2:3])
    return still < _QUIET or (still < 172_800 and pid.isdecimal() and _alive(int(pid)))


def _summary(run: Any, path: Path, still: float) -> dict[str, Any]:
    calls = run.calls
    if run.crash:
        state = "ended" if run.crash["kind"] == "KeyboardInterrupt" else "crashed"
    elif run.stop:
        state = "stopped"
    elif run.ended is not None:
        state = "failed" if calls and calls[-1].error else "finished"
    else:
        state = "running" if _runs_on(path, still) else "gone"
    last = max([run.started, *(c.started + (c.seconds or 0.0) for c in calls[-20:])])
    failed = sum(1 for c in calls if c.error)
    return {
        "id": path.stem,
        "program": run.program,
        "state": state,
        "started": run.started,
        "ended": run.ended if run.ended is not None else (last if state != "running" else None),
        "steps": len(calls),
        "usd": run.usd,
        "unknown": run.unknown,
        "tokens": run.tokens,
        "input": sum((c.usage or {}).get("input", 0) for c in calls if not c.replayed),
        "cached": sum((c.usage or {}).get("cache_read", 0) for c in calls if not c.replayed),
        "free": sum(1 for c in calls if c.replayed),
        "failed": failed,
        "limits": run.limits,
        "notes": list(dict.fromkeys(n for notes in [run.notes, *(c.notes for c in calls if not c.error)] for n in notes))[:50],
        "stop": run.stop,
        "crash": {"kind": run.crash["kind"][:80], "text": run.crash["text"][:_LONG], "trace": run.crash["trace"][-_LONG:]} if run.crash else None,
    }


class _Known:
    def __init__(self) -> None:
        self.stamp: tuple[int, int] = (0, 0)
        self.changed = 0
        self.summary: dict[str, Any] = {}
        self.path = Path()


class _Open:
    def __init__(self) -> None:
        self.seen: Any = None  # the file's stamp and the run's state, when it was last read
        self.why: dict[str, Any] | None = None
        self.steps: list[tuple[int, str]] = []  # when it last changed, and the step as JSON


class Runs:
    """What the page knows about the runs in one folder. Every change gets a number, so the page can ask for what is new."""

    def __init__(self, folder: str | Path) -> None:
        self.folder, self.shown_as = Path(folder).absolute(), str(folder)
        self.lock = threading.Lock()
        self.change = int(time.time() * 1000)  # higher than any number from an earlier start
        self.known: dict[str, _Known] = {}
        self.order: list[str] = []
        self.opened: OrderedDict[str, _Open] = OrderedDict()
        self.next_look = 0.0
        self.broken = ""  # the last file that couldn't be read

    def look(self) -> None:
        if time.monotonic() < self.next_look:
            return
        began = time.monotonic()
        order = []
        try:
            paths = _record.runs(self.folder)[:_MAX_RUNS]
        except OSError:
            paths = []
        for path in paths:
            try:
                info = path.stat()
                stamp = (info.st_size, info.st_mtime_ns)
                still = time.time() - info.st_mtime
                known = self.known.get(path.stem) or _Known()
                quiet = known.summary.get("state") == "running" and still >= _QUIET and not _runs_on(path, still)
                if known.stamp != stamp or quiet:
                    self.change += 1
                    known.stamp, known.summary, known.path, known.changed = stamp, _summary(_record.read(path), path, still), path, self.change
                    self.known[path.stem] = known
            except Exception as e:  # the other runs still show
                if path.stem not in self.known:
                    self.broken = f"{path.name}: {type(e).__name__}"
                    continue
            order.append(path.stem)
        if order != self.order:
            self.change += 1
            self.order = order
            self.known = {k: v for k, v in self.known.items() if k in set(order)}
        took = time.monotonic() - began
        self.next_look = time.monotonic() + max(0.2, took * 4)  # long runs are looked at less often

    def steps(self, name: str, since: int) -> tuple[list[str], int]:
        """The steps of one run that changed after `since`, as JSON, and how many steps there are."""
        known = self.known[name]
        run = self.opened.setdefault(name, _Open())
        self.opened.move_to_end(name)
        seen = (known.stamp, known.summary["state"])
        if run.seen != seen:
            read = _record.read(known.path)
            run.why = None if seen[1] == "running" else _reason(read)  # the model may still put it right
            tools: dict[int, list[Any]] = {}
            for t in read.tool_runs():
                tools.setdefault(t.asked_in, []).append(t)
            for i, call in enumerate(read.calls):
                text = json.dumps(_step(call, tools.get(call.n, [])), ensure_ascii=False, default=str)
                if i >= len(run.steps):
                    run.steps.append((known.changed, text))
                elif run.steps[i][1] != text:
                    run.steps[i] = (known.changed, text)
            del run.steps[len(read.calls) :]
            run.seen = seen
        while len(self.opened) > _MAX_OPEN:
            self.opened.popitem(last=False)
        return [text for changed, text in run.steps if changed > since], len(run.steps)

    def news(self, since: int, name: str, steps_since: int) -> tuple[bool, str]:
        """Whether anything changed, and the answer for the page."""
        with self.lock:
            self.look()
            runs = [k.summary for k in (self.known[n] for n in self.order) if k.changed > since]
            steps, count, why = [], None, None
            if name in self.known and self.known[name].changed > steps_since:
                steps, count = self.steps(name, steps_since)
                why = self.opened[name].why
            body = {"change": self.change, "now": time.time(), "folder": self.shown_as, "order": self.order, "runs": runs, "run": name, "count": count, "why": why}
            text = json.dumps(body, ensure_ascii=False, default=str)
            return self.change > since or count is not None, f'{text[:-1]}, "steps": [{", ".join(steps)}]}}'

    def answer(self, what: str, asked: dict[str, str]) -> Any:
        """The answer to a question about one run, or None."""
        with self.lock:
            known = self.known.get(asked.get("run", ""))
        if known is None:
            return None
        run = _record.read(known.path)
        if what == "/step":
            call = next((c for c in run.calls if str(c.n) == asked.get("n")), None)
            return _whole(call) if call else None
        if what == "/source":
            words = asked.get("words", "")[:500]
            return {"text": _why.source_text(run, words) if _why.source(run, words).place else ""}
        if what == "/compare":
            good = _compare.earlier_good(run, str(self.folder))
            return _against(run, good) if good else {"good": None}
        return None


def _page() -> tuple[bytes, str]:
    """The page, and the rule that lets the browser run only the script and the styles that are in it."""
    page = Path(__file__).with_name("_dashboard.html").read_bytes().replace(b"\r\n", b"\n")

    def digest(tag: bytes) -> str:
        found = re.search(rb"<" + tag + rb">(.*?)</" + tag + rb">", page, re.S)
        return "'sha256-" + base64.b64encode(hashlib.sha256(found.group(1) if found else b"").digest()).decode() + "'"

    return page, (
        f"default-src 'none'; script-src {digest(b'script')}; style-src {digest(b'style')}; font-src data:; img-src data: blob:; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'; require-trusted-types-for 'script'"
    )


def _same(given: str, secret: str) -> bool:
    return hmac.compare_digest(given.encode("utf-8", "replace"), secret.encode())


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows it would let another program take over the port

    def __init__(self, port: int, runs: Runs) -> None:
        self.runs, self.key = runs, secrets.token_urlsafe(24)
        self.once = ""  # stands in for the key in the browser's command line, which other users of this computer can see. Works one time.
        self.page, self.rules = _page()
        self.closing = False
        super().__init__(("127.0.0.1", port), _Handler)

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def server_close(self) -> None:
        self.closing = True
        super().server_close()

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/#{self.key}"  # what comes after # never leaves the browser

    def address_for_browser(self) -> str:
        self.once = "once-" + secrets.token_urlsafe(24)
        return f"http://127.0.0.1:{self.server_port}/#{self.once}"

    def swap(self, once: str) -> bytes | None:
        """The key, for the first one who has the code that was given to the browser."""
        with self.runs.lock:
            if not self.once or not _same(once, self.once):
                return None
            self.once = ""
            return self.key.encode()

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass  # a closed tab isn't worth a message


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "lookafter", ""
    timeout = 60

    def do_GET(self) -> None:
        if not _LOCAL.fullmatch(self.headers.get("Host", "")):  # a website that points its own name at this computer
            return self.reply(403, "text/plain", b"Open this page as 127.0.0.1 or localhost.")
        url = urlsplit(self.path)
        if url.path == "/":
            return self.reply(200, "text/html", self.server.page)
        if url.path not in ("/news", "/step", "/source", "/compare", "/key"):
            return self.reply(404, "text/plain", b"There is nothing here.")
        given = self.headers.get("X-Lookafter-Key", "")
        swapped = self.server.swap(given) if url.path == "/key" else None
        if swapped is None and (url.path == "/key" or not _same(given, self.server.key)):
            return self.reply(403, "text/plain", b"This needs the key from the address that lookafter printed.")
        if swapped is not None:
            return self.reply(200, "text/plain", swapped)
        asked = {k: v[0] for k, v in parse_qs(url.query).items()}
        name = asked.get("run", "")

        def number(k: str) -> int:
            return int(asked[k]) if asked.get(k, "").isdecimal() and len(asked[k]) < 20 else 0

        if url.path != "/news":
            try:
                found = self.server.runs.answer(url.path, asked)
            except Exception:  # an odd or deleted file
                found = None
            if found is None:
                return self.reply(404, "text/plain", b"lookafter can't tell.")
            return self.reply(200, "application/json", json.dumps(found, ensure_ascii=False, default=str).encode("utf-8", "replace"))
        until = time.monotonic() + min(number("wait"), 25)
        while True:
            new, text = self.server.runs.news(number("since"), name, number("steps"))
            if new or time.monotonic() >= until or self.server.closing:
                return self.reply(200, "application/json", text.encode("utf-8", "replace"))
            time.sleep(0.2)

    def reply(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        for k, v in {
            "Content-Type": f"{kind}; charset=utf-8",
            "Content-Length": str(len(body)),
            "Cache-Control": "no-store",
            "Content-Security-Policy": self.server.rules,
            "Cross-Origin-Opener-Policy": "same-origin",
            "Cross-Origin-Resource-Policy": "same-origin",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        }.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


def _ports(port: int | None) -> Iterator[int]:
    if port is not None:
        yield port
        return
    yield from range(PORT, PORT + 10)
    yield 0  # any free one


def serve(folder: str | Path = ".lookafter", port: int | None = None) -> _Server:
    """Start the page for one folder, on this computer only. The caller runs serve_forever()."""
    runs = Runs(folder)
    for p in _ports(port):
        try:
            return _Server(p, runs)
        except OSError as e:
            if port is not None or e.errno not in (errno.EADDRINUSE, errno.EACCES, getattr(errno, "WSAEACCES", errno.EACCES)):
                raise
    raise OSError(errno.EADDRINUSE, "no free port")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="lookafter watch", description="See your agent's runs in the browser, live, with every step, tool call and cost. Only this computer can open the page.")
    p.add_argument("--folder", default=".lookafter", help="where the runs are (default .lookafter)")
    p.add_argument("--port", type=int, help=f"the port to use (default {PORT}, or the next free one)")
    p.add_argument("--no-open", action="store_true", help="only print the address, don't open the browser")
    p.add_argument("program", nargs="?", help="also run this program with lookafter on, such as agent.py")
    p.add_argument("args", nargs=argparse.REMAINDER, help="passed on to the program")
    p.epilog = "Everything that lookafter run accepts can go after --, such as: lookafter watch -- --max-usd 5 agent.py"
    options = p.parse_args(argv)
    command = [a for a in [options.program, *options.args] if a is not None]
    if len(command) == 1 and Path(command[0]).is_dir():  # lookafter watch FOLDER, like lookafter FOLDER
        given = Path(command.pop())
        options.folder = str(given if given.name == ".lookafter" or not (given / ".lookafter").is_dir() else given / ".lookafter")
    return _show(options, command)


def _show(options: argparse.Namespace, command: list[str]) -> int:
    try:
        server = serve(options.folder, options.port)
    except (OSError, OverflowError) as e:
        print(f"lookafter: can't use port {options.port} ({getattr(e, 'strerror', None) or e}). Try another one, or leave out --port.", file=sys.stderr)
        return 2
    threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
    print(f"lookafter: watch your agent here: {server.address}\n         Only this computer can open it. Press Ctrl+C to close it.", file=sys.stderr, flush=True)
    if not options.no_open and _has_browser():
        threading.Thread(target=webbrowser.open, args=(server.address_for_browser(),), daemon=True).start()
    code = 0
    try:
        if command:
            code = _run(command)
            print("lookafter: your program has ended. The page stays open until you press Ctrl+C.", file=sys.stderr, flush=True)
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print(file=sys.stderr)
    finally:
        server.shutdown()
        server.server_close()
    return code


def _has_browser() -> bool:
    """Without a screen, Python would open a text browser right in the terminal."""
    return sys.platform in ("win32", "darwin") or any(os.environ.get(k) for k in ("DISPLAY", "WAYLAND_DISPLAY", "BROWSER"))


def _run(command: list[str]) -> int:
    """`lookafter run` in a process of its own, so that the page outlives the program."""
    child = subprocess.Popen([sys.executable, "-m", "lookafter", "run", *command])
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:  # the program got it too; the next one closes the page
            continue
