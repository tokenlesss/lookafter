"""What each step of a recorded run asked for and what came back, whichever way the agent does it.

Most agents use tool calls. Others let the model write code or plain text, and send the outcome back as a normal message
("Observation: ...", "exitcode: 1 ..."). Both end up here as the same thing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from . import _wire

_LABEL = re.compile(r"^\s*(?:call id: \S+\s*)?(?:error:\s*\n\s*)?(?:\[?(?:observation|tool (?:result|output|response)|output|result|execution (?:result|output|logs?))s?\]?\s*:\s*)*", re.I)
_TEXT_RESULT = re.compile(r"^\s*(?:call id:|\[?observation|exitcode:|error:|tool (?:result|output|response)|execution (?:result|output|logs?)|traceback \(most recent)", re.I)
_EXCEPTION = re.compile(r"^(?:[\w.]+\.)?([A-Z]\w*(?:Error|Exception|Exit|Interrupt|Timeout|Warning|NotFound|Failed|Refused))\b:? ?(.*)", re.M)
_FAILED_START = re.compile(
    r"^\W{0,3}(?:an? )?(?:(?:tool|execution|runtime|fatal|unexpected|internal|server|http|api) )?(?:(?:error|exception|failure)\b(?! (?:rate|count|log|handling|codes?|types?)\b)|failed(?=\W*$|[:.,]| (?:to|with|because|due|at|in|on|while|after)\b))", re.I
)
_FAILED_SHORT = re.compile(
    r"\b(?:no such file or directory|permission denied|access denied|command not found|not recognized as|is not (?:found|available|supported|allowed|valid)|does(?: not|n't) exist|(?:could|can) ?not (?:be )?(?:found|find|open|read|connect|access|load)|"
    r"timed out|timeout|unauthori[sz]ed|forbidden|invalid (?:argument|input|request|api key|parameter)|rate limit)",
    re.I,
)
_HTTP_PAGE = re.compile(r"\b(?:title: |<title>|http(?:/[\d.]+)? |status(?:[ _]code)?\W{1,3}|error )(4\d\d|5\d\d)\b", re.I)
_NOTHING = re.compile(
    r"^\W*(?:null|none|undefined|no (?!such )(?:\w+ ){0,3}(?:results?|matches|matching \w+|data|records?|rows|items?|files?|documents?|entries|output|content|information)(?: (?:were |was )?(?:found|returned|available))?[^\n]{0,120}|(?:found )?0 (?:results?|matches|rows|items?|files?)[^\n]{0,60}|nothing (?:was )?found[^\n]{0,60}|empty)?\W*$",
    re.I,
)
_READS = re.compile(r"(?:^|[^a-z])(?:get|find|search|list|read|fetch|look|lookup|load|query|open|visit|browse|download|show|check|select|view|retrieve|inspect|scrape|grep)", re.I)


def reads(name: str) -> bool:
    """True for a tool whose whole point is what it returns."""
    return bool(_READS.search(re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower().replace("_", " ")))


@dataclass
class Result:
    """Something a step asked for, and what came back."""

    step: int  # the model call that asked for it
    seen: int | None  # the model call that was shown the outcome, or None if that never happened
    tool: str  # "" when the model wrote code or text instead of calling a tool
    args: str
    text: str
    failed: bool = False
    empty: bool = False
    kind: str = ""  # the exception's name, or an HTTP status
    message: str = ""  # the part of the text that says what went wrong
    thread: int = 0

    @property
    def what(self) -> str:
        return self.tool or "the code the model wrote"


def arguments(args: str) -> dict[str, Any]:
    try:
        value = _wire.loads(args or "{}")
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def judge(text: str, flagged: bool = False) -> tuple[bool, bool, str, str]:
    """(failed, empty, kind, message) for what a tool gave back."""
    text = text or ""
    labelled_error = bool(re.match(r"^\s*(?:call id: \S+\s*)?error:", text, re.I))
    body = _LABEL.sub("", text, count=1).strip()
    code = re.match(r"exitcode: (-?\d+)[^\n]*\n?(?:code output:)?\s*", body, re.I)
    if code:
        body = body[code.end() :].strip()
        if code[1] == "0" and not body.startswith("Traceback"):
            return False, not body, "", ""
    failed = flagged or labelled_error or bool(code)
    data: Any = None
    if body[:1] == "{" and len(body) < 20_000:
        try:
            data = _wire.loads(body)
        except ValueError:
            data = None
    if isinstance(data, dict):
        problem = data.get("error") or data.get("errors") or data.get("exception")
        if problem or data.get("success") is False or data.get("ok") is False or str(data.get("status")).lower() in ("error", "failed", "failure"):
            words = problem if isinstance(problem, str) else (problem.get("message") if isinstance(problem, dict) else None) or data.get("message") or body
            kind = _kind(str(words))
            return True, False, kind, _first(str(words))
        if not flagged:
            return False, not any(v not in (None, "", [], {}, 0) for v in data.values()), "", ""
    trace = body.find("Traceback (most recent call last)")
    if 0 <= trace < 400 or (trace >= 0 and code):
        failed = True
        body = body[body.rfind("Traceback (most recent call last)") :]
        last = list(_EXCEPTION.finditer(body))
        if last:
            return True, False, last[-1][1], _first(body[last[-1].start() :])
    if _FAILED_START.match(body) or (_EXCEPTION.match(body) and len(body) < 3000):
        failed = True
    page = _HTTP_PAGE.search(body[:400])
    if page and (failed or len(body) < 1500):
        return True, False, page[1], _first(body)
    if not failed and len(body) < 300 and _FAILED_SHORT.search(body) and not _nothing(body):
        failed = True
    if failed:
        if re.search(r"no results found|0 results|nothing (?:was )?found", body[:600], re.I):
            return True, True, "empty", _first(body)
        return True, False, _kind(body), _first(body)
    return False, body in ("[]", "{}", '""', "()", "set()") or _nothing(body), "", ""


def _nothing(text: str) -> bool:
    return len(text) < 1000 and bool(_NOTHING.match(text))  # on a long line of dashes this takes minutes


def _kind(text: str) -> str:
    found = _EXCEPTION.search(text) or re.search(r"\b([A-Z]\w*(?:Error|Exception))\b", text)
    if found:
        return found[1]
    status = re.search(r"\b(4\d\d|5\d\d)\b", text[:200])
    return status[1] if status and re.search(r"error|status|http|client|server", text[:200], re.I) else ""


def _first(text: str, limit: int = 240) -> str:
    """The part a person needs to read."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    # "Error:" on its own line says nothing yet
    start = next((i for i, line in enumerate(lines) if not re.fullmatch(r"\W*(?:error|exception|code output)\W*", line, re.I)), 0)
    out = " ".join(lines[start : start + 2])
    return out if len(out) <= limit else out[:limit].rstrip() + "..."


def words_of(message: Any) -> str:
    return "\n".join(p.text for p in message.parts if p.kind == "text" and p.text)


def system_of(call: Any) -> str:
    """The system prompt as text. Some APIs also take it as a list of parts."""
    value = getattr(call, "system", "") or ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _norm(text: str) -> str:
    return re.sub(r"\W+", "", text)[:300]


def threads(run: Any) -> dict[int, int]:
    """For each call, the first call of the conversation it belongs to."""
    out: dict[int, int] = {}
    for c in run.calls:
        out[c.n] = out.get(c.after, c.n) if c.after is not None else c.n
    return out


def results(run: Any) -> list[Result]:
    """Everything the model asked for, in order, with what came back."""
    thread = threads(run)
    out: list[Result] = []
    loose: dict[str, Result] = {}  # tool calls whose result didn't come back as a tool result
    ids = iter([(c.n, p) for c in run.calls if c.answer for p in c.answer.parts if p.kind == "call"])
    for t in run.tool_runs():
        r = Result(t.asked_in, t.answered_in, t.name, t.args if isinstance(t.args, str) else json.dumps(t.args, default=str), t.result or "", thread=thread.get(t.asked_in, 0))
        part = next(ids, None)
        if t.result is None and t.answered_in is None and part and part[1].id:
            loose[part[1].id] = r
        if t.answered_in is not None:
            r.failed, r.empty, r.kind, r.message = judge(r.text, t.error)
        out.append(r)
    said = {_norm(words_of(c.answer)): c.n for c in run.calls if c.answer and words_of(c.answer).strip()}
    answered = {c.n for c in run.calls if c.answer}
    known: set[tuple[int, str]] = set()
    handled: set[str] = set()
    for c in run.calls:
        for i, m in enumerate(c.messages[c.new :], c.new):
            if m.role in ("assistant", "model", "system", "developer"):
                continue
            text = words_of(m)
            if not text or not _TEXT_RESULT.match(text):
                continue
            ident = next((k for k in loose if k in text[:200]), None)
            if ident:
                r = loose.pop(ident)
                handled.add(ident)
                r.seen, r.text = c.n, text
                r.failed, r.empty, r.kind, r.message = judge(text)
                continue
            step = None
            for b in reversed(c.messages[:i]):  # the answer that this is the outcome of
                if b.role in ("user", "tool") and not _TEXT_RESULT.match(words_of(b)):
                    break
                step = said.get(_norm(words_of(b))) if b.role in ("assistant", "model") else None
                if step:
                    break
            step = step or (c.after if c.after in answered else None)
            ident = re.match(r"\s*call id: (\S+)", text, re.I)
            if step is None or (step, text[:200]) in known or (ident and ident[1] in handled):
                continue
            known.add((step, text[:200]))
            out.append(Result(step, c.n, "", "", text, *judge(text), thread=thread.get(step, 0)))
    return sorted(out, key=lambda r: r.step)
