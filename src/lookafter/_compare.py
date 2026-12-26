"""lookafter compare: the first place where a bad run and a good run went different ways.

Two runs of the same agent are never word for word the same. So this compares what they did (which tools, with which
arguments, and what came back) and not how they put it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from . import _steps, _wire
from ._core import visible
from ._steps import Result, arguments, reads, system_of, words_of
from ._why import cut, name_of, pick, why

_CHANGES = re.compile(r"(?:^|_)(?:modify|update|change|edit|cancel|delete|remove|create|add|write|save|send|submit|set|book|return|exchange|close|pay|move|rename|insert|post|put|patch|commit|deploy|refund|order|run|execute)(?:_|$)", re.I)  # tools that change something
_ENDS = re.compile(r"final|finish|submit|answer|done|complete|respond|transfer|handoff|hand_off|output", re.I)  # tools that end a run
_MOVING = re.compile(r"\d{4}-\d\d-\d\d(?:[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?)?|\b\d\d:\d\d(?::\d\d)?\b|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f-]{22}\b|\b\d{10}(?:\.\d+|\d{3})?\b|\b0x[0-9a-f]+\b", re.I)


@dataclass
class Difference:
    step: int | None  # in the bad run. None when they did the same things
    other: int | None  # the matching step in the good run, if there is one
    kind: str  # "setup", "result", "arguments", "extra", "missing", "look_up", "answer" or "none"
    what: str
    bad: str = ""
    good: str = ""
    setup: list[str] = field(default_factory=list)  # what was already different before the first answer
    same: int = 0  # how many tool calls in a row were the same from the start
    small: bool = False  # True when this difference may not matter


def compare(bad: Any, good: Any) -> Difference:
    if not bad.calls or not good.calls:
        return Difference(None, None, "none", "One of the two runs made no model calls, so there is nothing to compare.")
    setup = _setup(bad, good)
    mine, theirs = _actions(bad), _actions(good)
    same = 0
    for a, b in zip(mine, theirs, strict=False):
        if _key(a) != _key(b) or _still(a.text) != _still(b.text):
            break
        same += 1
    found = _first(bad, good, mine, theirs)
    if found.small or found.kind == "answer":
        found = _odd_number(bad, good) or found
    found.setup, found.same = setup, same
    return found


def _actions(run: Any) -> list[Result]:
    out = []
    for r in _steps.results(run):
        if r.tool and not (arguments(r.args) and re.fullmatch(r"think|thought|plan|scratchpad", r.tool, re.I)):
            out.append(r)
    return out


def _key(r: Result) -> tuple[str, str]:
    values = arguments(r.args)
    return r.tool, json.dumps(values, sort_keys=True, default=str).casefold() if values else r.args.strip()


def _still(text: str) -> str:
    """The text without times and random ids, which are different in every run."""
    try:
        text = json.dumps(_wire.loads(text), sort_keys=True)
    except ValueError:
        pass
    return " ".join(_MOVING.sub("*", text).split())


def _changes(r: Result) -> bool:
    return bool(_CHANGES.search(r.tool)) and not re.match(r"(?:get|find|search|list|read|fetch|look|query|show|check|view)", r.tool, re.I)


def _show(r: Result) -> str:
    return f"{r.tool}({cut(r.args, 120)})"


def _first(bad: Any, good: Any, mine: list[Result], theirs: list[Result]) -> Difference:
    left = list(theirs)  # what the good run did and this one hasn't done yet
    small: Difference | None = None  # a difference that may not matter
    for r in mine:
        twin = next((x for x in left if _key(x) == _key(r)), None)
        if twin:
            left.remove(twin)
            if r.failed and not twin.failed:
                return Difference(r.step, twin.step, "result", f"Both runs called {_show(r)}. It worked in the good run and failed in the bad one.", cut(r.message or r.text, 200), cut(twin.text, 200))
            if r.empty and not twin.empty and reads(r.tool):
                return Difference(r.step, twin.step, "result", f"Both runs called {_show(r)}. It found something in the good run and nothing in the bad one.", cut(r.text, 200) or "(empty)", cut(twin.text, 200))
            if not small and r.seen is not None and twin.seen is not None and _still(r.text) != _still(twin.text):
                a, b = _apart(r.text, twin.text)
                small = Difference(r.step, twin.step, "result", f"Both runs called {_show(r)} and got different answers.", a, b, small=True)
            continue
        if any(_key(x) == _key(r) for x in theirs) and not _changes(r):
            continue  # it looked up the same thing again
        retried = r.failed and any(x.tool == r.tool and not x.failed and x.step > r.step for x in mine)
        if (_changes(r) or _ENDS.search(r.tool)) and not retried:
            near = next((x for x in left if x.tool == r.tool and not any(_key(x) == _key(m) for m in mine)), None)
            if near:
                names = _which(r, near)
                return Difference(r.step, near.step, "arguments", f"Both runs called {r.tool}, with a different {names}.", cut(r.args, 300), cut(near.args, 300))
            return Difference(r.step, None, "extra", f"Only the bad run called {_show(r)}.", cut(r.message or r.text, 200))
        if not small:
            instead = next((x for x in left if not any(_key(x) == _key(m) for m in mine)), None)
            small = Difference(r.step, instead.step if instead else None, "look_up", f"The bad run called {_show(r)}" + (f", and the good run called {_show(instead)}." if instead else ", and the good run didn't."), cut(r.message or r.text, 200), small=True)
    never = next((x for x in left if _changes(x) and not x.failed), None)
    last = next((c.n for c in reversed(bad.calls) if c.answer), None)
    if never:
        return Difference(last, never.step, "missing", f"The good run called {_show(never)}. The bad run never did.", cut(_said(bad, last), 200), cut(never.text, 200))
    if small:
        return small
    never = next((x for x in left if not any(_key(x) == _key(m) for m in mine)), None)
    if never:
        return Difference(last, never.step, "missing", f"The good run also called {_show(never)}. The bad run never did.", cut(_said(bad, last), 200), cut(never.text, 200))
    end = next((c.n for c in reversed(good.calls) if c.answer), None)
    a, b = _said(bad, last), _said(good, end)
    if _still(a) == _still(b):
        return Difference(None, None, "none", "Both runs called the same tools and gave the same answer." if mine or theirs else "Neither run called a tool, and both gave the same answer.")
    x, y = _apart(a, b)
    return Difference(last, end, "answer", ("Both runs called the same tools and got the same results." if mine or theirs else "Neither run called a tool.") + " What is different is the answer the model wrote.", x, y)


_NUMBER = re.compile(r"(?<![\w.#-])\d[\d,]*(?:\.\d+)?(?![\w-])")


def _numbers(text: str) -> set[str]:
    text = re.sub(r"^\s*\d+[.)]\s", " ", text, flags=re.M)  # not the numbers of a list
    out = set()
    for n in _NUMBER.findall(text):
        n = n.replace(",", "").rstrip(".")
        if not re.fullmatch(r"(?:19|20)\d\d", n):  # a year is hardly ever the mistake
            out.add(n.rstrip("0").rstrip(".") if "." in n else n)
    return out


def _odd_number(bad: Any, good: Any) -> Difference | None:
    """A number that the model wrote in the bad run, that nothing had shown it, and that the good run never had."""
    known = set()
    for c in good.calls:
        known |= _numbers("\n".join(p.text or "" for m in [*c.messages[c.new :], *([c.answer] if c.answer else [])] for p in m.parts))
    shown: set[str] = set()
    for c in bad.calls:
        shown |= _numbers("\n".join([system_of(c), *(p.text or "" for m in c.messages[c.new :] for p in m.parts)]))
        said = words_of(c.answer) if c.answer else ""
        odd = [n for n in sorted(_numbers(said) - shown - known, key=lambda n: said.find(n)) if said]
        if odd and c.n > 1:
            line = next((x for x in said.splitlines() if odd[0] in x.replace(",", "")), said)
            return Difference(c.n, None, "number", f"In step {c.n} of the bad run the model wrote {odd[0]}. Nothing it had been shown holds that number, and the good run never had it.", cut(line, 200))
        shown |= _numbers(said)
    return None


def _said(run: Any, n: int | None) -> str:
    return next((words_of(c.answer) for c in run.calls if c.n == n and c.answer), "")


def _apart(a: str, b: str, around: int = 60) -> tuple[str, str]:
    """The part of two texts where they start to differ."""
    a, b = " ".join(a.split()), " ".join(b.split())
    i = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    start = max(0, i - around)
    lead = "..." if start else ""
    return lead + cut(a[start:], around * 3), lead + cut(b[start:], around * 3)


def _which(a: Result, b: Result) -> str:
    x, y = arguments(a.args), arguments(b.args)
    names = [k for k in dict.fromkeys([*x, *y]) if x.get(k) != y.get(k)]
    return " and ".join(names[:3]) or "way of writing the arguments"


def _task(run: Any) -> str:
    return next((words_of(m) for m in run.calls[0].messages if m.role == "user" and words_of(m).strip()), "").strip()


def _tools(call: Any) -> dict[str, str]:
    """The description of each tool, by its name. A tool in a form that isn't known is left out."""
    out = {}
    for t in call.tools or []:
        try:
            f = t["function"] if isinstance(t.get("function"), dict) else t
            for d in f.get("functionDeclarations") or f.get("function_declarations") or [f]:
                out[str(d.get("name") or d.get("type") or next(iter(d), "?"))] = json.dumps(d, sort_keys=True, default=str)
        except (AttributeError, TypeError):
            pass
    return out


def _setup(bad: Any, good: Any) -> list[str]:
    a, b = bad.calls[0], good.calls[0]
    out = []
    if a.model != b.model:
        out.append(f"The bad run used {a.model}, and the good run {b.model}.")
    if _still(_task(bad)) != _still(_task(good)):
        x, y = _apart(_task(bad), _task(good))
        out.append(f'The first message was different. Bad: "{x}" Good: "{y}"')
    if _still(system_of(a)) != _still(system_of(b)):
        x, y = _apart(system_of(a), system_of(b))
        out.append(f'The system prompt was different. Bad: "{x}" Good: "{y}"')
    s, t = _tools(a), _tools(b)
    for text, names in (("Only the good run had the tool", _missing(t, s)), ("Only the bad run had the tool", _missing(s, t)), ("The description changed for", [k for k in s if k in t and s[k] != t[k]])):
        if names:
            out.append(f"{text} {', '.join(names[:6])}.")
    for k in dict.fromkeys([*(a.options or {}), *(b.options or {})]):
        x, y = (a.options or {}).get(k), (b.options or {}).get(k)
        if x != y:
            out.append(f"{k} was {cut(json.dumps(x, default=str), 60)} in the bad run and {cut(json.dumps(y, default=str), 60)} in the good one.")
    return out


def _missing(a: Iterable[str], b: Iterable[str]) -> list[str]:
    return [k for k in a if k not in set(b)]


# Words for people


def text(bad: Any, good: Any) -> str:
    d = compare(bad, good)
    out = [f"{which} {name_of(r)}, {len(r.calls)} step{'s' * (len(r.calls) != 1)}" for which, r in (("Bad: ", bad), ("Good:", good))] + [""]
    if d.setup:
        out += ["They didn't start the same:"] + [f"  {x}" for x in d.setup[:6]] + [""]
    if d.same:
        out.append(f"The first {d.same} tool calls were the same." if d.same > 1 else "The first tool call was the same.")
    if d.step is None:
        return "\n".join([*out, d.what]) + "\n"
    out.append(f"{'A small difference, which may not matter,' if d.small else 'The first difference that matters'} is in step {d.step} of the bad run" + (f" (step {d.other} of the good one)." if d.other else "."))
    out += ["", f"  {d.what}"] + ([f"  Bad:  {d.bad}"] if d.bad else []) + ([f"  Good: {d.good}"] if d.good else [])
    return "\n".join(out) + "\n"


def earlier_good(bad: Any, folder: str) -> Any:
    """The newest earlier run of the same program, with the same first message, that ended well."""
    from . import _record

    paths = _record.runs(folder)
    names = [p.stem for p in paths]
    for path in paths[names.index(bad.id) + 1 :] if bad.id in names else paths:
        run = _record.read(path)
        if run.program != bad.program or not run.calls or run.crash or run.stop or run.ended is None or _still(_task(run)) != _still(_task(bad)):
            continue
        found = why(run).found
        if not found or not found.sure:
            return run
    return None


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="lookafter compare", description="Show the first place where a bad run went another way than a good one. No AI model is asked.")
    p.add_argument("good", nargs="?", default="", help="the good run: the start of its name in .lookafter/runs (default: the newest earlier run that ended well)")
    p.add_argument("--bad", default="", metavar="ID", help="the bad run (default: the last one)")
    p.add_argument("--folder", default=".lookafter", help="where the runs are (default .lookafter)")
    p.add_argument("--json", action="store_true", help="the same as JSON, for programs")
    args = p.parse_args(argv)
    bad = pick(args.folder, args.bad)
    good = pick(args.folder, args.good) if args.good else bad and bad.calls and earlier_good(bad, args.folder)
    if not bad or not good:
        missing = args.bad if not bad else args.good
        print(f"There is no run called {missing} in {args.folder}." if missing else "There is no earlier run of this program that ended well and started with the same message. Name one with lookafter compare NAME. lookafter runs shows their names.", file=sys.stderr)
        return 1
    print(json.dumps(dataclasses.asdict(compare(bad, good)), indent=2, ensure_ascii=False) if args.json else visible(text(bad, good)), end="" if not args.json else "\n")
    return 0
