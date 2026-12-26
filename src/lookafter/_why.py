"""lookafter why: what ended a run, and what to try.

It reads the recording of a run and says only what that proves: the program crashed, the AI service refused a call, or
lookafter stopped a loop. It asks no AI model, and nothing leaves the computer. Rules that guessed where a run that ended
normally went wrong were tried on runs that people had marked. They named the wrong step too often, so they aren't here.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import _crash, _steps
from ._core import visible
from ._steps import Result, arguments, system_of


@dataclass
class Finding:
    """One thing that went wrong."""

    step: int  # the model call to look at
    rule: str
    what: str  # what happened
    fix: str  # what to try
    why: str = ""  # where it came from, when that is known
    sure: bool = False  # True when the recording shows that this ended the run. False when it is only likely
    quote: str = ""  # the words in the run that show it
    also: list[int] = field(default_factory=list)  # later steps where the same thing happened


@dataclass
class Why:
    found: Finding | None
    others: list[Finding] = field(default_factory=list)  # smaller things that also happened
    ending: str = ""  # how the run ended, in a sentence


def cut(text: str, limit: int = 160) -> str:
    """One short line, without codes that could change the colours or the text of the terminal."""
    text = " ".join(re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]|[\x00-\x1f\x7f-\x9f]", " ", str(text)).split())
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


# What to do about a failed tool: (kinds, words in the message, whose fault, what to try). The first match wins.
_CAUSES: list[tuple[str, str, str]] = [
    (r"unexpected keyword argument|got an unexpected|missing \d+ required|missing (?:a )?required|takes \d+ positional|field required|validation error|invalid arguments?|extra inputs|required (?:property|parameter|argument)",
     "The model called it with arguments that the tool doesn't take.",
     "Make the tool's description name every argument and give an example call. In the tool, answer a wrong call with the names it does take."),
    (r"ModuleNotFoundError|No module named|ImportError", "A Python package that it needs isn't installed.", "Install the package. If the model writes the code, tell it which packages it can use."),
    (r"UnboundLocalError|NameError|IndentationError|SyntaxError|ZeroDivisionError|RecursionError|AttributeError|NoneType", "This is a mistake in the code, not something the model asked for wrongly.", "Fix that line in the code. Run the tool by itself with the same arguments to see it fail."),
    (r"FileNotFoundError|no such file|NotADirectoryError|cannot find the (?:file|path)", "There is no file with that name where the program looks.", "Give the model a tool that lists the files, or put the full path in your prompt."),
    (r"\b401\b|unauthori[sz]ed|api key|authentication", "The service refused the key or sign-in.", "Check the key or sign-in that this tool uses. The model can't fix this one."),
    (r"\b403\b|forbidden|PermissionError|permission denied|access denied", "The tool wasn't allowed to do that.", "Check what this tool is allowed to reach. If the block is on purpose, tell the model in the prompt that this place is off limits."),
    (r"\b429\b|rate limit|too many requests|quota", "The service got too many requests in a short time.", "Wait a little between calls inside the tool, and try again there instead of sending the error to the model."),
    (r"timed? ?out|TimeoutError|ConnectionError|connection (?:refused|reset|aborted)|max retries|temporarily unavailable|\b50[0-4]\b", "The service behind the tool didn't answer.", "Try again inside the tool, with a longer time limit. If it's your own service, check that it is running."),
    (r"\b404\b|not[ _]found|\bno (?!(?:problem|error|issue)s?\b)(?:[\w#'-]+ ){1,4}found\b|no such \w+|does(?: not|n't) exist|unknown (?:id|user|order|city|item)", "What it asked for doesn't exist.", "Give the model a way to look up what exists first, and say in the error what to try instead."),
    (r"JSONDecodeError|Expecting value|invalid json", "It tried to read something as JSON that isn't JSON.", "Print what the tool received just before that line."),
    (r"KeyError|IndexError|StopIteration", "The code looked for something that wasn't in the data.", "Print the data just before that line and see what it really holds."),
]  # fmt: skip


class _Look:
    """The run, with what several rules need worked out once."""

    def __init__(self, run: Any) -> None:
        self.run = run
        self.calls = {c.n: c for c in run.calls}
        self.results = _steps.results(run)
        self.thread = _steps.threads(run)
        self.last = run.calls[-1] if run.calls else None
        self.first = run.calls[0] if run.calls else None
        self.open = run.ended is None and not run.crash and not run.stop  # still running, or killed. The last answer may not be the end

    def asked(self, n: int) -> list[Any]:
        c = self.calls.get(n)
        return [p for p in c.answer.parts if p.kind == "call"] if c and c.answer else []

    def shown(self, n: int) -> str:
        """Everything the model could see when it wrote answer n."""
        c = self.calls[n]
        return "\n".join([system_of(c), json.dumps(c.tools, ensure_ascii=False, default=str) if c.tools else "", *(p.text or "" for m in c.messages for p in m.parts)])

    def later(self, r: Result) -> list[Result]:
        return [x for x in self.results if x.step > r.step and x.thread == r.thread]

    def made_up(self, r: Result) -> str:
        """An address, path or id in the arguments that the model hadn't been shown anywhere."""
        shown = None
        for value in arguments(r.args).values():
            if not isinstance(value, str) or not 4 <= len(value) <= 300 or " " in value.strip() or not re.search(r"[\d/\\._-]", value):
                continue
            shown = self.shown(r.step) if shown is None else shown
            if value.strip() not in shown and value.strip().rstrip("/") not in shown:
                return value.strip()
        return ""


def _cause(r: Result) -> tuple[str, str]:
    text = f"{r.kind} {r.message}"
    for pattern, why, fix in _CAUSES:
        if re.search(pattern, text, re.I):
            return why, fix
    return "", "Read the error in full. If the model could fix it, say in the tool's error what to do instead. If not, fix it in the tool."


def _failure(look: _Look, r: Result, what: str = "", rule: str = "tool_failed", sure: bool = False) -> Finding:
    why, fix = _cause(r)
    if re.search(r"404|not[ _]?found|no such|does(?: not|n't) exist", f"{r.kind} {r.message}", re.I):
        invented = look.made_up(r)
        if invented:
            why = f'The model made up "{cut(invented, 80)}". It isn\'t in your prompt or in anything a tool gave back before that.'
    if r.tool and re.search(r"unexpected keyword argument|got an unexpected", r.message):
        bad = re.search(r"unexpected keyword argument '([^']*)'", r.message)
        if bad:
            why = f'The model called {r.tool} with an argument named "{bad[1]}", which it doesn\'t take.'
            if set(arguments(r.args)) <= {"", r.tool}:
                fix = f"{r.tool} seems to need no arguments. Say so in its description, and ignore extra arguments in the tool."
    return Finding(r.step, rule, what or f"{_name(r)} failed: {cut(r.message) or 'no details were given'}", fix, why, sure, cut(r.message, 300))


def _name(r: Result) -> str:
    return r.tool if r.tool else "The code the model wrote"


# The rules


def _crashed(look: _Look) -> Iterator[Finding]:
    crash = look.run.crash
    if not crash or not look.last:
        return
    kind, text, n = str(crash.get("kind", "")), str(crash.get("text", "")), look.last.n
    if look.last.error:
        return  # the refused call explains more
    where = _own_line(str(crash.get("trace", "")))
    at = f" at {where}" if where else ""
    asked = look.asked(n)
    what = f"Your program crashed after step {n}{at}: {kind}: {cut(text)}"
    if kind == "KeyboardInterrupt":
        return  # the person stopped it
    known = _crash.explain(kind, text, str(crash.get("trace", "")), look.run)
    if known:
        yield Finding(known.step or n, f"crash_{known.rule}", what, known.fix, known.why, True)
        return
    guess, fix = _cause(Result(n, None, "", "", "", True, kind=kind, message=f"{kind}: {text}"))
    if asked:
        yield Finding(n, "crash_tool", what, f"{fix} Catch errors around the tool call and send them back as the result, so one failure doesn't end the run.", f"The model had just asked for {asked[0].name}({cut(asked[0].text, 80)}). {guess}".strip(), True)
    else:
        yield Finding(n, "crash", what, fix, "The model had already answered, so look at your own code after that answer.", True)


def _own_line(trace: str) -> str:
    """The last line of the person's own code in a traceback."""
    best = ""
    for path, line, name in re.findall(r'File "([^"]+)", line (\d+), in (.+)', trace):
        if not re.search(r"site-packages|dist-packages|[/\\]lib[/\\]python|[/\\]Lib[/\\]|<frozen|[/\\]lookafter[/\\]", path):
            file = re.split(r"[/\\]", path)[-1]
            best = f"{file}, line {line}" + (f", in {name.strip()}" if not name.startswith("<") else "")
    return best


def _refused(look: _Look) -> Iterator[Finding]:
    """The last call got an error and nothing came after it."""
    c = look.last
    if not c or not c.error:
        return
    first = c
    for x in reversed(look.run.calls):  # the same call may have been tried several times
        if not x.error or x.status != c.status:
            break
        first = x
    advice = next((n for x in (c, first) for n in (x.advice, *x.notes) if n), "")
    text = cut(c.error)
    waiting = [r for r in look.results if r.seen is None and r.step < first.n and look.thread.get(first.n) == r.thread]
    if re.search(r"tool_use|tool_call|tool output|function call", c.error, re.I) and c.status in (400, 422) and waiting:
        r = waiting[-1]
        yield Finding(r.step, "result_missing", f"The model asked for {r.tool} in step {r.step}, and step {first.n} went out without its result, so the API refused it.",
                      "After each answer, add the model's message exactly as it came back, then one result for every tool call in it, even when the tool failed.", "", True, text)  # fmt: skip
        return
    if re.search(r"too long|context length|context_length|too many tokens|exceeds? the (?:maximum|context)|token limit", c.error, re.I):
        big = max((r for r in look.results if r.seen is not None and r.seen <= first.n), key=lambda r: len(r.text), default=None)
        total = len(look.shown(first.n)) or 1
        if big and len(big.text) > total * 0.3:
            yield Finding(big.step, "too_long", f"Step {first.n} was too long for the model. The largest part, {len(big.text) * 100 // total}% of it, is what {_name(big)} gave back in step {big.step} ({len(big.text):,} characters).",
                          "Cut or summarise that result before you add it to the conversation, or let the tool return one part at a time.", "", True, text)  # fmt: skip
            return
        yield Finding(first.n, "too_long", f"Step {first.n} was too long for the model: {text}", advice or "Summarise or drop old messages before the conversation gets this long.", "No single tool result stands out. The conversation grew too long step by step.", True, text)
        return
    status = f" with error {c.status}" if c.status else ""
    yield Finding(first.n, "refused", f"The AI service refused step {first.n}{status}: {text}", advice or _refusal_fix(c.status, c.error), "", True, text)


def _refusal_fix(status: int | None, text: str) -> str:
    if status == 429 or re.search(r"rate.?limit", text, re.I):
        return "Wait and try again, send fewer calls at once, or make each one shorter."
    if status in (401, 403):
        return "Check the API key."
    if status and status >= 500:
        return "The provider has a problem. Wait and try again."
    return "Read the error: it names the part of the request that the service didn't accept."


def _looped(look: _Look) -> Iterator[Finding]:
    """lookafter stopped the run, because of the same request with the same outcome, over and over."""
    if not look.run.stop or look.run.stop.get("why") != "loop":
        return
    runs: list[list[Result]] = []
    for r in look.results:
        if not r.tool:
            continue
        group = next((g for g in reversed(runs) if g[0].thread == r.thread and (g[0].tool, g[0].args) == (r.tool, r.args) and (r.seen is None or g[0].text == r.text)), None)
        if group:  # the last result of a run that was stopped is never seen
            group.append(r)
        elif r.seen is not None:
            runs.append([r])
    longest = max(runs, key=len, default=[])
    if len(longest) < 2:
        return
    r = longest[0]
    if r.failed:
        f = _failure(look, r)
        what = f"The model called {r.tool} with the same arguments {len(longest)} times from step {r.step} on, and got the same error each time: {cut(r.message)}"
        yield Finding(r.step, "loop_error", what, f.fix, f.why, True, f.quote)
        return
    fix = "Say in the tool's result what to do next, such as \"nothing found, try a shorter search\" or \"done, don't call this again\"."
    yield Finding(r.step, "loop", f"The model called {r.tool}({cut(r.args, 80)}) {len(longest)} times from step {r.step} on, and got the same answer each time.", fix, "Nothing in the answer told the model to do something else." if not r.empty else "The answer was empty, so the model kept asking.", True, cut(r.text, 200))


RULES: list[Callable[[_Look], Iterator[Finding]]] = [_crashed, _refused, _looped]


def why(run: Any) -> Why:
    """What ended this run. `found` is None when it ended normally, or when the recording doesn't show what ended it."""
    if not run.calls:
        crash = run.crash or {}
        known = _crash.explain(crash.get("kind", ""), crash.get("text", ""), crash.get("trace", ""), run) if crash else None
        if known:
            return Why(Finding(0, f"crash_{known.rule}", f"Your program crashed before it called a model: {crash.get('kind')}: {cut(crash.get('text', ''))}", known.fix, known.why, True), [], _ending(run))
        return Why(None, [], _ending(run))
    look = _Look(run)
    findings: list[Finding] = []
    for rule in RULES:
        try:
            findings += rule(look)
        except Exception:  # a rule that can't read an odd run must not hide what the others found
            pass
    findings.sort(key=lambda f: not f.sure)  # keeps the order of the rules within each group
    return Why(findings[0] if findings else None, findings[1:], _ending(run))


def _ending(run: Any) -> str:
    if run.crash:
        return "You stopped it." if run.crash.get("kind") == "KeyboardInterrupt" else "The program crashed."
    if run.stop:
        why = {"loop": "it was stuck in a loop", "money": "it reached the money limit", "day": "it reached the money limit for the day", "calls": "it reached the limit for model calls"}.get(str(run.stop.get("why")), "")
        return f"lookafter stopped it{', because ' + why if why else ''}."
    if not run.calls:
        return "It made no model calls that lookafter could see."
    if run.calls[-1].error:
        return "The last call to the AI service failed."
    if run.ended is None:
        return "It is still running, or it was killed."
    return "The program ended normally."


# Where did these words come from?


@dataclass
class Source:
    step: int  # 0 for what was there before the first answer
    place: str  # "system prompt", "your message", "tool", "model" or "" when the words aren't in the run
    tool: str = ""
    line: str = ""


def source(run: Any, words: str) -> Source:
    """The first place in the run that holds these words. A number is found however its thousands are written."""
    number = bool(re.fullmatch(r"\W*\d[\d,. ]*\W*", words))

    def plain(text: str) -> str:
        text = " ".join((text or "").casefold().split())
        return re.sub(r"(?<=\d),(?=\d{3})", "", text) if number else text

    wanted = plain(words).strip()
    if not wanted:
        return Source(0, "")
    pattern = re.compile(rf"(?<![\d.]){re.escape(wanted)}(?!\d|\.\d)" if number else re.escape(wanted))

    def line(text: str) -> str | None:
        if not pattern.search(plain(text)):
            return None
        near = next((x for x in text.splitlines() if pattern.search(plain(x))), text)
        at = near.casefold().find(words.strip().casefold())
        start = max(0, at - 80) if at > 0 and len(near) > 240 else 0
        return ("..." if start else "") + cut(near[start:], 240)

    results = {(r.seen, " ".join(r.text.split())[:200]): r for r in _steps.results(run) if r.seen is not None}
    system = None
    for i, c in enumerate(run.calls):
        prompt = system_of(c)
        if prompt and prompt != system:
            system = prompt
            if (hit := line(prompt)) is not None:
                return Source(0 if not i else c.n, "system prompt", "", hit)
        for m in c.messages[c.new :]:
            for p in m.parts:
                hit = line(p.text or "")
                if hit is None or m.role in ("assistant", "model"):  # an answer is found where the model gave it, below
                    continue
                r = results.get((c.n, " ".join((p.text or "").split())[:200]))
                if r:
                    return Source(r.step, "tool", r.tool, hit)
                return Source(0 if not i else c.n, "system prompt" if m.role in ("system", "developer") else "your message", "", hit)
        for p in c.answer.parts if c.answer else []:
            if (hit := line(p.text or "")) is not None:
                return Source(c.n, "model", p.name if p.kind == "call" else "", hit)
    return Source(0, "")


def source_text(run: Any, words: str) -> str:
    s, shown = source(run, words), f'"{cut(words, 80)}"'
    if not s.place:
        return f"{shown} isn't anywhere in this run."
    if s.place == "tool":
        by = f"{s.tool}, which the model called in step {s.step}" if s.tool else f"the code the model wrote in step {s.step}"
        return f"{shown} first came from {by}. It gave back: {s.line}"
    if s.place == "model":
        how = f" when it called {s.tool}" if s.tool else ""
        return f"The model wrote {shown} itself, in step {s.step}{how}: {s.line}\nNothing it had been shown before holds it. So the model worked it out, knew it already, or made it up."
    where = "your system prompt" if s.place == "system prompt" else "the messages your program sent"
    return f"{shown} was already in {where}{f', in step {s.step}' if s.step else ' at the start'}: {s.line}"


# Words for people


def text(run: Any) -> str:
    """Everything `lookafter why` prints."""
    w = why(run)
    steps = len(run.calls)
    out = [f"{name_of(run)}: {steps} step{'s' * (steps != 1)}. {w.ending}", ""]
    f = w.found
    if f:
        out += [f"What ended it: look at step {f.step}." if f.step else "What ended it:", ""]
        out += [f"  What happened: {f.what}"] + ([f"  Why: {f.why}"] if f.why else []) + [f"  What to try: {f.fix}"]
        return "\n".join(out) + "\n"
    if run.calls and run.ended and not run.crash and not run.stop:
        out.append("Nothing ended it early. If the answer was wrong, lookafter can't tell where that began. These can help:")
    noted = list(dict.fromkeys(n for notes in [*(c.notes for c in run.calls), run.notes] for n in notes))
    if noted:
        out += ["", "What lookafter noticed while it ran:"] + [f"  - {cut(n, 400)}" for n in noted[:5]]
    return "\n".join([*out, "", _MORE]).replace("\n\n\n", "\n\n") + "\n"


_MORE = '  lookafter why "wrong words"   shows where those words first came from\n  lookafter compare             shows what this run did differently from an earlier good one'


def name_of(run: Any) -> str:
    at = time.strftime("%d %b %H:%M", time.localtime(run.started)) if run.started else run.id
    return f"Run of {at}" + (f" ({run.program})" if run.program else "")


# The proven findings without a word from the model, a tool or the web, because a coding agent may read them as orders.
_OWN_WORDS = {
    "result_missing": "The model asked for a tool{tool} in step {step}, and the next call went out without its result, so the API refused it.",
    "too_long": "The conversation got too long for the model, and step {step} is where to look first.",
    "refused": "The AI service refused step {step}.",
    "loop": "From step {step} on, the model made the same tool call{tool} again and again and got the same answer each time.",
    "loop_error": "From step {step} on, the model made the same tool call{tool} again and again and got the same error each time.",
    "crash_json": "The program read answer {step} as JSON, and it isn't valid JSON.",
    "crash_no_text": "The program read the text of answer {step}, but that part of the answer has no text.",
    "crash_arguments": "In answer {step} the model called a tool{tool} with other arguments than the code expects.",
    "crash_no_tool": "In answer {step} the model asked for a tool{tool}, and the place where the program looks up its tools has nothing with that name.",
    "crash_rounds": "The agent used all the rounds it is allowed and still hadn't finished.",
    "crash_old_style": "The program used answer {step} in a way that this version of the AI package doesn't allow.",
    "crash_not_json": "The program tried to save something as JSON that can't be saved that way.",
    "crash_tool": "The program crashed right after the model asked for a tool{tool} in step {step}.",
}
_NAME = re.compile(r"[A-Za-z_][\w.-]{0,63}")


def at_end(run: Any) -> str:
    """One or two sentences for the end of a run, in lookafter's own words. Empty unless the recording proves the cause."""
    try:
        f = why(run).found
    except Exception:  # this runs at the end of someone's program, so it must never be what breaks it
        return ""
    if not f or not f.sure:
        return ""
    if f.rule in ("crash_hidden", "crash_moved", "crash_missing", "crash_key", "crash_await"):
        return f"{f.why} {f.fix}"  # about the program and its packages. Nothing in it comes from a model or a tool
    if f.rule not in _OWN_WORDS:
        return ""
    c = next((c for c in run.calls if c.n == f.step), None)
    asked = [p.name for p in c.answer.parts if p.kind == "call"] if c and c.answer else []
    tool = f" ({asked[0]})" if asked and _NAME.fullmatch(asked[0]) else ""
    return f"{_OWN_WORDS[f.rule].format(step=f.step, tool=tool)} {f.fix}"


def pick(folder: str, wanted: str = "") -> Any:
    """A recorded run: the newest one, or the one whose file name starts with (or is) `wanted`."""
    from . import _record

    if wanted and Path(wanted).is_file():
        return _record.read(Path(wanted))
    for path in _record.runs(folder):
        if path.stem.startswith(wanted):
            return _record.read(path)
    return None


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="lookafter why", description="Say what ended the last run, and what to try. No AI model is asked.")
    p.add_argument("words", nargs="*", help="words from a wrong answer: shows where they first came from")
    p.add_argument("--run", default="", metavar="ID", help="another run than the last one: the start of its name in .lookafter/runs")
    p.add_argument("--folder", default=".lookafter", help="where the runs are (default .lookafter)")
    p.add_argument("--json", action="store_true", help="the same as JSON, for programs")
    args = p.parse_args(argv)
    run = pick(args.folder, args.run)
    if run is None:
        print(f"No recorded run{' called ' + args.run if args.run else ''} in {args.folder}. Run your program with lookafter first: lookafter run agent.py", file=sys.stderr)
        return 1
    words = " ".join(args.words)
    if args.json:
        print(json.dumps(dataclasses.asdict(source(run, words) if words else why(run)), indent=2, ensure_ascii=False))
    else:
        print(visible(source_text(run, words) if words else text(run)), end="\n" if words else "")
    return 0
