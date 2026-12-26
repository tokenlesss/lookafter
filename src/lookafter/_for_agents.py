"""One last line for a coding agent that ran the program: the main finding, where it is, and the story.

One line, because agents often read only the end of the output. It has text from the model and from tools in it, which
can come from the web, so that text is short, in quotes, and can't add lines of its own.
"""

from __future__ import annotations

import json
import os
import re
import sysconfig
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Set by coding agents for the programs they start. Not here: names that people also set themselves, such as CI or COPILOT_MODEL.
_MARKS = (
    "AI_AGENT",
    "AMP_CURRENT_THREAD_ID",
    "ANTIGRAVITY_AGENT",
    "AUGMENT_AGENT",
    "CLAUDECODE",
    "CLINE_ACTIVE",
    "CODEX_SANDBOX",
    "CODEX_THREAD_ID",
    "CURSOR_AGENT",
    "GEMINI_CLI",
    "OPENCODE",
    "QWEN_CODE",
    "ROO_ACTIVE",
)
_NAMES = ("amp", "goose")  # these set AGENT, which people who build agents also use for their own things
_NO = ("", "0", "false", "no", "off")
_LONGEST = 300
_LONGEST_QUOTE = 160
# Notes that are good to know, but not the reason a run went wrong.
_MINOR = re.compile(r"The money limit can't count|Prompt caching|About \d+% of|The conversation now fills|Couldn't ")


def driven() -> bool:
    """Whether a coding agent started this program, as far as one can tell."""
    env = os.environ
    return any(env.get(name, "").strip().lower() not in _NO for name in _MARKS) or env.get("AGENT", "").strip().lower() in _NAMES


class Finding:
    """Add it to `_record.listeners`. It keeps only what the line needs, never the conversation."""

    def __init__(self) -> None:
        self._start()

    def _start(self) -> None:
        self.called = False  # a run without model calls has no story, and the file may hold an older one
        self.stop: str = ""
        self.crash: tuple[str, str, str] | None = None  # kind, text, where
        self.error: tuple[int, str, str] | None = None  # status, text, advice
        self.notes: list[str] = []

    def __call__(self, event: Mapping[str, Any]) -> None:
        kind, text = event.get("type"), str(event.get("text") or "")
        if kind == "run":
            self._start()
        elif kind == "call":
            self.called = True
        elif kind == "stop":
            self.stop = text
        elif kind == "crash" and event.get("kind") != "KeyboardInterrupt":  # someone ended it, so nothing broke
            self.crash = str(event.get("kind") or "Error"), text, where(str(event.get("trace") or ""))
        elif kind == "error":
            self.error = event.get("status") or 0, text, str(event.get("advice") or "")
        elif kind == "answer":
            self.error = None  # a later call worked, so the program got past it
        elif kind == "note" and text not in self.notes and len(self.notes) < 100:
            self.notes.append(text)

    def line(self, story: str | Path, why: str = "") -> str:
        """The line, or "" when there is nothing to report. `why` is a better answer, if there is one, in lookafter's own words."""
        found = _cut(why, _LONGEST) or self._found()
        if not found:
            return ""
        place = f" Where: {self.crash[2]}." if self.crash and self.crash[2] else ""
        read = f" Full story: {_clean(str(story))}" if self.called else ""
        return f"lookafter, for coding agents: {found}{'' if found.endswith(('.', '...')) else '.'}{place}{read}"

    def _found(self) -> str:
        if self.stop:
            head, _, _ = self.stop.rpartition(". If ")  # what follows is how to raise the limit, and the cause should be fixed first
            return _cut(f"lookafter stopped the run. {head or self.stop}", _LONGEST)
        if self.error:
            status, text, advice = self.error
            failed = f"The last model call failed with error {status}." if status else "The last model call got no answer."
            return f"{failed} {_cut(advice, _LONGEST) or 'It said: ' + _quote(text)}"
        if self.crash:
            kind, text, _ = self.crash
            return f"The program crashed with {_cut(kind, 60)}" + (f": {_quote(text)}" if text.strip() else "")
        if self.notes:
            first = next((n for n in self.notes if not _MINOR.match(n)), self.notes[0])
            more = len(self.notes) - 1
            return _cut(first, _LONGEST) + (f" ({more} more note{'s' * (more != 1)} in the story)" if more else "")
        return ""


def where(trace: str) -> str:
    """The deepest line of a traceback that is in the person's own code, such as "agent.py, line 14"."""
    last = trace.rpartition("Traceback (most recent call last):")[2]
    folders = [p for p in (sysconfig.get_path("stdlib"), str(Path(__file__).parent)) if p]
    library = [os.path.normcase(p) for f in folders for p in (f, os.path.realpath(f))]  # Homebrew's Python is behind a link
    for file, number in reversed(re.findall(r'File "([^"\n]+)", line (\d+)', last)):
        path = os.path.normcase(file)
        if file.startswith("<") or re.search(r"[\\/](site|dist)-packages[\\/]", path) or any(path.startswith(p + os.sep) for p in library):
            continue
        try:
            file = os.path.relpath(file) if Path(file).is_relative_to(Path.cwd()) else file
        except (OSError, ValueError):
            pass
        return f"{_clean(file)}, line {number}"
    return ""


def _clean(text: str) -> str:
    """On one line, without characters that a terminal or a reader could take for something else."""
    return " ".join("".join(" " if c.isspace() else c for c in text if c.isspace() or unicodedata.category(c)[0] != "C").split())


def _cut(text: str, limit: int) -> str:
    text = _clean(text[: limit * 20])
    return text if len(text) <= limit else text[:limit].rpartition(" ")[0].rstrip(".,:;") + "..." if " " in text[:limit] else text[:limit] + "..."


def _quote(text: str) -> str:
    return json.dumps(_cut(text, _LONGEST_QUOTE) or "(no details)", ensure_ascii=False)
