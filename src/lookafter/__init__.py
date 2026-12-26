"""See what your AI agent is doing, and stop it before it runs up a bill.

import lookafter
lookafter.start()
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from . import _core
from ._core import Stopped

__all__ = ["Stopped", "start", "stop"]
__version__ = _core.VERSION


def start(
    *,
    max_usd: float | None = 1.0,
    max_usd_per_day: float | None = 10.0,
    max_calls: int | None = 200,
    max_repeats: int | None = 6,
    replay: bool = False,
    quiet: bool = False,
    folder: str | Path = ".lookafter",
) -> None:
    """Watch every model call this program makes from now on. Call it once, at the top of your program.

    max_usd: stop before the next call once this run has cost about this much. None means no limit.
    max_usd_per_day: the same for all of today's runs in this folder together.
    max_calls: stop before the next call after this many. None means no limit.
    max_repeats: stop when the same tool calls give the same results this many times in a row. None turns it off.
    replay: when a request is exactly the same as in an earlier run, reuse the saved answer for free.
    quiet: don't print each step. The full story is still written to <folder>/last.md.

    A stop raises lookafter.Stopped. Set the environment variable LOOKAFTER=off to turn everything off.
    """
    if os.environ.get("LOOKAFTER", "").lower() in ("off", "0", "false", "no"):
        return
    settings: dict[str, Any] = {"max_usd": max_usd, "max_usd_per_day": max_usd_per_day, "max_calls": max_calls, "max_repeats": max_repeats, "replay": replay, "quiet": quiet, "folder": folder}
    _core.begin(_core.Run(**settings | (_core.from_command or {})))


def stop() -> str:
    """Stop watching and return a one-line summary. Not needed at the end of a program."""
    return _core.finish()
