"""lookafter run: watch a program without changing it."""

from __future__ import annotations

import argparse
import builtins
import os
import re
import runpy
import sys
import types
from pathlib import Path

from . import _core, start


def _limit(text: str, whole: bool = False) -> float | None:
    if text.lower() == "none":
        return None
    try:
        number = int(text) if whole else float(text.removeprefix("$"))
        if 0 <= number < float("inf"):
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"{text!r} isn't a number that can be a limit. Write a number such as {'20' if whole else '2.50'}, or none for no limit.")


def _whole(text: str) -> int | None:
    return _limit(text, whole=True)  # type: ignore[return-value]


def _too_late(program: list[str], args: list[str]) -> str:
    """What to say when a limit comes after the file name. The program gets it then, and the person believes it works."""
    late, rest = [], list(args)
    for i, a in enumerate(args):
        if re.match(r"--(max-usd|max-usd-per-day|max-calls|max-repeats)(=|$)", a):
            late += [a] if "=" in a else args[i : i + 2]
    for a in late:
        rest.remove(a)
    if not late:
        return ""
    right = _core.typed(["lookafter", "run", *late, *program, *rest])
    return f"lookafter: {' '.join(late)} comes after {program[-1]}, so it went to your program and is not a limit for lookafter. To set the limit: {right}"


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="lookafter run", description="Run a Python program with lookafter on, without changing the program.", argument_default=argparse.SUPPRESS)
    p.add_argument("--replay", action="store_true", help="reuse the saved answer when a request hasn't changed, for free")
    p.add_argument("--max-usd", type=_limit, metavar="N", help="stop once this run has cost about this much (default 1)")
    p.add_argument("--max-usd-per-day", type=_limit, metavar="N", help="stop once all runs in this folder have cost about this much today (default 10)")
    p.add_argument("--max-calls", type=_whole, metavar="N", help="stop after this many model calls (default 200)")
    p.add_argument("--max-repeats", type=_whole, metavar="N", help="stop when the same tool calls give the same results this many times in a row (default 6)")
    p.add_argument("--quiet", action="store_true", help="don't print each step")
    p.add_argument("-m", dest="module", action="store_true", help="the program is a module, as in python -m")
    p.add_argument("program", help="the file to run, such as agent.py")
    p.add_argument("args", nargs=argparse.REMAINDER, help="passed on to the program")
    p.epilog = "Write none instead of a number to turn a limit off."
    options = vars(p.parse_args(argv))
    program, args, module = options.pop("program"), options.pop("args"), options.pop("module", False)
    if Path(program).name in ("python", "python3", "python.exe") and args:  # lookafter run python agent.py
        program, args = args[0], args[1:]
        if program == "-m" and args:
            program, args, module = args[0], args[1:], True
    if not module and not Path(program).is_file():
        print(f"lookafter: there is no file {program} in {os.getcwd()}.", file=sys.stderr)
        return 2
    if late := _too_late([*(["-m"] if module else []), program], args):
        print(_core.visible(late), file=sys.stderr)
    _core.program = [*(["-m"] if module else []), program, *args]
    _core.from_command = options  # these win over the program's own lookafter.start(...)
    start()
    launch(program, args, module)
    return 0


def launch(program: str, args: list[str], module: bool) -> None:
    """Do what `python program args` does, in this process."""
    sys.argv = [program, *args]
    if not sys.flags.safe_path:
        sys.path[0] = os.getcwd() if module else str(Path(program).resolve().parent)
    if module:
        runpy.run_module(program, run_name="__main__", alter_sys=True)
        return
    main_module = types.ModuleType("__main__")
    main_module.__dict__.update(__file__=program, __builtins__=builtins)
    sys.modules["__main__"] = main_module
    exec(compile(Path(program).read_bytes(), program, "exec"), main_module.__dict__)  # noqa: S102, running the program is the point
