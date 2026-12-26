"""python -m lookafter: print the story of the last run. `run` watches a program, `spend` adds up what runs cost."""

from __future__ import annotations

import sys
from pathlib import Path

HELP = """lookafter                 print the story of the last run
lookafter FOLDER          the same, for a run log in another folder
lookafter run agent.py    run a program with lookafter on, without changing it (lookafter run -h for the limits)
lookafter why             what ended the last run, and what to try
lookafter watch           see your runs in the browser, live (lookafter watch agent.py also runs the program)
lookafter runs            a list of past runs
lookafter compare         what a bad run did differently from an earlier good one
lookafter demo            watch lookafter stop a pretend agent that is stuck. No key needed, costs nothing
lookafter spend           what the runs in this folder cost, for each day
lookafter usage           see or change whether lookafter counts which features you use (off unless you turn it on)"""


def main() -> int:
    args = sys.argv[1:]
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # some Windows terminals can't show every character
    if args[:1] == ["run"]:
        from . import _launch

        return _launch.main(args[1:])
    if args[:1] == ["why"]:
        from . import _why

        return _why.main(args[1:])
    if args[:1] == ["compare"]:
        from . import _compare

        return _compare.main(args[1:])
    if args[:1] == ["runs"]:
        return runs(Path(args[1] if args[1:] else ".lookafter"))
    if args[:1] == ["watch"]:
        from . import _dashboard

        return _dashboard.main(args[1:])
    if args[:1] == ["demo"]:
        from . import _demo

        return _demo.main(args[1:])
    if args[:1] == ["usage"]:
        from . import _usage

        return _usage.command(args[1:])
    if args[:1] in (["-h"], ["--help"], ["help"]):
        print(HELP)
        return 0
    if args[:1] == ["--version"]:
        from . import __version__

        print(__version__)
        return 0
    if args[:1] == ["spend"]:
        return spend(Path(args[1] if args[1:] else ".lookafter"))
    if args and args[0].endswith(".py"):
        print(f"To run it with lookafter on: lookafter run {args[0]}", file=sys.stderr)
        return 2
    folder = Path(args[0] if args else ".lookafter")
    try:
        from ._core import visible

        sys.stdout.write(visible((folder / "last.md").read_text("utf-8", errors="replace")))
        return 0
    except OSError:
        print(f"No run found in {folder.absolute()}. Run your program with lookafter first:\n\nlookafter run agent.py\n\nOr see how it works, without a key: lookafter demo", file=sys.stderr)
        return 1


def runs(folder: Path) -> int:
    import time

    from . import _record
    from ._core import visible

    paths = _record.runs(folder)[:20]
    if not paths:
        print(f"No runs in {folder.absolute()} yet. Run your program with lookafter first: lookafter run agent.py")
        return 0
    for path in reversed(paths):  # the newest at the bottom, where people look
        r = _record.read(path)
        how = "you ended it" if r.crash and r.crash["kind"] == "KeyboardInterrupt" else "crashed" if r.crash else {"loop": "stuck in a loop"}.get(r.stop["why"], "hit a limit") if r.stop else "last call failed" if r.ended and r.calls and r.calls[-1].error else "ended" if r.ended else "no end yet"
        usd = f"${r.usd:.4f}" + ("+" if r.unknown else "")
        print(visible(f"{path.stem}  {time.strftime('%d %b %H:%M', time.localtime(r.started))}  {how:<16}  {len(r.calls):>4} step{'s' if len(r.calls) != 1 else ' '}  {usd:>9}  {r.program[:60]}"))
    print("\nMore about one of them: lookafter why --run NAME\nAll of them in your browser: lookafter watch")
    return 0


def spend(folder: Path) -> int:
    from ._core import read_spend

    try:
        days = read_spend((folder / "spend.txt").read_text("utf-8", errors="replace"))
    except OSError:
        days = {}
    if not days:
        print(f"Nothing spent yet, as far as lookafter has seen in {folder.absolute()}.")
        return 0
    for day in sorted(days)[-14:]:
        print(f"{day}   ${days[day]:.2f}")
    print(f"{'All days':<10}   ${sum(days.values()):.2f}\n\nThese are estimates for runs that lookafter watched. Your provider's billing page has the real amount.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
