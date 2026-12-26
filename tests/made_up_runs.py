"""Made-up runs in the format that lookafter records, for the tests and to look at the page. No model is called.

python tests/made_up_runs.py FOLDER    writes three past runs, and then one live run
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

_HOST, _MODEL = "api.anthropic.com", "claude-haiku-4-5"
_IN, _OUT = 1e-6, 5e-6  # dollars for one token
_SYSTEM = "You plan children's parties. Use the tools. Keep answers short."
_TOOLS = {
    "read_file": ["path"],
    "get_weather": ["city", "date"],
    "find_places": ["city", "guests"],
    "book_place": ["place", "date"],
}

# What the model says, how long it takes, and the tools it asks for: (name, arguments, result, seconds, went wrong)
Step = tuple[str, float, list[tuple[str, dict[str, Any], str, float, bool]]]

PARTY: list[Step] = [
    ("I'll start with the guest list and the weather.", 1.6, [
        ("read_file", {"path": "guests.txt"}, "Ada, Ben, Chidi, Dana, Eli, Fen, Gus, Hana, Ines, Jo, Kai, Lou\nJo can't eat nuts.", 0.4, False),
        ("get_weather", {"city": "Leeds", "date": "2027-05-15"}, "Rain, 11 degrees", 1.1, False)]),
    ("Twelve guests, and it will rain. I need a place indoors.", 2.1, [
        ("find_places", {"city": "Leeds", "guests": 12}, "1. Bounce Barn, indoors, $140\n2. Puddle Farm, outdoors, $90\n3. The Paint Pot, indoors, $165", 2.4, False)]),
    ("Bounce Barn is indoors and costs the least.", 1.4, [
        ("book_place", {"place": "Bounce Barn", "date": "15 May"}, "Error: the date must look like 2027-05-15", 0.6, True)]),
    ("The date was in the wrong form. I'll fix it and try again.", 1.7, [
        ("book_place", {"place": "Bounce Barn", "date": "2027-05-15"}, "Booked for 14:00. Reference BB-2041.", 1.3, False)]),
    ("All set. Bounce Barn is booked for 15 May at 14:00, for 12 children, at $140. It's indoors, so rain won't matter. Jo can't eat nuts, so tell the kitchen when you order the cake.", 3.2, []),
]  # fmt: skip
LOOP: list[Step] = [("Let me look at the guest list." if n == 0 else "Let me try that again.", 1.2 + n % 3 * 0.4, [("read_file", {"path": "guest.txt"}, "Error: there is no file guest.txt", 0.3, True)]) for n in range(6)]


def play(folder: Path, program: str, steps: list[Step], *, started: float | None = None, pid: int | None = None, crash: tuple[str, str] | None = None, wait: Callable[[float], None] = time.sleep) -> Path:
    """Write one run the way lookafter records it. Live when `started` is None, else all at once, as if it began then."""
    clock = [started or 0.0]

    def now() -> float:
        return round(time.time() if started is None else clock[0], 3)

    def pause(seconds: float) -> None:
        clock[0] += seconds
        if started is None:
            wait(seconds)

    begin = now()
    name = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(begin))}-{os.getpid() if pid is None else pid}"
    path = folder / "runs" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    def add(**event: Any) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    add(type="run", v=1, at=begin, id=name, program=program, lookafter="demo", python="", limits={"max_usd": 1.0, "max_calls": 200, "max_repeats": 6}, replay=False)
    new: list[dict[str, Any]] = [{"role": "user", "content": "Plan a birthday party in Leeds on 15 May 2027 for everyone in guests.txt, for less than $200."}]
    sent, usd, tokens, waited, stopped = 0, 0.0, 0, 0.0, False
    size = 420
    for n, (says, seconds, calls) in enumerate(steps, 1):
        pause(0.05)
        first = {"system": _SYSTEM, "tools": [{"name": t, "input_schema": {"type": "object", "required": r}} for t, r in _TOOLS.items()]} if n == 1 else {}
        add(type="call", at=now(), n=n, api="anthropic", host=_HOST, model=_MODEL, stream=False, after=n - 1 or None, keep=sent, messages=new, options={"max_tokens": 2000}, **first)
        sent += len(new)
        size += sum(len(json.dumps(m)) // 4 for m in new)
        pause(seconds)
        asked = [{"id": f"t{n}{i}", "name": name, "args": json.dumps(args)} for i, (name, args, *_) in enumerate(calls)]
        out = 12 + len(says) // 4 + sum(len(a["args"]) // 3 + 20 for a in asked)
        cost = size * _IN + out * _OUT
        usd, tokens, waited = usd + cost, tokens + size + out, waited + seconds
        add(type="answer", at=now(), n=n, seconds=seconds, first=None, status=200, model=_MODEL, text=says, tools=asked, usage={"input": size, "output": out, "cache_read": 0, "cache_write": 0}, usd=round(cost, 6), cut_off=False, replayed=False)
        new = [{"role": "assistant", "content": [{"type": "text", "text": says}, *({"type": "tool_use", "id": a["id"], "name": a["name"], "input": args} for a, (_, args, *_) in zip(asked, calls, strict=True))]}]
        if calls:
            if crash and n == len(steps):
                pause(0.2)
                add(type="crash", at=now(), kind=crash[0], text=crash[1], trace=f'Traceback (most recent call last):\n  File "{program}", line 31, in <module>\n    places = search(args["city"], args["guest_count"])\n{crash[0]}: {crash[1]}')
                break
            pause(max(c[3] for c in calls))
            new.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": a["id"], "content": result, "is_error": wrong} for a, (_, _, result, _, wrong) in zip(asked, calls, strict=True)]})
        what = [(c[0], json.dumps(c[1]), c[2]) for c in calls]
        times = 0
        for _, _, earlier in reversed(steps[:n]):
            if not what or [(c[0], json.dumps(c[1]), c[2]) for c in earlier] != what:
                break
            times += 1
        named = f"{calls[0][0]}({what[0][1]})" if calls else ""
        if times == 3:
            add(type="note", at=now(), n=n, text=f"{named} has now run 3 times in a row with the same result. lookafter stops the run at 6.")
        if times >= 6:
            add(type="stop", at=now(), why="loop", text=f"The model called {named} 6 times in a row and got the same result every time. It's stuck in a loop. Look at what the tool returns: if it's an error, say in the result what to do instead.")
            stopped = True
            break
    pause(0.05)
    add(type="end", at=now(), calls=n, usd=round(usd, 6), unknown=0, tokens=tokens, seconds=round(waited, 1), stopped=stopped)
    return path


def past(folder: Path) -> None:
    """Three earlier runs, so there is something to look back at."""
    now = time.time()
    play(folder, "party_agent.py", PARTY[:2], started=now - 86_400 - 5000, pid=11, crash=("KeyError", "'guest_count'"))
    play(folder, "party_agent.py", PARTY, started=now - 3100, pid=12)
    play(folder, "party_agent.py", LOOP, started=now - 1500, pid=13)


if __name__ == "__main__":
    past(Path(sys.argv[1]))
    time.sleep(3)  # time to open the page
    play(Path(sys.argv[1]), "party_agent.py", PARTY)
