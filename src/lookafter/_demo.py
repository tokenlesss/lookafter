"""lookafter demo: a pretend agent gets stuck, and lookafter stops it. No key, no network, no cost."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import lookafter

from . import _core

# The same example as in the README. ".invalid" can never be a real address, so nothing could be sent even by mistake.
_URL = "https://pretend.invalid/v1/messages"
_MODEL = "claude-haiku-4-5"
_RESULT = "Error: notes.txt not found"
_SAYS = ("Let me look at the file.", "That didn't work. Let me try again.")
_ENOUGH = 12  # calls, in case lookafter is off and nothing stops the agent
_TOOL = {
    "name": "read_file",
    "description": "Read a file.",
    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
}

_BEFORE = """This is a pretend agent. It runs only on this computer, needs no key and costs nothing.
The prices are about what a real model would cost.

You: Summarise my notes in notes.txt
"""

_AFTER = """
What went wrong
  The tool read_file answered "{result}" each time, and the model asked for the same file again.
  With a real model, every try costs money, and an agent can go on like this for a long time.

How you would fix it
  Let the tool say what to do next: "notes.txt not found. The files here are: todo.txt, ideas.txt"

See every step:     lookafter {folder}
In your browser:    lookafter watch {folder}
Watch your own:     lookafter run agent.py"""

_NOT_STOPPED = "lookafter didn't stop the pretend agent, so the demo ended it after {calls} calls."


def main(argv: list[str], pause: float = 0.6) -> int:
    p = argparse.ArgumentParser(prog="lookafter demo", description="Watch lookafter stop a pretend agent that is stuck. It needs no key, and costs nothing.")
    p.parse_args(argv)
    if os.environ.get("LOOKAFTER", "").lower() in ("off", "0", "false", "no"):
        print("lookafter is turned off here, because the environment variable LOOKAFTER is set. Remove it, then run lookafter demo again.")
        return 1
    folder = Path(".lookafter", "demo")  # its own folder, so pretend dollars never count toward the limit for the day
    before = os.environ.get("DO_NOT_TRACK")
    os.environ["DO_NOT_TRACK"] = "1"  # a pretend run isn't use, so it stays out of the usage counts
    print(_BEFORE, flush=True)
    try:
        lookafter.start(max_usd_per_day=None, folder=folder)
        run = _core.current
        if run:
            run.hint = False
        calls = _agent(pause)
        print(_NOT_STOPPED.format(calls=calls))
        return 1
    except lookafter.Stopped as stop:
        print(f"\n{stop}", flush=True)
        if run:
            run.stopped = ""  # said already
    except KeyboardInterrupt:
        return 130
    finally:
        lookafter.stop()
        if before is None:
            del os.environ["DO_NOT_TRACK"]
        else:
            os.environ["DO_NOT_TRACK"] = before
    print(_AFTER.format(result=_RESULT, folder=folder), flush=True)
    return 0


def _agent(pause: float) -> int:
    """An ordinary agent loop: ask the model, run the tool it wants, send back the result, and ask again."""
    http = _http()
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Summarise my notes in notes.txt"}]
    with http.Client(transport=http.MockTransport(lambda request: _model(http, request, pause))) as client:
        for _ in range(_ENOUGH):
            answer = client.post(_URL, json={"model": _MODEL, "max_tokens": 1000, "tools": [_TOOL], "messages": messages}).json()
            call = answer["content"][-1]
            messages.append({"role": "assistant", "content": answer["content"]})
            messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": _RESULT, "is_error": True}]})
    return _ENOUGH


def _model(http: ModuleType, request: Any, pause: float) -> Any:
    """Stands in for the AI service, inside this program."""
    time.sleep(pause)
    turn = len(json.loads(request.content)["messages"]) // 2
    content = [
        {"type": "text", "text": _SAYS[min(turn, 1)]},
        {"type": "tool_use", "id": f"pretend_{turn + 1}", "name": "read_file", "input": {"path": "notes.txt"}},
    ]
    usage = {"input_tokens": 580 + 95 * turn, "output_tokens": 62}
    return http.Response(
        200,
        json={"id": f"pretend_{turn}", "type": "message", "role": "assistant", "model": _MODEL, "content": content, "stop_reason": "tool_use", "usage": usage},
    )


def _http() -> ModuleType:
    try:
        return importlib.import_module("httpx2")  # comes with lookafter
    except ImportError:
        return importlib.import_module("httpx")
