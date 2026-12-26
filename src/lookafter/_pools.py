"""Keeps a program from waiting forever when lookafter stops one of its workers.

In a pool from multiprocessing, a worker only passes on what is an Exception. lookafter.Stopped isn't one, and neither is
KeyboardInterrupt: they end the worker, its task is lost, and pool.map() waits for that task for good. So the worker gives back the stop
as the result of its task, and of all later tasks. The program then gets lookafter.Stopped from the pool, as if it had made the call itself.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from collections import deque
from typing import Any

_old_hook: Any = None
_stops: deque[BaseException] = deque(maxlen=20)  # in a worker process
_ready = 0  # that process


def _give_back(error: BaseException) -> bool:
    """Do the rest of a worker's job, with the stop as every result. False if it didn't end a worker of a pool."""
    step = error.__traceback__  # it has the steps that the error has ended, so not the worker's if the program caught it
    while step is not None and (step.tb_frame.f_code.co_name, step.tb_frame.f_globals.get("__name__")) != ("worker", "multiprocessing.pool"):
        step = step.tb_next
    if step is None:
        return False
    worker = dict(step.tb_frame.f_locals)
    job, part, get, put = worker.get("job"), worker.get("i"), worker["get"], worker["put"]
    while True:
        if job is not None:  # None: it hadn't begun a task yet
            put((job, part, (False, error)))
        task = get()
        if task is None:  # the pool is closing
            return True
        job, part = task[:2]


def _on_thread_crash(args: Any) -> None:
    from ._core import Stopped

    done = False
    if isinstance(args.exc_value, Stopped):
        with contextlib.suppress(Exception):
            done = _give_back(args.exc_value)
    if not done:
        (_old_hook or threading.__excepthook__)(args)


def _at_the_end() -> None:
    """Runs when a process made by multiprocessing ends."""
    with contextlib.suppress(Exception):
        any(_give_back(error) for error in _stops)


def stopping(error: BaseException) -> None:
    """Called just before a stop is raised."""
    global _ready
    process, util = sys.modules.get("multiprocessing.process"), sys.modules.get("multiprocessing.util")
    if process and util and process.parent_process():
        if _ready != os.getpid():
            _ready = os.getpid()
            _stops.clear()
            util.Finalize(None, _at_the_end, exitpriority=-1001)  # after everything else has ended
        _stops.append(error)


def install() -> None:
    global _old_hook
    if threading.excepthook is not _on_thread_crash:
        _old_hook, threading.excepthook = threading.excepthook, _on_thread_crash


def uninstall() -> None:
    global _old_hook
    if threading.excepthook is _on_thread_crash:
        threading.excepthook, _old_hook = _old_hook, None
