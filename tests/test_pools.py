"""A stop inside a worker of a pool ends the program. Python itself would let it wait forever."""

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from test_lookafter import anthropic

import lookafter
from lookafter import _pools

AGENT = """
import sys, time, httpx
import multiprocessing as mp
from multiprocessing.pool import ThreadPool
def ask(n=0):
    body = {{"model": "claude-haiku-4-5", "messages": [{{"role": "user", "content": f"question {{n}}"}}]}}
    return httpx.post("{url}/messages", json=body).status_code
def begin():
    for n in range(9): ask(n)
def careful(n):
    try:
        return ask(n)
    except BaseException:
        return -n
def pool(*args):
    return {pool}(2, *args)
if __name__ == "__main__":
"""
POOLS = ["ThreadPool"] + (["mp.get_context('fork').Pool"] if hasattr(os, "fork") else [])


def run(tmp_path, service, pool, code):
    pytest.importorskip("httpx")
    service.default = anthropic()
    (tmp_path / "agent.py").write_text(AGENT.format(url=service.url, pool=pool) + "".join(f"    {line}\n" for line in code.strip().splitlines()))
    env = {**os.environ, "PYTHONPATH": str(Path(lookafter.__file__).parents[1]), "NO_COLOR": "1"}
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "lookafter", "run", "--max-calls", "3", "agent.py"], check=False, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("pool", POOLS)
@pytest.mark.parametrize("code", ["p.map(ask, range(40))", "list(p.imap_unordered(ask, range(40)))", "[r.get() for r in [p.apply_async(ask, (n,)) for n in range(40)]]", "p.starmap(ask, [(n,) for n in range(40)])"])
def test_the_program_ends(tmp_path, service, pool, code):
    r = run(tmp_path, service, pool, f"with pool() as p:\n    {code}\nprint('not here')")
    assert r.returncode == 1 and "not here" not in r.stdout
    assert "\nlookafter stopped this run. It made 3 model calls, which is the limit." in r.stderr
    assert service.paid <= 6  # in the copies, each has a limit of its own


@pytest.mark.parametrize("pool", POOLS)
def test_the_pool_can_still_close(tmp_path, service, pool):
    """Each worker takes one goodbye from the pool. If one took none, or two, it would wait for them forever."""
    r = run(tmp_path, service, pool, """
p = pool()
rest = [p.apply_async(ask, (n,)) for n in range(20)]
for r in rest:
    try:
        r.get()
    except BaseException as e:
        print(type(e).__name__)
p.close()
p.join()
print("closed")
""")
    assert r.stdout.split()[-1] == "closed" and 14 <= r.stdout.count("Stopped") <= 17


@pytest.mark.parametrize("pool", POOLS)
def test_a_stop_before_the_first_task(tmp_path, service, pool):
    r = run(tmp_path, service, pool, """
with pool(begin) as p:
    p.map(ask, range(5))
""")
    assert r.returncode == 1 and "\nlookafter stopped this run. It made 3 model calls" in r.stderr


@pytest.mark.parametrize("pool", POOLS)
def test_a_program_that_catches_the_stop(tmp_path, service, pool):
    """Its workers go on, so their results have to stay the program's own."""
    r = run(tmp_path, service, pool, """
p = pool()
print(p.map(careful, range(1, 21), 1))
p.close()
p.join()
print("closed")
""")
    numbers = eval(r.stdout.splitlines()[0])
    assert len(numbers) == 20 and all(x in (200, -n) for n, x in enumerate(numbers, 1)) and min(numbers) < 0
    assert r.stdout.split()[-1] == "closed"


def test_other_errors_in_threads_are_shown_as_before(capsys):
    before = threading.excepthook
    lookafter.start()
    assert threading.excepthook is not before

    def broken():
        raise ZeroDivisionError("mine")

    def stopped():
        raise lookafter.Stopped("not in a pool")

    seen = []
    _pools._old_hook = lambda args: seen.append(args.exc_type)
    for f in (broken, stopped):
        t = threading.Thread(target=f)
        t.start()
        t.join()
    _pools._old_hook = before
    lookafter.stop()
    assert seen == [ZeroDivisionError, lookafter.Stopped] and threading.excepthook is before
