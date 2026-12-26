"""What lookafter touches, seen by Python itself: every connection, every changed file and every started program.

SECURITY.md promises this to people who have to approve lookafter, so a change that breaks the promise has to fail here.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import lookafter

AGENT = '''
import json, os, sys

seen = []

def watch(event, args):
    if event == "socket.connect":
        seen.append(["connect", str(args[1])])
    elif event == "socket.getaddrinfo":
        seen.append(["look up", str(args[0])])
    elif event == "open" and isinstance(args[2], int) and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
        seen.append(["write", os.path.abspath(os.fspath(args[0])) if not isinstance(args[0], int) else "a pipe"])
    elif event in ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork", "os.startfile"):
        seen.append(["start", str(args)])
    elif event in ("os.remove", "os.rename", "os.mkdir", "os.rmdir", "shutil.rmtree"):
        seen.append(["change", os.path.abspath(os.fspath(args[0]))])

import httpx
address = sys.argv[1]
sys.addaudithook(watch)
import lookafter
lookafter.start()
with httpx.Client() as c:
    for text in ("one", "two"):
        c.post(address + "/chat/completions", headers={"authorization": "Bearer private-key-1234567"}, json={"model": "gpt-5-mini", "messages": [{"role": "user", "content": text}]}).raise_for_status()
lookafter.stop()
print(json.dumps(seen))
'''


def touched(folder, service, **env):
    pytest.importorskip("httpx")
    service.default = (200, "application/json", {"model": "gpt-5-mini", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
    folder.mkdir()
    (folder / "agent.py").write_text(AGENT, "utf-8")
    source = str(Path(lookafter.__file__).parents[1])
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": source, "NO_PROXY": "*", **env}
    done = subprocess.run([sys.executable, "agent.py", service.url], check=False, cwd=folder, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return {tuple(x) for x in json.loads(done.stdout.splitlines()[-1])}


def test_no_other_connection_no_other_program_and_only_its_own_folder(tmp_path, service):
    without, with_it = touched(tmp_path / "off", service, LOOKAFTER="off"), touched(tmp_path / "on", service)
    assert {x for x in without if x[0] != "connect"} <= {("look up", "127.0.0.1")}

    def places(seen):
        return {x for x in seen if x[0] in ("connect", "look up", "start")}

    assert places(with_it) == places(without) != set()  # the same as without lookafter: only what the program does itself
    changed = {Path(p) for what, p in with_it if what in ("write", "change")}
    own = (tmp_path / "on" / ".lookafter").resolve()
    assert changed and all(own in (p.resolve(), *p.resolve().parents) for p in changed), changed
    assert service.paid == 4  # two calls each time, none added


def test_the_key_is_in_none_of_its_files(tmp_path, service):
    touched(tmp_path / "on", service)
    files = [f for f in (tmp_path / "on" / ".lookafter").rglob("*") if f.is_file()]
    assert len(files) >= 3
    assert not [f for f in files if b"private-key" in f.read_bytes()]
