"""Usage counts: nothing without a yes, nothing private, nothing twice. Reports only ever go to a stand-in on this machine."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import date, timedelta
from pathlib import Path

import pytest
from test_lookafter import anthropic, ask, loop_messages

import lookafter
from lookafter import _core, _usage

FIRST = "runs"


@pytest.fixture
def store(tmp_path):
    return tmp_path / "config" / "lookafter" / "usage"


@pytest.fixture
def person(monkeypatch):
    """Someone at a terminal who answers the question."""

    def answer(text):
        monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
        monkeypatch.setattr("builtins.input", lambda prompt: text)
        return _usage.command(["on"])

    return answer


@pytest.fixture
def address(service, monkeypatch):
    service.default = (200, "application/json", {})
    monkeypatch.setattr(_usage, "ADDRESS", service.url + "/reports")
    return service


def make_old(store, days=8):
    day = (date.today() - timedelta(days=days)).isoformat()
    (store / "counts").write_text("".join(json.dumps(json.loads(x) | {"day": day}) + "\n" for x in (store / "counts").read_text().splitlines()))


def test_no_address_exists_yet():
    assert _usage.ADDRESS == ""


def test_off_means_nothing_is_stored(store, service):
    httpx = pytest.importorskip("httpx2")
    service.default = anthropic()
    lookafter.start()
    with httpx.Client() as c:
        ask(c, service)
    lookafter.stop()
    _usage.count({"runs": 1})
    assert not store.parent.exists()


@pytest.mark.parametrize("answer", ["", "n", "no", "maybe"])
def test_only_a_clear_yes_turns_it_on(person, store, answer):
    person(answer)
    assert not store.exists()


def test_a_script_or_coding_agent_cannot_say_yes(store, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert _usage.command(["on"]) == 1
    assert "needs your own yes" in capsys.readouterr().out and not store.exists()


@pytest.mark.parametrize("name", ["DO_NOT_TRACK", "CI"])
def test_environment_keeps_it_off(person, store, monkeypatch, name):
    person("y")
    monkeypatch.setenv(name, "1")
    _usage.count({"runs": 1})
    assert not (store / "counts").exists()
    _usage.command(["off"])
    assert person("y") == 1 and not store.exists()


def test_a_whole_run_holds_only_known_names_and_numbers(person, store, service, capsys, monkeypatch):
    httpx = pytest.importorskip("httpx2")
    monkeypatch.setattr(_core, "_price", lambda model, host, usage: 0.001)
    service.default = anthropic("a private answer")
    person("yes")
    lookafter.start(replay=True)
    with httpx.Client() as c, pytest.raises(lookafter.Stopped):
        ask(c, service, "a private question")
        ask(c, service, loop_messages(6))
    lookafter.stop()
    lines = [json.loads(x) for x in (store / "counts").read_text().splitlines()]
    today = date.today().isoformat()
    assert lines == [{"day": today, "counts": {"runs": 1, "replay": 1, "anthropic": 1}}, {"day": today, "counts": {"stopped_loop": 1}}]
    capsys.readouterr()
    _usage.command([])
    shown = capsys.readouterr().out
    report = json.loads(shown[shown.index("{") : shown.rindex("}") + 1])
    assert set(report) == {"package", "version", "python", "system", "counts"} and report["counts"]["stopped_loop"] == 1


def test_every_name_the_code_counts_is_explained():
    source = Path(_core.__file__).read_text("utf-8")
    import re

    names = set(re.findall(r'self\.used\["(\w+)"\]', source)) | {f"stopped_{w}" for w in re.findall(r'self\.stop\("(\w+)"', source)}
    names |= {"runs", "run_command", "replay", "anthropic", "chat", "responses", "gemini", "ollama"}
    assert names == set(_usage.COUNTS)


def test_unknown_names_and_text_are_dropped(person, store):
    person("y")
    _usage.count({"runs": 1, "prompt": "secret"})
    _usage.count({"runs": "a secret"})
    assert "secret" not in (store / "counts").read_text()


def test_off_deletes_everything(person, store):
    person("y")
    _usage.count({"runs": 1})
    assert (store / "counts").exists()
    _usage.command(["off"])
    assert not store.exists()
    _usage.count({"runs": 1})  # a program that was still running
    assert not store.exists()


def test_a_report_goes_out_once_a_week(person, store, address):
    person("y")
    _usage.count({"runs": 1, "errors": 2})
    _usage.count({"runs": 1})
    _usage._send()
    assert not address.requests  # less than a week
    make_old(store)
    threads = [threading.Thread(target=_usage._send) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert [json.loads(b)["counts"] for _, _, b in address.requests] == [{"runs": 2, "errors": 2}]
    _usage.count({"runs": 1})
    _usage._send()
    assert len(address.requests) == 1


def test_two_programs_that_take_the_counts_at_the_same_moment(person, store, address, monkeypatch):
    """On Windows, both can have the file open already, and then renaming and deleting it work for both."""
    person("y")
    _usage.count({"runs": 1})
    make_old(store)
    both, lock, now, deleted = threading.Barrier(2), threading.Lock(), [store / "counts"], set()

    def replace(self, target):
        both.wait(10)
        with lock:
            os.rename(now[0], target)
            now[0] = Path(target)
        return now[0]

    def unlink(self, missing_ok=False):
        with lock:
            if self not in deleted:
                os.unlink(self)
            deleted.add(self)

    with monkeypatch.context() as m:
        m.setattr(Path, "replace", replace)
        m.setattr(Path, "unlink", unlink)
        threads = [threading.Thread(target=_usage._send) for _ in range(2)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert len(address.requests) == 1
    assert [p.name for p in store.iterdir()] == ["agreed"]


def test_off_also_deletes_what_a_crash_left(person, store):
    person("y")
    (store / "sending-1-2").write_text("x")
    _usage.command(["off"])
    assert not store.exists()


def test_a_yes_covers_one_address(person, store, address, monkeypatch, capsys):
    monkeypatch.setattr(_usage, "ADDRESS", "")
    person("y")
    _usage.count({"runs": 1})
    make_old(store)
    monkeypatch.setattr(_usage, "ADDRESS", address.url + "/reports")  # a later version
    _usage.send_if_due()
    _usage._send()
    assert not address.requests
    _usage.command([])
    assert "nothing is sent until you run `lookafter usage on` again" in capsys.readouterr().out


# The paths that broke a rule in the model of this flow


def test_turned_off_between_taking_and_posting(person, store, address, monkeypatch):
    person("y")
    _usage.count({"runs": 1})
    make_old(store)
    read = _usage._read

    def read_then_off(path):
        out = read(path)
        if path.name.startswith("sending"):
            _usage.command(["off"])
            path.parent.mkdir(parents=True)
            path.touch()
        return out

    monkeypatch.setattr(_usage, "_read", read_then_off)
    _usage._send()
    assert not address.requests


def test_a_run_that_ends_while_a_report_is_sent_is_not_counted_twice(person, store, address, monkeypatch):
    person("y")
    _usage.count({"runs": 1})
    make_old(store)
    monkeypatch.setattr(_usage, "report", lambda totals: _usage.count({"errors": 1}) or dict(totals))  # another program ends right now
    _usage._send()
    make_old(store)
    monkeypatch.setattr(_usage, "report", dict)
    _usage._send()
    assert [json.loads(b) for _, _, b in address.requests] == [{"runs": 1}, {"errors": 1}]


def test_the_file_stops_growing(person, store, monkeypatch):
    person("y")
    monkeypatch.setattr(_usage, "_MAX_BYTES", 100)
    for _ in range(20):
        _usage.count({"runs": 1})
    assert (store / "counts").stat().st_size < 200


# Damaged files and folders


@pytest.mark.parametrize("damage", [b"\xff\xfe\x00broken", b"{broken\n[]\n4\n\xff\xfe\n", b'{"day": "2020-01-01", "counts": {"NAME": Infinity}}\n{"day": 5}\n'])
@pytest.mark.parametrize("name", ["agreed", "counts"])
def test_damaged_files_never_raise(person, store, address, monkeypatch, capsys, name, damage):
    person("y")
    _usage.count({FIRST: 1})
    (store / name).write_bytes(damage.replace(b"NAME", FIRST.encode()))
    _usage.count({FIRST: 1})
    _usage.send_if_due()
    _usage._send()
    assert _usage.command([]) == 0
    assert ("counts are off" in capsys.readouterr().out.lower()) is (name == "agreed" and b"\xff" in damage)
    assert _usage.command(["off"]) == 0 and not store.exists()


def test_a_damaged_line_does_not_lose_the_others(person, store):
    person("y")
    _usage.count({FIRST: 1})
    with (store / "counts").open("ab") as f:
        f.write(b"\xff\xfe\n")
    _usage.count({FIRST: 1})
    assert _usage._read(store / "counts") == (date.today(), {FIRST: 2})


def test_no_home_folder_never_raises(monkeypatch):
    def no_home():
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.setattr(_usage.Path, "home", no_home)
    monkeypatch.setattr(_usage, "ADDRESS", "http://127.0.0.1:9/reports")
    _usage.count({FIRST: 1})
    _usage.send_if_due()


def test_off_says_so_when_it_cannot_delete(person, store, monkeypatch, capsys):
    person("y")

    def busy(self, missing_ok=False):
        raise PermissionError("in use")

    monkeypatch.setattr(_usage.Path, "unlink", busy)
    assert _usage.command(["off"]) == 1
    out = capsys.readouterr().out
    assert "Couldn't delete" in out and str(store) in out and "are deleted" not in out


# Short programs


def program(code, *flags):
    """Runs a short program that has this module as `u`, and returns how long it took."""
    setup = "import importlib.util as i, sys; s = i.spec_from_file_location('u', sys.argv[1]); u = i.module_from_spec(s); s.loader.exec_module(u)\n"
    start = time.monotonic()
    p = subprocess.run([sys.executable, *flags, "-c", setup + code, _usage.__file__, _usage.ADDRESS], check=False, capture_output=True, text=True, timeout=180)
    assert p.returncode == 0, p.stderr
    return time.monotonic() - start


def test_importing_it_loads_nothing_slow():
    program("slow = {'urllib.request', 'platform', 'importlib.metadata'} & set(sys.modules)\nassert not slow, slow", "-I", "-S")


def test_a_short_program_still_sends_its_report(person, store, address):
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    program("u.ADDRESS = sys.argv[2]; u.send_if_due()")
    assert len(address.requests) == 1


def test_a_silent_address_holds_a_program_up_for_two_seconds_at_most(person, store, monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as silent:  # takes the connection and never answers
        monkeypatch.setattr(_usage, "ADDRESS", f"http://127.0.0.1:{silent.getsockname()[1]}/reports")
        person("y")
        quick = program("u.ADDRESS = sys.argv[2]; u.send_if_due()")  # nothing is due
        _usage.count({FIRST: 1})
        make_old(store)
        slow = program("u.ADDRESS = sys.argv[2]; u.send_if_due()")
    assert 1.5 < slow - quick < 3.5


def test_offline_keeps_the_counts_for_later(person, store, address, monkeypatch):
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    works = _usage.ADDRESS
    for nowhere in ("http://127.0.0.1:9/reports", "http://no-such-host.invalid/reports"):
        monkeypatch.setattr(_usage, "ADDRESS", nowhere)
        (store / "agreed").write_text(nowhere)
        _usage._send()
        _usage.count({FIRST: 1})  # a newer line, before or after the old one
    monkeypatch.setattr(_usage, "ADDRESS", works)
    (store / "agreed").write_text(works)
    _usage._send()  # still due: the oldest line is over a week old
    assert [json.loads(r[2])["counts"] for r in address.requests] == [{FIRST: 3}]


@pytest.mark.parametrize("what", ["silent", "error"])
def test_a_report_that_may_have_arrived_is_never_sent_again(person, store, monkeypatch, what):
    import urllib.error
    import urllib.request

    def fail(*a, **kw):
        raise TimeoutError if what == "silent" else urllib.error.HTTPError("http://x", 500, "broken", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    monkeypatch.setattr(_usage, "ADDRESS", "http://127.0.0.1:9/reports")
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    _usage._send()
    assert not (store / "counts").exists()


def test_turned_off_while_offline_stays_off(person, store, monkeypatch):
    import urllib.error
    import urllib.request

    def off_then_fail(*a, **kw):
        _usage.command(["off"])
        raise urllib.error.URLError(ConnectionRefusedError())

    monkeypatch.setattr(urllib.request, "urlopen", off_then_fail)
    monkeypatch.setattr(_usage, "ADDRESS", "http://127.0.0.1:9/reports")
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    _usage._send()
    assert not store.exists()


def test_a_server_stopped_by_a_signal_is_counted(person, store, service, tmp_path):
    httpx = pytest.importorskip("httpx2")
    service.default = anthropic()
    person("y")
    (tmp_path / "server.py").write_text(f"""
import os, signal, lookafter, {httpx.__name__} as h
lookafter.start()
h.Client().post("{service.url}/messages", json={{"model": "claude-haiku-4-5", "messages": [{{"role": "user", "content": "hi"}}]}})
os.kill(os.getpid(), signal.SIGTERM)
""")
    env = {**os.environ, "PYTHONPATH": str(Path(_usage.__file__).parents[1]), "NO_PROXY": "*"}
    p = subprocess.run([sys.executable, "server.py"], check=False, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180)
    assert p.returncode != 0 and "Traceback" not in p.stderr
    assert _usage._read(store / "counts")[1] == {"runs": 1, "anthropic": 1}
