"""lookafter watch: the page, and who can read it. The runs are made up, in the format that lookafter records."""

import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import made_up_runs
import pytest
from test_kept_conversations import response
from test_lookafter import SRC, anthropic, ask

import lookafter
from lookafter import _dashboard


def record(folder, *events, name="20261224-212501-0"):
    path = folder / "runs" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
    return path


def run_event(**more):
    return {"type": "run", "v": 1, "at": 100.0, "id": "x", "program": "agent.py", "lookafter": "0.4.0", "python": "3.13.1", "limits": {"max_usd": 1.0, "max_calls": 200}, "replay": False} | more


def call(n, text="hello", **more):
    return {"type": "call", "at": 100.0 + n, "n": n, "api": "anthropic", "host": "api.anthropic.com", "model": "claude-haiku-4-5", "stream": False, "after": None, "keep": 0, "messages": [{"role": "user", "content": text}], "options": {}} | more


def answer(n, text="hi", **more):
    return {"type": "answer", "at": 100.5 + n, "n": n, "seconds": 0.5, "first": None, "status": 200, "model": "claude-haiku-4-5", "text": text, "tools": [], "usage": {"input": 10, "output": 5, "cache_read": 0, "cache_write": 0}, "usd": 0.001, "cut_off": False, "replayed": False} | more


class Page:
    def __init__(self, folder):
        self.server = _dashboard.serve(folder, 0)
        self.port, self.key = self.server.server_port, self.server.key
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def ask(self, path, key=None, method="GET", **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.putrequest(method, path, skip_host="Host" in headers)
        for k, v in ({"X-Lookafter-Key": self.key if key is None else key} | headers).items():
            c.putheader(k, v)
        c.endheaders()
        r = c.getresponse()
        body = r.read()
        c.close()
        return r, body

    def news(self, **query):
        r, body = self.ask("/news?" + "&".join(f"{k}={v}" for k, v in query.items()))
        assert r.status == 200
        return json.loads(body)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def folder(tmp_path):
    return tmp_path / ".lookafter"


@pytest.fixture
def page(folder):
    p = Page(folder)
    yield p
    p.close()


# Who can read it


def test_only_this_computer_can_reach_it(page):
    assert page.server.server_address[0] == "127.0.0.1"
    try:
        mine = {a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    except OSError:
        mine = set()
    for ip in mine:
        if not ip.startswith("127."):
            with pytest.raises(OSError):
                socket.create_connection((ip, page.port), 0.5).close()


@pytest.mark.parametrize("path", ["/news", "/news?since=0", "/step?run=x&n=1"])
def test_runs_need_the_key(page, folder, path):
    record(folder, run_event(), call(1, "my secret plan"))
    for key in ("", "wrong", page.key[:-1], page.key + "x", "é"):
        r, body = page.ask(path, key=key.encode("latin-1"))
        assert r.status == 403
        assert b"secret" not in body


def test_every_start_has_a_new_long_key(folder):
    keys = set()
    for _ in range(3):
        s = _dashboard.serve(folder, 0)
        keys.add(s.key)
        assert s.address == f"http://127.0.0.1:{s.server_port}/#{s.key}"
        s.server_close()
    assert len(keys) == 3
    assert min(map(len, keys)) >= 32


@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example", "evil.example:2229", "localhost.evil.example", "", "0.0.0.0", "192.168.1.5:2229"])
def test_a_website_that_points_its_name_here_gets_nothing(page, host):
    for path in ("/", "/news"):
        assert page.ask(path, Host=host)[0].status == 403


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1:2229", "LOCALHOST:80", "[::1]:2229"])
def test_local_names_work(page, host):
    assert page.ask("/", Host=host)[0].status == 200


def test_the_page_itself_holds_no_data_and_no_key(page, folder):
    record(folder, run_event(), call(1, "my secret plan"))
    r, body = page.ask("/", key="")
    assert r.status == 200
    assert b"secret plan" not in body
    assert page.key.encode() not in body


def test_it_can_only_be_read(page):
    for method in ("POST", "PUT", "DELETE", "OPTIONS"):
        assert page.ask("/news", method=method)[0].status == 501
    for path in ("/x", "/../pyproject.toml", "/runs/", "//etc/passwd", "/step"):
        assert page.ask(path)[0].status == 404


def test_other_sites_cannot_read_or_frame_it(page):
    for path in ("/", "/news"):
        h = page.ask(path)[0].headers
        assert "Access-Control-Allow-Origin" not in h
        assert h["Cross-Origin-Resource-Policy"] == "same-origin"
        assert h["X-Content-Type-Options"] == "nosniff"
        assert h["Cache-Control"] == "no-store"
        assert "frame-ancestors 'none'" in h["Content-Security-Policy"]


def test_the_code_for_the_browser_works_once(page, folder):
    record(folder, run_event(), call(1, "my secret plan"))
    assert page.ask("/key", key="")[0].status == 403  # none was given out yet
    once = page.server.address_for_browser().split("#")[1]
    assert page.key not in page.server.address_for_browser()
    assert page.ask("/key", key=once)[0].status == 403  # only the newest one
    once = page.server.address_for_browser().split("#")[1]
    assert page.ask("/news", key=once)[0].status == 403
    r, body = page.ask("/key", key=once)
    assert (r.status, body.decode()) == (200, page.key)
    assert page.ask("/key", key=once)[0].status == 403
    assert page.ask("/key", key="")[0].status == 403


@pytest.mark.parametrize(("platform", "env", "opens"), [("linux", {}, False), ("linux", {"DISPLAY": ":0"}, True), ("linux", {"BROWSER": "x"}, True), ("darwin", {}, True), ("win32", {}, True)])
def test_a_text_browser_never_takes_over_the_terminal(monkeypatch, platform, env, opens):
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "BROWSER"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sys, "platform", platform)
    assert _dashboard._has_browser() is opens


# The page file


def test_the_page_needs_nothing_from_the_web(page):
    html = page.server.page.decode()
    script = re.search(r"<script>(.*?)</script>", html, re.S)[1]
    assert not re.findall(r"""(?:src|href|url)\s*[=(]\s*["']?https?:""", html)
    assert not re.findall(r"https?://", script)
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "DOMParser"):
        assert risky not in script
    assert not re.search(r"""\son\w+=["']""", html.replace(script, ""))
    rules = page.server.rules
    assert "default-src 'none'" in rules
    assert "unsafe" not in rules
    assert "http:" not in rules
    assert "https:" not in rules


# What it shows


def test_a_run_shows_up_and_grows_while_it_happens(page, folder):
    first = page.news(since=0)
    assert first["order"] == []
    record(folder, run_event(), call(1, "read notes.txt"), name=f"20261224-212501-{os.getpid()}")
    seen = page.news(since=first["change"], wait=5)
    [run] = seen["runs"]
    assert (run["state"], run["steps"], run["program"], run["ended"]) == ("running", 1, "agent.py", None)
    steps = page.news(since=seen["change"], run=run["id"], steps=0)
    [step] = steps["steps"]
    assert step["sent"][0]["text"] == "read notes.txt"
    assert step["answered"] is False
    record(folder, answer(1, "Let me look.", tools=[{"id": "t1", "name": "read_file", "args": '{"path": "notes.txt"}'}]), name=run["id"])
    after = page.news(since=steps["change"], run=run["id"], steps=steps["change"], wait=5)
    [step] = after["steps"]
    assert step["said"][0]["text"] == "Let me look."
    assert (step["tools"][0]["name"], step["tools"][0]["result"]) == ("read_file", None)
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "no such file", "is_error": True}]}
    said = {"role": "assistant", "content": [{"type": "text", "text": "Let me look."}, {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "notes.txt"}}]}
    record(folder, call(2, after=1, keep=1, messages=[said, result]), name=run["id"])
    last = page.news(since=after["change"], run=run["id"], steps=after["change"], wait=5)
    assert [s["n"] for s in last["steps"]] == [1, 2]  # step 1 has its result now
    assert last["steps"][0]["tools"][0]["result"]["text"] == "no such file"
    assert last["steps"][0]["tools"][0]["error"] is True
    assert last["steps"][1]["sent"] == []  # neither its own words nor the result a second time


def test_waiting_ends_as_soon_as_something_happens(page, folder):
    record(folder, run_event(), call(1), answer(1), {"type": "end", "at": 102.0})
    now = page.news(since=0)
    threading.Timer(0.4, lambda: record(folder, run_event(), name="20261224-212502-0")).start()
    began = time.monotonic()
    later = page.news(since=now["change"], wait=20)
    assert 0.2 < time.monotonic() - began < 5
    assert len(later["order"]) == 2
    assert [r["id"] for r in later["runs"]] == ["20261224-212502-0"]  # only what is new


def test_nothing_new_gives_a_short_answer_after_the_wait(page, folder):
    record(folder, run_event(), call(1), answer(1), {"type": "end", "at": 102.0})
    now = page.news(since=0, run="20261224-212501-0")
    assert len(now["steps"]) == 1
    began = time.monotonic()
    again = page.news(since=now["change"], run="20261224-212501-0", steps=now["change"], wait=1)
    assert time.monotonic() - began >= 0.9
    assert again["runs"] == again["steps"] == []
    assert again["count"] is None


@pytest.mark.parametrize(
    ("events", "state"),
    [
        ([{"type": "end", "at": 103.0}], "finished"),
        ([{"type": "stop", "at": 102.0, "why": "loop", "text": "Stuck."}, {"type": "end", "at": 103.0}], "stopped"),
        ([{"type": "crash", "at": 102.0, "kind": "KeyError", "text": "'path'", "trace": "Traceback"}, {"type": "end", "at": 103.0}], "crashed"),
        ([{"type": "crash", "at": 102.0, "kind": "KeyboardInterrupt", "text": "", "trace": ""}, {"type": "end", "at": 103.0}], "ended"),
    ],
)
def test_how_a_run_ended(page, folder, events, state):
    record(folder, run_event(), call(1), answer(1), *events)
    [run] = page.news(since=0)["runs"]
    assert (run["state"], run["ended"]) == (state, 103.0)
    assert (run["stop"] or {}).get("why") == ("loop" if state == "stopped" else None)
    assert (run["crash"] or {}).get("kind") == {"crashed": "KeyError", "ended": "KeyboardInterrupt"}.get(state)


def test_a_killed_program_is_not_shown_as_running(page, folder, monkeypatch):
    child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    path = record(folder, run_event(), call(1), name=f"20261224-212501-{child.pid}")
    [run] = page.news(since=0)["runs"]
    assert run["state"] == "running"
    os.utime(path, (time.time() - 60, time.time() - 60))  # quiet for a minute, but alive
    now = page.news(since=0)
    assert now["runs"][0]["state"] == "running"
    child.kill()
    child.wait()
    later = page.news(since=now["change"], wait=5)
    assert later["runs"][0]["state"] == "gone"
    assert later["runs"][0]["ended"] == 101.0


def test_looking_for_a_program_leaves_it_alone():
    child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    assert _dashboard._alive(child.pid)
    time.sleep(0.2)
    assert child.poll() is None
    child.communicate(b"\n")
    assert not _dashboard._alive(child.pid)
    assert not _dashboard._alive(0)
    assert not _dashboard._alive(-1)
    assert not _dashboard._alive(10**30)


def test_a_failed_call_and_its_advice(page, folder):
    record(folder, run_event(), call(1), {"type": "error", "at": 101.5, "n": 1, "seconds": 0.5, "status": 429, "text": "rate limited", "advice": "Wait a little."}, {"type": "note", "at": 101.6, "n": 1, "text": "Your key is in agent.py."})
    now = page.news(since=0, run="20261224-212501-0")
    [step] = now["steps"]
    assert step["error"] == {"status": 429, "text": "rate limited", "advice": "Wait a little."}
    assert step["notes"] == ["Your key is in agent.py."]
    assert now["runs"][0]["failed"] == 1


def test_long_texts_are_cut_until_you_ask(page, folder):
    long = "word " * 40_000
    record(folder, run_event(), call(1, long, system="Be brief."), answer(1, long))
    raw = page.ask("/news?since=0&run=20261224-212501-0")[1]
    assert len(raw) < 20_000
    step = json.loads(raw)["steps"][0]
    assert step["said"][0]["more"] == len(long) - _dashboard._LONG
    whole = json.loads(page.ask("/step?run=20261224-212501-0&n=1")[1])
    assert whole["messages"][0]["parts"][0]["text"] == long
    assert whole["answer"][0]["text"] == long
    assert whole["system"] == "Be brief."
    assert page.ask("/step?run=20261224-212501-0&n=2")[0].status == 404
    assert page.ask("/step?run=../../x&n=1")[0].status == 404


def test_odd_files_do_not_hide_the_others(page, folder):
    path = record(folder, run_event(), call(1), answer(1))
    with open(path, "ab") as f:
        f.write(b'\xff\xfe not json\n{"type": "from the future", "at": 1}\n{"type": "answer", "n": 2, "text": "half a li')
    (folder / "runs" / "20261224-999999-0.jsonl").write_bytes(b"\x00\x01")
    (folder / "runs" / "20261224-888888-0.jsonl").mkdir()
    (folder / "runs" / "readme.txt").write_text("hello")
    now = page.news(since=0, run="20261224-212501-0")
    assert "20261224-212501-0" in now["order"]
    assert len(now["steps"]) == 1


def test_odd_characters_survive(page, folder):
    text = "</script><img src=x onerror=alert(1)> 🧸 \ud800 \u2028 \x00"
    record(folder, run_event(program=text), call(1, text), answer(1, text))
    now = page.news(since=0, run="20261224-212501-0")
    assert "🧸" in now["steps"][0]["said"][0]["text"]
    assert "<img src=x onerror=alert(1)>" in now["runs"][0]["program"]


def test_a_deleted_run_goes_away(page, folder):
    path = record(folder, run_event(), call(1))
    now = page.news(since=0, run=path.stem)
    path.unlink()
    later = page.news(since=now["change"], run=path.stem, steps=now["change"], wait=5)
    assert later["order"] == []


def test_a_page_from_an_earlier_start_catches_up(folder):
    record(folder, run_event(), call(1), answer(1))
    old = Page(folder)
    change = old.news(since=0)["change"]
    old.close()
    time.sleep(0.01)
    new = Page(folder)
    assert len(new.news(since=change)["runs"]) == 1
    new.close()


def test_many_pages_at_once(page, folder):
    made_up_runs.past(folder)
    start = page.news(since=0)
    got = []

    def wait():
        got.append(page.news(since=start["change"], wait=10)["order"][0])

    threads = [threading.Thread(target=wait) for _ in range(8)]
    for t in threads:
        t.start()
    time.sleep(0.3)
    record(folder, run_event(), name="20991224-212501-0")
    for t in threads:
        t.join(10)
    assert got == ["20991224-212501-0"] * 8


def test_a_long_run_stays_quick(page, folder):
    events = [run_event()]
    for n in range(1, 1001):
        events += [call(n, after=n - 1 or None, keep=(n - 1) * 2, messages=[{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next " * 50}][n == 1 :]), answer(n)]
    path = record(folder, *events)
    now = page.news(since=0, run=path.stem)
    assert len(now["steps"]) == 1000
    record(folder, call(1001))
    began = time.monotonic()
    more = page.news(since=now["change"], run=path.stem, steps=now["change"], wait=10)
    assert [s["n"] for s in more["steps"]] == [1001]  # only the new step is sent again
    assert time.monotonic() - began < 8


# The command


def test_the_next_free_port(folder, monkeypatch):
    monkeypatch.setattr(_dashboard, "PORT", 22290)
    a = _dashboard.serve(folder)
    b = _dashboard.serve(folder)
    try:
        assert a.server_port != b.server_port
        with pytest.raises(OSError):
            _dashboard.serve(folder, a.server_port)
    finally:
        a.server_close()
        b.server_close()


def start(*args):
    code = "import sys; from lookafter._dashboard import main; sys.exit(main(sys.argv[1:]))"
    env = os.environ | {"PYTHONPATH": str(Path(_dashboard.__file__).parents[1]), "PYTHONUNBUFFERED": "1"}
    p = subprocess.Popen([sys.executable, "-c", code, "--no-open", "--port", "0", *args], stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    line = p.stderr.readline()
    return p, re.search(r"http://127\.0\.0\.1:(\d+)/#(\S+)", line)


def get(found, path="/news?since=0"):
    c = http.client.HTTPConnection("127.0.0.1", int(found[1]), timeout=10)
    c.request("GET", path, headers={"X-Lookafter-Key": found[2]})
    return json.loads(c.getresponse().read())


def test_watch_runs_a_program_and_the_page_outlives_it(tmp_path):
    (tmp_path / "agent.py").write_text("import sys\nprint('ran with', sys.argv[1:])\n")
    p, found = start("agent.py", "--fast", "x")
    try:
        assert p.stdout.readline().strip() == "ran with ['--fast', 'x']"
        while "has ended" not in p.stderr.readline():
            pass
        assert get(found)["order"] is not None
        assert p.poll() is None
    finally:
        p.kill()
        p.communicate()


def test_options_for_lookafter_run_go_after_two_dashes(monkeypatch):
    seen = []
    monkeypatch.setattr(_dashboard, "_show", lambda options, command: seen.append(command) or 0)
    _dashboard.main(["--", "--max-usd", "5", "agent.py", "--x"])
    _dashboard.main(["agent.py", "--port", "3"])
    _dashboard.main([])
    assert seen == [["--max-usd", "5", "agent.py", "--x"], ["agent.py", "--port", "3"], []]


def test_a_folder_can_be_given(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(_dashboard, "_show", lambda options, command: seen.append((options.folder, command)) or 0)
    (tmp_path / "p" / ".lookafter").mkdir(parents=True)
    _dashboard.main(["p"])
    _dashboard.main([str(Path("p", ".lookafter"))])
    assert seen == [(str(Path("p", ".lookafter")), [])] * 2


def test_the_made_up_runs_look_like_real_ones(page, folder):
    made_up_runs.past(folder)
    live = made_up_runs.play(folder, "agent.py", made_up_runs.PARTY, wait=lambda seconds: None)
    now = page.news(since=0, run=live.stem)
    assert [r["state"] for r in now["runs"]] == ["finished", "stopped", "finished", "crashed"]
    assert [len(s["tools"]) for s in now["steps"]] == [2, 1, 1, 1, 0]
    assert all(t["result"] for s in now["steps"] for t in s["tools"])


def test_where_it_went_wrong(page, folder):
    made_up_runs.past(folder)
    [crashed, finished, stopped] = sorted(page.news(since=0)["order"])
    loop = page.news(since=0, run=stopped)["why"]
    assert loop["found"]["step"] == 1
    assert loop["found"]["sure"]
    assert "read_file" in loop["found"]["what"]
    assert "step 1" in loop["own"]
    assert page.news(since=0, run=crashed)["why"]["found"]["step"] == 2
    assert not (page.news(since=0, run=finished)["why"]["found"] or {}).get("sure")


def test_nothing_is_said_about_a_run_that_still_goes_on(page, folder):
    name = f"20261224-212501-{os.getpid()}"
    refused = {"type": "error", "at": 102.5, "n": 2, "seconds": 0.5, "status": 401, "text": "invalid x-api-key", "advice": "Check the key."}
    record(folder, run_event(), call(1), answer(1), call(2, after=1), refused, name=name)
    now = page.news(since=0, run=name)
    assert now["runs"][0]["state"] == "running"
    assert now["why"] is None
    record(folder, {"type": "crash", "at": 110.0, "kind": "AuthenticationError", "text": "invalid x-api-key", "trace": ""}, {"type": "end", "at": 110.0}, name=name)
    later = page.news(since=now["change"], run=name, steps=now["change"], wait=5)
    assert later["steps"] == []
    assert (later["why"]["found"]["step"], later["why"]["found"]["fix"]) == (2, "Check the key.")


def test_a_mistake_in_the_failure_finder_leaves_the_page_alone(page, folder, monkeypatch):
    class Broken:
        def __getattr__(self, name):
            raise ZeroDivisionError

    for name in ("_why", "_steps", "_compare"):
        monkeypatch.setattr(_dashboard, name, Broken())
    made_up_runs.past(folder)
    stopped = max(page.news(since=0)["order"])
    now = page.news(since=0, run=stopped)
    assert (now["why"], len(now["steps"])) == (None, 6)
    assert now["steps"][0]["tools"][0]["error"]
    assert page.ask(f"/compare?run={stopped}")[0].status in (404, 500)
    assert page.news(since=0)["order"]


def test_a_step_that_only_probably_went_wrong_is_left_out(page, folder, monkeypatch):
    guess = _dashboard._why.Finding(1, "a guess", "The order wasn't found.", "Look it up first.", sure=False)
    monkeypatch.setattr(_dashboard._why, "why", lambda run: _dashboard._why.Why(guess))
    name = made_up_runs.play(folder, "orders.py", made_up_runs.PARTY, started=1_800_000_000.0, pid=1).stem
    assert page.news(since=0, run=name)["why"] == {"found": None, "own": ""}
    monkeypatch.setattr(_dashboard, "_GUESSES", True)
    page.server.runs.opened.clear()
    found = page.news(since=0, run=name)["why"]["found"]
    assert (found["step"], found["sure"]) == (1, False)


def test_two_runs_that_did_the_same(page, folder):
    for start in (1_800_000_000.0, 1_800_000_100.0):
        name = made_up_runs.play(folder, "party_agent.py", made_up_runs.PARTY, started=start, pid=1).stem
    page.news(since=0)
    found = json.loads(page.ask(f"/compare?run={name}")[1])
    assert (found["step"], found["what"]) == (None, "Both runs called the same tools and gave the same answer.")


def test_a_failure_that_only_the_text_tells(page, folder):
    asked = [{"id": "t1", "name": "read_file", "args": "{}"}, {"id": "t2", "name": "read_file", "args": "{}"}]
    results = [{"role": "assistant", "content": ""}, {"role": "tool", "tool_call_id": "t1", "content": "Error: there is no file guest.txt"}, {"role": "tool", "tool_call_id": "t2", "content": "Ada, Ben"}]
    record(folder, run_event(), call(1, api="openai"), answer(1, tools=asked), call(2, api="openai", after=1, keep=1, messages=results))
    [first, _] = page.news(since=0, run="20261224-212501-0")["steps"]
    assert [t["error"] for t in first["tools"]] == [True, False]


def test_a_bad_run_next_to_the_last_good_one(page, folder):
    made_up_runs.past(folder)
    [crashed, finished, stopped] = sorted(page.news(since=0)["order"])
    found = json.loads(page.ask(f"/compare?run={stopped}")[1])
    assert found["good"] == finished
    assert found["what"]
    assert json.loads(page.ask(f"/compare?run={crashed}")[1]) == {"good": None}
    assert page.ask("/compare?run=nothing")[0].status == 404


def test_where_words_first_came_from(page, folder):
    made_up_runs.past(folder)
    [_, finished, _] = sorted(page.news(since=0)["order"])
    assert "find_places" in json.loads(page.ask(f"/source?run={finished}&words=Puddle%20Farm")[1])["text"]
    assert json.loads(page.ask(f"/source?run={finished}&words=dinosaur")[1]) == {"text": ""}


# With the real recorder


def test_a_recorded_run(page, folder, service):
    service.replies = [anthropic("Let me look.", ("read_file", {"path": "a.txt"}, "t1")), anthropic("It says hello.")]
    lookafter.start(quiet=True)
    first = [{"role": "user", "content": "read a.txt"}]
    with httpx.Client() as c:
        said = ask(c, service, first, system="Be brief.", tools=[{"name": "read_file", "input_schema": {"type": "object"}}]).json()["content"]
        [name] = page.news(since=0)["order"]
        now = page.news(since=0, run=name)
        assert (now["runs"][0]["state"], len(now["steps"]), now["why"]) == ("running", 1, None)
        ask(c, service, [*first, {"role": "assistant", "content": said}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "hello"}]}])
    lookafter.stop()
    page.news(since=now["change"], wait=5)
    now = page.news(since=0, run=name)
    assert (now["runs"][0]["state"], now["runs"][0]["limits"]["max_calls"], now["runs"][0]["steps"]) == ("finished", 200, 2)
    [one, two] = now["steps"]
    assert (one["tools"][0]["name"], one["tools"][0]["result"]["text"], one["tools"][0]["back"]) == ("read_file", "hello", 2)
    assert two["said"][0]["text"] == "It says hello."
    whole = json.loads(page.ask(f"/step?run={name}&n=1")[1])
    assert (whole["system"], whole["tools"]) == ("Be brief.", ["read_file"])


def test_a_conversation_that_the_service_keeps(page, folder, service):
    service.replies = [response(0, "c0"), response(1, text="There is no such file.")]
    lookafter.start(quiet=True)
    with httpx.Client() as c:
        c.post(service.url + "/responses", json={"model": "gpt-5-mini", "input": "read a.txt"})
        c.post(service.url + "/responses", json={"model": "gpt-5-mini", "previous_response_id": "resp_0", "input": [{"type": "function_call_output", "call_id": "c0", "output": "Error: no such file"}]})
    lookafter.stop()
    [name] = page.news(since=0)["order"]
    [one, two] = page.news(since=0, run=name)["steps"]
    assert (one["tools"][0]["result"]["text"], one["tools"][0]["error"]) == ("Error: no such file", True)
    assert two["after"] == 1
    messages = json.loads(page.ask(f"/step?run={name}&n=2")[1])["messages"]
    assert [(m["kept"], m["new"]) for m in messages] == [(True, False), (True, False), (False, True)]


def test_a_program_that_ends_after_its_last_call_failed(page, folder, service):
    service.replies = [(401, "application/json", {"error": {"type": "authentication_error", "message": "invalid x-api-key"}})]
    lookafter.start(quiet=True)
    with httpx.Client() as c:
        ask(c, service)
    lookafter.stop()
    [name] = page.news(since=0)["order"]
    now = page.news(since=0, run=name)
    assert now["runs"][0]["state"] == "failed"
    assert now["why"]["found"]["sure"]
    [step] = now["steps"]
    assert "key" in step["error"]["advice"]
    assert step["error"]["advice"] not in step["notes"]


def test_a_crash_before_the_first_step(page, folder, tmp_path):
    Path("agent.py").write_text("import os\nos.environ['MY_API_KEY']\n")
    subprocess.run([sys.executable, "-m", "lookafter", "run", "agent.py"], check=False, capture_output=True, env=os.environ | {"PYTHONPATH": SRC}, timeout=60)
    [name] = page.news(since=0)["order"]
    now = page.news(since=0, run=name)
    assert (now["runs"][0]["state"], now["steps"]) == ("crashed", [])
    assert now["why"]["found"]["step"] == 0
    assert "MY_API_KEY" in now["why"]["found"]["why"]


def test_the_second_run_in_one_second_is_known_to_go_on(page, folder):
    path = record(folder, run_event(), call(1), name=f"20261224-212501-{os.getpid()}-2")
    os.utime(path, (time.time() - 60, time.time() - 60))
    [run] = page.news(since=0)["runs"]
    assert run["state"] == "running"


def test_the_tools_of_each_api_have_names():
    gemini = [{"functionDeclarations": [{"name": "a"}, {"name": "b"}]}]
    assert _dashboard._tool_names([{"name": "a"}, {"type": "function", "function": {"name": "b"}}, {"type": "web_search"}, "odd", *gemini]) == ["a", "b", "web_search", "a", "b"]
    assert _dashboard._tool_names("odd") == []


def test_a_port_in_use_is_explained(page, capsys):
    assert _dashboard.main(["--no-open", "--port", str(page.port)]) == 2
    assert f"can't use port {page.port}" in capsys.readouterr().err
