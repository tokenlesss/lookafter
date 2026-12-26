"""The recording of a run: what is read back is what was sent, and nothing in it can hurt the program."""

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest
from test_lookafter import JSON, KEY, SRC, anthropic, anthropic_stream, ask, http, loop_messages, sse

import lookafter
from lookafter import _core, _record

__all__ = ["http"]  # a fixture
MODEL = "claude-haiku-4-5"


def last():
    return _record.read(_record.runs()[0])


def chat(text="Hi", calls=()):
    tools = [{"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, n, a in calls]
    return 200, JSON, {"model": "gpt-x", "choices": [{"message": {"role": "assistant", "content": text, "tool_calls": tools}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 2}}


# Everything comes back


SHAPES = {
    "anthropic": ("/messages", "messages", lambda role, text: {"role": role, "content": text}),
    "chat": ("/chat/completions", "messages", lambda role, text: {"role": role, "content": text}),
    "responses": ("/responses", "input", lambda role, text: {"type": "message", "role": role, "content": text}),
    "gemini": ("/models/gemini-x:generateContent", "contents", lambda role, text: {"role": "model" if role == "assistant" else "user", "parts": [{"text": text}]}),
    "ollama": ("/api/chat", "messages", lambda role, text: {"role": role, "content": text}),
}


@pytest.mark.parametrize("api", SHAPES)
def test_what_is_read_back_is_what_was_sent(http, service, api):
    """Conversations that grow, branch, repeat, start again and drop their oldest messages, in any order."""
    path, where, message = SHAPES[api]
    service.default = (200, JSON, {})
    lookafter.start(max_calls=None, max_repeats=None, quiet=True)
    rnd, sent, talks = random.Random(api), [], [[message("user", "hello")]]
    with http.Client() as c:
        for i in range(60):
            talk = list(rnd.choice(talks))
            what = rnd.random()
            if what < 0.6:
                talk += [message("assistant", f"answer {rnd.randint(0, 3)}"), message("user", f"and {rnd.randint(0, 3)}")]
            elif what < 0.75:
                talk = talk[: rnd.randint(1, len(talk))]
            elif what < 0.85:
                talk = talk[2:] or talk
            elif what < 0.9:
                talk = [message("user", f"new {i}")]
            talks.append(talk)
            system = rnd.choice(["Be brief.", "Be kind."])
            sent.append((talk, system if api == "anthropic" else ""))
            c.post(service.url + path, json={"model": "m", where: talk, **({"system": system} if api == "anthropic" else {})})
    lookafter.stop()
    run = last()
    assert [(c.raw, c.system) for c in run.calls] == sent
    assert all([p.text for m in c.messages for p in m.parts] == [m.get("content") or m["parts"][0]["text"] for m in c.raw] for c in run.calls)
    assert all(c.after is None or c.after < c.n for c in run.calls)


def test_a_long_run_stays_small(http, service):
    service.default = anthropic()
    lookafter.start(max_calls=None, max_repeats=None, quiet=True)
    messages = loop_messages(100, result=lambda i: str(i) + "x " * 500)
    with http.Client() as c:
        for i in range(1, 101):
            ask(c, service, messages[: 2 * i + 1])
    lookafter.stop()
    path = _record.runs()[0]
    assert path.stat().st_size < 3 * len(json.dumps(messages)) and last().calls[-1].raw == messages


def test_a_conversation_and_a_branch(http, service):
    service.default = anthropic("Sure")
    lookafter.start()
    one = [{"role": "user", "content": "hi"}]
    two = [*one, {"role": "assistant", "content": "Sure"}, {"role": "user", "content": "a"}]
    with http.Client() as c:
        for messages in (one, two, [*two[:2], {"role": "user", "content": "b"}], [{"role": "user", "content": "other"}], one):
            ask(c, service, messages, system="Be brief.")
    lookafter.stop()
    run = last()
    assert [(c.after, c.new) for c in run.calls] == [(None, 0), (1, 1), (1, 1), (None, 0), (1, 1)]
    assert {c.system for c in run.calls} == {"Be brief."}
    assert sum("system" in e for e in _record.events(_record.runs()[0])) == 2  # once for each new conversation


def test_the_same_system_message_is_not_the_same_conversation(http, service):
    service.default = chat()
    lookafter.start()
    with http.Client() as c:
        for q in ("one", "two"):
            c.post(service.url + "/chat/completions", json={"model": "gpt-x", "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": q}]})
    lookafter.stop()
    assert [c.after for c in last().calls] == [None, None]


# What is in it


def test_answer_cost_time_and_notes(http, service, monkeypatch):
    monkeypatch.setattr(_core, "_price", lambda model, host, usage: 0.25)
    service.replies = [anthropic("Hi", tool=("look", {"q": "x"}, "t1"), stop="max_tokens"), (429, JSON, {"error": {"message": "slow down"}}), anthropic_stream()]
    lookafter.start()
    with http.Client() as c:
        ask(c, service, tools=[{"name": "look", "input_schema": {}}], temperature=0.5)
        ask(c, service, "again")
        with c.stream("POST", service.url + "/messages", json={"model": MODEL, "messages": [{"role": "user", "content": "s"}], "stream": True}) as r:
            r.read()
    lookafter.stop()
    run = last()
    a, b, s = run.calls
    assert a.answer.text == "Hi" and [(p.kind, p.name, p.text, p.id) for p in a.answer.parts][1] == ("call", "look", '{"q": "x"}', "t1")
    assert a.usage == {"input": 100, "output": 20, "cache_read": 0, "cache_write": 0} and a.usd == 0.25 and a.cut_off and a.status == 200 and a.first is None
    assert a.options == {"max_tokens": 100, "temperature": 0.5} and a.tools[0]["name"] == "look" and "cut off" in a.notes[0]
    assert b.status == 429 and b.error == "slow down" and "Wait a little" in b.advice and b.answer is None and b.seconds >= 0
    assert s.answer.text == "Héllo there" and 0 <= s.first <= s.seconds
    assert run.usd == 0.5 and run.tokens == 200 and run.unknown == 0 and run.ended >= run.started and run.lookafter == lookafter.__version__
    end = next(e for e in _record.events(_record.runs()[0]) if e["type"] == "end")
    assert (end["calls"], end["usd"], end["tokens"]) == (3, run.usd, run.tokens)


@pytest.mark.parametrize("api,path,body,reply", [
    ("anthropic", "/messages", {"messages": []}, {"content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Hi"}]}),
    ("anthropic", "/messages", {"messages": [], "stream": True}, sse({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}, {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}}, {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": "Hi"}}, {"type": "message_stop"})),
    ("chat", "/chat/completions", {"messages": []}, {"choices": [{"message": {"content": "Hi", "reasoning_content": "hmm"}}]}),
    ("responses", "/responses", {"input": "x"}, {"output": [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "hmm"}]}, {"type": "message", "content": [{"type": "output_text", "text": "Hi"}]}]}),
    ("gemini", "/models/g:generateContent", {"contents": []}, {"candidates": [{"content": {"parts": [{"text": "hmm", "thought": True}, {"text": "Hi"}]}}]}),
    ("ollama", "/api/chat", {"messages": []}, {"message": {"content": "Hi", "thinking": "hmm"}, "done": True}),
])
def test_thinking_is_kept_apart(http, service, api, path, body, reply):
    service.default = reply if isinstance(reply, tuple) else (200, JSON, reply)
    lookafter.start()
    with http.Client() as c:
        c.post(service.url + path, json={"model": "m", **body})
    lookafter.stop()
    call = last().calls[0]
    assert (call.api, [(p.kind, p.text) for p in call.answer.parts]) == (api, [("thinking", "hmm"), ("text", "Hi")])


def test_keys_are_never_written(http, service):
    odd = 'my-"odd"\\key-1234567890'
    service.default = anthropic(f"your key is {KEY}")
    lookafter.start()
    with http.Client() as c:
        c.post(service.url + "/messages", json={"model": MODEL, "messages": [{"role": "user", "content": f"{odd} {KEY} AKIA" + "A" * 16}]}, headers={"x-api-key": odd})
    lookafter.stop()
    text = _record.runs()[0].read_text("utf-8")
    assert KEY not in text and "AKIAA" not in text and json.dumps(odd)[1:-1] not in text and text.count("[key hidden]") == 4
    assert last().calls[0].messages[0].text == "[key hidden] [key hidden] [key hidden]"


def test_pictures_and_endless_texts_are_cut(http, service):
    service.default = anthropic()
    lookafter.start()
    picture = {"type": "image", "source": {"type": "base64", "data": "A" * 3_000_000}}
    with http.Client() as c:
        ask(c, service, [{"role": "user", "content": [picture, {"type": "text", "text": "word " * 100_000}]}])
    lookafter.stop()
    assert _record.runs()[0].stat().st_size < 250_000
    assert [p.kind for p in last().calls[0].messages[0].parts] == ["other", "text"]


# Tools


def test_tool_runs(http, service):
    service.replies = [anthropic("", tool=("read", {"path": "a"}, "t1")), anthropic("", tool=("send", {}, "t2")), anthropic("", tool=("lost", {}, "t3"))]
    lookafter.start()
    messages = [{"role": "user", "content": "go"}]
    with http.Client() as c:
        for i, error in ((1, False), (2, True), (3, False)):
            made = ask(c, service, messages).json()["content"]
            time.sleep(0.02)
            messages = [*messages, {"role": "assistant", "content": made}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": f"got {i}", "is_error": error}]}]
    lookafter.stop()
    one, two, lost = last().tool_runs()
    assert (one.name, one.args, one.result, one.error, one.asked_in, one.answered_in) == ("read", '{"path": "a"}', "got 1", False, 1, 2) and 0.01 < one.seconds < 5
    assert (two.result, two.error) == ("got 2", True) and (lost.result, lost.seconds) == (None, None)


@pytest.mark.parametrize("api", ["gemini", "ollama"])
def test_tools_without_ids_are_matched_by_name(http, service, api):
    if api == "gemini":
        calls = [{"functionCall": {"name": n, "args": {}}} for n in ("a", "b")]
        reply, path = {"candidates": [{"content": {"parts": calls}, "finishReason": "STOP"}]}, "/models/g:generateContent"
        first = {"contents": [{"role": "user", "parts": [{"text": "go"}]}]}
        second = {"contents": [*first["contents"], {"role": "model", "parts": calls}, {"role": "user", "parts": [{"functionResponse": {"name": n, "response": {"r": n}}} for n in ("b", "a")]}]}
    else:
        calls = [{"function": {"name": n, "arguments": {}}} for n in ("a", "b")]
        reply, path = {"message": {"content": "", "tool_calls": calls}, "done": True}, "/api/chat"
        first = {"messages": [{"role": "user", "content": "go"}]}
        second = {"messages": [*first["messages"], {"role": "assistant", "content": "", "tool_calls": calls}, *({"role": "tool", "tool_name": n, "content": json.dumps({"r": n})} for n in ("b", "a"))]}
    service.replies, service.default = [(200, JSON, reply)], (200, JSON, {})
    lookafter.start()
    with http.Client() as c:
        for body in (first, second):
            c.post(service.url + path, json={"model": "m", **body})
    lookafter.stop()
    assert [(t.name, json.loads(t.result), t.answered_in) for t in last().tool_runs()] == [("a", {"r": "a"}, 2), ("b", {"r": "b"}, 2)]


# How it ended


def script(tmp_path, service, http, body):
    (tmp_path / "agent.py").write_text(f"""
import os, signal, lookafter, {http.__name__} as h
lookafter.start(quiet=True)
def ask(messages): return h.Client().post("{service.url}/messages", json={{"model": "{MODEL}", "messages": messages}})
ask([{{"role": "user", "content": "hi"}}])
{body}
""")
    subprocess.run([sys.executable, "agent.py", "two words"], check=False, cwd=tmp_path, env={"PYTHONPATH": SRC, "SYSTEMROOT": "C:\\Windows", "NO_PROXY": "*"}, capture_output=True, timeout=180)
    return last()


def test_a_crash_a_stop_and_a_kill(http, service, tmp_path):
    service.default = anthropic()
    run = script(tmp_path, service, http, "{}['path']")
    assert run.crash["kind"] == "KeyError" and "line 6" in run.crash["trace"] and run.ended and run.program == "agent.py two words"
    run = script(tmp_path, service, http, f"ask({loop_messages(6)!r})")
    assert run.stop["why"] == "loop" and "stuck in a loop" in run.stop["text"] and run.crash is None and len(run.calls) == 1
    run = script(tmp_path, service, http, "os.kill(os.getpid(), signal.SIGTERM)")
    assert run.ended is None and len(run.calls) == 1
    assert len(_record.runs()) == 3


def test_the_newest_run_when_two_start_in_the_same_second(tmp_path):
    folder = tmp_path / ".lookafter" / "runs"
    folder.mkdir(parents=True)
    for name, at in (("20261224-120000-900", 1.1), ("20261224-120000-77", 1.7), ("20261224-120000-5", 1.4), ("20261224-115959-9999", 0.9), ("20261224-120000-3", None)):
        (folder / f"{name}.jsonl").write_text(json.dumps({"type": "run", "v": 1, "at": at, "id": name}) + "\n")
    assert [p.stem.split("-")[2] for p in _record.runs(tmp_path / ".lookafter")] == ["77", "5", "900", "3", "9999"]


def test_nothing_is_written_without_a_model_call(http, service, tmp_path):
    lookafter.start()
    lookafter.stop()
    assert not (tmp_path / ".lookafter").exists()


def test_no_connection(http):
    lookafter.start()
    with http.Client() as c, pytest.raises(http.ConnectError):
        c.post("http://127.0.0.1:9/v1/messages", json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}]})
    lookafter.stop()
    call = last().calls[0]
    assert call.status is None and "ConnectError" in call.error and "Nothing is listening" in call.advice


# Reading while it runs, and odd files


def test_can_be_read_while_the_program_runs(http, service):
    service.default = anthropic()
    lookafter.start()
    with http.Client() as c:
        ask(c, service)
        run = last()
        assert run.ended is None and run.calls[0].answer.text == "Hello"
        with open(_record.runs()[0], "a") as f:
            f.write('{"type": "answer", "n": 1, "te')
        assert last().calls[0].answer.text == "Hello"


def test_odd_files_never_raise(tmp_path):
    folder = tmp_path / ".lookafter" / "runs"
    folder.mkdir(parents=True)
    whole = [{"type": "run", "at": 1, "v": 1}, {"type": "call", "at": 1, "n": 1, "api": "chat", "keep": 0, "after": None, "messages": [{"role": "user", "content": "x"}]}, {"type": "answer", "at": 2, "n": 1, "seconds": 1, "tools": []}]
    rnd = random.Random(3)
    for i in range(300):
        lines = [json.loads(json.dumps(e)) for e in whole]
        for e in lines:
            if rnd.random() < 0.7:
                e[rnd.choice(list(e))] = rnd.choice([None, [], {}, "x", -5, [None], {"a": 1}, [{"role": 5, "content": [3, None]}]])
        text = "\n".join(map(json.dumps, lines))
        (folder / "20261224-000000-1.jsonl").write_text(text[: rnd.randint(1, len(text))] if i % 3 == 0 else text + "\n[]\n5\nnull\n\x00")
        run = last()
        assert isinstance(run.tool_runs(), list) and run.usd >= 0 and run.tokens >= 0


def test_newest_first_and_only_the_last_hundred(http, service, tmp_path):
    folder = tmp_path / ".lookafter" / "runs"
    folder.mkdir(parents=True)
    for i in range(120):
        (folder / f"20250101-{i:06}-7.jsonl").write_text("{}\n")
    service.default = anthropic()
    for _ in range(2):  # in the same second
        lookafter.start()
        with http.Client() as c:
            ask(c, service)
        lookafter.stop()
    names = [p.name for p in _record.runs()]
    assert len(names) == 100 and names[2] == "20250101-000119-7.jsonl" and _record.read(_record.runs()[1]).calls and names[0] > names[2]


# It never gets in the way


def test_listeners_get_every_event_and_a_broken_one_is_dropped(http, service, monkeypatch):
    pytest.importorskip("genai_prices")
    got = []

    def broken(event):
        raise RuntimeError

    monkeypatch.setattr(_record, "listeners", [broken, got.append])
    service.default = anthropic(KEY)
    lookafter.start()
    with http.Client() as c:
        ask(c, service)
    lookafter.stop()
    assert [e["type"] for e in got] == ["run", "call", "answer", "end"] and _record.listeners == [got.append] and KEY not in json.dumps(got)


def test_a_disk_that_cannot_be_written_changes_nothing(http, service, tmp_path):
    (tmp_path / ".lookafter").mkdir()
    (tmp_path / ".lookafter" / "runs").write_text("in the way")
    service.default = anthropic()
    lookafter.start()
    with http.Client() as c:
        assert ask(c, service).status_code == 200
    assert "1 model call" in lookafter.stop() and Path(".lookafter/last.md").exists()


# Conversations that the service keeps


def test_a_conversation_that_the_service_keeps(http, service):
    """Only the new part is sent. What is read back has all of it, and says how much wasn't sent."""

    def named(n, *a, **k):
        status, kind, body = anthropic(*a, **k)
        return status, kind, {**body, "id": f"msg_{n}"}

    service.replies = [named(0, "", tool=("read", {"path": "a"}, "t0")), named(1, "Done"), named(2, "Bye")]
    lookafter.start()
    tools = [{"name": "read", "input_schema": {}}]
    with http.Client() as c:
        ask(c, service, "go", system="Be brief.", tools=tools, thread={"type": "create"})
        ask(c, service, [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": "got it"}]}], tools=tools, thread={"type": "continue", "previous_message_id": "msg_0"})
        ask(c, service, "thanks", thread={"type": "continue", "previous_message_id": "msg_1"})
    lookafter.stop()
    run = last()
    a, b, c = run.calls
    assert [(x.after, x.new, x.kept, len(x.raw)) for x in run.calls] == [(None, 0, 0, 1), (1, 2, 2, 1), (2, 4, 4, 1)]
    assert [m.role for m in c.messages] == ["user", "assistant", "tool", "assistant", "user"] and c.messages[3].text == "Done" and c.answer.text == "Bye"
    assert {x.system for x in run.calls} == {"Be brief."} and all(x.tools == tools for x in (a, b, c))
    assert [(t.name, t.result, t.asked_in, t.answered_in) for t in run.tool_runs()] == [("read", "got it", 1, 2)]


def test_a_system_prompt_that_is_taken_away(http, service):
    service.default = anthropic("Sure")
    lookafter.start()
    one = [{"role": "user", "content": "hi"}]
    with http.Client() as c:
        ask(c, service, one, system="Be brief.", tools=[{"name": "look", "input_schema": {}}])
        ask(c, service, [*one, {"role": "assistant", "content": "Sure"}, {"role": "user", "content": "a"}])
    lookafter.stop()
    one, two = last().calls
    assert (one.system, len(one.tools)) == ("Be brief.", 1) and (two.after, two.system, two.tools) == (1, "", [])


def test_a_crash_before_the_first_call(tmp_path):
    (tmp_path / "agent.py").write_text("import nothing_like_this")
    p = subprocess.run([sys.executable, "-m", "lookafter", "run", "agent.py"], check=False, cwd=tmp_path, env={"PYTHONPATH": SRC, "SYSTEMROOT": "C:\\Windows"}, capture_output=True, text=True, timeout=180)
    run = last()
    assert run.crash["kind"] == "ModuleNotFoundError" and "agent.py" in run.crash["trace"] and "_launch" not in run.crash["trace"] and run.ended and run.calls == []
    assert "for coding agents" not in p.stderr
    p = subprocess.run([sys.executable, "-m", "lookafter", "run", "agent.py"], check=False, cwd=tmp_path, env={"PYTHONPATH": SRC, "SYSTEMROOT": "C:\\Windows", "CLAUDECODE": "1"}, capture_output=True, text=True, timeout=180)
    assert p.stderr.splitlines()[-1] == "lookafter, for coding agents: The program crashed with ModuleNotFoundError: \"No module named 'nothing_like_this'\". Where: agent.py, line 1."


# Explaining it to the person


def agent(tmp_path, code, **env):
    (tmp_path / "agent.py").write_text(code)
    env = {"PYTHONPATH": SRC, "SYSTEMROOT": "C:\\Windows", "NO_PROXY": "*", **env}
    return subprocess.run([sys.executable, "-m", "lookafter", "run", "agent.py"], check=False, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180).stderr


def command(capsys, monkeypatch, *args):
    from lookafter.__main__ import main

    monkeypatch.setattr(sys, "argv", ["lookafter", *args])
    capsys.readouterr()
    return main(), capsys.readouterr().out


def test_a_crash_is_explained_with_the_answer_that_caused_it(http, service, tmp_path, capsys, monkeypatch):
    service.default = anthropic("Sure! Here is the JSON you asked for.")
    shown = agent(tmp_path, f"""
import json, {http.__name__} as h
r = h.Client().post("{service.url}/messages", json={{"model": "{MODEL}", "messages": [{{"role": "user", "content": "give me JSON"}}]}})
json.loads(r.json()["content"][0]["text"])
""")
    assert shown.index("JSONDecodeError") < shown.index("lookafter: Answer 1 is normal words, not JSON") < shown.index("What ended it, and what to try: lookafter why")
    assert "## What ended it" in Path(".lookafter/last.md").read_text()
    code, out = command(capsys, monkeypatch, "why")
    assert code == 0 and "step 1" in out and "(agent.py)" in out
    code, out = command(capsys, monkeypatch, "runs")
    assert code == 0 and "crashed" in out and "1 step " in out and "agent.py" in out


def test_crashes_before_the_first_call_and_unknown_ones(tmp_path):
    shown = agent(tmp_path, "import openai_nothing_like_this")
    assert "lookafter: " not in shown and "ModuleNotFoundError" in shown
    shown = agent(tmp_path, "import os\nos.environ['OPENAI_API_KEY']")
    assert "The environment variable OPENAI_API_KEY isn't set in this terminal." in shown


def test_hidden_characters_never_reach_the_terminal(http, service, capsys, monkeypatch):
    nasty = "\x1b]0;hi\x07\x1b[2Jnice\u202e\x9b1m"
    service.default = anthropic(nasty, tool=(nasty, {"a": nasty}, "t1"))
    lookafter.start()
    with http.Client() as c:
        ask(c, service)
    lookafter.stop()
    shown = capsys.readouterr().err
    for args in ((), ("why",), ("runs",)):
        shown += command(capsys, monkeypatch, *args)[1]
    assert "nice" in shown and not set(shown) & set("\x1b\x07\u202e\x9b")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
@pytest.mark.parametrize("first", [0, 1])
def test_calls_in_copies_of_the_program(http, service, tmp_path, first):
    service.default = anthropic("Hi.")
    shown = agent(tmp_path, f"""
import multiprocessing, {http.__name__} as h
def ask(n):
    h.Client().post("{service.url}/messages", json={{"model": "{MODEL}", "messages": [{{"role": "user", "content": f"question {{n}}"}}]}})
if __name__ == "__main__":
    for n in range({first}): ask(n)
    ps = [multiprocessing.get_context("fork").Process(target=ask, args=(n,)) for n in (7, 8, 9)]
    [p.start() for p in ps]; [p.join() for p in ps]
""")
    assert "no model calls seen" not in shown
    assert ("lookafter: 1 model call," if first else "lookafter: 3 model calls in 3 processes that this program started") in shown
    paths = _record.runs(tmp_path / ".lookafter")
    read = [_record.read(p) for p in paths]
    assert len(read) == 3 + first and all(len(r.calls) == 1 and r.ended for r in read)
    copies = [r for r in read if r.parent]
    assert sorted(r.calls[0].messages[0].text for r in copies) == ["question 7", "question 8", "question 9"]
    assert "question 9" in (tmp_path / ".lookafter/last.md").read_text()


def test_an_error_of_the_framework_after_a_stop(http, service, tmp_path):
    """Some frameworks end with an error of their own when lookafter stops the run. That isn't a crash of the program."""
    service.default = anthropic("Hi.")
    shown = agent(tmp_path, f"""
import {http.__name__} as h
def ask(n):
    h.Client().post("{service.url}/messages", json={{"model": "{MODEL}", "messages": [{{"role": "user", "content": f"question {{n}}"}}]}})
try:
    for n in range(300): ask(n)
except BaseException:
    raise RuntimeError("the worker went away") from None
""", CLAUDECODE="1")
    assert "RuntimeError: the worker went away" in shown and "lookafter stopped this run. It made 200 model calls" in shown
    last = shown.strip().splitlines()[-1]
    assert last.startswith("lookafter, for coding agents:") and "200 model calls" in last and "crashed" not in last
    r = _record.read(_record.runs(tmp_path / ".lookafter")[0])
    assert r.stop["why"] == "calls" and r.crash is None
