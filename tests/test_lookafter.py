import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import lookafter
from lookafter import _core, _explain, _wire

SRC = str(Path(__file__).parents[1] / "src")
KEY = "sk-test-abcdefghijklmnop1234567890"
JSON = "application/json"
SSE = "text/event-stream; charset=utf-8"


@pytest.fixture(params=["httpx2", "httpx"])
def http(request):
    return pytest.importorskip(request.param)


def anthropic(text="Hello", tool=None, usage=(100, 20), stop="end_turn"):
    content = [{"type": "text", "text": text}] if text else []
    if tool:
        content.append({"type": "tool_use", "id": tool[2], "name": tool[0], "input": tool[1]})
    return 200, JSON, {"type": "message", "model": "claude-haiku-4-5", "content": content, "stop_reason": stop, "usage": {"input_tokens": usage[0], "output_tokens": usage[1]}}


def sse(*events, done=False, names=True):
    out = "".join((f"event: {e['type']}\n" if names and "type" in e else "") + f"data: {json.dumps(e)}\n\n" for e in events)
    return 200, SSE, (out + ("data: [DONE]\n\n" if done else "")).encode()


def anthropic_stream():
    return sse(
        {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "content": [], "model": "claude-haiku-4-5", "usage": {"input_tokens": 50, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Héllo "}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "there"}},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t1", "name": "look", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"q": '}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '"x"}'}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 30}},
        {"type": "message_stop"},
    )


def ask(client, service, messages="hi", **extra):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    return client.post(service.url + "/messages", json={"model": "claude-haiku-4-5", "max_tokens": 100, "messages": messages, **extra}, headers={"x-api-key": KEY})


def loop_messages(times, result="Error: no such file", args=None):
    out = [{"role": "user", "content": "read it"}]
    for i in range(times):
        out.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "read_file", "input": args(i) if args else {"path": "a.txt"}}]})
        out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": result(i) if callable(result) else result}]})
    return out


def story():
    return Path(".lookafter/last.md").read_text("utf-8")


# 1. Answers arrive unchanged


def test_plain_call(http, service, capsys):
    service.replies = [anthropic("Hi there")]
    lookafter.start()
    with http.Client() as c:
        r = ask(c, service)
    assert r.json()["content"][0]["text"] == "Hi there"
    err = capsys.readouterr().err
    assert "step 1  claude-haiku-4-5" in err and "120 tokens" in err and "says: Hi there" in err
    assert "Asked: hi" in story() and "Said: Hi there" in story()


def test_stream_unchanged(http, service, capsys):
    service.replies = [anthropic_stream()] * 2
    with http.Client() as c:
        with c.stream("POST", service.url + "/messages", json={"messages": [], "stream": True}) as r:
            plain = b"".join(r.iter_bytes())
        lookafter.start()
        with c.stream("POST", service.url + "/messages", json={"messages": [], "stream": True}) as r:
            assert b"".join(r.iter_bytes()) == plain
    err = capsys.readouterr().err
    assert "80 tokens" in err and "says: Héllo there" in err and '-> look({"q": "x"})' in err


def test_async_and_async_stream(http, service, capsys):
    service.replies = [anthropic("One"), anthropic_stream()]

    async def main():
        async with http.AsyncClient() as c:
            r = await ask(c, service)
            assert r.json()["content"][0]["text"] == "One"
            async with c.stream("POST", service.url + "/messages", json={"messages": [], "stream": True}) as r:
                return [line async for line in r.aiter_lines()]

    lookafter.start()
    lines = asyncio.run(main())
    assert lines[0] == "event: message_start"
    assert "says: Héllo there" in capsys.readouterr().err


def test_other_traffic_and_stop_leave_no_trace(http, service):
    before = http.Client.send
    service.default = (200, JSON, {"ok": True})
    lookafter.start()
    with http.Client() as c:
        assert c.post(service.url + "/orders", json={"a": 1}).json() == {"ok": True}
        assert c.post(service.url + "/messages", content=b"not json").json() == {"ok": True}
    assert not Path(".lookafter").exists()
    lookafter.stop()
    assert http.Client.send is before


def test_off_switch(http, service, monkeypatch):
    monkeypatch.setenv("LOOKAFTER", "off")
    before = http.Client.send
    lookafter.start()
    assert http.Client.send is before


@pytest.mark.parametrize("path,reply,words", [
    ("/chat/completions", (200, JSON, {"model": "m", "choices": [{"message": {"content": None, "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": '{"x":1}'}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}), ['-> f({"x": 1})', "10 tokens"]),
    ("/chat/completions", sse({"model": "m", "choices": [{"delta": {"content": "Yo "}}]}, {"choices": [{"delta": {"content": "man"}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}]}, {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}, done=True), ["says: Yo man", "7 tokens"]),
    ("/chat/completions", sse({"model": "m", "choices": [{"delta": {"content": "Yo"}, "finish_reason": "stop"}]}, done=True), ["tokens not reported", "include_usage"]),
    ("/responses", (200, JSON, {"model": "m", "output": [{"type": "function_call", "name": "g", "arguments": "{}", "call_id": "c"}, {"type": "message", "content": [{"type": "output_text", "text": "Done"}]}], "usage": {"input_tokens": 4, "output_tokens": 4}}), ["-> g({})", "says: Done", "8 tokens"]),
    ("/responses", sse({"type": "response.output_text.delta", "delta": "x"}, {"type": "response.completed", "response": {"model": "m", "output": [{"type": "message", "content": [{"type": "output_text", "text": "xyz"}]}], "usage": {"input_tokens": 1, "output_tokens": 1}}}), ["says: xyz"]),
    ("/models/gem-1:generateContent", (200, JSON, {"modelVersion": "gem-1", "candidates": [{"content": {"parts": [{"text": "Hey"}, {"functionCall": {"name": "h", "args": {"b": 2}}}]}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 3}}), ["says: Hey", '-> h({"b": 2})', "9 tokens"]),
])
def test_other_formats(http, service, capsys, path, reply, words):
    service.replies = [reply]
    lookafter.start()
    with http.Client() as c:
        c.post(service.url + path, json={"model": "m", "messages": [], "input": "q", "contents": []}).raise_for_status()
    err = capsys.readouterr().err
    assert not [w for w in words if w not in err], err


# 2. Loops


def test_loop_is_stopped_before_the_next_paid_call(http, service, capsys):
    service.default = anthropic()
    lookafter.start()
    with http.Client() as c:
        for n in range(6):
            ask(c, service, loop_messages(n))
        assert capsys.readouterr().err.count("times in a row") == 1
        with pytest.raises(lookafter.Stopped, match=r"read_file\(.*6 times in a row"):
            try:
                ask(c, service, loop_messages(6))
            except Exception:
                pytest.fail("an agent's own 'except Exception' must not swallow the stop")
    assert service.paid == 6


def test_progress_is_not_a_loop(http, service):
    service.default = anthropic()
    lookafter.start()
    with http.Client() as c:
        ask(c, service, loop_messages(20, result=lambda i: f"{i}% done"))
        ask(c, service, loop_messages(20, args=lambda i: {"path": f"{i}.txt"}))
        for _ in range(20):
            ask(c, service, loop_messages(1))  # the same start in 20 separate conversations


def test_two_step_loop():
    _, turns = _wire.read_history("anthropic", {"messages": loop_messages(12, args=lambda i: {"path": "ab"[i % 2]})})
    assert _wire.repeats(turns) == (6, 2)


def test_loops_in_other_formats():
    chat = [{"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": '{"a":1, "b":2}'}}]}, {"role": "tool", "tool_call_id": "1", "content": "no"}]
    other = [{"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": '{"b":2,"a":1}'}}]}, chat[1]]
    assert _wire.repeats(_wire.read_history("chat", {"messages": (chat + other) * 3})[1])[0] == 6
    resp = [{"type": "function_call", "name": "f", "arguments": "{}", "call_id": "1"}, {"type": "function_call_output", "call_id": "1", "output": "no"}]
    assert _wire.repeats(_wire.read_history("responses", {"input": resp * 5})[1])[0] == 5
    gem = [{"role": "model", "parts": [{"functionCall": {"name": "f", "args": {}}}]}, {"role": "user", "parts": [{"functionResponse": {"name": "f", "response": {"r": 1}}}]}]
    assert _wire.repeats(_wire.read_history("gemini", {"contents": gem * 4})[1])[0] == 4


# 3. Limits


def test_call_limit(http, service):
    service.default = anthropic()
    lookafter.start(max_calls=3)
    with http.Client() as c:
        for i in range(3):
            ask(c, service, str(i))
        with pytest.raises(lookafter.Stopped, match="made 3 model calls"):
            ask(c, service, "x")
    assert service.paid == 3


def test_money_limit(http, service, monkeypatch):
    monkeypatch.setattr(_core, "_price", lambda model, host, usage: 0.4)
    service.default = anthropic()
    lookafter.start(max_usd=1)
    with http.Client() as c:
        for i in range(3):
            ask(c, service, str(i))
        with pytest.raises(lookafter.Stopped, match=r"about \$1\.20"):
            ask(c, service, "x")
    assert service.paid == 3


def test_unknown_price_is_never_shown_as_zero(http, service, capsys, monkeypatch):
    monkeypatch.setattr(_core, "_price", lambda model, host, usage: None)
    service.default = anthropic()
    lookafter.start()
    with http.Client() as c:
        ask(c, service)
    out = capsys.readouterr().err + lookafter.stop()
    assert "cost unknown" in out and "can't count this call" in out and "$0.0" not in out


# 4. Replay


@pytest.mark.parametrize("reply", [anthropic("Same"), anthropic_stream()], ids=["plain", "stream"])
def test_replay_makes_no_calls(http, service, capsys, reply):
    busy = (529, JSON, {"error": {"message": "Overloaded"}})
    service.replies = [busy, reply, anthropic("Second")]
    seen = []
    for run in range(2):
        lookafter.start(replay=True)
        with http.Client() as c:
            for _ in range(3 if run == 0 else 2):
                r = ask(c, service, stream=reply[1] == SSE)
                if r.status_code == 200:
                    seen.append(r.text)
        lookafter.stop()
    assert service.paid == 3
    assert seen[:2] == seen[2:] and seen[0] != seen[1]
    assert "2 replayed for free" in capsys.readouterr().err


def test_half_read_stream_is_not_saved(http, service):
    service.replies = [anthropic_stream()]
    lookafter.start(replay=True)
    with http.Client() as c, c.stream("POST", service.url + "/messages", json={"messages": []}) as r:
        next(r.iter_raw(10))
    assert not list(Path(".lookafter").glob("replay/*.json"))


def test_damaged_saved_answer_is_ignored(http, service):
    service.replies = [anthropic("A"), anthropic("B")]
    for expected in "AB":
        lookafter.start(replay=True)
        with http.Client() as c:
            assert ask(c, service).json()["content"][0]["text"] == expected
        lookafter.stop()
        for f in Path(".lookafter/replay").glob("*.json"):
            f.write_text("{oops")


# 5. Errors in plain words


@pytest.mark.parametrize("status,message,words", [
    (401, "invalid x-api-key", "The API key was refused"),
    (400, "Your credit balance is too low to access the Anthropic API", "no credit left"),
    (429, "You exceeded your current quota, please check your plan and billing details", "no credit left"),
    (429, "Rate limit reached", "Too many requests"),
    (400, "messages.2: `tool_use` ids were found without `tool_result` blocks immediately after: t1", "Every tool call must be answered"),
    (400, "An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'", "Every tool call must be answered"),
    (400, "prompt is too long: 214000 tokens > 200000 maximum", "too long for this model"),
    (400, "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.", "wants max_completion_tokens"),
    (529, "Overloaded", "overloaded"),
])
def test_errors_are_explained(status, message, words):
    assert words in _explain.explain(status, json.dumps({"error": {"message": message}}), "api.anthropic.com")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_retired_model_lists_ones_that_work(http, service, capsys, asynchronous):
    service.replies = [(404, JSON, {"error": {"type": "not_found_error", "message": "model: claude-haiku-4-5"}})]
    lookafter.start()
    if asynchronous:

        async def main():
            async with http.AsyncClient() as c:
                return await ask(c, service)

        r = asyncio.run(main())
    else:
        with http.Client() as c:
            r = ask(c, service)
    assert r.status_code == 404 and "not_found_error" in r.text
    assert "Your key can use: new-model, old-model." in capsys.readouterr().err


def test_no_local_server(http, capsys):
    lookafter.start()
    with http.Client() as c, pytest.raises(http.ConnectError):
        c.post("http://127.0.0.1:9/v1/chat/completions", json={"messages": []})
    assert "Nothing is listening" in capsys.readouterr().err


def test_cut_off_answer(http, service, capsys):
    service.replies = [anthropic("Once upon a", stop="max_tokens")]
    lookafter.start()
    with http.Client() as c:
        ask(c, service)
    assert "cut off" in capsys.readouterr().err


# 6. Keys


def test_keys_never_reach_the_disk_or_screen(http, service, capsys):
    odd = "my-private-key-value"
    service.replies = [anthropic(f"your key is {KEY}"), (401, JSON, {"error": {"message": f"bad key {odd}"}}), anthropic("fine")]
    lookafter.start(replay=True)
    with http.Client() as c:
        ask(c, service, f"my key is {KEY}")
        c.post(service.url + f"/messages?key={odd}", json={"messages": [{"role": "user", "content": odd}]}, headers={"authorization": f"Bearer {odd}"})
        ask(c, service, "ok")
    lookafter.stop()
    files = [f for f in Path(".lookafter").rglob("*") if f.is_file()]
    everything = "".join(f.read_text("utf-8") for f in files) + capsys.readouterr().err
    assert KEY not in everything and odd not in everything
    assert Path(".lookafter/.gitignore").read_text() == "*\n"


# Whole programs


def run_script(tmp_path, code, *args):
    (tmp_path / "agent.py").write_text(code)
    env = {**os.environ, "PYTHONPATH": SRC, "NO_PROXY": "*"}
    return subprocess.run([sys.executable, "agent.py", *args], check=False, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180)


def test_stop_reads_well_in_a_real_program(http, service, tmp_path):
    service.default = anthropic("", tool=("read_file", {"path": "a.txt"}, "t"))
    p = run_script(tmp_path, f"""
import lookafter
lookafter.start()
import {http.__name__} as h
c = h.Client()
messages = [{{"role": "user", "content": "read a.txt"}}]
while True:
    try:
        r = c.post("{service.url}/messages", json={{"messages": messages}}).json()
    except Exception:
        continue
    messages.append({{"role": "assistant", "content": r["content"]}})
    messages.append({{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "t", "content": "Error: not found"}}]}})
""")
    assert p.returncode == 1 and "Traceback" not in p.stderr
    assert "It's stuck in a loop" in p.stderr and "agent.py, line 9" in p.stderr and "lookafter: 6 model calls" in p.stderr
    assert service.paid == 6
    shown = subprocess.run([sys.executable, "-m", "lookafter"], check=False, cwd=tmp_path, env={**os.environ, "PYTHONPATH": SRC}, capture_output=True, text=True, timeout=180)
    assert "**Stopped:**" in shown.stdout and "Result of read_file: Error: not found" in shown.stdout


def test_ordinary_crash_keeps_its_traceback(tmp_path):
    p = run_script(tmp_path, "import lookafter\nlookafter.start()\nraise ValueError('mine')")
    assert "Traceback" in p.stderr and "ValueError: mine" in p.stderr


def test_unwritable_folder_does_not_break_the_program(http, service, capsys):
    Path("blocked").write_text("a file, not a folder")
    service.default = anthropic("Still here")
    lookafter.start(folder="blocked", replay=True)
    with http.Client() as c:
        assert ask(c, service).status_code == 200
    assert "can't write the run log" in capsys.readouterr().err


@pytest.mark.parametrize("body", [{"messages": [], "tools": [{"name": 3, "input_schema": {"required": [None]}}, {"name": [], "input_schema": 1}, 4]}, {"messages": 3, "tools": "x", "tool_choice": [1]}, {"messages": None}, {"messages": [None, 3, {"role": "user"}]}, {"messages": [{"role": "assistant", "content": [{"type": "tool_use"}]}]}])
@pytest.mark.parametrize("reply", [(200, JSON, []), (200, JSON, {"content": 3}), (200, SSE, b"data: {broken\n\ndata: 4\n\n"), (200, JSON, b"")])
def test_odd_data_never_breaks_the_program(http, service, body, reply):
    service.default = reply
    lookafter.start()
    with http.Client() as c:
        assert c.post(service.url + "/messages", json=body).status_code == 200


def test_version_is_the_same_everywhere():
    import tomllib

    root = Path(__file__).parents[1]
    assert tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]["version"] == lookafter.__version__
    assert f"## {lookafter.__version__} (" in (root / "CHANGELOG.md").read_text("utf-8")
