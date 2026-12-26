"""A model that is stuck can write thousands of brackets, and a tool can read them somewhere. No call breaks on that, and each one counts."""

import json
from types import SimpleNamespace

import pytest
from test_lookafter import JSON, SSE, anthropic

import lookafter
from lookafter import _core, _wire

SHAPES = {"list": lambda n: "[" * n, "dict": lambda n: '{"a":' * n, "closed": lambda n: "[" * n + "]" * n, "closed dict": lambda n: '{"a":' * n + "1" + "}" * n}
MODEL = {"model": "claude-haiku-4-5"}


def chat(args):
    call = {"id": "c1", "type": "function", "function": {"name": "look", "arguments": args}}
    return 200, JSON, {"model": "gpt-5", "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 5, "completion_tokens": 5}}


@pytest.mark.parametrize("depth", [100, 330, 500, 900, 990, 5_000, 100_000])
@pytest.mark.parametrize("shape", SHAPES)
def test_every_call_gets_its_answer_and_counts(service, tmp_path, monkeypatch, shape, depth):
    http = pytest.importorskip("httpx2")
    monkeypatch.chdir(tmp_path)
    deep = SHAPES[shape](depth)
    result = [{"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "look", "input": {}}]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": deep}]}]
    asked = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "look", "arguments": deep}}]},
        {"role": "tool", "tool_call_id": "t1", "content": deep},
    ]
    tools = [{"type": "function", "function": {"name": "look", "parameters": {"type": "object", "properties": {}, "required": ["q"]}}}]
    calls = [
        ("/messages", {"messages": [{"role": "user", "content": deep}]}, anthropic(deep)),
        ("/messages", {"messages": [{"role": "user", "content": "hi"}, *result]}, anthropic("ok")),
        ("/chat/completions", {"messages": [{"role": "user", "content": "hi"}, *asked], "tools": tools}, chat(deep)),
        ("/messages", {"messages": [{"role": "user", "content": "a"}]}, (400, JSON, deep.encode())),
        ("/messages", {"messages": [{"role": "user", "content": "b"}]}, (200, JSON, deep.encode())),
        ("/messages", {"messages": [{"role": "user", "content": "c"}]}, (200, SSE, f"data: {deep}\n\n".encode())),
    ]
    if shape.startswith("closed") and depth < 600:  # as real JSON, and not as text
        inner = f'{{"type": "tool_use", "id": "t1", "name": "look", "input": {{"q": {deep}}}}}'
        text = f'{{"model": "claude-haiku-4-5", "messages": [{{"role": "user", "content": "hi"}}, {{"role": "assistant", "content": [{inner}]}}, {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "t1", "content": "x"}}]}}]}}'
        calls.append(("/messages", text, (200, JSON, f'{{"type": "message", "model": "claude-haiku-4-5", "content": [{inner}], "usage": {{"input_tokens": 5, "output_tokens": 5}}}}'.encode())))
    lookafter.start(max_calls=len(calls))
    with http.Client() as c:
        for n, (path, body, reply) in enumerate(calls, 1):
            service.replies = [reply]
            r = c.post(service.url + path, content=body if isinstance(body, str) else json.dumps(MODEL | body), headers={"content-type": JSON})
            assert (r.status_code, r.content) == (reply[0], reply[2] if isinstance(reply[2], bytes) else json.dumps(reply[2]).encode())
            assert _core.current.calls == n
        with pytest.raises(lookafter.Stopped):
            c.post(service.url + "/messages", json=MODEL | {"messages": [{"role": "user", "content": "hi"}]})
    assert lookafter.stop()


def test_a_request_or_an_answer_that_lookafter_cannot_read(service, tmp_path, monkeypatch, capsys):
    """Whatever goes wrong in lookafter itself, the program gets its answer, and the limit still works."""
    http = pytest.importorskip("httpx2")
    monkeypatch.chdir(tmp_path)

    def broken(*a, **k):
        raise RuntimeError("a mistake in lookafter")

    service.default = anthropic("fine")
    lookafter.start(max_calls=2)
    monkeypatch.setattr(_wire, "read_history", broken)
    monkeypatch.setattr(_wire, "read_reply", broken)
    body = MODEL | {"messages": [{"role": "user", "content": "hi"}]}
    with http.Client() as c:
        for _ in range(2):
            assert c.post(service.url + "/messages", json=body).json()["content"][0]["text"] == "fine"
        with pytest.raises(lookafter.Stopped):
            c.post(service.url + "/messages", json=body)
    assert "cost unknown for 2 of them" in lookafter.stop()
    assert "couldn't read one of the answers" in capsys.readouterr().err
    assert service.paid == 2


@pytest.mark.parametrize("content", [b"[" * 100_000, b"not JSON", b"[]", b"5", b'{"text": "a chat program of another kind"}'])
def test_what_is_no_model_call_still_does_not_count(tmp_path, monkeypatch, content):
    monkeypatch.chdir(tmp_path)
    lookafter.start()
    url = SimpleNamespace(path="/v1/messages", netloc=b"elsewhere", params={})
    assert _core.current.open(SimpleNamespace(method="POST", url=url, headers={}, content=content)) is None
    assert _core.current.calls == 0
