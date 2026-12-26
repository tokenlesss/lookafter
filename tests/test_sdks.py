"""The real Anthropic and OpenAI packages and the real price list, against the stand-in service."""

import asyncio
import json
from pathlib import Path

import pytest
from test_lookafter import JSON, KEY, anthropic, anthropic_stream, run_script, sse

import lookafter
from lookafter import _core

USAGE = {"input": 1000, "output": 100, "cache_read": 0, "cache_write": 0}


@pytest.fixture
def claude(service):
    sdk = pytest.importorskip("anthropic")
    return lambda cls="Anthropic", **kw: getattr(sdk, cls)(api_key=KEY, base_url=service.url.removesuffix("/v1"), **kw)


@pytest.fixture
def gpt(service):
    sdk = pytest.importorskip("openai")
    return lambda cls="OpenAI", **kw: getattr(sdk, cls)(api_key=KEY, base_url=service.url, **kw)


ASK = {"model": "claude-haiku-4-5", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}
TOOL_REPLY = anthropic("", tool=("read_file", {"path": "a.txt"}, "t"), stop="tool_use")


def full(reply):
    status, kind, body = reply
    return status, kind, {"id": "m", "role": "assistant", "stop_sequence": None, **body}


def chat(text="Hey", calls=None):
    return 200, JSON, {"id": "c", "object": "chat.completion", "created": 1, "model": "gpt-5-mini", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text, "tool_calls": calls}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}}


def test_anthropic_call_and_cost(service, claude, capsys):
    service.replies = [full(anthropic("Hi", usage=(1000, 100)))]
    client = claude()  # made before start(), as beginners will do
    lookafter.start()
    assert client.messages.create(**ASK).content[0].text == "Hi"
    assert "1,100 tokens, $0.0015" in capsys.readouterr().err


def test_anthropic_stream_helper(service, claude, capsys):
    service.replies = [anthropic_stream()] * 2
    lookafter.start(replay=True)
    texts = []
    for _ in range(2):
        with claude().messages.stream(**ASK) as s:
            texts.append("".join(s.text_stream))
            message = s.get_final_message()
        assert message.content[1].input == {"q": "x"}
        lookafter.stop()
        lookafter.start(replay=True)
    assert texts == ["Héllo there"] * 2 and service.paid == 1
    assert '-> look({"q": "x"})' in capsys.readouterr().err


def test_anthropic_async(service, claude, capsys):
    service.replies = [full(anthropic("Hi")), anthropic_stream()]

    async def main():
        async with claude("AsyncAnthropic") as c:
            one = await c.messages.create(**ASK)
            two = [e.type async for e in await c.messages.create(**ASK, stream=True)]
            return one.content[0].text, two[-1]

    lookafter.start()
    assert asyncio.run(main()) == ("Hi", "message_stop")
    assert "says: Héllo there" in capsys.readouterr().err


def test_sdk_retry_keeps_its_place_in_replay(service, claude):
    busy = (529, JSON, {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    service.replies = [busy, full(anthropic("After a retry"))]
    for _ in range(2):
        lookafter.start(replay=True)
        assert claude(max_retries=2).messages.create(**ASK).content[0].text == "After a retry"
        lookafter.stop()
    assert service.paid == 2


def test_stop_gets_through_the_sdk_without_a_retry(service, claude):
    service.default = full(TOOL_REPLY)
    lookafter.start(max_repeats=4)
    messages = [{"role": "user", "content": "read a.txt"}]
    c = claude(max_retries=5)
    with pytest.raises(lookafter.Stopped, match="4 times in a row"):
        while True:
            r = c.messages.create(**{**ASK, "messages": messages})
            messages += [{"role": "assistant", "content": r.content}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "Error"}]}]
    assert service.paid == 4


def test_retired_model_error_still_reaches_the_program(service, claude, capsys):
    import anthropic as sdk

    service.replies = [(404, JSON, {"type": "error", "error": {"type": "not_found_error", "message": "model: claude-haiku-4-5"}})]
    lookafter.start()
    with pytest.raises(sdk.NotFoundError, match="not_found_error"):
        claude().messages.create(**ASK)
    assert "Your key can use: new-model, old-model." in capsys.readouterr().err
    assert [m for m, _, _ in service.requests] == ["POST", "GET"]


def test_openai_chat_stream_and_responses(service, gpt, capsys):
    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "gpt-5-mini"}
    done = {"id": "r", "object": "response", "created_at": 1, "model": "gpt-5-mini", "status": "completed", "output": [{"id": "o", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "Third", "annotations": []}]}], "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "usage": {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100, "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}}
    service.replies = [chat("First"), sse({**chunk, "choices": [{"index": 0, "delta": {"content": "Second"}, "finish_reason": "stop"}]}, {**chunk, "choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}}, done=True), (200, JSON, done)]
    lookafter.start()
    c, q = gpt(), {"model": "gpt-5-mini", "messages": [{"role": "user", "content": "hi"}]}
    assert c.chat.completions.create(**q).choices[0].message.content == "First"
    stream = c.chat.completions.create(**q, stream=True, stream_options={"include_usage": True})
    assert "".join(x.choices[0].delta.content for x in stream if x.choices) == "Second"
    assert c.responses.create(model="gpt-5-mini", input="hi").output_text == "Third"
    err = capsys.readouterr().err
    assert all(f"says: {w}" in err for w in ("First", "Second", "Third")) and err.count("$0.0004") + err.count("$0.0005") == 3


def test_openai_async(service, gpt):
    service.default = chat("Yes")

    async def main():
        async with gpt("AsyncOpenAI") as c:
            return await asyncio.gather(*(c.chat.completions.create(model="gpt-5-mini", messages=[{"role": "user", "content": str(i)}]) for i in range(8)))

    lookafter.start()
    assert [r.choices[0].message.content for r in asyncio.run(main())] == ["Yes"] * 8
    assert "8 model calls" in lookafter.stop()


def test_missing_key_is_explained(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    p = run_script(tmp_path, "import lookafter\nlookafter.start()\nimport openai\nopenai.OpenAI()")
    assert "Traceback" in p.stderr and "Your program has no API key" in p.stderr and "OPENAI_API_KEY=" in p.stderr


@pytest.mark.parametrize("model,host,usage,dollars", [
    ("claude-haiku-4-5", "api.anthropic.com", {}, 0.0015),
    ("claude-haiku-4-5", "api.anthropic.com", {"cache_read": 900}, 0.00069),
    ("claude-haiku-4-5", "api.anthropic.com", {"cache_write": 900}, 0.001725),
    ("claude-haiku-4-5", "127.0.0.1:4000", {}, 0.0015),
    ("anthropic/claude-haiku-4-5", "my-gateway.example", {}, 0.0015),
    ("llama3.2", "localhost:11434", {}, 0.0),
    ("gpt-oss:20b", "localhost:11434", {}, 0.0),
    ("no-such-model", "api.anthropic.com", {}, None),
])
def test_prices(model, host, usage, dollars):
    pytest.importorskip("genai_prices")
    got = _core._price(model, host, {**USAGE, **usage})
    assert got == dollars if dollars is None else got == pytest.approx(dollars)


def test_real_money_limit(service, claude):
    service.default = full(anthropic("x", usage=(400_000, 0)))  # $0.40 each on this model
    lookafter.start(max_usd=1)
    c = claude()
    with pytest.raises(lookafter.Stopped, match=r"about \$1\.20"):
        while True:
            c.messages.create(**ASK)
    assert service.paid == 3
    assert json.dumps(KEY)[1:-1] not in Path(".lookafter/last.md").read_text()
