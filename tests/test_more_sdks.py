"""More real packages against the stand-in service: Google, Mistral, Groq, Ollama, LiteLLM, and three agent frameworks."""

import asyncio
import json

import pytest
from test_lookafter import JSON, KEY, anthropic
from test_sdks import chat, full

import lookafter

USER = [{"role": "user", "content": "read a.txt"}]
PARAMS = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
FUNCTION = {"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": PARAMS}}
CHAT_CALLS = [chat(None, [{"id": f"call_{i}", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}]) for i in range(9)]  # like the real thing, never the same id twice


def gemini(part):
    return 200, JSON, {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}], "modelVersion": "gemini-2.5-flash", "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100, "totalTokenCount": 1100}}


def ollama(done=True, **message):
    return {"model": "llama3.2", "created_at": "2026-12-24T00:00:00Z", "message": {"role": "assistant", "content": "", **message}, "done": done, **({"done_reason": "stop", "prompt_eval_count": 1000, "eval_count": 100} if done else {})}


OLLAMA_CALL = {"tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.txt"}}}]}


def seen(capsys, *words):
    err = capsys.readouterr().err
    assert not [w for w in words if w not in err], err
    return err


@pytest.fixture
def root(service):
    return service.url.removesuffix("/v1")


def test_google(service, root, capsys):
    genai = pytest.importorskip("google.genai")
    service.replies = [gemini({"functionCall": {"name": "read_file", "args": {"path": "a.txt"}}}), gemini({"text": "All read"})]
    lookafter.start()
    c = genai.Client(api_key=KEY, http_options={"base_url": root})
    config = {"tools": [{"function_declarations": [{"name": "read_file", "description": "Read", "parameters_json_schema": PARAMS}]}]}
    history = [{"role": "user", "parts": [{"text": "read a.txt"}]}]
    r = c.models.generate_content(model="gemini-2.5-flash", contents=history, config=config)
    assert r.function_calls[0].name == "read_file"
    history += [r.candidates[0].content, {"role": "user", "parts": [{"function_response": {"name": "read_file", "response": {"result": "hello"}}}]}]
    assert c.models.generate_content(model="gemini-2.5-flash", contents=history, config=config).text == "All read"
    lookafter.stop()
    err = seen(capsys, "step 1  gemini-2.5-flash", '-> read_file({"path": "a.txt"})', '<- read_file: {"result": "hello"}', "says: All read", "1,100 tokens, $0.0")
    assert "!" not in err


def test_google_automatic_tools_loop_is_stopped(service, root):
    genai = pytest.importorskip("google.genai")
    service.default = gemini({"functionCall": {"name": "read_file", "args": {"path": "a.txt"}}})

    def read_file(path: str) -> str:
        """Read a file."""
        return "Error: not found"

    lookafter.start(max_repeats=4)
    c = genai.Client(api_key=KEY, http_options={"base_url": root})
    with pytest.raises(lookafter.Stopped, match="4 times in a row"):
        c.models.generate_content(model="gemini-2.5-flash", contents="read a.txt", config={"tools": [read_file]})
    assert service.paid == 4


@pytest.mark.parametrize("over", ["httpx", "aiohttp"])
def test_google_async(service, root, capsys, monkeypatch, over):
    genai = pytest.importorskip("google.genai")
    pytest.importorskip(over)
    monkeypatch.setattr("google.genai._api_client.has_aiohttp", over == "aiohttp")
    service.replies = [gemini({"text": "Hello"})]
    lookafter.start()

    async def main():
        c = genai.Client(api_key=KEY, http_options={"base_url": root})
        return (await c.aio.models.generate_content(model="gemini-2.5-flash", contents="hi")).text

    assert asyncio.run(main()) == "Hello"
    seen(capsys, "says: Hello")


def test_mistral(service, root, capsys):
    pytest.importorskip("mistralai")
    from mistralai.client import Mistral

    service.replies = [CHAT_CALLS[0], chat("All read")]
    lookafter.start()
    c = Mistral(api_key=KEY, server_url=root)
    r = c.chat.complete(model="mistral-large-latest", messages=USER, tools=[FUNCTION])
    assert r.choices[0].message.tool_calls[0].function.name == "read_file"
    assert asyncio.run(c.chat.complete_async(model="mistral-large-latest", messages=USER)).choices[0].message.content == "All read"
    seen(capsys, '-> read_file({"path": "a.txt"})', "says: All read", "1,100 tokens")


def test_groq(service, root, capsys):
    groq = pytest.importorskip("groq")
    service.replies = [CHAT_CALLS[0], chat("All read")]
    lookafter.start()
    c = groq.Groq(api_key=KEY, base_url=root)
    assert c.chat.completions.create(model="openai/gpt-oss-20b", messages=USER, tools=[FUNCTION]).choices[0].message.tool_calls
    assert c.chat.completions.create(model="openai/gpt-oss-20b", messages=USER).choices[0].message.content == "All read"
    seen(capsys, '-> read_file({"path": "a.txt"})', "says: All read", "1,100 tokens")


def test_ollama(service, root, capsys):
    sdk = pytest.importorskip("ollama")
    lines = b"".join(json.dumps(x).encode() + b"\n" for x in (ollama(False, content="All "), ollama(False, content="read"), ollama()))
    service.replies = [(200, JSON, ollama(**OLLAMA_CALL)), (200, "application/x-ndjson", lines), (200, JSON, {"model": "llama3.2", "response": "Yo", "done": True, "prompt_eval_count": 3, "eval_count": 2})]
    lookafter.start()
    c = sdk.Client(host=root)
    r = c.chat(model="llama3.2", messages=USER, tools=[FUNCTION])
    messages = [*USER, r.message, {"role": "tool", "tool_name": "read_file", "content": "hello"}]
    assert "".join(p.message.content for p in c.chat(model="llama3.2", messages=messages, tools=[FUNCTION], stream=True)) == "All read"
    assert c.generate(model="llama3.2", prompt="hi").response == "Yo"
    lookafter.stop()
    err = seen(capsys, '-> read_file({"path": "a.txt"})', "<- read_file: hello", "says: All read", "says: Yo", "1,100 tokens, $0.0000", "5 tokens")
    assert "!" not in err


def test_ollama_loop_and_replay(service, root):
    sdk = pytest.importorskip("ollama")
    service.default = (200, JSON, ollama(**OLLAMA_CALL))
    for _ in range(2):
        lookafter.start(max_repeats=4, replay=True)
        messages = list(USER)
        with pytest.raises(lookafter.Stopped, match="4 times in a row"):
            while True:
                messages += [sdk.Client(host=root).chat(model="llama3.2", messages=messages).message, {"role": "tool", "content": "Error"}]
        lookafter.stop()
    assert service.paid == 4


def test_ollama_model_that_is_not_there(service, root, capsys):
    sdk = pytest.importorskip("ollama")
    service.replies = [(404, JSON, {"error": "model 'llama9' not found"})]
    lookafter.start()
    with pytest.raises(sdk.ResponseError):
        sdk.Client(host=root).chat(model="llama9", messages=USER)
    seen(capsys, "ollama pull llama9. This computer has: new-model, old-model.")
    assert service.requests[-1][:2] == ("GET", "/api/tags")


def test_litellm(service, root, capsys):
    litellm = pytest.importorskip("litellm")
    service.replies = [full(anthropic("From LiteLLM")), chat("Also")]
    lookafter.start()
    assert litellm.completion(model="anthropic/claude-haiku-4-5", messages=USER, api_key=KEY, api_base=root).choices[0].message.content == "From LiteLLM"
    assert litellm.completion(model="openai/gpt-5-mini", messages=USER, api_key=KEY, api_base=service.url).choices[0].message.content == "Also"
    seen(capsys, "says: From LiteLLM", "says: Also")


@pytest.mark.parametrize("name", ["anthropic", "openai"])
def test_langchain(service, root, capsys, name):
    pytest.importorskip("langchain_" + name)
    if name == "anthropic":
        from langchain_anthropic import ChatAnthropic

        service.replies = [full(anthropic("", tool=("read_file", {"path": "a.txt"}, "t"), stop="tool_use")), full(anthropic("Done"))]
        model = ChatAnthropic(model="claude-haiku-4-5", api_key=KEY, base_url=root)
    else:
        from langchain_openai import ChatOpenAI

        service.replies = [CHAT_CALLS[0], chat("Done")]
        model = ChatOpenAI(model="gpt-5-mini", api_key=KEY, base_url=service.url)
    lookafter.start()
    assert model.bind_tools([FUNCTION]).invoke("read a.txt").tool_calls[0]["name"] == "read_file"
    assert asyncio.run(model.ainvoke("hi")).text == "Done"
    seen(capsys, '-> read_file({"path": "a.txt"})', "says: Done")


@pytest.mark.parametrize("stream", [False, True])
def test_a_stop_in_langchains_async_calls(service, stream):
    pytest.importorskip("langchain_openai")
    from langchain_openai import ChatOpenAI

    service.default = chat("Done")
    model = ChatOpenAI(model="gpt-5-mini", api_key=KEY, base_url=service.url)
    lookafter.start(max_calls=1)

    async def ask():
        await model.ainvoke("hi")
        if stream:
            return [part async for part in model.astream("hi again")]
        return await model.ainvoke("hi again")

    with pytest.raises(lookafter.Stopped, match="1 model calls"):
        asyncio.run(ask())
    with pytest.raises(lookafter.Stopped, match="1 model calls"):
        asyncio.run(model.abatch(["one", "two"]))
    assert service.paid == 1


def test_openai_agents_loop_is_stopped(service):
    agents = pytest.importorskip("agents")
    from openai import AsyncOpenAI

    service.replies = list(CHAT_CALLS)

    @agents.function_tool
    def read_file(path: str) -> str:
        """Read a file."""
        return "Error: not found"

    agents.set_tracing_disabled(True)
    lookafter.start(max_repeats=4)
    model = agents.OpenAIChatCompletionsModel("gpt-5-mini", AsyncOpenAI(api_key=KEY, base_url=service.url))
    with pytest.raises(lookafter.Stopped, match="4 times in a row"):
        agents.Runner.run_sync(agents.Agent("reader", model=model, tools=[read_file]), "read a.txt", max_turns=20)
    assert service.paid == 4


def test_pydantic_ai_loop_is_stopped(service):
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    service.replies = list(CHAT_CALLS)
    agent = Agent(OpenAIChatModel("gpt-5-mini", provider=OpenAIProvider(base_url=service.url, api_key=KEY)))

    @agent.tool_plain
    def read_file(path: str) -> str:
        return "Error: not found"

    lookafter.start(max_repeats=4)
    with pytest.raises(lookafter.Stopped, match="4 times in a row"):
        agent.run_sync("read a.txt")
    assert service.paid == 4
