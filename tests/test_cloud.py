"""Models on Amazon Bedrock and Claude on Google Vertex are watched and limited like the others."""

import asyncio
import base64
import json
import random
import struct
import zlib

import pytest
from test_lookafter import JSON, anthropic, anthropic_stream, loop_messages

import lookafter
from lookafter import _core, _explain, _record, _wire

MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
PATH = "/model/us.anthropic.claude-haiku-4-5-20251001-v1%3A0"
HI = [{"role": "user", "content": [{"text": "hi"}]}]
TOOLS = {"tools": [{"toolSpec": {"name": "read_file", "description": "Read.", "inputSchema": {"json": {"type": "object", "required": ["path"]}}}}]}
USAGE = {"inputTokens": 100, "outputTokens": 20, "totalTokens": 170, "cacheReadInputTokens": 50, "cacheWriteInputTokens": 0}
CALL = {"toolUse": {"toolUseId": "t1", "name": "read_file", "input": {"path": "a.txt"}}}


def frame(kind, data, of="event"):
    """One event of an Amazon stream, with the checksums that boto3 looks at."""
    head = b"".join(bytes([len(k)]) + k.encode() + b"\7" + struct.pack(">H", len(v)) + v.encode() for k, v in ((f":{of}-type", kind), (":content-type", "application/json"), (":message-type", of)))
    body = json.dumps(data).encode()
    start = struct.pack(">II", 16 + len(head) + len(body), len(head))
    start += struct.pack(">I", zlib.crc32(start))
    return start + head + body + struct.pack(">I", zlib.crc32(start + head + body))


def converse(*content, stop="end_turn"):
    return 200, JSON, {"output": {"message": {"role": "assistant", "content": list(content) or [{"text": "Hi there"}]}}, "stopReason": stop, "usage": USAGE, "metrics": {"latencyMs": 5}}


def converse_stream():
    events = [
        ("messageStart", {"role": "assistant"}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "Hm."}}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "Let me "}}),
        ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "look."}}),
        ("contentBlockStop", {"contentBlockIndex": 1}),
        ("contentBlockStart", {"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "t1", "name": "read_file"}}}),
        ("contentBlockDelta", {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '{"path": '}}}),
        ("contentBlockDelta", {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '"a.txt"}'}}}),
        ("contentBlockStop", {"contentBlockIndex": 2}),
        ("messageStop", {"stopReason": "tool_use"}),
        ("metadata", {"usage": USAGE, "metrics": {"latencyMs": 5}}),
    ]
    return 200, "application/vnd.amazon.eventstream", b"".join(frame(*e) for e in events)


def claude_stream():
    """The same events as the Anthropic API, each packed in one of Amazon's."""
    lines = [line[6:] for line in anthropic_stream()[2].splitlines() if line.startswith(b"data: ")]
    return 200, "application/vnd.amazon.eventstream", b"".join(frame("chunk", {"bytes": base64.b64encode(line).decode(), "p": "abc"}) for line in lines)


def loop(rounds):
    out = list(HI)
    for n in range(rounds):
        out += [{"role": "assistant", "content": [{"toolUse": {**CALL["toolUse"], "toolUseId": f"t{n}"}}]}, {"role": "user", "content": [{"toolResult": {"toolUseId": f"t{n}", "content": [{"text": "not found"}], "status": "error"}}]}]
    return out


def last():
    return _record.read(_record.runs()[0]).calls[-1]


@pytest.fixture
def bedrock(service, monkeypatch):
    boto3 = pytest.importorskip("boto3")
    from botocore.config import Config

    for name in ("AWS_PROFILE", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "none")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "none")
    return boto3.client("bedrock-runtime", endpoint_url=service.url.removesuffix("/v1"), region_name="us-east-1", aws_access_key_id="a", aws_secret_access_key="b", config=Config(retries={"total_max_attempts": 1}))


# boto3


def test_converse(service, bedrock, capsys):
    service.replies = [converse({"text": "Let me look."}, CALL, stop="tool_use")] * 2
    ask = {"modelId": MODEL, "messages": HI, "system": [{"text": "Be brief."}], "toolConfig": TOOLS, "inferenceConfig": {"maxTokens": 99}}
    plain = bedrock.converse(**ask)
    lookafter.start()
    seen = bedrock.converse(**ask)
    lookafter.stop()
    assert [seen[k] for k in ("output", "stopReason", "usage")] == [plain[k] for k in ("output", "stopReason", "usage")]
    err = capsys.readouterr().err
    assert f"step 1  {MODEL}  " in err
    assert "says: Let me look." in err
    assert '-> read_file({"path": "a.txt"})' in err
    call = last()
    assert (call.api, call.model, call.answer.text, call.options) == ("anthropic", MODEL, "Let me look.", {"max_tokens": 99})
    assert call.usage == {"input": 150, "output": 20, "cache_read": 50, "cache_write": 0}
    assert (_wire.plain(call.system), call.tools[0]["name"], call.messages[0].text) == ("Be brief.", "read_file", "hi")


def test_a_converse_stream_passes_through_unchanged(service, bedrock):
    service.replies = [converse_stream()] * 2
    plain = list(bedrock.converse_stream(modelId=MODEL, messages=HI)["stream"])
    lookafter.start()
    assert list(bedrock.converse_stream(modelId=MODEL, messages=HI)["stream"]) == plain
    lookafter.stop()
    call = last()
    assert [(p.kind, p.text, p.name) for p in call.answer.parts] == [("thinking", "Hm.", ""), ("text", "Let me look.", ""), ("call", '{"path": "a.txt"}', "read_file")]
    assert (call.usage["input"], call.usage["output"]) == (150, 20)
    assert call.first is not None


def test_a_stream_that_is_left_early(service, bedrock):
    service.replies = [converse_stream()]
    lookafter.start()
    stream = bedrock.converse_stream(modelId=MODEL, messages=HI)["stream"]
    next(iter(stream))
    stream.close()
    lookafter.stop()
    assert last().status == 200


def test_claude_in_its_own_form(service, bedrock):
    body = json.dumps({"anthropic_version": "bedrock-2023-05-31", "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}]})
    service.replies = [claude_stream(), claude_stream(), anthropic("Hi there")]
    plain = list(bedrock.invoke_model_with_response_stream(modelId=MODEL, body=body)["body"])
    lookafter.start()
    assert list(bedrock.invoke_model_with_response_stream(modelId=MODEL, body=body)["body"]) == plain
    streamed = last()
    assert json.loads(bedrock.invoke_model(modelId=MODEL, body=body)["body"].read())["content"][0]["text"] == "Hi there"
    lookafter.stop()
    assert (last().answer.text, last().model) == ("Hi there", "claude-haiku-4-5")
    assert streamed.answer.parts
    assert streamed.usage


def test_amazons_own_model(service, bedrock):
    service.replies = [converse()]
    lookafter.start()
    bedrock.invoke_model(modelId="us.amazon.nova-lite-v1:0", body=json.dumps({"schemaVersion": "messages-v1", "messages": HI}))
    lookafter.stop()
    assert (last().model, last().answer.text) == ("us.amazon.nova-lite-v1:0", "Hi there")


def test_limits_and_loops_stop_before_the_paid_call(service, bedrock):
    service.default = converse()
    lookafter.start(max_calls=3)
    for _ in range(3):
        bedrock.converse(modelId=MODEL, messages=HI)
    with pytest.raises(lookafter.Stopped, match="3 model calls"):
        bedrock.converse(modelId=MODEL, messages=HI)
    lookafter.start()
    for ask in (bedrock.converse, bedrock.converse_stream):
        with pytest.raises(lookafter.Stopped, match="stuck in a loop"):
            ask(modelId=MODEL, messages=loop(6))
    assert service.paid == 3


def test_a_run_again_is_free(service, bedrock):
    def run():
        return bedrock.converse(modelId=MODEL, messages=HI)["output"], list(bedrock.converse_stream(modelId=MODEL, messages=HI)["stream"])

    service.replies = [converse(), converse_stream()]
    lookafter.start()
    first = run()
    lookafter.start(replay=True)
    assert run() == first
    assert service.paid == 2


def test_other_amazon_services_are_left_alone(service, bedrock, capsys):
    import boto3

    service.replies = [(200, JSON, {"embedding": [0.1], "inputTextTokenCount": 1}), (200, "text/xml", b"<r><GetCallerIdentityResult><Account>1</Account></GetCallerIdentityResult></r>")]
    lookafter.start()
    bedrock.invoke_model(modelId="amazon.titan-embed-text-v2:0", body=json.dumps({"inputText": "hi"}))
    boto3.client("sts", endpoint_url=service.url, region_name="us-east-1", aws_access_key_id="a", aws_secret_access_key="b").get_caller_identity()
    lookafter.stop()
    assert "step 1" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("status", "text", "advice"),
    [
        (403, "You don't have access to the model with the specified model ID.", "Ask for access"),
        (403, "The security token included in the request is expired", "aws sso login"),
        (403, "User: arn:aws:iam::1:user/a is not authorized to perform: bedrock:InvokeModel on resource: x", "permission bedrock:InvokeModel"),
        (400, "Invocation of model ID x with on-demand throughput isn\u2019t supported. Retry your request with the ID of an inference profile", "inference profile"),
        (400, "The provided model identifier is invalid.", "isn't available"),
        (429, "Too many requests, please wait before trying again.", "Wait a little"),
    ],
)
def test_errors(service, bedrock, status, text, advice, capsys):
    service.replies = [(status, JSON, {"message": text})]
    lookafter.start()
    with pytest.raises(bedrock.exceptions.ClientError, match=text[:20]):
        bedrock.converse(modelId=MODEL, messages=HI)
    lookafter.stop()
    assert advice in capsys.readouterr().err


def test_async_boto3(service):
    aioboto3 = pytest.importorskip("aioboto3")
    service.replies = [converse(), converse_stream()]
    service.default = converse()

    async def go():
        async with aioboto3.Session(aws_access_key_id="a", aws_secret_access_key="b", region_name="us-east-1").client("bedrock-runtime", endpoint_url=service.url.removesuffix("/v1")) as client:
            whole = await client.converse(modelId=MODEL, messages=HI)
            assert whole["output"]["message"]["content"][0]["text"] == "Hi there"
            seen = [last().answer.text]
            events = [e async for e in (await client.converse_stream(modelId=MODEL, messages=HI))["stream"]]
            assert len(events) == 12
            with pytest.raises(lookafter.Stopped, match="stuck in a loop"):
                await client.converse(modelId=MODEL, messages=loop(6))
            return [*seen, last().answer.text]

    lookafter.start()
    assert asyncio.run(go()) == ["Hi there", "Let me look."]
    assert service.paid == 2


# Anthropic's own clients for both clouds


def of_bedrock(url):
    pytest.importorskip("boto3")
    return pytest.importorskip("anthropic").AnthropicBedrock(base_url=url, aws_region="us-east-1", aws_access_key="a", aws_secret_key="b", max_retries=0)


def of_vertex(url):
    pytest.importorskip("google.auth")
    return pytest.importorskip("anthropic").AnthropicVertex(base_url=url, region="global", project_id="p", access_token="t", max_retries=0)


@pytest.mark.parametrize(("make", "model", "stream"), [(of_bedrock, MODEL, claude_stream), (of_vertex, "claude-haiku-4-5@20251001", anthropic_stream)])
def test_anthropics_clients(service, make, model, stream):
    client = make(service.url)
    hi = {"model": model, "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}]}
    service.replies = [anthropic("Hi there"), stream(), stream()]
    lookafter.start()
    assert client.messages.create(**hi).content[0].text == "Hi there"
    assert (last().api, last().answer.text) == ("anthropic", "Hi there")
    with client.messages.stream(**hi) as s:
        whole = s.get_final_message()
    assert last().answer.text == "".join(b.text for b in whole.content if b.type == "text")
    assert last().first is not None
    with pytest.raises(lookafter.Stopped, match="stuck in a loop"):
        client.messages.create(**{**hi, "messages": loop_messages(6)})
    assert service.paid == 2


# Reading


@pytest.mark.parametrize(
    ("path", "model"),
    [
        (f"{PATH}/converse", MODEL),
        (f"{PATH}/invoke-with-response-stream", MODEL),
        ("/model/arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.amazon.nova-lite-v1:0/converse-stream", "us.amazon.nova-lite-v1:0"),
        ("/v1/projects/p/locations/global/publishers/anthropic/models/claude-haiku-4-5@20251001:streamRawPredict", "claude-haiku-4-5@20251001"),
        ("/v1beta/models/gemini-2.5-flash:generateContent", "gemini-2.5-flash"),
    ],
)
def test_the_model_is_in_the_address(path, model):
    assert _wire.is_model_path(path)
    assert _wire.request_model("gemini" if "gemini" in model else "anthropic", path, {}) == model


def test_the_price_is_known():
    pytest.importorskip("genai_prices")
    usage = {"input": 1_000_000, "output": 0, "cache_read": 0, "cache_write": 0}
    assert _core._price(MODEL, "bedrock-runtime.us-east-1.amazonaws.com", usage) > 0.5
    assert _core._price("claude-haiku-4-5@20251001", "aiplatform.googleapis.com", usage) > 0.5


def test_a_broken_stream_never_raises():
    whole, chance = converse_stream()[2], random.Random(3)
    for n in range(0, len(whole), 7):
        _wire.read_reply("anthropic", whole[:n], True)
    for _ in range(300):
        raw = bytearray(whole)
        for _ in range(4):
            raw[chance.randrange(1, len(raw))] = chance.randrange(256)
        _wire.read_reply("anthropic", bytes(raw), True)
    assert _wire.read_reply("anthropic", whole, True).complete


def test_odd_requests_never_raise():
    odd = [5, None, "x", [], [5], {}, [{"text": 5}], [{"toolUse": 5}], [{"toolResult": {"content": 5}}], [{"image": {"source": {"bytes": "x"}}}]]
    for value in odd:
        for body in ({"messages": [{"role": "user", "content": value}]}, {"messages": value}, {"messages": HI, "system": value, "toolConfig": {"tools": value}}):
            kind = _wire.api_kind(f"{PATH}/converse", body)
            _wire.read_history(kind, _wire.from_amazon(f"{PATH}/converse", body))


def test_pictures_are_left_out():
    body = {"messages": [{"role": "user", "content": [{"image": {"format": "png", "source": {"bytes": "AAAA"}}}, {"document": {"name": "x"}}]}]}
    assert _wire.from_amazon("/model/x/converse", body)["messages"][0]["content"] == [{"type": "image"}, {"type": "document"}]


def test_advice_for_keys_is_unchanged():
    assert "ANTHROPIC_API_KEY" in _explain.explain(401, "invalid x-api-key", "api.anthropic.com")


@pytest.mark.parametrize("path", ["/v1/projects/p/locations/l/publishers/anthropic/models/count-tokens:rawPredict", "/model/m/count-tokens"])
def test_counting_tokens_is_no_model_call(path):
    assert not _wire.is_model_path(path)
