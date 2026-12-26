"""Answers that are long or odd. Made-up keys only."""

import base64
import json
import os

import httpx
import pytest

from lookafter import _core, _record, _wire

KEY = "sk-" + "proj-" + "Zq8" * 14


def stream(*events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events).encode()


def lines(*events):
    return "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events).encode()


def the_same_answer(text):
    """1000 tokens in and 1000 out, in the form of each service's stream, with a text that comes in the event with the tokens where a service does that."""
    part = [{"type": "message", "content": [{"type": "output_text", "text": text}]}]
    used = {"input_tokens": 1000, "output_tokens": 1000}
    return {
        ("api.openai.com/v1/responses", "input"): stream({"type": "response.completed", "response": {"model": "gpt-5-mini", "output": part, "usage": used}}),
        ("api.openai.com/v1/chat/completions", "messages"): lines({"model": "gpt-5-mini", "choices": [{"delta": {"content": text}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 1000}}) + b"data: [DONE]\n\n",
        ("api.anthropic.com/v1/messages", "messages"): stream(
            {"type": "message_start", "message": {"model": "claude-haiku-4-5", "usage": used}, "note": text},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": used, "note": text},
            {"type": "message_stop"},
        ),
        ("generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent", "contents"): lines(
            {"modelVersion": "gemini-2.5-flash", "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 1000}}
        ),
        ("localhost:11434/api/chat", "messages"): (json.dumps({"model": "qwen3", "message": {"content": text}, "done": True, "prompt_eval_count": 1000, "eval_count": 1000}, ensure_ascii=False) + "\n").encode(),
    }


@pytest.mark.parametrize("n", range(5))
@pytest.mark.parametrize("mark", ["\u2028", "\u2029", "\x85"])
def test_characters_that_end_a_line_in_a_text(mark, n, tmp_path):
    pytest.importorskip("genai_prices")
    (address, messages), raw = list(the_same_answer(f"one{mark}two").items())[n]
    run = _core.Run(None, None, None, None, False, True, tmp_path)
    call = run.open(httpx.Request("POST", f"https://{address}", json={"model": "m", messages: [{"role": "user", "content": "hi"}], "stream": True}))
    call.answered(200, "text/event-stream", raw)
    assert (run.tokens, run.unknown) == (2000, 0)
    assert _record.read(run.recorder.path).calls[0].answer.text == f"one{mark}two"


def test_a_long_answer_is_looked_through_once():
    pieces = [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f" {n % 9}"}} for n in range(5000)]
    raw = stream(*pieces, {"type": "other", "note": KEY}).decode()
    short = _core._pieces(raw)
    assert KEY in short
    assert len(short) < len(raw) / 10


def test_the_data_of_a_picture_is_left_out():
    data = base64.b64encode(os.urandom(9000)).decode()
    for key in ("", KEY):
        text = json.dumps({"parts": [{"inlineData": {"mimeType": "image/png", "data": data}}, {"image": f"data:image/png;base64,{data}"}, {"text": key}]})
        for form in (text, text.replace("/", "\\/"), json.dumps(json.loads(text), indent=2)):
            short = _core._pieces(form)
            assert len(short) < 400
            assert key in short


@pytest.mark.parametrize("secret", [KEY, "postgres://app:ab,cd,Ef12345@db/x"])
def test_a_key_right_before_the_data_of_a_picture_is_found(secret):
    for said in (f"a, {secret} {'A' * 3000}", secret + "A" * 3000, "A" * 3000 + "," + secret):
        short = _core._pieces(json.dumps({"parts": [{"text": said}]}))
        assert _record.hide(short) != short, said[:60]


@pytest.mark.parametrize("name", ["content", "tool"])
def test_a_key_in_a_long_answer_is_not_saved(name, tmp_path):
    run = _core.Run(None, None, None, None, False, True, tmp_path)
    call = run.open(httpx.Request("POST", "https://api.anthropic.com/v1/messages", json={"model": "claude-haiku-4-5", "max_tokens": 9, "stream": True, "messages": [{"role": "user", "content": "hi"}]}))
    kind = {"content": "text_delta", "tool": "input_json_delta"}[name]
    into = {"content": "text", "tool": "partial_json"}[name]
    block = {"content": {"type": "text", "text": ""}, "tool": {"type": "tool_use", "id": "t", "name": "f", "input": {}}}[name]
    pieces = [{"type": "content_block_delta", "index": 0, "delta": {"type": kind, into: KEY[n : n + 5]}} for n in range(0, len(KEY), 5)]
    call.answered(200, "text/event-stream", stream({"type": "content_block_start", "index": 0, "content_block": block}, *pieces, {"type": "message_stop"}))
    assert _wire.read_reply("anthropic", stream(*pieces, {"type": "message_stop"}), True).complete
    assert not list(tmp_path.glob("replay/*.json"))


def counted(tmp_path, **usage):
    run = _core.Run(1.0, None, None, None, False, True, tmp_path)
    call = run.open(httpx.Request("POST", "https://api.openai.com/v1/chat/completions", json={"model": "gpt-5-mini", "messages": [{"role": "user", "content": "hi"}]}))
    body = {"model": "gpt-5-mini", "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}], "usage": usage}
    call.answered(200, "application/json", json.dumps(body).encode())
    return run


@pytest.mark.parametrize("odd", [-1, -5_000_000, "1000", None, float("nan"), float("inf"), 10**40, 0, [1000], {"n": 1000}])
def test_tokens_that_can_not_be_right(odd, tmp_path):
    run = counted(tmp_path, prompt_tokens=odd, completion_tokens=odd)
    assert (run.tokens, run.usd, run.unknown) == (0, 0.0, 1)
    assert "The money limit can't count this call" in (tmp_path / "last.md").read_text("utf-8")
    assert not (tmp_path / "spend.txt").exists()


def test_one_odd_number_is_enough(tmp_path):
    assert counted(tmp_path, prompt_tokens=5_000_000, completion_tokens=-1).unknown == 1


def test_tokens_with_a_point(tmp_path):
    pytest.importorskip("genai_prices")
    whole = counted(tmp_path / "a", prompt_tokens=1000, completion_tokens=1000)
    point = counted(tmp_path / "b", prompt_tokens=1000.0, completion_tokens=1000.0)
    assert (point.tokens, point.usd, point.unknown) == (whole.tokens, whole.usd, 0)


@pytest.mark.parametrize("cached", [-1, -5_000_000, 5000, "9"])
def test_saved_tokens_that_can_not_be_right(cached, tmp_path):
    run = counted(tmp_path, prompt_tokens=1000, completion_tokens=1000, prompt_tokens_details={"cached_tokens": cached})
    assert run.tokens >= 0
    assert (run.usd, run.unknown) == (0.0, 1)


def test_tokens_below_zero_do_not_make_room_for_more(tmp_path):
    pytest.importorskip("genai_prices")
    run = _core.Run(1.0, None, None, None, False, True, tmp_path)
    for n, used in enumerate([(1_000_000, 10), (-900_000, 10)]):
        call = run.open(httpx.Request("POST", "https://api.anthropic.com/v1/messages", json={"model": "claude-haiku-4-5", "max_tokens": 9, "messages": [{"role": "user", "content": f"hi {n}"}]}))
        body = {"type": "message", "model": "claude-haiku-4-5", "content": [], "usage": {"input_tokens": used[0], "cache_read_input_tokens": 0, "output_tokens": used[1]}}
        if n:
            body["usage"]["cache_read_input_tokens"] = 1_000_000
        spent = run.usd
        call.answered(200, "application/json", json.dumps(body).encode())
        assert run.tokens == 1_000_010
        assert run.usd >= spent
        run.max_usd = None
    assert run.unknown == 1
