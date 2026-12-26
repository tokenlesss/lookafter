"""Some services keep the conversation, and the program sends only what is new. A loop has to be seen there too."""

import httpx
import pytest
from test_lookafter import JSON, KEY, anthropic, ask

import lookafter

RESULT = {"type": "tool_result", "content": "Error: no such file"}


def response(n, *calls, text=""):
    out = [{"type": "function_call", "call_id": c, "name": "read_file", "arguments": '{"path": "a.txt"}'} for c in calls]
    out += [{"type": "message", "content": [{"type": "output_text", "text": text}]}] if text else []
    return 200, JSON, {"id": f"resp_{n}", "model": "gpt-5-mini", "output": out, "usage": {"input_tokens": 100, "output_tokens": 20}}


def named(n, tool=True):
    status, kind, body = anthropic("" if tool else "Done", ("read_file", {"path": "a.txt"}, f"t{n}") if tool else None)
    return status, kind, {**body, "id": f"msg_{n}"}


def test_a_loop_in_an_anthropic_thread_is_stopped(service, capsys):
    service.replies = [named(n) for n in range(20)]
    lookafter.start(max_repeats=4)
    with httpx.Client() as c, pytest.raises(lookafter.Stopped, match="4 times in a row"):
        ask(c, service, thread={"type": "create"})
        for n in range(19):
            ask(c, service, [{"role": "user", "content": [{**RESULT, "tool_use_id": f"t{n}"}]}], thread={"type": "continue", "previous_message_id": f"msg_{n}"})
    assert service.paid == 4
    assert "<- read_file: Error: no such file" in capsys.readouterr().err


@pytest.mark.parametrize("how", ["previous_response_id", "conversation"])
def test_a_loop_with_the_responses_api_is_stopped(service, capsys, how):
    service.replies = [response(n, f"c{n}") for n in range(20)]
    lookafter.start(max_repeats=4)
    with httpx.Client(headers={"authorization": f"Bearer {KEY}"}) as c, pytest.raises(lookafter.Stopped, match="4 times in a row"):
        c.post(service.url + "/responses", json={"model": "gpt-5-mini", "input": "read a.txt", **({"conversation": "conv_1"} if how == "conversation" else {})})
        for n in range(19):
            link = {"conversation": {"id": "conv_1"}} if how == "conversation" else {"previous_response_id": f"resp_{n}"}
            c.post(service.url + "/responses", json={"model": "gpt-5-mini", "input": [{"type": "function_call_output", "call_id": f"c{n}", "output": "Error: no such file"}], **link})
    assert service.paid == 4
    assert "<- read_file: Error: no such file" in capsys.readouterr().err


def test_a_normal_thread_gets_no_notes(service, capsys):
    pytest.importorskip("genai_prices")
    service.replies = [named(0), named(1, tool=False), named(2, tool=False), named(3, tool=False)]
    lookafter.start()
    with httpx.Client() as c:
        ask(c, service, thread={"type": "create"})
        ask(c, service, [{"role": "user", "content": [{**RESULT, "tool_use_id": "t0"}]}], thread={"type": "continue", "previous_message_id": "msg_0"})
        ask(c, service, "thanks", thread={"type": "continue", "previous_message_id": "msg_1"})
        ask(c, service, "bye", thread={"type": "continue", "previous_message_id": "msg_2"})
    lookafter.stop()
    assert "!" not in capsys.readouterr().err


def test_two_ways_on_from_one_answer_stay_apart(service):
    """The same answer continued many times is not a loop."""
    service.replies = [named(0), *[named(n, tool=False) for n in range(1, 9)]]
    lookafter.start(max_repeats=3)
    with httpx.Client() as c:
        ask(c, service, thread={"type": "create"})
        for _ in range(8):
            ask(c, service, [{"role": "user", "content": [{**RESULT, "tool_use_id": "t0"}]}], thread={"type": "continue", "previous_message_id": "msg_0"})
    assert service.paid == 9


def in_text(times, result="Observation: no such file"):
    """What smolagents sends: tool calls and results as plain text."""
    out = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "read a.txt"}]
    for n in range(times):
        out += [{"role": "assistant", "content": f"Calling tools: read_file, call_{n}"}, {"role": "user", "content": result(n) if callable(result) else result}]
    return out


def chat_call(n):
    call = {"id": f"call_{n}", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}
    return 200, JSON, {"id": f"c{n}", "model": "gpt-5-mini", "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def send(c, service, messages):
    return c.post(service.url + "/chat/completions", json={"model": "gpt-5-mini", "messages": messages})


def test_a_loop_with_results_in_plain_text_is_stopped(service, capsys):
    service.replies = [chat_call(n) for n in range(20)]
    lookafter.start(max_repeats=4)
    with httpx.Client() as c, pytest.raises(lookafter.Stopped, match="4 times in a row"):
        for n in range(20):
            send(c, service, in_text(n))
    assert service.paid == 4
    assert "<- read_file: Observation: no such file" in capsys.readouterr().err


@pytest.mark.parametrize("messages", [lambda n: in_text(0), lambda n: in_text(n, lambda i: f"Observation: line {i}")], ids=["same question again", "results change"])
def test_what_looks_like_a_loop_but_is_not(service, messages):
    service.replies = [chat_call(n) for n in range(9)]
    lookafter.start(max_repeats=3)
    with httpx.Client() as c:
        for n in range(9):
            send(c, service, messages(n))
    assert service.paid == 9


def test_the_reason_is_shown_when_a_framework_hides_the_stop(service, capsys):
    service.default = chat_call(1)
    lookafter.start(max_calls=2)
    with httpx.Client() as c:
        for _ in range(4):
            try:
                send(c, service, in_text(0))
            except BaseException:
                pass
    lookafter.stop()
    assert capsys.readouterr().err.count("lookafter stopped this run. It made 2 model calls") == 1
