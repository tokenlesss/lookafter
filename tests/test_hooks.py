"""Calls made with aiohttp and requests are watched like the others, and lookafter says so when it saw none."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_lookafter import JSON, KEY, SRC, anthropic, anthropic_stream, loop_messages

import lookafter
from lookafter import _hooks, _record

MODEL = "claude-haiku-4-5"
BODY = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}


def of_requests(url, body, stream=False, read=None, **kw):
    import requests

    r = requests.post(url, json=body, headers={"x-api-key": KEY}, stream=stream, timeout=20, **kw)
    if stream:
        return r.status_code, r.headers.get("x-lookafter"), read(r) if read else b"".join(r.iter_content(5))
    return r.status_code, r.headers.get("x-lookafter"), r.content


def of_aiohttp(url, body, stream=False, read=None, **kw):
    import aiohttp

    async def go():
        async with aiohttp.ClientSession(headers={"x-api-key": KEY}) as s, s.post(url, json=body, **kw) as r:
            return r.status, r.headers.get("x-lookafter"), await read(r) if read else b"".join([c async for c in r.content.iter_any()]) if stream else await r.read()

    return asyncio.run(go())


@pytest.fixture(params=["requests", "aiohttp"])
def post(request):
    pytest.importorskip(request.param)
    return {"requests": of_requests, "aiohttp": of_aiohttp}[request.param]


def last():
    return _record.read(_record.runs()[0])


def test_a_call(service, post, capsys):
    service.replies = [anthropic("Hi there")]
    plain = post(service.url + "/messages", BODY)
    service.replies = [anthropic("Hi there")]
    lookafter.start()
    assert post(service.url + "/messages", BODY) == plain
    lookafter.stop()
    assert "says: Hi there" in capsys.readouterr().err
    call = last().calls[0]
    assert (call.api, call.model, call.answer.text, call.host) == ("anthropic", MODEL, "Hi there", service.url.split("/")[2])
    assert KEY not in Path(".lookafter/last.md").read_text() + _record.runs()[0].read_text()


def test_the_limit_and_the_loop_stop_come_before_the_paid_call(service, post):
    service.default = anthropic()
    lookafter.start(max_calls=3)
    for _ in range(3):
        post(service.url + "/messages", BODY)
    with pytest.raises(lookafter.Stopped, match="3 model calls"):
        post(service.url + "/messages", BODY)
    lookafter.start()
    with pytest.raises(lookafter.Stopped, match="stuck in a loop"):
        post(service.url + "/messages", {**BODY, "messages": loop_messages(6)})
    assert service.paid == 3


def test_a_stream_passes_through_unchanged(service, post):
    service.replies = [anthropic_stream()] * 2
    plain = post(service.url + "/messages", {**BODY, "stream": True}, stream=True)
    lookafter.start()
    assert post(service.url + "/messages", {**BODY, "stream": True}, stream=True) == plain
    lookafter.stop()
    call = last().calls[0]
    assert call.answer.text == "Héllo there" and call.first <= call.seconds and call.usage["output"] == 30


def test_a_stream_that_is_read_in_other_ways(service, post):
    service.replies = [anthropic_stream()] * 4
    if post is of_requests:
        ways = [lambda r: list(r.iter_lines()), lambda r: r.text]
    else:

        async def lines(r):
            return [line async for line in r.content]

        async def pieces(r):
            return await r.content.readexactly(5) + await r.content.read(3) + (await r.content.readchunk())[0] + await r.content.read()

        ways = [lines, pieces]
    for read in ways:
        lookafter.start()
        post(service.url + "/messages", {**BODY, "stream": True}, stream=True, read=read)
        lookafter.stop()
        assert last().calls[0].answer.text == "Héllo there"


def test_a_stream_that_is_left_early_is_still_written_down(service, post):
    service.replies = [anthropic_stream()]
    if post is of_requests:

        def one(r):
            for chunk in r.iter_content(5):
                return chunk
    else:

        async def one(r):
            return await r.content.read(5)

    lookafter.start()
    post(service.url + "/messages", {**BODY, "stream": True}, stream=True, read=one)
    lookafter.stop()
    assert last().calls[0].answer is not None


@pytest.mark.parametrize("stream", [False, True])
def test_replay(service, post, stream):
    service.replies = [anthropic_stream() if stream else anthropic("Saved")]
    body = {**BODY, "stream": stream}
    lookafter.start()
    first = post(service.url + "/messages", body, stream=stream)
    lookafter.start(replay=True)
    again = post(service.url + "/messages", body, stream=stream)
    lookafter.stop()
    assert service.paid == 1 and (again[0], again[2]) == (first[0], first[2]) and (first[1], again[1]) == (None, "replayed")
    assert last().calls[0].replayed


def test_replayed_answers_can_be_read_in_the_usual_ways(service, post):
    service.replies = [anthropic("Saved")]
    if post is of_requests:

        def read(r):
            r.raise_for_status()
            return r.ok, r.json()["content"], r.text[:1]
    else:

        async def read(r):
            r.raise_for_status()
            return r.ok, (await r.json())["content"], (await r.text())[:1]

    lookafter.start()
    first = post(service.url + "/messages", BODY, stream=True, read=read)
    lookafter.start(replay=True)
    assert post(service.url + "/messages", BODY, stream=True, read=read)[2] == first[2]
    assert service.paid == 1


def test_errors(service, post, capsys):
    service.replies = [(404, JSON, {"type": "error", "error": {"type": "not_found_error", "message": "model: x"}}), (429, JSON, {"error": {"message": "slow down"}})]
    lookafter.start()
    assert post(service.url + "/messages", BODY)[0] == 404
    assert post(service.url + "/messages", {**BODY, "stream": True}, stream=True)[0] == 429
    with pytest.raises(Exception, match=r"(?i)connect"):
        post("http://127.0.0.1:9/v1/messages", BODY)
    shown = capsys.readouterr().err
    assert "Your key can use: new-model, old-model." in shown and "Wait a little" in shown and "Nothing is listening on 127.0.0.1:9" in shown


def test_other_requests_are_left_alone(service, post):
    service.default = (200, JSON, {"ok": 1})
    lookafter.start()
    assert json.loads(post(service.url + "/search", {"q": 1})[2]) == {"ok": 1}
    assert lookafter.stop().startswith("lookafter: no model calls seen")


def test_the_hooks_come_out_again(service, post):
    service.default = anthropic()
    lookafter.start()
    post(service.url + "/messages", BODY)
    assert _hooks._originals
    lookafter.stop()
    assert not _hooks._originals and _hooks._late not in sys.meta_path
    post(service.url + "/messages", BODY)
    assert len(last().calls) == 1


# When the library is loaded later, and when nothing was seen


def script(tmp_path, code):
    (tmp_path / "agent.py").write_text(code)
    return subprocess.run([sys.executable, "-m", "lookafter", "run", "agent.py"], check=False, cwd=tmp_path, env={"PYTHONPATH": SRC, "SYSTEMROOT": "C:\\Windows", "NO_PROXY": "*"}, capture_output=True, text=True, timeout=180)


@pytest.mark.parametrize("name,code", [
    ("httpx2", "httpx2.post(URL, json=BODY)"),
    ("httpx", "from httpx import Client\nClient().post(URL, json=BODY)"),
    ("requests", "requests.post(URL, json=BODY)"),
    ("aiohttp", "import asyncio\nasync def go():\n    async with aiohttp.ClientSession() as s:\n        await s.post(URL, json=BODY)\nasyncio.run(go())"),
])
def test_a_library_the_program_loads_later(service, tmp_path, name, code):
    pytest.importorskip(name)
    service.default = anthropic()
    p = script(tmp_path, f"import sys\nassert '{name}' not in sys.modules\nimport {name}\nURL, BODY = '{service.url}/messages', {BODY!r}\n{code}\n")
    assert p.returncode == 0, p.stderr
    assert "lookafter: 1 model call" in p.stderr


def test_says_so_when_no_call_was_seen(tmp_path):
    p = script(tmp_path, "import urllib.request\nprint('done')")
    assert "no model calls seen" in p.stderr and "the limits did not work for it" in p.stderr and "httpx" in p.stderr
    (tmp_path / "claude_agent_sdk.py").write_text("")
    p = script(tmp_path, "import claude_agent_sdk")
    assert "The Claude Agent SDK runs Claude Code as a separate program, which lookafter can't see." in p.stderr
    p = script(tmp_path, "1 / 0")
    assert "ZeroDivisionError" in p.stderr and "no model calls" not in p.stderr


def test_a_call_through_two_libraries_counts_once(service):
    """LiteLLM puts aiohttp under httpx."""
    transport = pytest.importorskip("litellm.llms.custom_httpx.aiohttp_transport")
    aiohttp, httpx = pytest.importorskip("aiohttp"), pytest.importorskip("httpx")
    service.default = anthropic()
    lookafter.start()

    async def go():
        async with aiohttp.ClientSession() as s, httpx.AsyncClient(transport=transport.LiteLLMAiohttpTransport(client=s)) as c:
            return (await c.post(service.url + "/messages", json=BODY)).status_code

    assert asyncio.run(go()) == 200
    assert "1 model call," in lookafter.stop() and service.paid == 1
