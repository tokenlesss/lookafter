"""A program has to get the same from a call with and without lookafter, and from a saved answer, however it reads it."""

import asyncio
import gzip
import json
import socketserver
import threading

import pytest

from lookafter import _core

pieces = [{"id": "c", "model": "gpt-5-mini", "choices": [{"index": 0, "delta": {"role": "assistant", "content": word}, "finish_reason": None}]} for word in ("One", " two", " three")]
used = {"prompt_tokens": 1000, "completion_tokens": 500}
STREAM = "".join(f"data: {json.dumps(p)}\n\n" for p in [*pieces, {"id": "c", "model": "gpt-5-mini", "choices": [], "usage": used}]).encode() + b"data: [DONE]\n\n"
WHOLE = json.dumps({"id": "c", "model": "gpt-5-mini", "choices": [{"index": 0, "message": {"role": "assistant", "content": "One"}, "finish_reason": "stop"}], "usage": used}).encode()
ERROR = b'{"error": {"message": "Slow down, please."}}'
# How the service answers: status, type, the bytes, whether they are packed, and whether they come in chunks
ANSWERS = {
    "a stream": (200, "text/event-stream", STREAM, False, True),
    "a packed stream": (200, "text/event-stream", STREAM, True, True),
    "a whole answer": (200, "application/json", WHOLE, False, False),
    "a packed whole answer": (200, "application/json", WHOLE, True, False),
    "a long line": (200, "text/plain", b"a" * 300_000, False, False),
    "nothing": (200, "application/json", b"", False, False),
    "no content": (204, "application/json", b"", False, False),
    "too many calls": (429, "application/json", ERROR, False, False),
    "a packed error": (400, "application/json", ERROR, True, False),
    "an error in chunks": (500, "text/html", b"<html>sorry\xff</html>", False, True),
}


class Answer(socketserver.StreamRequestHandler):
    def handle(self):
        name, size = self.rfile.readline().split(b"/")[1].decode().replace("-", " "), 0
        while line := self.rfile.readline().strip():
            if line.lower().startswith(b"content-length:"):
                size = int(line.split(b":")[1])
        self.rfile.read(size)
        status, kind, raw, packed, in_chunks = ANSWERS[name]
        raw = gzip.compress(raw, mtime=0) if packed else raw
        head = f"HTTP/1.1 {status} X\r\ncontent-type: {kind}\r\nconnection: close\r\n" + "content-encoding: gzip\r\n" * packed
        if in_chunks:
            parts = [raw[n : n + 50] for n in range(0, len(raw), 50)]
            raw = b"".join(b"%x\r\n%s\r\n" % (len(p), p) for p in [*parts, b""])
        elif status != 204:
            head += f"content-length: {len(raw)}\r\n"
        self.wfile.write(head.encode() + b"transfer-encoding: chunked\r\n" * in_chunks + b"\r\n" + raw)


@pytest.fixture(scope="module")
def address():
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Answer) as server:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        yield f"http://127.0.0.1:{server.server_address[1]}"
        server.shutdown()


def body(stream):
    return {"model": "gpt-5-mini", "messages": [{"role": "user", "content": "hi"}], **({"stream": True} if stream else {})}


def with_httpx(package, read, stream):
    def program(url):
        with package.Client(verify=False) as client, client.stream("POST", url, json=body(stream)) as r:
            return r.status_code, {"raw": lambda: b"".join(r.iter_raw()), "bytes": lambda: b"".join(r.iter_bytes()), "lines": lambda: [*r.iter_lines()], "read": r.read, "first": lambda: next(r.iter_bytes(3), b"")}[read]()

    return program


def with_async_httpx(package, read, stream):
    async def talk(url):
        async with package.AsyncClient(verify=False) as client, client.stream("POST", url, json=body(stream)) as r:
            return r.status_code, [x async for x in r.aiter_lines()] if read == "lines" else await r.aread() if read == "read" else b"".join([x async for x in (r.aiter_raw() if read == "raw" else r.aiter_bytes())])

    return lambda url: asyncio.run(talk(url))


def with_aiohttp(package, read, stream):
    async def talk(url):
        async with package.ClientSession() as session, session.post(url, json=body(stream)) as r:
            if read == "chunks":
                return r.status, b"".join([x async for x in r.content.iter_any()])
            if read == "lines":
                return r.status, [x async for x in r.content] if r.content_type != "text/plain" else await r.content.read()
            return r.status, await {"read": r.read, "content": r.content.read, "first": lambda: r.content.read(3)}[read]()

    return lambda url: asyncio.run(talk(url))


def with_requests(package, read, stream):
    def program(url):
        with package.post(url, json=body(stream), stream=read != "whole") as r:
            return r.status_code, r.content if read in ("whole", "content") else [*r.iter_lines()] if read == "lines" else b"".join(r.iter_content(7))

    return program


WAYS = [
    *(("httpx", with_httpx, read) for read in ("raw", "bytes", "lines", "read", "first")),
    *(("httpx2", with_httpx, read) for read in ("raw", "lines")),
    *(("httpx", with_async_httpx, read) for read in ("raw", "bytes", "lines", "read")),
    *(("aiohttp", with_aiohttp, read) for read in ("chunks", "lines", "read", "content", "first")),
    *(("requests", with_requests, read) for read in ("whole", "content", "lines", "pieces")),
]


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "whole"])
@pytest.mark.parametrize(("package", "make", "read"), WAYS, ids=[f"{p} {m.__name__[5:]} {r}" for p, m, r in WAYS])
def test_the_same_answer(package, make, read, stream, address, tmp_path):
    program = make(pytest.importorskip(package), read, stream)
    for n, name in enumerate(ANSWERS):
        url = f"{address}/{name.replace(' ', '-')}/v1/chat/completions"
        alone = program(url)
        for replay in (False, True):  # the second one gets the saved answer, if there is one
            run = _core.Run(None, None, None, None, replay, True, tmp_path / str(n))
            _core.begin(run)
            try:
                watched = program(url)
            finally:
                _core.finish()
            if run.replayed and read == "raw":  # it was saved unpacked
                alone = make(pytest.importorskip(package), "bytes", stream)(url)
            assert watched == alone, (name, "saved" if run.replayed else "watched")
            assert run.calls == 1


@pytest.mark.parametrize("status", [200, 429])
def test_an_answer_that_a_test_made_up(status, tmp_path):
    httpx = pytest.importorskip("httpx")
    run = _core.Run(None, None, None, None, False, True, tmp_path)
    _core.begin(run)
    try:
        with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(status, json={"a": 1}))) as client, client.stream("POST", "http://x/v1/chat/completions", json=body(True)) as r:
            assert json.loads(r.read()) == {"a": 1}
    finally:
        _core.finish()
    assert run.calls == 1
