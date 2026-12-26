"""Puts the watching into httpx2, httpx, aiohttp, requests and boto3 when the program loads them, and does it for the last three.

Google's package uses aiohttp for async calls when it's installed. requests is what many first programs use. boto3 is Amazon's.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import importlib.util
import io
import json
import sys
from dataclasses import dataclass, field
from types import ModuleType, SimpleNamespace
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

from . import _core

_originals: list[tuple[type, str, Any]] = []


@dataclass
class Request:
    """What _core.Run.open reads from an httpx request."""

    method: str
    url: Any
    content: bytes
    headers: dict[str, str] = field(default_factory=dict)


# aiohttp


def _request(session: Any, method: str, url: Any, options: dict[str, Any]) -> Request | None:
    if method.upper() != "POST" or not isinstance(options.get("data"), (str, bytes, type(None))):
        return None
    full = session._build_url(url)
    with contextlib.suppress(Exception):  # aiohttp says what is wrong with them
        full = full.update_query(options.get("params") or {})
    data = options.get("data")
    if data is None:
        data = json.dumps(options.get("json"))
    headers = {str(k).lower(): str(v) for k, v in [*session.headers.items(), *dict(options.get("headers") or {}).items()]}
    host = full.host + (f":{full.port}" if full.port and not full.is_default_port() else "")
    return Request("POST", SimpleNamespace(path=full.path, netloc=host.encode(), params=dict(full.query)), data.encode() if isinstance(data, str) else data, headers)


def _tee(mod: ModuleType, response: Any, call: _core.Call) -> None:
    """Pass a streamed answer on as it comes, and keep a copy."""
    inner, chunks, size = response.content, [], 0
    kind = response.headers.get("content-type", "")
    if inner.at_eof():  # there is no answer, and aiohttp has another kind of reader for that
        call.answered(response.status, kind, b"")
        return

    def finish(ended: bool) -> None:
        if not call.finished:
            call.answered(response.status, kind, b"".join(chunks), ended and size <= _core._MAX_KEEP)

    def keep(chunk: bytes) -> bytes:
        nonlocal size
        call.began()
        size += len(chunk)
        if size <= _core._MAX_KEEP:
            chunks.append(chunk)
        if inner.at_eof():
            finish(True)
        return chunk

    async def watched(read: Any) -> bytes:
        try:
            return keep(await read)
        except Exception as e:
            call.failed(e)
            raise

    class Tee(mod.StreamReader):  # type: ignore[name-defined, misc]
        """The same reader. What it doesn't have itself is looked up in the real one."""

        def __init__(self) -> None: ...

        def __getattr__(self, name: str) -> Any:
            return getattr(inner, name)

        def at_eof(self) -> bool:
            return bool(inner.at_eof())

        def set_exception(self, *args: Any, **kw: Any) -> None:
            inner.set_exception(*args, **kw)

        async def read(self, n: int = -1) -> bytes:
            return await watched(inner.read(n))

        async def readany(self) -> bytes:
            return await watched(inner.readany())

        async def readline(self, **kw: Any) -> bytes:
            return await watched(inner.readline(**kw))

        async def readuntil(self, separator: bytes = b"\n", **kw: Any) -> bytes:
            return await watched(inner.readuntil(separator, **kw))

        async def readexactly(self, n: int) -> bytes:
            return await watched(inner.readexactly(n))

        async def readchunk(self) -> tuple[bytes, bool]:
            chunk, end = await inner.readchunk()
            return keep(chunk), end

        def read_nowait(self, n: int = -1) -> bytes:
            return keep(inner.read_nowait(n))

    def closing(close: Any) -> Any:
        @functools.wraps(close)
        def closed(*args: Any) -> Any:
            finish(False)
            return close(*args)

        return closed

    response.content = Tee()
    response.close, response.release = closing(response.close), closing(response.release)


class _NoConnection:
    """aiohttp's reader tells its connection when to pause. A saved answer has none."""

    _reading_paused = False

    def __getattr__(self, name: str) -> Any:
        return lambda *args, **kw: None


def _unread(mod: ModuleType, raw: bytes) -> Any:
    """What aiohttp reads an answer from, with an answer that has already come."""
    content = mod.StreamReader(_NoConnection(), max(2**16, len(raw)), loop=asyncio.get_running_loop())
    content.feed_data(raw)
    content.feed_eof()
    return content


def _replayed(mod: ModuleType, session: Any, url: Any, saved: dict[str, Any]) -> Any:
    """A saved answer as the kind of object aiohttp gives."""
    loop, raw = asyncio.get_running_loop(), saved["body"].encode("utf-8", "surrogateescape")
    content = _unread(mod, raw)

    class Replayed(mod.ClientResponse):  # type: ignore[name-defined, misc]
        _connection = _writer = None
        _closed, _released = True, False  # aiohttp refuses to read an answer that was let go

        def __init__(self) -> None:
            self.method, self._real_url, self._url, self._session, self._loop = "POST", session._build_url(url), session._build_url(url), session, loop
            self.status, self.reason, self.content, self._body, self._history, self.cookies = saved["status"], "OK", content, raw, (), {}
            self._traces: list[Any] = []
            self._headers = mod.typedefs.CIMultiDictProxy(mod.typedefs.CIMultiDict({"content-type": saved["type"], "x-lookafter": "replayed"}))
            self._cache: dict[str, Any] = {}
            self._resolve_charset = lambda *_: "utf-8"

        def __del__(self, *_: Any) -> None: ...

        def close(self) -> None: ...

        def release(self) -> None: ...

        def raise_for_status(self) -> None: ...

    return Replayed()


def _wrap_aiohttp(mod: ModuleType, original: Any) -> Any:
    @functools.wraps(original)
    async def request(self: Any, method: str, url: Any, **kw: Any) -> Any:
        run, call = _core.current, None
        if run is not None and not _core.inside.get():  # an httpx client can use aiohttp underneath
            with contextlib.suppress(Exception):
                seen = _request(self, method, url, kw)
                call = run.open(seen) if seen else None
        if run is None or call is None:
            return await original(self, method, url, **kw)
        if call.replay:
            try:
                response = _replayed(mod, self, url, call.replay)
            except Exception:
                run.unsaved(call)  # this version of aiohttp is built in another way, so ask again
            else:
                call.answered(call.replay["status"], call.replay["type"], call.replay["body"].encode("utf-8", "surrogateescape"))
                return response
        try:
            with call.waiting():
                response = await original(self, method, url, **kw)
                call.signed(lambda: SimpleNamespace(headers=response.request_info.headers, url=SimpleNamespace(params=response.request_info.url.query)))
                stream = response.status < 400 and call.streamed
                if not stream:
                    await response.read()
        except Exception as e:
            call.failed(e)
            raise
        if stream:
            _tee(mod, response, call)
            return response
        raw = await response.read()
        if raw:
            with contextlib.suppress(Exception):
                response.content = _unread(mod, raw)  # the program can read it in pieces
        if _core.is_missing_model(response.status, raw):
            with contextlib.suppress(Exception):
                path = _core.models_path(response.url.path)
                async with await original(self, "GET", response.url.with_path(path), headers=kw.get("headers"), timeout=mod.ClientTimeout(total=5)) as r:
                    call.models = _core.model_names(await r.json(content_type=None))
        call.answered(response.status, response.headers.get("content-type", ""), raw)
        return response

    return request


# requests


def _tee_requests(response: Any, call: _core.Call) -> None:
    inner, chunks, size = response.iter_content, [], 0

    def iter_content(*args: Any, **kw: Any) -> Any:
        nonlocal size
        ended = False
        try:
            for chunk in inner(*args, **kw):
                call.began()
                size += len(chunk)
                if size <= _core._MAX_KEEP:
                    chunks.append(chunk.encode() if isinstance(chunk, str) else chunk)
                yield chunk
            ended = True
        except Exception as e:
            call.failed(e)
            raise
        finally:
            if not call.finished:
                call.answered(response.status_code, response.headers.get("content-type", ""), b"".join(chunks), ended and size <= _core._MAX_KEEP)

    def close() -> None:
        if not call.finished:  # it was read in another way, so all that's known is that there was an answer
            call.answered(response.status_code, response.headers.get("content-type", ""), b"".join(chunks), False)
        closing()

    closing = response.close
    response.iter_content, response.close = iter_content, close


def _wrap_requests(mod: ModuleType, original: Any) -> Any:
    @functools.wraps(original)
    def send(self: Any, request: Any, **kw: Any) -> Any:
        run, call = _core.current, None
        if run is not None and request.method == "POST":
            with contextlib.suppress(Exception):
                url, body = urlsplit(request.url), request.body or b""
                where = SimpleNamespace(path=url.path, netloc=url.netloc.rpartition("@")[2].encode(), params=dict(parse_qsl(url.query)))
                headers = {str(k).lower(): v.decode() if isinstance(v, bytes) else str(v) for k, v in request.headers.items()}
                call = run.open(Request("POST", where, body.encode() if isinstance(body, str) else body, headers))
        if call is None:
            return original(self, request, **kw)
        if call.replay:
            response = mod.Response()
            response.status_code, response.url, response.request, response.encoding = call.replay["status"], request.url, request, "utf-8"
            response.headers.update({"content-type": call.replay["type"], "x-lookafter": "replayed"})
            response._content = call.replay["body"].encode("utf-8", "surrogateescape")
            response._content_consumed = True
            response.raw = io.BytesIO(response._content)
            call.answered(response.status_code, call.replay["type"], response._content)
            return response
        try:
            with call.waiting():
                response = original(self, request, **kw)
                stream = kw.get("stream") and response.status_code < 400
                raw = b"" if stream else response.content
        except Exception as e:
            call.failed(e)
            raise
        if stream:
            _tee_requests(response, call)
            return response
        if _core.is_missing_model(response.status_code, raw):
            with contextlib.suppress(Exception):
                url = urlsplit(request.url)
                call.models = _core.model_names(mod.get(url._replace(path=_core.models_path(url.path)).geturl(), headers={k: v for k, v in request.headers.items() if k.lower() not in ("content-length", "content-type")}, timeout=5).json())
        call.answered(response.status_code, response.headers.get("content-type", ""), raw)
        return response

    return send


# boto3, which makes its calls with botocore


class _Copied:
    """The part of Amazon's answer that is read later. This passes a stream on as it comes, and keeps a copy."""

    def __init__(self, inner: Any, done: Any, call: _core.Call) -> None:
        self._inner, self._done, self._call, self._chunks, self._size = inner, done, call, [], 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _keep(self, chunk: bytes) -> bytes:
        self._call.began()
        self._size += len(chunk)
        if self._size <= _core._MAX_KEEP:
            self._chunks.append(chunk)
        return chunk

    def _finish(self, ended: bool) -> None:
        if not self._call.finished:
            self._done(b"".join(self._chunks), ended and self._size <= _core._MAX_KEEP)

    def stream(self, *args: Any, **kw: Any) -> Any:
        try:
            for chunk in self._inner.stream(*args, **kw):
                yield self._keep(chunk)
        except Exception as e:
            self._call.failed(e)
            raise
        self._finish(True)

    def read(self, *args: Any, **kw: Any) -> bytes:
        try:
            chunk = self._keep(self._inner.read(*args, **kw))
        except Exception as e:
            self._call.failed(e)
            raise
        if not chunk or not args or args[0] is None:
            self._finish(True)
        return chunk

    def close(self) -> None:
        self._finish(False)
        self._inner.close()


def _wrap_botocore(mod: ModuleType, original: Any) -> Any:
    def whole(raw: bytes) -> Any:
        """An answer that was already read, in the form that botocore reads again."""
        from urllib3 import HTTPResponse

        return HTTPResponse(io.BytesIO(raw), preload_content=False)

    @functools.wraps(original)
    def send(self: Any, request: Any) -> Any:
        run, call = _core.current, None
        if run is not None and request.method == "POST":
            with contextlib.suppress(Exception):
                url, body = urlsplit(request.url), request.body or b""
                where = SimpleNamespace(path=unquote(url.path), netloc=url.netloc.rpartition("@")[2].encode(), params={})
                headers = {str(k).lower(): v.decode() if isinstance(v, bytes) else str(v) for k, v in request.headers.items()}
                call = run.open(Request("POST", where, body.encode() if isinstance(body, str) else body, headers))
        if call is None:
            return original(self, request)
        if call.replay:
            raw, kind = call.replay["body"].encode("utf-8", "surrogateescape"), call.replay["type"]
            call.answered(call.replay["status"], kind, raw)
            headers = {"content-type": kind, "content-length": str(len(raw)), "x-lookafter": "replayed"}
            return mod.botocore.awsrequest.AWSResponse(request.url, call.replay["status"], headers, whole(raw))
        try:
            with call.waiting():
                response = original(self, request)
                status, kind = response.status_code, response.headers.get("content-type", "")
                stream = status < 400 and "eventstream" in kind
                raw = b"" if stream else response.content
        except Exception as e:
            call.failed(e)
            raise
        if stream:
            response.raw = _Copied(response.raw, lambda raw, ended: call.answered(status, kind, raw, ended), call)
        else:
            response.raw = whole(raw)
            call.answered(status, kind, raw)
        return response

    return send


# Putting the hooks in

_HTTPX = [("Client", "send", _core.wrap_sync), ("AsyncClient", "send", _core.wrap_async)]
_HOOKS: dict[str, list[tuple[str, str, Any]]] = {
    "httpx2": _HTTPX,
    "httpx": _HTTPX,
    "aiohttp": [("ClientSession", "_request", _wrap_aiohttp)],
    "requests": [("Session", "send", _wrap_requests)],
    "botocore.httpsession": [("URLLib3Session", "send", _wrap_botocore)],
}


def _hook(mod: ModuleType) -> None:
    for name, method, wrap in _HOOKS.get(mod.__name__, ()):
        cls = getattr(mod, name, None)
        if cls is not None and hasattr(cls, method) and all(cls is not c for c, _, _ in _originals):
            _originals.append((cls, method, getattr(cls, method)))
            setattr(cls, method, wrap(mod, getattr(cls, method)))


class _Late:
    """Waits for the program to load one of them, so lookafter loads nothing that the program doesn't."""

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        if name not in _HOOKS:
            return None
        sys.meta_path.remove(self)  # type: ignore[arg-type]
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)  # type: ignore[arg-type]
        if spec is None or spec.loader is None:
            return spec
        load = spec.loader.exec_module

        def exec_module(module: ModuleType) -> None:
            load(module)
            if _core.current:
                _hook(module)

        with contextlib.suppress(AttributeError):
            spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


_late = _Late()


def install() -> bool:
    """False if none of them is installed, so there is nothing to watch."""
    for name in _HOOKS:
        if name in sys.modules:
            _hook(sys.modules[name])
    if _late not in sys.meta_path:
        sys.meta_path.insert(0, _late)  # type: ignore[arg-type]
    return any(name in sys.modules or importlib.util.find_spec(name.partition(".")[0]) for name in _HOOKS)


def uninstall() -> None:
    if _late in sys.meta_path:
        sys.meta_path.remove(_late)  # type: ignore[arg-type]
    while _originals:
        cls, method, original = _originals.pop()
        setattr(cls, method, original)
