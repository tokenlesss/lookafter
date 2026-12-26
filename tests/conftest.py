"""A stand-in model service on this machine. Nothing here talks to a real provider."""

import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import lookafter
from lookafter import _core, _for_agents


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128  # the usual 5 refuses calls that a test makes at the same moment, when the computer is busy


class Service:
    def __init__(self):
        self.replies, self.requests, self.default = [], [], None
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self):
                n = int(self.headers.get("content-length") or 0)
                body = self.rfile.read(n)
                service.requests.append((self.command, self.path, body))
                if self.command == "GET":
                    status, kind, out = 200, "application/json", {"data": [{"id": "old-model", "created": 1}, {"id": "new-model", "created": 9}]}
                else:
                    status, kind, out = service.replies.pop(0) if service.replies else service.default
                raw = out if isinstance(out, bytes) else json.dumps(out).encode()
                self.send_response(status)
                self.send_header("content-type", kind)
                if "gzip" in self.headers.get("accept-encoding", ""):
                    raw = gzip.compress(raw)
                    self.send_header("content-encoding", "gzip")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = answer

            def log_message(self, *a):
                pass

        self.http = _Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()

    @property
    def paid(self):
        return sum(m == "POST" for m, _, _ in self.requests)


@pytest.fixture
def service():
    s = Service()
    yield s
    s.http.shutdown()
    s.http.server_close()


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("LOOKAFTER", "CI", "DO_NOT_TRACK", "AGENT", *_for_agents._MARKS):  # a coding agent may run these tests
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))  # never the real usage counts
    monkeypatch.setattr(_core, "from_command", None)
    yield
    lookafter.stop()
