"""Keys that a program uses in other ways than in a header, and keys that a tool finds. None of them is written down, and other text stays as it is."""

import asyncio
import base64
import json
import sys
import time
from types import SimpleNamespace

import pytest
from test_lookafter import JSON, SSE, anthropic
from test_secrets import HI, key, left, post  # noqa: F401 (post is a fixture)

import lookafter
from lookafter import _core, _keys

A, B = key(40).replace("/", "a").replace("+", "b"), key(40, seed=2).replace("/", "a").replace("+", "b")
KNOWN = {
    "Anthropic": "sk-ant-api03-" + A, "OpenAI": "sk-proj-" + A, "Google": "AIza" + A[:35], "Google, new": "AQ.Ab8RN6" + A, "xAI": "xai-" + A + B, "Perplexity": "pplx-" + A + B[:8], "NVIDIA": "nvapi-" + A + B[:24], "Cerebras": "csk-" + (A + B[:8]).lower(),
    "Tavily": "tvly-dev-" + A[:32], "Replicate": "r8_" + A[:37], "LangSmith": "lsv2_pt_" + "0a1b2c3d" * 4 + "_0a1b2c3d4e", "Pinecone": "pcsk_" + A[:6] + "_" + A + B[:23], "Firecrawl": "fc-" + "0a1b2c3d" * 4, "Groq": "gsk_" + A, "Hugging Face": "hf_" + A[:34],
    "GitHub": "ghp_" + A[:36], "GitLab": "glpat-" + A[:20], "npm": "npm_" + A[:36], "PyPI": "pypi-AgEIcHlwaS5vcmc" + A + B, "Stripe": "sk_live_" + A, "Stripe, organization": "sk_org_live_" + A, "SendGrid": "SG." + A[:22] + "." + A + "abc", "Slack": "xoxb-" + A, "Slack app": "xapp-1-A0" + A,
    "Notion": "ntn_" + A, "Linear": "lin_api_" + A, "Amazon": "AKIA" + "A1B2C3D4E5F6G7H8", "Amazon, temporary": "ASIA" + "A1B2C3D4E5F6G7H8", "sign-in token": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOjEyMzQ1Njc4OTB9." + A, "sign-in token without its end": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOjEyMzQ1Njc4OTB9",
}  # fmt: skip


def readable(text, *keys):
    return [k for k in keys for i in range(len(k) - 9) if k[i : i + 10] in text]


# What stands around a key


@pytest.mark.parametrize("before", [" ", "\n", "\t", "\r\n", "\f", "\b", "\x00", "\xa0", "=", ":", '"', "'", "/", "：", "钥", "%3D", "%22", "\x1b[32m", "\x1b[0;1;31m", "\x1b[38;2;1;2;3m", "\x1b[m", "\x1b[01;31m\x1b[K"])
def test_a_key_after_any_character(before):
    """In JSON a line break is \\n, so a key on a line of its own comes after the letter n. A tool's result can be JSON inside that."""
    for secret in KNOWN.values():
        text = f"x{before}{secret}{before}y"
        for full in (text, repr(text), json.dumps(text), json.dumps(text, ensure_ascii=False), json.dumps(json.dumps({"out": text}), ensure_ascii=False), json.dumps(json.dumps(json.dumps(text)))):
            assert not readable(_keys.hide(full), secret), full


def test_a_file_with_keys_that_a_tool_prints(post, tmp_path, capsys):  # noqa: F811
    lookafter.start()
    said = "keys:\n" + "\n".join(KNOWN.values()) + "\n\x1b[32m" + KNOWN["Anthropic"] + "\x1b[0m"
    for got in (said, json.dumps({"out": said})):
        talk = [*HI["messages"], {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": got}]}]
        post({}, anthropic(f"I see:\n{KNOWN['OpenAI']}"), {**HI, "messages": talk})
    assert left(tmp_path, capsys, *[k for name, k in KNOWN.items() if name != "sign-in token without its end"]) == []


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        (f"postgres://app:{A}@db.example.com:5432/shop", A),
        (f"https://{A[:20]}:{B[:20]}@gateway.example.com/v1", B[:20]),
        (f"redis://:{A}@cache:6379/0", A),
        (f'SHOP_API_KEY="{A}"', A),
        (f"export DB_PASSWORD={A[:20]}", A[:20]),
        (f"NPM_TOKEN = '{A}'", A),
        ("DB_PASS=Sup3r!Secret", "Sup3r!Secret"),
        (f"# .env\nMODE=fast\nAWS_SECRET_ACCESS_KEY={A}\nNAME=x", A),
        (f"STRIPE_KEY_LIVE={A}", A),
        (f"deploy --verbose --api-key {A} now", A),
        (f"deploy --shop-token={A}", A),
        (json.dumps(["deploy", "--password", "Sup3r!Secret", "now"]), "Sup3r!Secret"),
        (json.dumps({"command": f"curl -H 'Authorization: Bearer {A}' -H \"x-api-key: {B}\" https://example.com"}), A),
        (f'curl -H "X-Api-Key: {B}" https://example.com', B),
    ],
)
def test_passwords_in_addresses_and_env_files(text, secret):
    for full in (text, json.dumps(text), json.dumps(json.dumps({"out": text}))):
        out = _keys.hide(full)
        assert not readable(out, secret), out
        assert "[key hidden]" in out


ORDINARY = [
    "the risk-assessment-of-the-new-plan, a task-list-for-the-next-week, mask-image-for-the-header",
    "http://localhost:8080/a@b https://example.com:443/x user@example.com git@github.com:a/b.git npm:@types/node@20.1.0",
    "MAX_TOKENS=100000000 PWD=/home/ann/project2024x HOTKEY=ctrl SORT_KEY=created_at",
    'API_KEY = os.getenv("OPENAI_API_KEY")\nclient = OpenAI(api_key=os.environ["OPENAI_API_KEY"], token=settings.token)',
    "SECRET_KEY = settings.SECRET_KEY; TOKEN=$GITHUB_TOKEN; API_KEY=<your key>; API_KEY = your-api-key-here",
    'NAME_OF_TOKEN = "ANTHROPIC_AUTH_TOKEN"',
    "next_page_token=CAUQAA1234567890abcd, key: PROJ-1234, issue key=customfield_10002, token count: 1234567890",
    "commit 9b0e1003def63f21bc64cf2a697eb65ed46e1c9f, id 123e4567-e89b-12d3-a456-426614174000, sha256:0a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f9",
    "deploy --api-key $API_KEY --token your-own-token --max-tokens 100000000 --sort-key created_at_2024 --password, Bearer authentication-is-needed, api-key: required",
    "hf_hub_download_with_many_retries npm_config_registry_with_a_long_name eyJ eyJhbGciOiJIUzI1NiJ9 AQ.1 SG.2",
]


@pytest.mark.parametrize("text", ORDINARY)
def test_ordinary_text_stays(text):
    for full in (text, json.dumps(text), json.dumps(json.dumps(text))):
        assert _keys.hide(full) == full


REPEATED = ["eyJ-", "eyJaaaaaaaaaaa-", "eyJaaaaaaaaaa.", "eyJaaaaaaaaaa.eyJaaaaaaaaaa.", "SG.", "SG.aaaaaaaaaaaaaaaaaaaaa-", "://", "://a:", "://" + "a" * 90, "://a:" + "b" * 290 + " ", "sk_live_", "npm_", "AQ.A", "KEY=", "--", "--a-a-", "--a-token ", "--token", "Bearer ", "pi-key: ", "KEY=a1aaaaaaaaaaaaaaa(", "SECRET=\\\\", "\\n\\t", "\x1b[1m", "%3D", "a", " "]


@pytest.mark.parametrize("part", REPEATED)
def test_hiding_stays_quick(part):
    text = part * (1_000_000 // len(part))
    start = time.process_time()  # not the time of other programs on a busy machine
    _keys.hide(text, [A, B])
    _keys.in_code(text)
    assert time.process_time() - start < 5


# Where a program uses a key

TOOL_SERVERS = {
    "Anthropic": {"mcp_servers": [{"type": "url", "name": "files", "url": f"https://mcp.example.com/sse?token={B}", "authorization_token": A}]},
    "in the path": {"mcp_servers": [{"type": "url", "name": "files", "url": f"https://mcp.example.com/s/{A}/mcp"}]},
    "OpenAI": {"tools": [{"type": "mcp", "server_label": "x", "server_url": "https://mcp.example.com", "authorization": A, "headers": {"X-Workspace": B, "Accept": "application/json"}}]},
    "Gemini": {"tools": [{"mcpServers": [{"streamableHttpTransport": {"headers": {"Authorization": f"Bearer {A}"}}}]}]},
    "Azure": {"data_sources": [{"type": "azure_search", "parameters": {"authentication": {"type": "api_key", "key": A}, "embedding_dependency": {"authentication": {"type": "api_key", "key": B}}}}]},
    "LiteLLM": {"api_key": A, "aws_secret_access_key": B},
    "a list of headers": {"tools": [{"type": "shell", "headers": [{"name": "X-Any", "value": A}]}]},
    "JSON as text": {"vertex_credentials": json.dumps({"type": "service_account", "client_secret": A})},
}


@pytest.mark.parametrize("name", TOOL_SERVERS)
def test_keys_that_go_along_for_another_service(post, tmp_path, capsys, name):  # noqa: F811
    lookafter.start()
    post({}, anthropic("ok"), HI | TOOL_SERVERS[name])
    post({}, (424, JSON, {"error": {"message": f"The server refused {A} and {B}"}} if B in str(TOOL_SERVERS[name]) else {"error": {"message": f"The server refused {A}"}}), HI | TOOL_SERVERS[name])
    assert left(tmp_path, capsys, A, *[B] * (B in str(TOOL_SERVERS[name]))) == []


def test_what_only_has_the_name_of_a_key_stays(post, tmp_path):  # noqa: F811
    lookafter.start()
    schema = {"type": "object", "properties": {"key": {"type": "string", "description": "such as customer_segment_2024"}, "token": {"type": "string", "default": "customer_support"}}, "required": ["key"]}
    talk = [*HI["messages"], {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "get", "input": {"key": "PROJ-1234567890", "token": "a1b2c3d4e5f6a7b8c9"}}]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}]
    more = {"tools": [{"name": "get", "input_schema": schema}], "filters": {"key": "customer_segment_2024"}, "prompt_cache_key": "session-a1b2c3d4e5f6", "max_tokens": 100000000, "metadata": {"author": "Ann Example 2nd edition"}}
    post({}, anthropic("ok"), HI | more | {"messages": talk})
    lookafter.stop()
    assert "[key hidden]" not in next((tmp_path / ".lookafter" / "runs").glob("*.jsonl")).read_text("utf-8")


def test_keys_on_the_command_line(post, tmp_path, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sys, "argv", ["agent.py", "--api-key", A, f"--token={B}", f"SHOP_API_KEY={A[::-1]}", "--db", f"postgres://app:{B[::-1]}@db/x", "--max-tokens", "100000000", "ordinary", "words", "--mode", "interactive"])
    lookafter.start(max_calls=1)
    post({}, anthropic("ok"))
    with pytest.raises(lookafter.Stopped) as e:
        post({}, anthropic("ok"))
    assert not readable(str(e.value), A, B)
    assert "--max-tokens 100000000 ordinary words --mode interactive" in (tmp_path / ".lookafter" / "last.md").read_text("utf-8")
    assert left(tmp_path, capsys, A, B, A[::-1], B[::-1]) == []


def test_keys_on_the_command_line_of_lookafter_run(post, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(_core, "from_command", {"max_calls": 1})
    monkeypatch.setattr(_core, "program", ["agent.py", "--api-key", A, "go"])
    lookafter.start(max_calls=1)
    post({}, anthropic("ok"))
    with pytest.raises(lookafter.Stopped, match=r"--max-calls 5 agent.py --api-key \"\[key hidden\]\" go|--api-key \[key hidden\] go"):
        post({}, anthropic("ok"))
    lookafter.stop()
    assert not readable(capsys.readouterr().err, A)


def test_keys_in_the_environment(post, tmp_path, capsys, monkeypatch):  # noqa: F811
    lookafter.start()  # before the program reads its .env file
    post({}, anthropic("ok"))
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", A)
    monkeypatch.setenv("DB_PASSWORD", "Sup3rS3cret")
    monkeypatch.setenv("SHOP_TOKEN", B)
    (tmp_path / "secret_2024_file.json").write_text("{}")
    for name, value in {"GOOGLE_APPLICATION_CREDENTIALS": str(tmp_path / "secret_2024_file.json"), "MAX_TOKENS": "100000000", "OPENAI_API_KEY": "not-needed", "TOKENIZERS_PARALLELISM": "false-1234567890abc"}.items():
        monkeypatch.setenv(name, value)
        assert value not in _keys.around()
    post({}, anthropic(f"The values are {A}, Sup3rS3cret and {B}."), HI | {"system": f"{A} Sup3rS3cret {B}"})
    assert left(tmp_path, capsys, A, "Sup3rS3cret", B) == []


BASIC = base64.b64encode(f"user:{A}".encode()).decode()


@pytest.mark.parametrize("way", ["call", "client", "own class", "async", "address"])
def test_a_sign_in_that_httpx_adds_at_the_last_moment(service, tmp_path, monkeypatch, capsys, way):
    http = pytest.importorskip("httpx2")
    monkeypatch.chdir(tmp_path)

    class Own(http.Auth):
        def auth_flow(self, request):
            request.headers["Authorization"] = f"Bearer {A}"
            yield request

    said = f"refused: {A} {BASIC}" if way != "own class" else f"refused: {A}"
    service.default = 401, JSON, {"error": {"message": said}}
    url = service.url + "/messages"
    lookafter.start()
    if way == "async":

        async def go():
            async with http.AsyncClient(auth=("user", A)) as c:
                await c.post(url, json=HI)

        asyncio.run(go())
    else:
        with http.Client(auth={"client": ("user", A), "own class": Own()}.get(way)) as c:
            c.post(url.replace("://", f"://user:{A}@") if way == "address" else url, json=HI, **({"auth": ("user", A)} if way == "call" else {}))
    assert left(tmp_path, capsys, A, BASIC) == []


@pytest.mark.parametrize("way", ["params", "raise", "no params", "auth", "client"])
def test_a_sign_in_that_aiohttp_adds(service, tmp_path, monkeypatch, capsys, way):
    aiohttp = pytest.importorskip("aiohttp")
    monkeypatch.chdir(tmp_path)
    auth = aiohttp.BasicAuth("user", A)
    service.default = 401, JSON, {"error": {"message": f"refused: {A}" + (f" {BASIC}" if way in ("auth", "client") else "")}}
    lookafter.start()

    async def go():
        async with aiohttp.ClientSession(auth=auth if way == "client" else None, raise_for_status=way == "raise") as s:
            more = {"params": {"key": A}} if way in ("params", "raise") else {"auth": auth} if way == "auth" else {"params": None}
            async with s.post(service.url + "/messages" + (f"?key={A}" if way == "no params" else ""), json=HI, **more) as r:
                return await r.json()

    if way == "raise":
        with pytest.raises(aiohttp.ClientResponseError):
            asyncio.run(go())
    else:
        assert "refused" in asyncio.run(go())["error"]["message"]
    assert left(tmp_path, capsys, A, BASIC) == []


def test_a_server_that_meets_many_keys(post, tmp_path):  # noqa: F811
    """Each user of a server can have an own key. Looking for thousands of them would slow it down."""
    lookafter.start()
    for n in range(_core._MAX_KEYS + 20):
        post({"x-api-key": f"{n:03}{A}"}, anthropic("ok"))
    assert len(_core.current.secrets) == _core._MAX_KEYS
    assert f"{n:03}{A}" in _core.current.secrets


# Crashes


@pytest.mark.parametrize("calls", [0, 1])
def test_a_key_that_a_function_was_given(post, tmp_path, capsys, monkeypatch, calls):  # noqa: F811
    lookafter.start()
    monkeypatch.setattr(_core, "_old_hook", lambda *a: None)  # Python's own, which shows the error as it is
    if calls:
        post({}, anthropic("ok"))

    class Shop:
        def __init__(self, token):
            self.token = token

        def go(self):
            raise RuntimeError(f"the shop refused {self.token}")

    def connect(api_key):
        try:
            Shop(B).go()
        except RuntimeError as e:
            raise ValueError(f"no shop for {api_key}: {e}") from e

    with pytest.raises(ValueError, match="no shop") as e:
        connect(A)
    _core._on_crash(ValueError, e.value, e.tb)
    assert left(tmp_path, capsys, A, B) == []


def test_a_key_in_the_line_that_crashed(tmp_path, capsys, monkeypatch):
    (tmp_path / "agent.py").write_text(f'def Client(api_key): pass\nClient(api_key="{A}", retries=5)\n')
    lookafter.start()
    monkeypatch.setattr(_core, "_old_hook", lambda *a: None)
    with pytest.raises(TypeError) as e:
        exec(compile((tmp_path / "agent.py").read_text(), str(tmp_path / "agent.py"), "exec"), {})
    _core._on_crash(TypeError, e.value, e.tb)
    assert left(tmp_path, capsys, A) == []


def test_a_key_without_a_name_in_a_line_of_code():
    assert _keys.in_code(f"    client = Client('{A}')") == [A]
    for text in ('row["customerRecord2024Export"]', 'model="claude-haiku-4-5-20251001"', 'f("123e4567-e89b-12d3-a456-426614174000")', 'File "/Users/ann/Projects2024/agent2v3x4y5Z6.py", line 3', 'KeyError: "TotalRevenueQ3FY2026"'):
        assert _keys.in_code(text) == [], text


# Answers that a test made by hand


@pytest.mark.parametrize("way", ["sync", "async"])
def test_an_answer_made_by_hand_has_no_request(tmp_path, monkeypatch, way):
    """People replace `send` in their own tests. httpx raises an error when someone asks such an answer for its request."""
    http = pytest.importorskip("httpx2")
    monkeypatch.chdir(tmp_path)
    request = http.Request("POST", "https://api.anthropic.com/v1/messages", json=HI)

    def answer(self, request, **kw):
        return http.Response(200, json=anthropic("ok")[2])

    async def later(self, request, **kw):
        return answer(self, request)

    lookafter.start()
    got = asyncio.run(_core.wrap_async(http, later)(None, request)) if way == "async" else _core.wrap_sync(http, answer)(None, request)
    assert got.status_code == 200
    assert _core.current.calls == 1


# Saved answers


def anthropic_stream(text):
    start = {"type": "message_start", "message": {"id": "m", "model": "claude-haiku-4-5", "usage": {"input_tokens": 5, "output_tokens": 1}}}
    pieces = [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[i : i + 4]}} for i in range(0, len(text), 4)]
    return [start, {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}, *pieces, {"type": "message_stop"}]


def chat_stream(text, tool=False):
    def one(piece):
        return {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "f", "arguments": piece}}]} if tool else {"content": piece}

    text = json.dumps({"q": text}) if tool else text
    return [{"model": "gpt-5", "choices": [{"index": 0, "delta": one(text[i : i + 5]) if i == 0 or not tool else {"tool_calls": [{"index": 0, "function": {"arguments": text[i : i + 5]}}]}}]} for i in range(0, len(text), 5)]


@pytest.mark.parametrize("way", ["Anthropic", "OpenAI", "a tool call", "escapes", "slashes", "an address", "no key"])
@pytest.mark.parametrize("known", [True, False])
def test_an_answer_with_a_key_is_not_saved(post, tmp_path, way, known):  # noqa: F811
    secret = {"slashes": f"{A[:20]}/{A[20:]}", "an address": A}.get(way, A if known else KNOWN["Anthropic"])
    if not known and way == "slashes":
        pytest.skip("such a key has no form of its own")
    said = f"It is {f'postgres://app:{secret}@db/x' if way == 'an address' else 'nowhere' if way == 'no key' else secret}."
    path, body = ("/chat/completions", HI | {"model": "gpt-5", "stream": True}) if way in ("OpenAI", "a tool call") else ("/messages", HI)
    raw = json.dumps(anthropic(said)[2])
    reply = {
        "Anthropic": (200, SSE, "".join(f"data: {json.dumps(e)}\n\n" for e in anthropic_stream(said)).encode()),
        "OpenAI": (200, SSE, ("".join(f"data: {json.dumps(e)}\n\n" for e in chat_stream(said)) + "data: [DONE]\n\n").encode()),
        "a tool call": (200, SSE, ("".join(f"data: {json.dumps(e)}\n\n" for e in chat_stream(said, True)) + "data: [DONE]\n\n").encode()),
        "escapes": (200, JSON, raw.replace(secret, "".join(f"\\u{ord(c):04x}" for c in secret)).encode()),
        "slashes": (200, JSON, raw.replace("/", "\\/").encode()),
    }.get(way, (200, JSON, raw.encode()))
    lookafter.start()
    post({"x-api-key": secret} if known else {}, reply, body, path)
    lookafter.stop()
    assert len(list((tmp_path / ".lookafter").glob("replay/*"))) == (way == "no key")


def test_a_password_in_the_address_of_amazons_service():
    hook = pytest.importorskip("lookafter._hooks")._wrap_botocore
    seen = []
    lookafter.start()
    run = _core.current
    run.open = lambda request: seen.append(request.url.netloc)
    hook(None, lambda self, request: "answer")(None, SimpleNamespace(method="POST", url=f"https://user:{A}@bedrock.example.com/model/x/converse", body=b"{}", headers={}))
    assert seen == [b"bedrock.example.com"]
