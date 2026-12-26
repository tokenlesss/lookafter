"""No part of a key ends up in a file or on the screen, wherever a service or a tool repeats it."""

import json
import random
import string
import time

import pytest
from test_lookafter import JSON, anthropic, loop_messages

import lookafter
from lookafter import _core, _record

CHARS = string.ascii_letters + string.digits + "/+"
HI = {"model": "claude-haiku-4-5", "messages": [{"role": "user", "content": "hi"}]}


def key(n, start="", seed=1):
    return start + "".join(random.Random(seed).choices(CHARS, k=n))


def left(tmp_path, capsys, *keys):
    """The parts of the keys that can be read somewhere. Eight characters in a row are a part."""
    lookafter.stop()
    shown = capsys.readouterr()
    places = {"screen": shown.out + shown.err} | {str(f.relative_to(tmp_path)): f.read_text("utf-8") for f in (tmp_path / ".lookafter").rglob("*") if f.is_file()}
    assert "[key hidden]" in "".join(places.values())
    text = {name: t.replace("\\/", "/") for name, t in places.items()}
    return sorted({(name, k[i : i + 8]) for name, t in text.items() for k in keys for i in range(len(k) - 7) if k[i : i + 8] in t})


@pytest.fixture
def post(service, tmp_path, monkeypatch):
    http = pytest.importorskip("httpx2")
    monkeypatch.chdir(tmp_path)

    def send(headers, reply, body=HI, path="/messages"):
        service.replies.append(reply)
        with http.Client() as c:
            return c.post(service.url + path, headers=headers, json=body)

    return send


HEADERS = ["x-amz-security-token", "Authorization", "x-api-key", "api-key", "x-goog-api-key", "Ocp-Apim-Subscription-Key", "Helicone-Auth", "x-portkey-api-key", "cf-aig-authorization", "Proxy-Authorization", "Cookie", "X-Gateway-Token"]


@pytest.mark.parametrize("slash", ["/", "\\/"])
@pytest.mark.parametrize("header", HEADERS)
def test_a_service_that_repeats_the_headers(post, tmp_path, capsys, header, slash):
    """Amazon does this when a signature is wrong, so that people can compare. Some servers write / as \\/ in JSON."""
    secret = key(400)
    said = json.dumps({"message": f"The signature doesn't match. The Canonical String for this request should have been\n'POST\n/model/x/converse\n\n{header.lower()}:{secret}\n\nhost'"}).replace("/", slash)
    lookafter.start()
    assert post({header: f"Bearer {secret}" if "uth" in header else secret}, (403, JSON, said.encode())).status_code == 403
    assert left(tmp_path, capsys, secret) == []


@pytest.mark.parametrize(("at", "word"), [(2_000, "word "), (10_000, "word "), (20_000 // 3, "词")])  # the last one is 20,000 bytes
@pytest.mark.parametrize("known", [True, False])
def test_a_key_where_a_long_error_is_cut(post, tmp_path, capsys, at, word, known):
    secret = key(60) if known else key(60, "sk-").replace("/", "a").replace("+", "b")
    lookafter.start()
    for before in (10, 30, 55):
        said = f"{(word * at)[: at - before]} {secret} {secret}"
        post({"x-api-key": secret if known else "something-else"}, (400, "text/plain", said.encode()))
    assert left(tmp_path, capsys, secret) == []


@pytest.mark.parametrize("first", ["long", "short"])
def test_a_key_that_begins_with_another_one(post, tmp_path, capsys, first):
    short = key(20)
    long = short + key(30, seed=2)
    lookafter.start()
    post({"Authorization": f"Bearer {long}", "x-api-key": short} if first == "long" else {"Authorization": f"Bearer {short}", "x-api-key": long}, (400, "text/plain", f"{long} and {short}".encode()))
    assert left(tmp_path, capsys, short, long) == []


def test_a_key_with_another_kind_of_key_inside(post, tmp_path, capsys):
    secret = f"{key(12)}.{'sk-' + 'a1b2c3d4' * 4}.{key(12, seed=2)}"
    lookafter.start()
    post({"x-api-key": secret}, (400, "text/plain", f"wrong key {secret}".encode()), HI | {"messages": [{"role": "user", "content": f"why is {secret} wrong?"}]})
    assert left(tmp_path, capsys, secret) == []


KEYS = ["ASIA" + "A1B2C3D4E5F6G7H8", "AKIA" + "A1B2C3D4E5F6G7H8", "ABSK" + key(120).replace("+", "x") + "==", "bedrock-api-key-" + key(200), "hf_" + "aBcDeFgHiJ" * 3 + "kLmN", "ya29." + "a0AfB_-x" * 10]


@pytest.mark.parametrize("secret", KEYS)
def test_a_key_that_a_tool_found(post, tmp_path, capsys, secret):
    """Such as in a file it read. Nobody knows it, so only its form gives it away."""
    lookafter.start()
    talk = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]}]
    for before in (0, 1_990, 199_990):
        got = f"{'word ' * (before // 5)} {secret} end"
        post({}, anthropic("ok"), HI | {"messages": [*talk, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": got}]}]})
    assert left(tmp_path, capsys, secret) == []


def test_words_that_only_look_a_bit_like_keys_stay(post, tmp_path):
    lookafter.start()
    said = "hf_hub_download_with_many_retries ASIAN countries ABSKURDITY bedrock-api-key-id"
    post({}, anthropic(said))
    lookafter.stop()
    assert said in (tmp_path / ".lookafter" / "last.md").read_text("utf-8")


def test_the_whole_way_with_temporary_amazon_keys(service, tmp_path, capsys, monkeypatch):
    boto3 = pytest.importorskip("boto3")
    monkeypatch.chdir(tmp_path)
    token = key(900)
    client = boto3.client("bedrock-runtime", region_name="us-east-1", endpoint_url=service.url.removesuffix("/v1"), aws_access_key_id=KEYS[0], aws_secret_access_key=key(40, seed=3), aws_session_token=token)
    lookafter.start()
    service.replies.append((403, JSON, {"message": f"The Canonical String for this request should have been\n'POST\nx-amz-security-token:{token}\n' Credential={KEYS[0]}/20261225"}))
    with pytest.raises(Exception, match="Canonical"):
        client.converse(modelId="us.anthropic.claude-haiku-4-5-20251001-v1:0", messages=[{"role": "user", "content": [{"text": "hi"}]}])
    assert left(tmp_path, capsys, token, KEYS[0]) == []


def test_the_key_of_another_service(post, tmp_path, capsys):
    """An agent that uses two services, and a tool that prints the settings for both."""
    lookafter.start()
    first, second = key(40), key(40, seed=2)
    for own in (first, second):
        post({"x-api-key": own}, anthropic(f"The first is {first}"), HI | {"system": own})
    assert left(tmp_path, capsys, first, second) == []


def test_a_loop_with_a_key_in_the_arguments(post, tmp_path, capsys):
    secret = key(40, "sk-").replace("/", "a").replace("+", "b")
    talk = loop_messages(6, args=lambda i: {"why": "x" * 25, "key": secret})
    lookafter.start()
    with pytest.raises(lookafter.Stopped) as e:
        post({"x-api-key": "something-else"}, anthropic("ok"), HI | {"messages": talk})
    assert secret[:8] not in str(e.value)
    lookafter.stop()


def test_amazons_signatures_are_not_collected(post, tmp_path):
    """There is a new one for each call, and a server makes many calls."""
    lookafter.start()
    for n in range(3):
        post({"Authorization": f"AWS4-HMAC-SHA256 Credential={KEYS[0]}/20261225, Signature={n}" + "a" * 60}, anthropic("ok"))
    assert not [s for s in _core.current.secrets if s.startswith("AWS4")]


def test_a_crash_with_a_key_in_its_text(post, tmp_path, capsys, monkeypatch):
    secret = key(60)
    lookafter.start()
    post({"x-api-key": secret}, anthropic("ok"))
    error = ValueError("word " * 1_994 + f"{secret} {secret}")
    monkeypatch.setattr(_core, "_old_hook", lambda *a: None)  # Python's own, which shows the error as it is
    _core._on_crash(ValueError, error, None)
    assert left(tmp_path, capsys, secret) == []


def pem(kind="PRIVATE KEY", lines=8, headers=""):
    return "\n".join([f"-----BEGIN {kind}-----", *headers.splitlines(), *(key(64, seed=n) for n in range(1, lines)), key(21, seed=99) + "=", f"-----END {kind}-----"])


LINES = {
    "as it is": lambda t: t,
    "Windows": lambda t: t.replace("\n", "\r\n"),
    "JSON": json.dumps,
    "JSON in JSON": lambda t: json.dumps(json.dumps({"private_key": t})),
    "with line numbers": lambda t: "\n".join(f"{n:6}\t{line}" for n, line in enumerate(t.split("\n"), 9)),
    "with arrows": lambda t: "\n".join(f"{n}→{line}" for n, line in enumerate(t.split("\n"), 98)),
    "quoted": lambda t: "\n".join(f"> {line}" for line in t.split("\n")),
    "indented": lambda t: t.replace("\n", "\n    "),
    "one line": lambda t: t.replace("\n", " "),
    "no lines": lambda t: t.replace("\n", ""),
}


@pytest.mark.parametrize("way", LINES)
@pytest.mark.parametrize("cut", [0, 23, 60, 200])
def test_a_private_key_in_any_form(way, cut):
    for kind, headers in (("PRIVATE KEY", ""), ("OPENSSH PRIVATE KEY", ""), ("RSA PRIVATE KEY", "Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,0A1B2C3D\n"), ("PGP PRIVATE KEY BLOCK", "Version: GnuPG v2\n")):
        text = pem(kind, headers="" if way == "no lines" else headers)  # no program can read headers without lines
        shown = LINES[way](text[: len(text) - cut])
        for full in (f"before {shown} and after", json.dumps({"a": f"before {shown}", "b": "after"}, ensure_ascii=False)):
            out = _record.hide(full)
            assert "before" in out and "after" in out and "[key hidden]" in out
            assert not [part for n in range(1, 8) for part in (key(64, seed=n)[:20], key(64, seed=n)[-20:]) if part in out]
            if full[0] == "{":
                assert json.loads(out)["b"] == "after"


@pytest.mark.parametrize("text", ["-----BEGIN PRIVATE KEY-----", "A key starts with -----BEGIN PRIVATE KEY----- and ends with -----END PRIVATE KEY-----.", "-----BEGIN PRIVATE KEY-----\n...\n-----END PRIVATE KEY-----", "-----BEGIN CERTIFICATE-----\n" + key(64), "-----BEGIN PUBLIC KEY-----\n" + key(64)])
def test_what_is_no_private_key_stays(text):
    assert _record.hide(text) == text


@pytest.mark.parametrize("part", ["-----BEGIN PRIVATE KEY-----", "-----BEGIN PRIVATE KEY-----\n", "-----BEGIN PRIVATE KEY-----\\n", "-----BEGIN ", "-----BEGIN RSA ", "-----", "-----BEGIN PRIVATE KEY-----" + "A" * 15 + " ", "-----BEGIN PRIVATE KEY-----a: 1\n", "a: 1 ", "a: b c ", "\\", "12\t", "sk-", "A" * 40 + " "])
def test_hiding_is_quick(part):
    text = "-----BEGIN PRIVATE KEY-----" + part * (1_000_000 // len(part))
    start = time.perf_counter()
    _record.hide(text)
    assert time.perf_counter() - start < 3


def test_a_private_key_that_a_tool_reads(post, tmp_path, capsys):
    text = pem()
    parts = [key(64, seed=n)[:24] for n in range(1, 8)]
    talk = [{"role": "user", "content": "deploy"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "key.pem"}}]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": text}]}]
    lookafter.start()
    post({"x-api-key": "something-else"}, anthropic(f"The key is {text[:300]}"), {**HI, "messages": talk})
    assert left(tmp_path, capsys, *parts) == []
