"""Finds the keys in a text and in what a program uses, so that lookafter never writes them down.

A key is found in one of two ways: by its form, such as sk-..., or because lookafter has seen where the program uses it. In a
conversation only the form counts, because a tool can have an argument called "key" that is no secret.
"""

from __future__ import annotations

import base64
import contextlib
import functools
import os
import re
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import parse_qsl, quote, urlsplit

from . import _wire

# What can stand between two lines of a private key: also as JSON, twice as JSON, or with the line numbers that coding agents see.
_GAP = r"(?:\\++[nrt]|[\s→|>:]){0,16}+(?:\d{1,6}(?:\\++t|[\s→|>:]){1,4}+)?+"
# How keys start, and what comes after that.
_FORMS = (
    *((start, r"[\w-]{16,}") for start in ("sk-", "pk-", "rk-")),
    *((start, r"\w{20,}") for start in (r"gh[pousr]_", "github_pat_", "gsk_", "pcsk_", "ntn_", "lin_api_", "shpat_", "shpss_")),
    *((start, r"[\w-]{20,}") for start in ("glpat-", r"ya29\.", "tvly-", r"xapp-\d-", r"AQ\.A")),
    *((start, r"[A-Za-z0-9]{30,}") for start in ("hf_", "npm_", "r8_")),
    *((start, r"[A-Za-z0-9]{16,}") for start in ("sk_live_", "sk_test_", "rk_live_", "rk_test_", "sk_org_live_", "sk_org_test_")),
    *((start, r"[\w-]{40,}") for start in ("xai-", "pplx-", "nvapi-", "csk-", "pypi-AgE")),
    *((start, r"[A-Za-z0-9+/]{40,}={0,2}") for start in ("ABSK", "bedrock-api-key-")),
    (r"A[KS]IA", r"[0-9A-Z]{16}\b"),
    ("AIza", r"[\w-]{30,}"),
    (r"xox[abprs]-", r"[\w-]{10,}"),
    (r"lsv2_[ps][tk]_", r"[\w-]{30,}"),
    ("fc-", r"[0-9a-f]{32}\b"),
    (r"SG\.", r"[\w-]{20,}\.[\w-]{40,}"),
    ("eyJ", r"[\w-]{10,500}+\.eyJ[\w-]{10,}+(?:\.[\w-]*)?"),  # a sign-in token (JWT), also without its end
)
# What can stand right before a key: no letter, or one that belongs to a character that is written as \n, \u003d, \x1b or %3D, however
# deep in JSON, or to a color code. Only English letters count, because Chinese and Japanese have no spaces around a key.
_BEFORE = (r"\\[nrtbf]", r"\\u[0-9a-fA-F]{4}", r"\\x[0-9a-fA-F]{2}", r"%[0-9a-fA-F]{2}", r"[\[\d;][mK]")
SECRET = re.compile(
    # Each form begins with a plain letter, and what stands before it is checked after that. This way Python skips other text quickly.
    "|".join(f"{start}(?:(?<!\\w{start})|" + "|".join(f"(?<={b}{start})" for b in _BEFORE) + f"){rest}" for start, rest in _FORMS)
    # A private key, also without its end. Nothing in it can match in two ways, or a page full of first lines would take minutes.
    + r"|-----BEGIN (?:[A-Z0-9]{1,12} ){0,4}PRIVATE KEY(?: BLOCK)?-----"
    rf"(?:{_GAP}[A-Za-z][A-Za-z-]{{1,20}}: (?:[^\n\\\"]{{0,100}}+(?=[\n\\])|[\w.,-]{{1,60}}+(?: [\w.]{{1,12}}(?![\w+/=:-]))?+))*+(?:{_GAP}[A-Za-z0-9+/=]{{16,}}+)++(?:{_GAP}[A-Za-z0-9+/=]++)?+(?:{_GAP}-----END [A-Z0-9 ]{{0,60}}-----)?+",
    re.ASCII,
)
_ADDRESS = re.compile(r"://[^\s/:@\"'<>\\]{0,100}+:[^\s/@\"'<>\\]{1,300}+@")  # with a name and a password
# A line of a .env file, also in JSON and after `export`. A colon is for settings files, and for JSON that has them by name.
_LINE = re.compile(r"((KEY|TOKEN|SECRET|PASSWORD|PASSWD|_PASS|_PWD)(?:_(?:LIVE|PROD|DEV|TEST|\d))?(?: ?= ?|(?:\\{0,7}[\"'])?: ?)(\\{0,7}[\"'])?)([\w+/=.~!@#$%^&*:-]{8,}+)(?=[\\\"'\s,;]|$)")

# What a command is given, also as a list in JSON: --api-key abc, ["--token", "abc"], or a header.
_GIVEN = re.compile(r"((?:--(?:[a-z]{1,20}-){0,3}(key|token|secret|password)(?:=|[\\\"' ,]{1,16}+)|Bearer |pi-[Kk]ey: ?))([\w+/=.~!@#$%^&*:-]{8,}+)(?=[\\\"'\s,;)\]]|$)")

# A password or a key with its name in small letters, such as in ~/.aws/credentials, a settings file, JSON or XML. With names in small
# letters most texts are harmless, so what holds a name, a path or an example has to stay. The first letter is left out, because it can be a capital one.
_IS = r"\\{0,15}[\"']?\s{0,3}(?:=>|:=|[:>]|=(?!=))\s{0,3}(?:[bfru](?=\\{0,15}[\"']))?"
_WRITTEN = [
    (word, re.compile(word + r"(?:[_-]?(?:[Aa]ccess|[Bb]ase|[Kk]ey|[Tt]oken|[Vv]alue|[Hh]ash|live|prod|dev|test|\d)){0,3}(?:\s?: ?(?:str|string|String)(?= ?=))?" + _IS))
    for word in ("assword", "asswd", "assphrase", "ecret", "pi_key", "piKey", "pikey", "ccess_token", "ccessToken", "uth_token", "uthToken", "efresh_token", "efreshToken", "rivate_token", "ession_token", "ot_token")
]
# These names have other uses too, so then the value has to look like a key: "auth" in Docker's settings, `token` in a kubeconfig, ?key= in an address.
_PERHAPS = [(word, re.compile(word + _IS)) for word in ("oken", "uth", "ccess_key", "ccessKey", "ccountKey", "ey-data")] + [("key=", re.compile(r"(?:[?&]|\\u0026)key="))]
_OPAQUE = re.compile(r"(?:page|change|request|action|continuation|idempotency)[ _-]?token$", re.I)  # no secret
_RANDOM = re.compile(r"[\w+/=.~:-]{20,}")
_BARE = re.compile(r"(?:[^\s\"'`\\,;<>(){}\[\]&]|&(?!\w{1,40}=)){8,500}+")
_LAST = re.compile(r"[ \t]{0,20}(?:$|[\r\n\\\"'<#&])")  # what follows a value in a settings file
_NETRC = re.compile(r"(login(?:\s|\\{1,15}[nt]){1,9}[^\s\\\"']{1,100}(?:\s|\\{1,15}[nt]){1,9}password(?:\s|\\{1,15}[nt]){1,9})[^\s\\\"']{6,200}")
_ODD = re.compile(r"\d|[!@#$%^&+~]|[A-Za-z]{30}")  # what a password has and a word doesn't
_PLACE = re.compile(r"[~.]{0,2}/.*|[A-Za-z]:\\.*|.*[({].*[)}].*|\$[A-Za-z_]\w*|\$\d+(?!\$).*|%.*%")
_NONE = re.compile(r"os\.environ.*|(?:https?|file)://[^@]*|[\w=]*%[sdr]|.*\*{4}.*|[),].*\(.*|[A-Za-z]?[a-z]*(?:[A-Z][a-z]+)*")  # the last one is for names such as AuthSecretAccessKey
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_VARIABLE = re.compile(r"[A-Za-z_]\w*(?:\.\w+)*")
_END = re.compile(r"\\*+[\r\n]|\\++n")
_QUOTE = re.compile(r"(\\*+)([\"'])")
_CLOSES = re.compile(r"\s{0,99}+(?:[,:\]}]|$)")  # what follows the last quote of a text in JSON

# The names of what holds a key. Names like "key" have other uses too, so then the value has to look like one.
_NAME = re.compile(r"api[-_]?key|secret|passw|passphrase|(?:^|_)(?:pass|pwd)$|authorization|token$", re.I)
_MAYBE = re.compile(r"key$|token|auth|credential|cookie|signature|connection", re.I)
_NOT = re.compile(r"(?:page|next|cursor|stop|start|end|eos|bos|pad|sep|unk|cache|max|public)[-_]?(?:token|key)|tokeni|author(?!i)", re.I)
_MIXED = re.compile(r"(?=\S*?(?:\d[A-Za-z]|[A-Za-z]\d))\S{16,}")  # digits next to letters, which names made of words don't have
_WORDS = re.compile(r"[a-z]+(?:[_-][a-z]+)*|[A-Z]+(?:_[A-Z]+)*")
_CHANGES = re.compile(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")
_CODE = re.compile(r"[$%]?[A-Za-z_]+(?:\.[A-Za-z_]+)*%?")  # settings.KEY and $KEY


def hide(text: str, secrets: Iterable[str] = ()) -> str:
    """The text without keys: the ones that were used, and whatever else looks like one. Do this before a text is cut, because
    nobody recognises half a key. The longest come first, because a key can begin with another one."""
    forms = {form for s in [*secrets] for form in (s, s.replace("/", "\\/"), s.replace("/", "\\u002F").replace("+", "\\u002B"), quote(s, safe=""))}  # some services write them so
    for form in sorted(forms, key=len, reverse=True):
        text = text.replace(form, "[key hidden]")
    text = _GIVEN.sub(_given, _LINE.sub(_line, _ADDRESS.sub("://[key hidden]@", SECRET.sub("[key hidden]", text))))
    for word, written in _WRITTEN:
        if word in text:
            text = _without_named(text, written, _is_secret)
    for word, written in _PERHAPS:
        if word in text:
            text = _without_named(text, written, _is_random)
    if "password" in text:
        text = _NETRC.sub(r"\1[key hidden]", text)
    return text


def _line(m: re.Match[str]) -> str:
    before, name, quoted, value = m.groups()
    code = not quoted and (_CODE.fullmatch(value) or (before.rstrip()[-1] == ":" and _DOTTED.fullmatch(value) and len(_CHANGES.findall(value)) < 5))
    return f"{before}[key hidden]" if is_key(name, value) and not code else m[0]


@functools.lru_cache(2000)
def _holds(name: str) -> bool | None:
    """Whether something with this name holds a key. None: maybe."""
    return False if _NOT.search(name) else True if _NAME.search(name) else None if _MAYBE.search(name) else False


def _given(m: re.Match[str]) -> str:
    before, name, value = m.groups()
    return f"{before}[key hidden]" if is_key(name or "key", value) and not _CODE.fullmatch(value) else m[0]


def _without_named(text: str, written: re.Pattern[str], secret: Callable[[str, re.Match[str], int, int], bool]) -> str:
    parts, last, at = [], 0, 0
    while m := written.search(text, at):
        start, end = _value(text, m)
        if start < end and secret(text, m, start, end):
            parts += [text[last:start], "[key hidden]"]
            last = end
        at = max(end, m.end())
    return "".join([*parts, text[last:]])


def _value(text: str, m: re.Match[str]) -> tuple[int, int]:
    """Where the text behind this name begins and ends. The same place twice if there's nothing that could be a key."""
    if mark := _QUOTE.match(text, m.end()):
        _, end, closed = _quoted(text, mark, min(len(text), mark.end() + 500))
        return (mark.end(), end) if closed and not re.search(r"\s", text[mark.end() : end]) else (m.end(), m.end())
    bare = _BARE.match(text, m.end())
    return bare.span() if bare else (m.end(), m.end())


def _is_secret(text: str, m: re.Match[str], start: int, end: int) -> bool:
    value = text[start:end]
    if len(value) < 8 or not _ODD.search(value) or value.isdigit() or _WORDS.fullmatch(value) or _NONE.fullmatch(value) or (_PLACE.fullmatch(value) and not _MIXED.fullmatch(value)):
        return False
    if m[0][-1] == ">" and m[0][-2] != "=" and text[end : end + 1] != "<":  # XML, or a text such as <user>:<password>@host
        return False
    if start > m.end():  # in quotes
        return True
    if _VARIABLE.fullmatch(value) and len(_CHANGES.findall(value)) < 5 and (not _LAST.match(text, end) or re.search(r"(?:_|\.)(?:key|token|secret|pass)", value, re.I)):
        return False  # code, such as password=other.password2)
    return text[max(0, m.start() - 2) : m.start() - 1] != ":"  # the address of a secret at Amazon: arn:aws:secretsmanager:...:secret:name


def _is_random(text: str, m: re.Match[str], start: int, end: int) -> bool:
    value = text[start:end]
    if not _RANDOM.fullmatch(value) or len(_CHANGES.findall(value)) < 4:
        return False
    name = text[max(0, m.start() - 20) : m.start()] + re.split(r"[^\w-]", m[0])[0]  # with what stands before it, as in next_token
    return not _OPAQUE.search(name) and not _NOT.search(re.split(r"[^\w-]", name)[-1]) and _is_secret(text, m, start, end)


def _quoted(text: str, opening: re.Match[str], stop: int) -> tuple[int, int, bool]:
    """Where to go on after this quote, where its content ends, and whether a second quote ends it."""
    depth, at = len(opening[1]), opening.end()
    others: set[str] = set()  # quotes in the quotes that have no second one yet
    while m := _QUOTE.search(text, at, stop):
        more, odd = divmod(len(m[1]) - depth, depth + 1)
        if m[2] == opening[2] and not odd and more >= 0 and more % 2 == 0:
            return m.end(), m.end() - 1 - depth, True
        if (more < 0 or odd or (m[2] != opening[2] and m[0] not in others)) and _CLOSES.match(text, m.end()):  # the end of the whole text in JSON
            return m.end(), m.start(), False
        others ^= {m[0]}
        at = m.end()
    line = _END.search(text, opening.end(), stop)
    end = line.start() if line else stop
    while end > opening.end() and text[end - 1] == "\\":
        end -= 1
    return end, end, False


def is_key(name: str, value: str) -> bool:
    if len(value) < 8 or (sure := _holds(name)) is False or value.isdigit() or _WORDS.fullmatch(value):  # such as "required" or "not-needed"
        return False
    return bool(sure or _MIXED.fullmatch(value))


def signs(value: str) -> list[str]:
    """What is secret in the text that signs a request in."""
    kind, _, key = value.strip().partition(" ")
    if kind.lower() == "basic":
        try:
            return [key.strip(), base64.b64decode(key).decode().partition(":")[2]]  # a name and a password
        except ValueError:
            pass
    return [key.strip() if kind.lower() in ("bearer", "basic") else value.strip()]


def sent(value: Any) -> list[str]:
    """What a request holds to sign in somewhere else, such as to a tool server or a search index. Give it no messages."""
    keys, todo = [], [("", value)]
    while todo:
        inside, value = todo.pop()
        for name, v in value.items() if isinstance(value, dict) else [("", v) for v in value]:
            if isinstance(v, (dict, list, tuple)):
                todo.append((name.lower() or inside, v))
            elif isinstance(v, str):
                keys += [k for k in signs(v) if is_key(name, k) or ((inside == "headers" or _NAME.search(inside)) and _MIXED.fullmatch(k))]
                if v[:1] == "{":
                    with contextlib.suppress(ValueError):
                        todo.append((name.lower(), _wire.loads(v)))
                if v.startswith(("https://", "http://")):
                    keys += _in_address(v)
    return keys


def _in_address(url: str) -> list[str]:
    """Some tool servers have the key in their address."""
    try:
        parts = urlsplit(url)
        return [v for k, v in parse_qsl(parts.query) if is_key(k, v)] + [p for p in parts.path.split("/") if len(p) > 23 and _MIXED.fullmatch(p)]
    except ValueError:
        return []


def typed(words: list[str]) -> list[str]:
    """The keys on a command line, such as in --api-key abc, --token=abc and TOKEN=abc."""
    keys = []
    for word, after in zip(words, [*words[1:], ""], strict=False):
        name, equals, value = word.partition("=")
        if not equals:
            value = after if word.startswith("-") and not after.startswith("-") else ""
        if re.fullmatch(r"[\w-]{1,60}", name) and is_key(name, value):
            keys.append(value)
    return keys


def around() -> list[str]:
    """The keys in the program's environment. A tool can print them, and some never go along with a call, such as Amazon's secret key."""
    return [v for k, v in os.environ.items() if is_key(k, v) and "://" not in v and not (re.match(r"[~/.]|[A-Za-z]:", v) and os.path.exists(os.path.expanduser(v)))]


def in_crash(error: BaseException | None) -> list[str]:
    """The keys that the functions of a crash were given. Its text and its lines of code can show them."""
    keys: list[str] = []
    seen = set()
    while error is not None and id(error) not in seen and len(seen) < 20:
        seen.add(id(error))
        step = error.__traceback__
        while step is not None and len(keys) < 40:
            here = step.tb_frame.f_locals
            of = getattr(here.get("self"), "__dict__", None)
            for values in (here, of if isinstance(of, dict) else {}):
                keys += [v for k, v in list(values.items()) if isinstance(k, str) and type(v) is str and is_key(k, v)]
            step = step.tb_next
        error = error.__cause__ or error.__context__
    return keys


def in_code(text: str) -> list[str]:
    """The keys that are written in lines of code, such as Client(api_key="abc") and Client("abc"). Without a name, only a text that
    changes often between letters and digits counts."""
    named = [v for k, v in re.findall(r"\b([A-Za-z_][\w-]{0,60})[\"']?\s{0,3}[=:]\s{0,3}[rbfu]?[\"']([^\"'\s]{8,500})[\"']", text) if is_key(k, v)]
    bare = [v for v in re.findall(r"[\"']([\w+=-]{20,500})[\"']", text) if v.lower() != v != v.upper() and len(_CHANGES.findall(v)) > 3]
    return named + bare
