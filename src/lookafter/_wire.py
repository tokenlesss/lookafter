"""Reads the request and response formats of the common model APIs. Never raises on odd data."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

JSON = dict[str, Any]


@dataclass
class ToolCall:
    name: str
    args: str
    id: str = ""


@dataclass
class Turn:
    """One round of tool use: what the model asked for and what it got back."""

    calls: list[ToolCall]
    results: dict[str, str] = field(default_factory=dict)

    def key(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(sorted((c.name, c.args, self.results.get(c.id, "")) for c in self.calls))


@dataclass
class Reply:
    model: str = ""
    text: str = ""
    thinking: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] | None = None  # input (all of it), output, cache_read, cache_write
    cut_off: bool = False
    complete: bool = True
    id: str = ""


# Bedrock and Vertex have the name of the model in the address
_CLOUD = re.compile(r"/models?/(?!count-tokens[:/])(.+?)(?:/(?:invoke|invoke-with-response-stream|converse|converse-stream)|:(?:rawPredict|streamRawPredict))$")


def is_model_path(path: str) -> bool:
    """A quick look at the address, before anything is read."""
    return path.endswith(("/messages", "/chat/completions", "/responses", "/api/chat", "/api/generate")) or "enerateContent" in path or bool(_CLOUD.search(path))


def is_stream(kind: str, path: str, body: JSON) -> bool:
    return bool(body.get("stream", kind == "ollama")) or path.endswith(("-stream", ":streamRawPredict")) or "streamGenerateContent" in path


def api_kind(path: str, body: Any) -> str | None:
    if not isinstance(body, dict):
        return None
    if _CLOUD.search(path) and "messages" in body:  # Claude's own form, or Amazon's, which from_amazon() turns into Claude's
        return "anthropic" if "anthropic_version" in body or not path.endswith("Predict") else None
    if "generateContent" in path or "streamGenerateContent" in path:
        return "gemini"
    if path.endswith("/messages") and "messages" in body:
        return "anthropic"
    if path.endswith("/chat/completions") and "messages" in body:
        return "chat"
    if path.endswith("/responses") and ("input" in body or "previous_response_id" in body):
        return "responses"
    if (path.endswith("/api/chat") and "messages" in body) or (path.endswith("/api/generate") and "prompt" in body):
        return "ollama"
    return None


def loads(text: str | bytes) -> Any:
    """json.loads, but thousands of open brackets are a ValueError, like all text that isn't JSON. A model can write that when it's stuck."""
    try:
        return json.loads(text)
    except RecursionError:
        raise ValueError("it is nested too deeply") from None


def _dicts(value: Any) -> list[JSON]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _args(value: Any) -> str:
    """Tool arguments as JSON text with sorted keys, so equal calls compare equal."""
    if isinstance(value, str):
        try:
            value = loads(value or "{}")
        except ValueError:
            return value
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(t for t in map(_text, value) if t)
    if isinstance(value, dict):
        for k in ("text", "refusal"):
            if isinstance(value.get(k), str):
                return value[k]
        kind = value.get("type", "")
        if kind in ("image", "image_url", "input_image", "document", "file", "input_file", "input_audio"):
            return f"[{kind}]"
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return str(value)


arguments = _args


def plain(value: Any) -> str:
    """Any piece of a message as text to read."""
    return _text(value["parts"] if isinstance(value, dict) and isinstance(value.get("parts"), list) else value)


def request_model(kind: str, path: str, body: JSON) -> str:
    cloud = _CLOUD.search(path)
    if cloud:
        return unquote(cloud[1]).rsplit("/", 1)[-1]  # the last part of a long Amazon name (ARN), without the number of the account
    if kind == "gemini":
        return path.rsplit("/", 1)[-1].split(":", 1)[0]
    return str(body.get("model") or "unknown model")


def from_amazon(path: str, body: JSON) -> JSON:
    """A request to Bedrock's Converse, for any model, in the form of the Anthropic API. They say the same with other names."""
    if not _CLOUD.search(path) or "anthropic_version" in body:
        return body
    set_to, tools = body.get("inferenceConfig") or {}, body.get("toolConfig") or {}
    names = {"max_tokens": "maxTokens", "temperature": "temperature", "top_p": "topP", "stop_sequences": "stopSequences"}
    out: JSON = {"messages": [{"role": m.get("role"), "content": [_block(b) for b in _dicts(m.get("content"))]} for m in _dicts(body["messages"])]}
    if body.get("system"):
        out["system"] = [_block(b) for b in _dicts(body["system"])]
    specs = [t["toolSpec"] for t in _dicts(tools.get("tools")) if isinstance(t.get("toolSpec"), dict)]
    if specs:
        out["tools"] = [{"name": t.get("name"), "description": t.get("description", ""), "input_schema": (t.get("inputSchema") or {}).get("json") or {}} for t in specs]
    if tools.get("toolChoice"):
        out["tool_choice"] = {"type": next(iter(tools["toolChoice"]))}
    return out | {ours: set_to[theirs] for ours, theirs in names.items() if theirs in set_to}


def _block(b: JSON) -> JSON:
    call, result, thought = b.get("toolUse"), b.get("toolResult"), b.get("reasoningContent")
    if isinstance(b.get("text"), str):
        return {"type": "text", "text": b["text"]}
    if isinstance(call, dict):
        return {"type": "tool_use", "id": call.get("toolUseId"), "name": call.get("name"), "input": call.get("input")}
    if isinstance(result, dict):
        parts = [_block(p) if "json" not in p else {"type": "text", "text": _args(p["json"])} for p in _dicts(result.get("content"))]
        return {"type": "tool_result", "tool_use_id": result.get("toolUseId"), "content": parts, **({"is_error": True} if result.get("status") == "error" else {})}
    if isinstance(thought, dict):
        return {"type": "thinking", "thinking": (thought.get("reasoningText") or thought).get("text") or ""}
    kind = next(iter(b), "unknown")  # images and files, without what is in them
    return {"type": kind if kind != "video" else "file"}


def continues(kind: str, body: JSON) -> str:
    """The answer that this request goes on from, when the service keeps the conversation and the program sends only what is new."""
    if kind == "responses":
        talk = body.get("conversation")
        return str(body.get("previous_response_id") or (talk.get("id") if isinstance(talk, dict) else talk) or "")
    thread = body.get("thread")
    return str(thread.get("previous_message_id") or "") if kind == "anthropic" and isinstance(thread, dict) else ""


def opening(kind: str, body: JSON) -> tuple[str, int]:
    """How a conversation starts, to know it again, and how many messages it has now."""
    messages = _dicts(body.get("contents" if kind == "gemini" else "input" if kind == "responses" else "messages"))
    first = next((i for i, m in enumerate(messages) if m.get("role") == "user"), 0)
    return json.dumps([body.get("model"), messages[: first + 1]], sort_keys=True, default=str), len(messages)


def read_history(kind: str, body: JSON, before: list[Turn] | None = None) -> tuple[str, list[Turn]]:
    """The last thing the user said, and every tool round so far in this conversation. `before`: the rounds that only the service has."""
    asked, turns = "", [Turn(t.calls, dict(t.results)) for t in before or []]
    calls: list[ToolCall] = []

    def flush() -> None:
        nonlocal calls
        if calls:
            turns.append(Turn(calls))
            calls = []

    def result(call_id: str, value: Any) -> None:
        flush()
        for turn in reversed(turns):
            if any(c.id == call_id for c in turn.calls):
                turn.results[call_id] = _text(value)
                return

    if kind == "anthropic":
        for m in _dicts(body.get("messages")):
            content = m.get("content")
            blocks = _dicts(content)
            if m.get("role") == "assistant":
                flush()
                calls = [
                    ToolCall(str(b.get("name")), _args(b.get("input")), str(b.get("id")))
                    for b in blocks
                    if b.get("type") == "tool_use"
                ]
                continue
            for b in blocks:
                if b.get("type") == "tool_result":
                    result(str(b.get("tool_use_id")), b.get("content"))
            said = content if isinstance(content, str) else _text([b for b in blocks if b.get("type") != "tool_result"])
            asked = said or asked
    elif kind == "chat":
        for m in _dicts(body.get("messages")):
            if m.get("role") == "assistant":
                flush()
                for c in _dicts(m.get("tool_calls")):
                    f = c.get("function") or c.get("custom") or {}
                    calls.append(ToolCall(str(f.get("name")), _args(f.get("arguments", f.get("input"))), str(c.get("id"))))
            elif m.get("role") == "tool":
                result(str(m.get("tool_call_id")), m.get("content"))
            elif m.get("role") == "user":
                asked = _text(m.get("content")) or asked
    elif kind == "responses":
        items = body.get("input")
        if isinstance(items, str):
            asked = items
        for m in _dicts(items):
            if m.get("type") == "function_call":
                calls.append(ToolCall(str(m.get("name")), _args(m.get("arguments")), str(m.get("call_id"))))
            elif m.get("type") == "function_call_output":
                result(str(m.get("call_id")), m.get("output"))
            elif m.get("role") == "user":
                asked = _text(m.get("content")) or asked
    elif kind == "gemini":
        n = 0
        for m in _dicts(body.get("contents")):
            parts = _dicts(m.get("parts"))
            if m.get("role") == "model":
                flush()
                for p in parts:
                    f = p.get("functionCall") or p.get("function_call")
                    if isinstance(f, dict):
                        n += 1
                        calls.append(ToolCall(str(f.get("name")), _args(f.get("args")), f"{f.get('name')}#{n}"))
                continue
            waiting = list(calls)
            for p in parts:
                f = p.get("functionResponse") or p.get("function_response")
                if isinstance(f, dict):
                    match = next((c for c in waiting if c.name == f.get("name")), None)
                    if match:
                        waiting.remove(match)
                        result(match.id, f.get("response"))
            asked = _text([p for p in parts if "text" in p]) or asked
    elif kind == "ollama":  # no ids: a result names its tool, or comes in the same order
        waiting, asked = [], _text(body.get("prompt"))
        for n, m in enumerate(_dicts(body.get("messages"))):
            if m.get("role") == "assistant":
                flush()
                functions = [c.get("function") or {} for c in _dicts(m.get("tool_calls"))]
                calls = [ToolCall(str(f.get("name")), _args(f.get("arguments")), f"{n}.{i}") for i, f in enumerate(functions)]
                waiting = list(calls)
            elif m.get("role") == "tool" and waiting:
                match = next((c for c in waiting if c.name == m.get("tool_name", m.get("name"))), waiting[0])
                waiting.remove(match)
                result(match.id, m.get("content"))
            elif m.get("role") == "user":
                asked = _text(m.get("content")) or asked
    flush()
    return asked, turns


def read_tools(kind: str, body: JSON) -> dict[str, list[str]]:
    """The tools the model may call, each with the arguments it must have. Empty if any of them can't be read."""
    tools: dict[str, list[str]] = {}
    for t in _dicts(body.get("tools")):
        if kind == "gemini":
            found = _dicts(t.get("functionDeclarations") or t.get("function_declarations"))
        else:
            found = [t.get("function") or t.get("custom") or t] if kind in ("chat", "ollama") else [t]
        for f in found:
            schema = f.get("input_schema") or f.get("parameters") or f.get("parametersJsonSchema") or {}
            if not f.get("name"):
                return {}  # a tool that runs at the provider: the model may call it by a name we don't know
            required = schema.get("required") if isinstance(schema, dict) else None
            tools[str(f["name"])] = [str(r) for r in required] if isinstance(required, list) else []
    return tools


def must_call_a_tool(kind: str, body: JSON) -> bool:
    """True when the request makes the model call a tool, which programs do to get an answer in a fixed form."""
    if kind == "gemini":
        config = body.get("toolConfig") or body.get("tool_config") or {}
        return ((config.get("functionCallingConfig") or config.get("function_calling_config") or {}).get("mode")) == "ANY"
    choice = body.get("tool_choice")
    return choice.get("type") not in ("auto", "none") if isinstance(choice, dict) else choice == "required"


def is_single(kind: str, body: JSON) -> bool:
    """True when the request holds one message and nothing from before."""
    if continues(kind, body):
        return False
    if kind == "gemini":
        return len(_dicts(body.get("contents"))) == 1
    if kind == "responses":
        items = body.get("input")
        return isinstance(items, str) or len(_dicts(items)) == 1
    return len([m for m in _dicts(body.get("messages")) if m.get("role") not in ("system", "developer")]) == 1


def repeats(turns: list[Turn]) -> tuple[int, int]:
    """How many times in a row the conversation ends with the same 1 to 3 rounds: (times, rounds)."""
    keys = [t.key() for t in turns]
    best = (0, 1)
    for size in (1, 2, 3):
        tail, times = keys[-size:], 0
        while len(keys) >= size * (times + 1) and keys[len(keys) - size * (times + 1) : len(keys) - size * times] == tail:
            times += 1
        if times > best[0]:
            best = (times, size)
    return best


def _amazon_events(raw: bytes) -> list[JSON]:
    """Amazon's own form of a stream: blocks of bytes, each with its length, some headers, and JSON. Checksums aren't checked."""
    out, at = [], 0
    while at + 16 <= len(raw):
        size, head = int.from_bytes(raw[at : at + 4], "big"), int.from_bytes(raw[at + 4 : at + 8], "big")
        if size < 16 + head or at + size > len(raw):
            break  # cut off in the middle
        headers, p, end = {}, at + 12, at + 12 + head
        while p < end:
            name, p = raw[p + 1 : p + 1 + raw[p]].decode("utf-8", "replace"), p + 1 + raw[p]
            kind, p = raw[p], p + 1
            length = {0: 0, 1: 0, 2: 1, 3: 2, 4: 4, 5: 8, 8: 8, 9: 16}.get(kind)
            if length is None:  # text or bytes, with their length in front
                length, p = int.from_bytes(raw[p : p + 2], "big"), p + 2
            headers[name], p = raw[p : p + length].decode("utf-8", "replace"), p + length
        try:
            data = loads(raw[end : at + size - 4] or b"{}")
            if isinstance(data.get("bytes"), str):  # an event in the model's own form
                data = loads(base64.b64decode(data["bytes"]))
                out.append(data)
            else:
                out.append({headers.get(":event-type") or headers.get(":exception-type") or "": data})
        except (ValueError, AttributeError):
            pass
        at += size
    return out


def _from_converse(events: list[JSON]) -> list[JSON]:
    """The answer of Bedrock's Converse in the form of the Anthropic API, as one message or as a stream."""

    def usage(u: Any) -> JSON:
        names = {"input_tokens": "inputTokens", "output_tokens": "outputTokens", "cache_read_input_tokens": "cacheReadInputTokens", "cache_creation_input_tokens": "cacheWriteInputTokens"}
        return {ours: u[theirs] for ours, theirs in names.items() if theirs in u} if isinstance(u, dict) else {}

    first = events[0] if events else {}
    if "output" in first and "stopReason" in first:
        message = (first["output"] or {}).get("message") or {}
        return [{"content": [_block(b) for b in _dicts(message.get("content"))], "stop_reason": first["stopReason"], "usage": usage(first.get("usage"))}]
    out: list[JSON] = []
    for e in events:
        kind, data = next(iter(e.items()), ("", None))
        if not isinstance(data, dict):
            continue
        n = data.get("contentBlockIndex")
        if kind == "contentBlockStart":
            out.append({"type": "content_block_start", "index": n, "content_block": _block(data.get("start") or {"text": ""})})
        elif kind == "contentBlockDelta":
            d = data.get("delta") or {}
            text, call, thought = d.get("text"), d.get("toolUse"), d.get("reasoningContent")
            if isinstance(text, str):
                out += [{"type": "content_block_delta", "index": n, "delta": {"type": "text_delta", "text": text}}]
            elif isinstance(call, dict):
                out += [{"type": "content_block_delta", "index": n, "delta": {"type": "input_json_delta", "partial_json": call.get("input") or ""}}]
            elif isinstance(thought, dict):
                out += [{"type": "content_block_delta", "index": n, "delta": {"type": "thinking_delta", "thinking": thought.get("text") or ""}}]
        elif kind == "messageStop":
            out += [{"type": "message_delta", "delta": {"stop_reason": data.get("stopReason")}}, {"type": "message_stop"}]
        elif kind == "metadata":
            out.append({"type": "message_delta", "usage": usage(data.get("usage"))})
    return out or events


def _events(raw: bytes) -> list[JSON]:
    if raw[:1] == b"\0":
        return _amazon_events(raw)
    text = raw.decode("utf-8", "replace")
    if text.lstrip()[:1] in ("{", "["):
        try:
            data = loads(text)
        except ValueError:
            return []
        return _dicts(data) if isinstance(data, list) else [data]
    out = []
    for line in raw.splitlines():  # bytes, because in a text more characters end a line, and a model can write those
        if line.startswith(b"data:"):
            try:
                event = loads(line[5:].decode("utf-8", "replace"))
            except ValueError:
                continue
            if isinstance(event, dict):
                out.append(event)
    return out


_ODD = -(10**15)  # for a number of tokens that can't be right, so low that adding others to it doesn't hide it


def _num(d: Any, *keys: str) -> int:
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    if d is None:
        return 0
    return int(d) if isinstance(d, (int, float)) and 0 <= d < 1e10 else _ODD


def read_reply(kind: str, raw: bytes, streamed: bool) -> Reply:
    try:
        r = _READERS[kind](_events(raw), streamed, raw)
    except Exception:
        return Reply(complete=False)
    if r.usage and (min(r.usage.values()) < 0 or not r.usage["input"] + r.usage["output"]):
        r.usage = None  # the cost isn't known, and that is what people have to hear. A wrong one could stop a run, or never stop it.
    return r


def _anthropic(events: list[JSON], streamed: bool, raw: bytes) -> Reply:
    r = Reply()
    usage: JSON = {}
    if events and not any("type" in e for e in events):
        events = _from_converse(events)
    if not streamed:
        blocks, m = _dicts(events[0].get("content")), events[0]
        usage, stop = m.get("usage") or {}, m.get("stop_reason")
    else:
        m, by_index, stop = {}, {}, None
        r.complete = any(e.get("type") == "message_stop" for e in events)
        for e in events:
            t = e.get("type")
            if t == "message_start":
                m = e.get("message") or {}
                usage.update(m.get("usage") or {})
            elif t == "content_block_start":
                by_index[e.get("index")] = {**(e.get("content_block") or {}), "json": ""}
            elif t == "content_block_delta":
                b, d = by_index.setdefault(e.get("index"), {"json": ""}), e.get("delta") or {}
                b.setdefault("type", {"text_delta": "text", "thinking_delta": "thinking"}.get(d.get("type", "")))  # Amazon doesn't announce these
                if d.get("type") == "text_delta":
                    b["text"] = b.get("text", "") + d.get("text", "")
                elif d.get("type") == "thinking_delta":
                    b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
                elif d.get("type") == "input_json_delta":
                    b["json"] += d.get("partial_json", "")
            elif t == "message_delta":
                stop = (e.get("delta") or {}).get("stop_reason") or stop
                usage.update({k: v for k, v in (e.get("usage") or {}).items() if v is not None})
        blocks = list(by_index.values())
        for b in blocks:
            if b.get("json"):
                b["input"] = b["json"]
    r.model, r.id = str(m.get("model") or ""), str(m.get("id") or "")
    r.text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    r.thinking = "\n".join(str(b["thinking"]) for b in blocks if b.get("type") == "thinking" and b.get("thinking"))
    r.calls = [ToolCall(str(b.get("name")), _args(b.get("input")), str(b.get("id"))) for b in blocks if b.get("type") == "tool_use"]
    r.cut_off = stop == "max_tokens"
    if usage:
        read, write = _num(usage, "cache_read_input_tokens"), _num(usage, "cache_creation_input_tokens")
        r.usage = {"input": _num(usage, "input_tokens") + read + write, "output": _num(usage, "output_tokens"), "cache_read": read, "cache_write": write}
    return r


def _chat(events: list[JSON], streamed: bool, raw: bytes) -> Reply:
    r = Reply(complete=not streamed or b"[DONE]" in raw)
    usage, parts, done = None, {}, None
    for e in events:
        r.model = str(e.get("model") or r.model)
        usage = e.get("usage") or usage
        for choice in _dicts(e.get("choices"))[:1]:
            m = choice.get("delta" if streamed else "message") or {}
            r.text += _text(m.get("content")) or _text(m.get("refusal"))
            r.thinking += _text(m.get("reasoning_content") or m.get("reasoning"))
            done = choice.get("finish_reason") or done
            for i, c in enumerate(_dicts(m.get("tool_calls"))):
                f = c.get("function") or c.get("custom") or {}
                p = parts.setdefault(c.get("index", i), {"name": "", "args": "", "id": ""})
                p["name"] += f.get("name") or ""
                p["args"] += f.get("arguments") or f.get("input") or ""
                p["id"] = p["id"] or c.get("id") or ""
    r.calls = [ToolCall(p["name"], _args(p["args"]), p["id"]) for p in parts.values()]
    r.cut_off = done == "length"
    if usage:
        r.usage = {"input": _num(usage, "prompt_tokens"), "output": _num(usage, "completion_tokens"), "cache_read": _num(usage, "prompt_tokens_details", "cached_tokens"), "cache_write": 0}
    return r


def _responses(events: list[JSON], streamed: bool, raw: bytes) -> Reply:
    m = events[0] if not streamed else {}
    if streamed:
        for e in events:
            if e.get("type") in ("response.completed", "response.incomplete", "response.failed"):
                m = e.get("response") or {}
    r = Reply(model=str(m.get("model") or ""), complete=bool(m), id=str(m.get("id") or ""))
    for item in _dicts(m.get("output")):
        if item.get("type") == "message":
            r.text += "".join(_text(c) for c in _dicts(item.get("content")))
        elif item.get("type") == "reasoning":
            r.thinking += _text(item.get("summary"))
        elif item.get("type") == "function_call":
            r.calls.append(ToolCall(str(item.get("name")), _args(item.get("arguments")), str(item.get("call_id"))))
    r.cut_off = (m.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
    if m.get("usage"):
        u = m["usage"]
        r.usage = {"input": _num(u, "input_tokens"), "output": _num(u, "output_tokens"), "cache_read": _num(u, "input_tokens_details", "cached_tokens"), "cache_write": 0}
    return r


def _gemini(events: list[JSON], streamed: bool, raw: bytes) -> Reply:
    r = Reply()
    done = None
    for e in events:
        r.model = str(e.get("modelVersion") or r.model)
        for c in _dicts(e.get("candidates"))[:1]:
            done = c.get("finishReason") or done
            for p in _dicts((c.get("content") or {}).get("parts")):
                if isinstance(p.get("functionCall"), dict):
                    r.calls.append(ToolCall(str(p["functionCall"].get("name")), _args(p["functionCall"].get("args"))))
                elif p.get("thought"):
                    r.thinking += p.get("text") or ""
                else:
                    r.text += p.get("text") or ""
        u = e.get("usageMetadata")
        if u:
            r.usage = {"input": _num(u, "promptTokenCount"), "output": _num(u, "candidatesTokenCount") + _num(u, "thoughtsTokenCount"), "cache_read": _num(u, "cachedContentTokenCount"), "cache_write": 0}
    r.complete = done is not None
    r.cut_off = done == "MAX_TOKENS"
    return r


def _ollama(events: list[JSON], streamed: bool, raw: bytes) -> Reply:
    r = Reply()
    lines = [loads(line) for line in raw.splitlines() if line.strip()]  # a stream is one JSON object on each line
    for e in lines:
        m = e.get("message") or {}
        r.model = str(e.get("model") or r.model)
        r.text += _text(m.get("content")) + _text(e.get("response"))
        r.thinking += _text(m.get("thinking")) + _text(e.get("thinking"))
        for c in _dicts(m.get("tool_calls")):
            f = c.get("function") or {}
            r.calls.append(ToolCall(str(f.get("name")), _args(f.get("arguments"))))
    end = lines[-1]
    r.complete, r.cut_off = end.get("done") is True, end.get("done_reason") == "length"
    if r.complete:
        r.usage = {"input": _num(end, "prompt_eval_count"), "output": _num(end, "eval_count"), "cache_read": 0, "cache_write": 0}
    return r


_READERS = {"anthropic": _anthropic, "chat": _chat, "responses": _responses, "gemini": _gemini, "ollama": _ollama}
