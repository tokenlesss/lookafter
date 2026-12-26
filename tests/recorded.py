"""Makes the recording of a run in the documented format, without running anything."""

import json

from lookafter import _record

READ = {"name": "read_file", "description": "Read a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
SAVE = {"name": "save_file", "description": "Save a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}}}}


def step(say="", *calls, back=(), error=None, status=400, cut_off=False, advice="", user=None, drop=0, unanswered=False):
    """One model call: what it said, the tools it called as (name, arguments), and what each gave back."""
    return {"say": say, "calls": calls, "back": back, "error": error, "status": status, "cut_off": cut_off, "advice": advice, "user": user, "drop": drop, "unanswered": unanswered}


def write(folder, *steps, task="Read notes.txt and tell me the total.", system="You are a helper.", tools=(READ, SAVE), api="anthropic", crash=None, stop=None, end=True, name="20261224-120000-1", model="m-1", options=None, program="agent.py"):
    """Writes one run file and gives its path."""
    events = [{"type": "run", "v": 1, "at": 1782350701.2, "id": name, "program": program, "lookafter": "0.4.0", "python": "3.13", "limits": {}, "replay": False}]
    messages, sent, ids = [{"role": "user", "content": task}], 0, 0
    if api == "chat" and system:
        messages.insert(0, {"role": "system", "content": system})
    for n, s in enumerate(steps, 1):
        if s["drop"]:
            messages, sent = messages[s["drop"] :], 0
        e = {"type": "call", "at": 1782350701.2 + n, "n": n, "api": api, "host": "h", "model": model, "stream": False, "after": n - 1 or None, "keep": sent, "messages": messages[sent:], "options": options or {"max_tokens": 100}}
        if n == 1:
            e["tools"] = list(tools) if api == "anthropic" else [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in tools]
            if api == "anthropic":
                e["system"] = system
        events.append(e)
        sent = len(messages)
        if s["error"]:
            events.append({"type": "error", "at": 1782350702.0 + n, "n": n, "seconds": 0.5, "status": s["status"], "text": s["error"], "advice": s["advice"]})
            continue
        made = []
        for tool, args in s["calls"]:
            ids += 1
            made.append((f"t{ids}", tool, args if isinstance(args, str) else json.dumps(args)))
        events.append({"type": "answer", "at": 1782350702.0 + n, "n": n, "seconds": 0.5, "first": None, "status": 200, "model": model, "text": s["say"], "tools": [{"id": i, "name": t, "args": a} for i, t, a in made], "usage": {"input": 10, "output": 5, "cache_read": 0, "cache_write": 0}, "usd": 0.0, "cut_off": s["cut_off"], "replayed": False})  # fmt: skip
        if api == "anthropic":
            messages = [*messages, {"role": "assistant", "content": ([{"type": "text", "text": s["say"]}] if s["say"] else []) + [{"type": "tool_use", "id": i, "name": t, "input": _load(a)} for i, t, a in made]}]
        else:
            messages = [*messages, {"role": "assistant", "content": s["say"] or None, **({"tool_calls": [{"id": i, "type": "function", "function": {"name": t, "arguments": a}} for i, t, a in made]} if made else {})}]
        results = [] if s["unanswered"] else list(zip(made, s["back"], strict=False))
        if results and api == "anthropic":
            messages = [*messages, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": r if isinstance(r, str) else r[0], **({} if isinstance(r, str) else {"is_error": True})} for (i, _, _), r in results]}]
        elif results:
            messages = [*messages, *({"role": "tool", "tool_call_id": i, "content": r if isinstance(r, str) else r[0]} for (i, _, _), r in results)]
        if s["user"]:
            messages = [*messages, {"role": "user", "content": s["user"]}]
    if stop:
        events.append({"type": "stop", "at": 1782350799.0, "why": stop, "text": f"It reached the limit: {stop}."})
    if crash:
        events.append({"type": "crash", "at": 1782350799.1, "kind": crash[0], "text": crash[1], "trace": crash[2] if len(crash) > 2 else ""})
    if end:
        events.append({"type": "end", "at": 1782350799.2, "calls": len(steps), "usd": 0.0, "unknown": 0, "tokens": 0, "seconds": 1.0})
    path = folder / ".lookafter" / "runs" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events), "utf-8")
    return path


def _load(text):
    try:
        return json.loads(text)
    except ValueError:
        return {}


def run(folder, *steps, **more):
    return _record.read(write(folder, *steps, **more))
