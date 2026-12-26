"""Plain words for the crashes people meet first when they build an agent.

explain() gives a cause and a next step when a crash matches a case below, and None when it doesn't. It never guesses.
What makes it better than a search engine: it knows the answer that the program tripped over.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from . import _wire


@dataclass
class Crash:
    why: str
    fix: str
    rule: str
    step: int | None = None  # the answer it is about, when it is about one


# Where things moved to. Each new address was imported with the versions in the comment before it was written here.
_LANGCHAIN = {  # langchain 1.7.1, langchain-classic 1.1.0, langchain-community 0.4.2, langchain-core 1.9.6, langchain-openai 1.8.11
    "initialize_agent": ("langchain_classic.agents", "langchain-classic"), "AgentExecutor": ("langchain_classic.agents", "langchain-classic"),
    "AgentType": ("langchain_classic.agents", "langchain-classic"), "create_react_agent": ("langchain_classic.agents", "langchain-classic"),
    "create_tool_calling_agent": ("langchain_classic.agents", "langchain-classic"), "Tool": ("langchain_core.tools", "langchain-core"),
    "ChatOpenAI": ("langchain_openai", "langchain-openai"), "OpenAI": ("langchain_openai", "langchain-openai"), "OpenAIEmbeddings": ("langchain_openai", "langchain-openai"),
    "PromptTemplate": ("langchain_core.prompts", "langchain-core"), "LLMChain": ("langchain_classic.chains", "langchain-classic"), "hub": ("langchain_classic", "langchain-classic"),
}  # fmt: skip
_LANGCHAIN_MODULES = {
    "chains": ("langchain_classic.chains", "langchain-classic"), "memory": ("langchain_classic.memory", "langchain-classic"), "retrievers": ("langchain_classic.retrievers", "langchain-classic"),
    "prompts": ("langchain_core.prompts", "langchain-core"), "output_parsers": ("langchain_core.output_parsers", "langchain-core"), "docstore": ("langchain_core.documents", "langchain-core"),
    "vectorstores": ("langchain_community.vectorstores", "langchain-community"), "document_loaders": ("langchain_community.document_loaders", "langchain-community"),
    "utilities": ("langchain_community.utilities", "langchain-community"), "callbacks": ("langchain_community.callbacks", "langchain-community"),
    "text_splitter": ("langchain_text_splitters", "langchain-text-splitters"), "schema": ("langchain_core.messages", "langchain-core"), "llms": ("langchain_openai", "langchain-openai"),
}  # fmt: skip
_AGENT_NAMES = ("initialize_agent", "AgentExecutor", "AgentType", "create_react_agent", "create_tool_calling_agent", "agents")

# The name in the import, and the name to install, where the two are different.
_PIP = {
    "dotenv": "python-dotenv", "bs4": "beautifulsoup4", "cv2": "opencv-python", "PIL": "pillow", "yaml": "pyyaml", "sklearn": "scikit-learn", "fitz": "pymupdf", "docx": "python-docx",
    "pptx": "python-pptx", "dateutil": "python-dateutil", "serpapi": "google-search-results", "google.genai": "google-genai", "agents": "openai-agents", "tavily": "tavily-python",
    "faiss": "faiss-cpu", "jwt": "pyjwt", "claude_agent_sdk": "claude-agent-sdk", "langchain_openai": "langchain-openai", "langchain_anthropic": "langchain-anthropic",
    "langchain_community": "langchain-community", "langchain_classic": "langchain-classic", "langchain_text_splitters": "langchain-text-splitters", "pydantic_ai": "pydantic-ai",
}  # fmt: skip
_SAME_NAME = {"openai", "anthropic", "langchain", "langgraph", "litellm", "groq", "mistralai", "ollama", "httpx", "requests", "pandas", "numpy", "pydantic", "tiktoken", "chromadb", "streamlit", "gradio", "fastapi", "rich", "smolagents", "crewai"}
_AI_FILES = _SAME_NAME | {"dotenv", "agents", "mcp", "json", "typing", "types", "random", "token", "email", "queue", "select", "code"}
_NO_KEY = re.compile(r"api_key client option must be set|Missing credentials|Could not resolve authentication method|No API key was provided|Missing key inputs|API key.{0,20}(?:required|not set|missing)", re.I)
_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", r"google[/\\]genai": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
_KEY_NAME = re.compile(r"^[A-Z][A-Z0-9_]*(?:KEY|TOKEN|SECRET)$")


def explain(kind: str, text: str, trace: str = "", run: Any = None) -> Crash | None:
    """kind is the exception's name, text what it says, trace the traceback. run is the recording, if there is one."""
    kind, text = str(kind or "").rsplit(".", 1)[-1], str(text or "")
    trace = str(trace or (getattr(run, "crash", None) or {}).get("trace") or "")
    found = None
    for case in (_hidden, _moved, _missing, _key, _rounds, _json, _no_text, _old_style, _arguments, _awaited, _not_json):
        try:
            found = case(kind, text, trace, _Last(run))
        except Exception:  # explaining a crash must never add a second one
            pass
        if found:
            return found
    return None


class _Last:
    """The last answer the program got."""

    def __init__(self, run: Any) -> None:
        call = next((c for c in reversed(run.calls) if c.answer), None) if run and run.calls else None
        parts = call.answer.parts if call else []
        self.n = call.n if call else None
        self.said = "\n".join(p.text for p in parts if p.kind == "text" and p.text).strip()
        self.asked = [(p.name, p.text or "") for p in parts if p.kind == "call"]
        self.thought = any(p.kind == "thinking" for p in parts)
        self.cut_off = bool(getattr(call, "cut_off", False))
        self.api = call.api if call else ""
        self.takes = _takes(call.tools or []) if call else {}

    @property
    def tool(self) -> str:
        return self.asked[0][0] if self.asked else ""


def _takes(tools: list[Any]) -> dict[str, list[str]]:
    """The arguments of each tool, as its description names them. A tool in a form that isn't known is left out."""
    out = {}
    for t in tools:
        try:
            f = t["function"] if isinstance(t.get("function"), dict) else t
            for d in f.get("functionDeclarations") or f.get("function_declarations") or [f]:
                schema = d.get("input_schema") or d.get("parameters") or {}
                out[str(d.get("name"))] = list(schema.get("properties") or {})
        except (AttributeError, TypeError):
            pass
    return out


def _place(trace: str) -> tuple[str, str]:
    """The function and the line of the person's own code where it crashed. Both are empty without a traceback."""
    best = ("", "")
    for path, name, line in re.findall(r'File "([^"]+)", line \d+, in (.+)\n(?!\s*File )\s*(.*)', trace):
        if not re.search(r"site-packages|dist-packages|[/\\]lib[/\\]python|[/\\]Lib[/\\]|<frozen|[/\\]lookafter[/\\]", path):
            best = (name.strip(), line.strip())
    return best


def _reads_answer(trace: str, last: _Last) -> bool:
    """True when the line that crashed is about the model's answer, and not inside one of the tools."""
    where, line = _place(trace)
    return where not in [n for n, _ in last.asked] and bool(re.search(r"\b(?:content|choices|message|output_text|completion|candidates)\b", line))


def _version(package: str) -> str:
    from importlib import metadata

    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return ""


def _install(package: str) -> str:
    """The command for this very Python, because a package is often installed in another one."""
    python = sys.executable or "python"
    python = f'"{python}"' if " " in python else python
    if find_spec("pip") is None:  # as in an environment that uv made
        return f"uv pip install --python {python} {package}"
    return f"{python} -m pip install {package}"


def set_key(name: str) -> str:
    """How to give the program its key, on this system."""
    windows = sys.platform == "win32"
    line = f'$env:{name}="your key"' if windows else f'export {name}="your key"'
    return f"Type this in the same terminal{' (PowerShell)' if windows else ''}, with your own key in it, and start the program again:\n\n    {line}\n\nIt lasts until you close the terminal. If the key is in a .env file, load that file first with load_dotenv()."


def _cut(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


# The cases


def _hidden(kind: str, text: str, trace: str, last: _Last) -> Crash | None:
    """The person's own file has the name of a package."""
    if kind not in ("ImportError", "AttributeError", "ModuleNotFoundError"):
        return None
    path = next(iter(re.findall(r"""['"(]([^'"()]*?\w+\.py)['")]""", text)), "")
    name = re.search(r"(?:from|module) '(\w+)", text) or re.search(r"No module named '(\w+)\.", text)
    if path and not re.search(r"site-packages|dist-packages", path) and re.split(r"[/\\]", path)[-1] != "__init__.py":
        file = re.split(r"[/\\]", path)[-1]
    elif name and name[1] in _AI_FILES and "is not a package" in text or (name and name[1] in _SAME_NAME and kind == "AttributeError" and Path(f"{name[1]}.py").is_file()):
        file = f"{name[1]}.py"
    else:
        return None
    if file[:-3] not in _AI_FILES or not name or name[1] != file[:-3]:
        return None
    return Crash(f"Your own file is called {file}, so Python loads that file instead of the {file[:-3]} package.", f"Rename {file} to something else, such as my_{file}, and run it again.", "hidden")


def _moved(kind: str, text: str, trace: str, last: _Last) -> Crash | None:
    """Code from an older guide, run with a newer package."""
    if kind == "APIRemovedInV1" or "no longer supported in openai>=1.0.0" in text:
        return Crash("This code was written for the openai package before version 1. " + _have("openai"), "Use client = openai.OpenAI() and then client.chat.completions.create(...). The answer's text is in response.choices[0].message.content.", "moved")
    gone = re.search(r"cannot import name '(\w+)' from '([\w.]+)'", text)
    module = re.search(r"No module named '([\w.]+)'", text)
    if gone and gone[2].split(".")[0] == "langchain" and _version("langchain"):
        return _langchain(gone[1], _LANGCHAIN.get(gone[1]))
    if module and module[1].startswith("langchain.") and _version("langchain"):
        part = module[1].split(".")[1]
        return _langchain(module[1], _LANGCHAIN_MODULES.get(part))
    if "module 'openai' has no attribute 'error'" in text or (module and module[1] == "openai.error"):
        return Crash("The openai package has had no openai.error since version 1. " + _have("openai"), "The errors are in openai itself now: write openai.RateLimitError instead of openai.error.RateLimitError.", "moved")
    if (gone and gone[1] in ("HUMAN_PROMPT", "AI_PROMPT") and gone[2] == "anthropic") or re.search(r"'(?:Async)?Anthropic' object has no attribute 'completions?'", text):
        return Crash("This code uses Anthropic's old text completions. " + _have("anthropic"), 'Use client.messages.create(model=..., max_tokens=2000, messages=[{"role": "user", "content": "..."}]).', "moved")
    if module and module[1] == "google.generativeai":
        return Crash("google.generativeai is Google's old package. The new one is called google-genai.", f"{_install('google-genai')}, and then: from google import genai. The calls look different, so follow a current guide.", "moved")
    return None


def _have(package: str) -> str:
    version = _version(package)
    return f"You have {package} {version}." if version else ""


def _langchain(name: str, home: tuple[str, str] | None) -> Crash:
    version = _version("langchain")
    why = f"This code was written for an older LangChain. You have version {version}, and {name} isn't there any more."
    if name in _AGENT_NAMES:
        fix = "For a new agent, use the current way: from langchain.agents import create_agent."
        if home:
            fix += f" To keep the old code, import {name} from {home[0]} instead ({_install(home[1])})."
        return Crash(why, fix, "moved")
    if home:
        return Crash(why, f"It lives in {home[0]} now. Change the import, and if that package is missing: {_install(home[1])}", "moved")
    return Crash(why, "Look for a guide written for LangChain 1, or for this name in the langchain-classic package, which holds the older parts.", "moved")


def _missing(kind: str, text: str, trace: str, last: _Last) -> Crash | None:
    found = re.search(r"No module named '([\w.]+)'", text)
    google = kind == "ImportError" and re.search(r"cannot import name 'genai' from 'google'", text)
    if not (found and kind == "ModuleNotFoundError") and not google:
        return None
    name = "google.genai" if google or not found else found[1]
    top = name.split(".")[0]
    package = _PIP.get(name) or _PIP.get(top) or (top if top in _SAME_NAME else "")
    if not package:
        return None
    named = f"{name} comes from a package called {package}, and" if package != top else f"The {package} package"
    if re.search(r"[/\\](?:pipx|uv[/\\]tools)[/\\]", sys.prefix):
        return Crash(f"lookafter is installed on its own, away from your agent's packages, so it can't find {package}.", "Install lookafter next to them: turn on your agent's environment (source .venv/bin/activate) and type pip install lookafter. pipx and uv tool keep it apart.", "missing")
    return Crash(f"{named} {'it ' if package != top else ''}isn't installed in the Python that runs this program.", f"{_install(package)}", "missing")


def _key(kind: str, text: str, trace: str, last: _Last) -> Crash | None:
    name = text.strip("'\"")
    if kind == "KeyError" and _KEY_NAME.match(name):
        return Crash(f"The environment variable {name} isn't set in this terminal.", set_key(name), "key")
    if last.n is None and kind in ("TypeError", "ValueError", "OpenAIError", "AnthropicError", "GroqError", "MistralError") and _NO_KEY.search(text):
        name = (re.search(r"\b[A-Z]+_API_KEY\b", text) or [""])[0] or next((v for k, v in _KEYS.items() if re.search(rf"site-packages[/\\]{k}[/\\]", trace)), "")
        return Crash("Your program has no API key. Get one from your provider.", set_key(name or "NAME_OF_THE_KEY"), "key")
    return None


def _rounds(kind: str, text: str, trace: str, last: _Last) -> Crash | None:
    """The framework's own limit on how often an agent may go round."""
    limit = re.search(r"Recursion limit of (\d+) reached|Max turns \((\d+)\) exceeded|request_limit of (\d+)", text)
    if kind not in ("GraphRecursionError", "MaxTurnsExceeded", "UsageLimitExceeded") or not limit:
        return None
    number = next(g for g in limit.groups() if g)
    setting = {"GraphRecursionError": "recursion_limit", "MaxTurnsExceeded": "max_turns", "UsageLimitExceeded": "request_limit"}[kind]
    return Crash(f"The agent used all {number} of the rounds it is allowed and still hadn't finished.", f"First look at its last few steps. If it is repeating itself, fix what the tool returns. If every step was useful, raise {setting}.", "rounds", last.n)


def _json(kind: str, text: str, trace: str, last: _Last) -> Crash | None:
    none = kind == "TypeError" and "the JSON object must be str" in text and "NoneType" in text
    if kind != "JSONDecodeError" and not none or last.n is None:
        return None
    bad = next(((name, args) for name, args in last.asked if args and _json_error(args) == text), None)
    if bad:
        cut = " because it reached the length limit" if last.cut_off else ""
        return Crash(f"Your code read the arguments for {bad[0]} as JSON, and in answer {last.n} they aren't: {_cut(bad[1], 120)}" + (f" They stop in the middle{cut}." if last.cut_off else ""),
                     "Raise max_tokens." if last.cut_off else "Catch this error, and send it back as the tool's result, so the model can try again.", "json", last.n)  # fmt: skip
    if last.asked:  # the tool may have read something else as JSON, such as a web page
        if last.said or not _reads_answer(trace, last):
            return None
        return Crash(f"Your code read the text of answer {last.n} as JSON, but that answer has no text. It is a call to {last.tool}.", "Look for tool calls first. Run the tool, send its result back, and read the text of the answer that comes after.", "json", last.n)
    if not none and _json_error(last.said) != text or re.search(r"[/\\](?:requests|httpx|aiohttp|urllib)[/\\]", trace):
        return None  # it was reading something else
    if not last.said:
        return Crash(f"Your code read answer {last.n} as JSON, but the answer is empty.", "Look at the last message you sent to the model.", "json", last.n)
    if last.cut_off:
        return Crash(f"Answer {last.n} reached the length limit, so its JSON stops in the middle: ...{_cut(last.said[-60:])}", "Raise max_tokens (or max_output_tokens).", "json", last.n)
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", last.said, re.S | re.I)
    if fence and not _json_error(fence[1]):
        return Crash(f"In answer {last.n} the model put its JSON inside a ``` block, and your code read the whole answer as JSON.", "Ask for JSON with your provider's structured output setting. Or take the text between the ``` marks before you read it.", "json", last.n)
    start = min((i for i in (last.said.find("{"), last.said.find("[")) if i >= 0), default=-1)
    if start < 0 or start > 0:
        about = "normal words, not JSON" if start < 0 else "normal words before the JSON"
        return Crash(f"Answer {last.n} is {about}: {_cut(last.said, 100)}", "Ask for JSON with your provider's structured output setting, so the model can't write anything else.", "json", last.n)
    return Crash(f"The JSON in answer {last.n} has a mistake in it: {text}", "Ask for JSON with your provider's structured output setting. Or catch this error and ask the model again.", "json", last.n)


def _json_error(text: str) -> str:
    """What Python says when it reads this as JSON. Empty when it is fine."""
    try:
        _wire.loads(text)
    except ValueError as e:
        return str(e)
    return ""


_READS_TEXT = re.compile(
    r"'(?:\w*ToolUseBlock|\w*FunctionToolCall|\w*ToolCall|ThinkingBlock|RedactedThinkingBlock|ResponseReasoningItem)' object has no attribute '(?:text|content)'"
    r"|can only concatenate str \(not \"NoneType\"\)|unsupported operand type\(s\) for \+=?: '(?:NoneType' and 'str|str' and 'NoneType)'"
    r"|'NoneType' object (?:has no attribute '(?:strip|split|lower|upper|replace|startswith|endswith|find|splitlines|encode|text|format)'|is not (?:iterable|subscriptable))"
    r"|argument of type 'NoneType' is not (?:iterable|a container or iterable)|object of type 'NoneType' has no len\(\)|expected string or bytes-like object, got 'NoneType'"
)


def _no_text(kind: str, text: str, trace: str, last: _Last) -> Crash | None:
    """The program read the text of an answer that is a tool call."""
    if kind not in ("AttributeError", "TypeError") or not _READS_TEXT.search(text):
        return None
    if "Thinking" in text or "ReasoningItem" in text:
        return Crash("The first part of an answer can hold the model's thinking, which has no text field.", 'Go through all the parts and take the ones of type "text", instead of the first one.', "no_text", last.n)
    if last.asked and ("NoneType" not in text or (not last.said and _reads_answer(trace, last))):
        return Crash(f"Your code read the text of answer {last.n}, but the model asked for a tool there: {last.tool}({_cut(last.asked[0][1], 80)}). That part has no text.",
                     "Check for tool calls first. Run the tool, add its result to the messages, and call the model again. Read the text when it stops asking for tools.", "no_text", last.n)  # fmt: skip
    return None  # some other None, which says nothing about the model


def _old_style(kind: str, text: str, trace: str, last: _Last) -> Crash | None:
    found = re.search(r"'((?:Parsed)?ChatCompletion\w*|Message|Response|GenerateContentResponse|AIMessage|Choice)' object is not subscriptable|'(ChatCompletionMessage|ChatCompletion|Message|Response)' object has no attribute 'get'", text)
    if kind in ("TypeError", "AttributeError") and found:
        name = found[1] or found[2]
        if {"Message": "anthropic", "Response": "responses", "Choice": "chat"}.get(name, last.api) != last.api or (name == "Response" and last.asked):
            return None  # many packages have something with these names. requests has a Response too
        example = {"Message": "message.content[0].text", "Response": "response.output_text", "GenerateContentResponse": "response.text", "AIMessage": "message.content"}.get(name, "response.choices[0].message.content")
        return Crash(f"The answer is an object ({name}), not a dictionary, so [\"...\"] doesn't work on it.", f"Use dots instead: {example}", "old_style", last.n)
    if kind == "AttributeError" and re.search(r"'list' object has no attribute '(?:text|strip|split|lower)'", text) and last.api == "anthropic" and _reads_answer(trace, last):
        return Crash("The content of an answer is a list of parts, not one text.", "Take the text out of the parts: message.content[0].text. With tools, check each part's type first.", "old_style", last.n)
    return None


def _arguments(kind: str, text: str, trace: str, last: _Last) -> Crash | None:
    """The model filled in the tool's arguments in another way than the code expects."""
    if not last.asked:
        return None
    if kind == "KeyError":
        key = text.strip("'\"")
        if key in [name for name, _ in last.asked]:
            return Crash(f"In answer {last.n} the model asked for the tool {key}, and the place where your code looks up its tools has nothing with that name.",
                         f"Add {key} there. If you never gave the model that tool, send an error back as the result, with the names it can use, so it can try again.", "no_tool", last.n)  # fmt: skip
        for name, args in last.asked:
            has = _names(args)
            if has is not None and key not in has and key in last.takes.get(name, []):
                return Crash(f'Your code looked for "{key}". In answer {last.n} the model called {name} with {_and(has)}.',
                             f'Read it with args.get("{key}"). When it is missing, send an error back as the tool\'s result, so the model can try again. Mark it as required in the tool\'s description.', "arguments", last.n)  # fmt: skip
    wrong = re.search(r"(\w+)\(\) (?:got an unexpected keyword argument '(\w*)'|missing \d+ required (?:positional|keyword-only) arguments?: (.+))", text)
    if kind == "TypeError" and wrong:
        call = next(((n, a) for n, a in last.asked if n == wrong[1]), None) or (last.asked[0] if len(last.asked) == 1 and _fits(wrong, last) else None)
        if call:
            what = f'"{wrong[2]}", which {wrong[1]} doesn\'t take' if wrong[2] is not None else f"without {wrong[3]}"
            how = f"with {what}" if wrong[2] is not None else what
            return Crash(f"In answer {last.n} the model called {call[0]} {how}.", "Catch the error around the tool call and send it back as the tool's result, so the model can try again. Check that the description names the same arguments as the function.", "arguments", last.n)
    return None


def _fits(wrong: re.Match[str], last: _Last) -> bool:
    """The function has another name than the tool. Is the argument that it complains about one of this call?"""
    name, args = last.asked[0]
    has = _names(args) or []
    return wrong[2] in has if wrong[2] is not None else any(x in last.takes.get(name, []) and x not in has for x in re.findall(r"'(\w+)'", wrong[3]))


def _names(args: str) -> list[str] | None:
    try:
        value = _wire.loads(args or "{}")
    except ValueError:
        return None
    return list(value) if isinstance(value, dict) else None


def _and(names: list[str]) -> str:
    return " and ".join(f'"{n}"' for n in names[:6]) or "no arguments"


def _awaited(kind: str, text: str, trace: str, last: _Last) -> Crash | None:
    if "'coroutine' object" in text and kind in ("AttributeError", "TypeError"):
        return Crash("This is an async call that hasn't run yet. It needs await in front of it.", "Write await before the call, inside an async def function. Or use the normal client instead of the Async one.", "await")
    if kind == "RuntimeError" and "asyncio.run() cannot be called from a running event loop" in text:
        return Crash("A notebook (or another async program) is already running an event loop, and asyncio.run() can't start a second one.", "In a notebook, write await main() instead of asyncio.run(main()).", "await")
    return None


def _not_json(kind: str, text: str, trace: str, last: _Last) -> Crash | None:
    found = re.search(r"Object of type (\w+) is not JSON serializable", text)
    if kind != "TypeError" or not found:
        return None
    if re.search(r"Block$|^ChatCompletion|^Response|Message$|ToolCall$", found[1]):
        return Crash(f"A {found[1]} is an object from the AI package, and it can't be saved as JSON the way it is.", "Turn it into a dictionary first, with .model_dump().", "not_json", last.n)
    if last.asked:
        return Crash(f"Your code tried to write a {found[1]} as JSON, and JSON has no such thing.", "If it is a tool's result, turn it into text before you send it back: str(result), or json.dumps(result, default=str).", "not_json", last.n)
    return None
