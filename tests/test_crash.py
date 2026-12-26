"""Crashes in the person's own program. Where it can, a test makes the real package raise the real error."""

import json
import traceback

import pytest
from recorded import run, step

from lookafter import _crash, _why

READ_CALL = ("read_file", {"path": "notes.txt"})


def crash_of(do):
    """(kind, text, trace) of what do() raises."""
    try:
        do()
    except Exception as e:
        return type(e).__name__, str(e), traceback.format_exc()
    raise AssertionError("it didn't crash")


def explained(crash, *steps, tmp_path=None):
    return _crash.explain(*crash, run(tmp_path, *steps, crash=crash) if steps else None)


# Imports


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("cannot import name 'initialize_agent' from 'langchain.agents' (/x/site-packages/langchain/agents/__init__.py)", ["create_agent", "langchain_classic.agents"]),
        ("No module named 'langchain.chains'", ["langchain_classic.chains", "langchain-classic"]),
        ("No module named 'langchain.text_splitter'", ["langchain_text_splitters"]),
        ("cannot import name 'ChatOpenAI' from 'langchain.chat_models' (/x/site-packages/langchain/chat_models/__init__.py)", ["langchain_openai"]),
        ("cannot import name 'Something' from 'langchain' (/x/site-packages/langchain/__init__.py)", ["langchain-classic"]),
    ],
)
def test_moved_langchain_names(text, says, monkeypatch):
    monkeypatch.setattr(_crash, "_version", lambda package: "1.7.1")
    c = _crash.explain("ModuleNotFoundError" if text.startswith("No module") else "ImportError", text)
    assert c.rule == "moved" and "1.7.1" in c.why and all(s in c.fix for s in says)


def test_every_new_address_is_real():
    """Needs the LangChain packages. The addresses go out of date, so run this before each release."""
    import importlib

    for package in ("langchain_classic", "langchain_community", "langchain_openai", "langchain_text_splitters"):
        pytest.importorskip(package)
    for name, (module, _) in _crash._LANGCHAIN.items():
        exec(f"from {module} import {name}")
    for module, _ in _crash._LANGCHAIN_MODULES.values():
        importlib.import_module(module)
    from langchain.agents import create_agent  # noqa: F401


def test_langchain_that_is_not_installed_is_not_called_old(monkeypatch):
    monkeypatch.setattr(_crash, "_version", lambda package: "")
    assert _crash.explain("ModuleNotFoundError", "No module named 'langchain.chains'").rule == "missing"


def test_the_old_openai_way():
    openai = pytest.importorskip("openai")
    c = explained(crash_of(lambda: openai.ChatCompletion.create(model="x")))
    assert c.rule == "moved" and "client.chat.completions.create" in c.fix and openai.__version__ in c.why


def test_a_package_with_another_name(monkeypatch):
    monkeypatch.setattr(_crash, "find_spec", lambda name: object())
    c = _crash.explain("ModuleNotFoundError", "No module named 'dotenv'")
    assert "python-dotenv" in c.why and c.fix.endswith("-m pip install python-dotenv")
    monkeypatch.setattr(_crash, "find_spec", lambda name: None)  # an environment made by uv has no pip
    assert _crash.explain("ModuleNotFoundError", "No module named 'dotenv'").fix.startswith("uv pip install --python ")


def test_an_unknown_package_is_not_guessed():
    """A made-up name to install could be somebody's trap."""
    assert _crash.explain("ModuleNotFoundError", "No module named 'my_helpers'") is None


@pytest.mark.parametrize(
    ("kind", "text"),
    [
        ("ImportError", "cannot import name 'OpenAI' from 'openai' (consider renaming '/home/me/openai.py' if it has the same name as a library you intended to import)"),
        ("ImportError", "cannot import name 'OpenAI' from 'openai' (/home/me/openai.py)"),
        ("ImportError", "cannot import name 'OpenAI' from partially initialized module 'openai' (most likely due to a circular import) (C:\\me\\openai.py)"),
        ("AttributeError", "module 'openai' has no attribute 'OpenAI' (consider renaming '/home/me/openai.py' if it has the same name as a library you intended to import)"),
    ],
)
def test_a_file_that_hides_a_package(kind, text):
    c = _crash.explain(kind, text)
    assert c.rule == "hidden" and "openai.py" in c.why and "Rename openai.py" in c.fix


def test_a_name_missing_from_your_own_module_is_not_a_hidden_package():
    assert _crash.explain("ImportError", "cannot import name 'load' from 'helpers' (/home/me/helpers.py)") is None


def test_a_key_that_is_not_set():
    assert "OPENAI_API_KEY" in _crash.explain("KeyError", "'OPENAI_API_KEY'").why


# Reading the answer

AT_ANSWER = 'Traceback (most recent call last):\n  File "/home/me/agent.py", line 9, in <module>\n    print("Answer: " + response.choices[0].message.content)\n'
IN_TOOL = 'Traceback (most recent call last):\n  File "/home/me/agent.py", line 30, in main\n    out = read_file(**args)\n  File "/home/me/agent.py", line 9, in read_file\n    return page.content.strip()\n'


def test_text_of_a_tool_call(tmp_path):
    types = pytest.importorskip("anthropic.types")
    block = types.ToolUseBlock.model_construct(id="t1", name="read_file", input={"path": "notes.txt"}, type="tool_use")
    c = explained(crash_of(lambda: block.text), step("", READ_CALL, unanswered=True), tmp_path=tmp_path)
    assert (c.rule, c.step) == ("no_text", 1) and "read_file" in c.why


@pytest.mark.parametrize("do", [lambda t: "Answer: " + t, lambda t: t.strip(), lambda t: len(t), lambda t: "a" in t, lambda t: t + "a", lambda t: t[0]])
def test_no_text_because_of_a_tool_call(tmp_path, do):
    kind, text, _ = crash_of(lambda: do(None))
    c = explained((kind, text, AT_ANSWER), step("", READ_CALL, unanswered=True), tmp_path=tmp_path)
    assert c.rule == "no_text" and "answer 1" in c.why and "read_file" in c.why
    for elsewhere in (IN_TOOL, ""):  # the tool's own code can trip over a None too
        assert explained((kind, text, elsewhere), step("", READ_CALL, unanswered=True), tmp_path=tmp_path) is None


def test_another_none_is_not_blamed_on_the_model(tmp_path):
    assert explained(crash_of(lambda: None.strip()), step("The total is 42."), tmp_path=tmp_path) is None
    assert explained(crash_of(lambda: None.strip())) is None


def test_an_answer_used_as_a_dictionary(tmp_path):
    types = pytest.importorskip("openai.types.chat")
    answer = types.ChatCompletion.model_construct(id="x", choices=[])
    c = explained(crash_of(lambda: answer["choices"]), step("hi"), tmp_path=tmp_path)
    assert c.rule == "old_style" and "response.choices[0].message.content" in c.fix


def test_missing_await():
    async def ask():
        return 1

    def go():
        waiting = ask()
        try:
            waiting.choices
        finally:
            waiting.close()

    assert "await" in explained(crash_of(go)).fix


# JSON


@pytest.mark.parametrize(
    ("said", "cut_off", "says"),
    [
        ('```json\n{"total": 42}\n```', False, "``` block"),
        ('Here is the JSON:\n{"total": 42}', False, "normal words before the JSON"),
        ("The total is 42.", False, "normal words, not JSON"),
        ('{"total": 42, "rows": [1, 2', True, "length limit"),
        ("{'total': 42}", False, "has a mistake"),
    ],
)
def test_an_answer_that_is_not_json(tmp_path, said, cut_off, says):
    c = explained(crash_of(lambda: json.loads(said)), step(said, cut_off=cut_off), tmp_path=tmp_path)
    assert (c.rule, c.step) == ("json", 1) and says in c.why


def test_arguments_that_are_not_json(tmp_path):
    c = explained(crash_of(lambda: json.loads('{"path": "no')), step("", ("read_file", '{"path": "no'), cut_off=True, unanswered=True), tmp_path=tmp_path)
    assert "read_file" in c.why and "Raise max_tokens" in c.fix


def test_a_tool_call_read_as_json(tmp_path):
    kind, text, _ = crash_of(lambda: json.loads(""))
    c = explained((kind, text, AT_ANSWER), step("", READ_CALL, unanswered=True), tmp_path=tmp_path)
    assert "It is a call to read_file" in c.why
    assert explained((kind, text, IN_TOOL), step("", READ_CALL, unanswered=True), tmp_path=tmp_path) is None
    assert explained((kind, text, IN_TOOL), step("I'll read it.", READ_CALL, unanswered=True), tmp_path=tmp_path) is None


def test_a_web_page_that_is_not_json_is_not_blamed_on_the_model(tmp_path):
    trace = AT_ANSWER + '  File "/x/site-packages/requests/models.py", line 975, in json\n    return complexjson.loads(self.text)\n'
    kind, text, _ = crash_of(lambda: json.loads("The total is 42."))
    assert explained((kind, text, trace), step("The total is 42."), tmp_path=tmp_path) is None


def test_json_from_somewhere_else_is_not_blamed_on_the_model(tmp_path):
    assert explained(crash_of(lambda: json.loads("<html>")), step('{"total": 42}'), tmp_path=tmp_path) is None
    assert explained(crash_of(lambda: json.loads("<html>"))) is None


# Tools


def test_an_argument_under_another_name(tmp_path):
    c = explained(("KeyError", "'path'", ""), step("", ("read_file", {"file": "notes.txt"}), unanswered=True), tmp_path=tmp_path)
    assert '"file"' in c.why and '"path"' in c.why
    assert explained(("KeyError", "'price'", ""), step("The price is 3."), tmp_path=tmp_path) is None
    assert explained(("KeyError", "'temp'", ""), step("", READ_CALL, unanswered=True), tmp_path=tmp_path) is None  # no argument is called that


def test_a_tool_that_is_not_in_the_table(tmp_path):
    """TOOLS[call.name](**call.input)"""
    c = explained(("KeyError", "'read_file'", ""), step("", READ_CALL, unanswered=True), tmp_path=tmp_path)
    assert (c.rule, c.step) == ("no_tool", 1) and "Add read_file there" in c.fix and "send an error back" in c.fix


def test_tools_in_an_odd_form_do_not_hide_the_other_explanations(tmp_path):
    odd = ("web_search", None, {"function": "x", "parameters": "y"}, {"functionDeclarations": 3}, {"name": "read_file", "input_schema": {"properties": {"path": {}}}})
    r = run(tmp_path, step("", ("read_file", {"file": "a"}), unanswered=True), tools=odd)
    assert _crash.explain("ModuleNotFoundError", "No module named 'dotenv'", "", r).rule == "missing"
    assert '"path"' in _crash.explain("KeyError", "'path'", "", r).why


def test_a_response_of_another_package(tmp_path):
    crash = ("TypeError", "'Response' object is not subscriptable", IN_TOOL)
    assert explained(crash, step("", READ_CALL, unanswered=True), tmp_path=tmp_path) is None


def test_an_argument_the_function_does_not_take(tmp_path):
    def read_file(path):
        return path

    c = explained(crash_of(lambda: read_file(file="a")), step("", ("read_file", {"file": "a"}), unanswered=True), tmp_path=tmp_path)
    assert c.rule == "arguments" and '"file"' in c.why
    c = explained(crash_of(lambda: read_file()), step("", ("read_file", {}), unanswered=True), tmp_path=tmp_path)
    assert "without 'path'" in c.why


@pytest.mark.parametrize(("kind", "text", "setting"), [("GraphRecursionError", "Recursion limit of 25 reached without hitting a stop condition.", "recursion_limit"), ("MaxTurnsExceeded", "Max turns (10) exceeded", "max_turns"), ("UsageLimitExceeded", "The next request would exceed the request_limit of 50", "request_limit")])
def test_the_frameworks_own_limits(kind, text, setting):
    c = _crash.explain(kind, text)
    assert setting in c.fix and "all " in c.why


def test_a_result_that_is_not_text(tmp_path):
    import datetime

    c = explained(crash_of(lambda: json.dumps({"at": datetime.date(2026, 1, 2)})), step("", READ_CALL, unanswered=True), tmp_path=tmp_path)
    assert c.rule == "not_json" and "str(result)" in c.fix


# In lookafter why


def test_why_names_the_line_of_your_own_code(tmp_path):
    trace = 'Traceback (most recent call last):\n  File "/home/me/agent.py", line 12, in run_tool\n    return data["temp"]\n  File "/usr/lib/python3.13/json/__init__.py", line 3, in x\nZeroDivisionError: division by zero'
    f = _why.why(run(tmp_path, step("", READ_CALL, unanswered=True), crash=("ZeroDivisionError", "division by zero", trace))).found
    assert (f.step, f.sure) == (1, True) and "agent.py, line 12, in run_tool" in f.what and "read_file" in f.why


def test_a_crash_before_the_first_call(tmp_path):
    w = _why.why(run(tmp_path, crash=("ModuleNotFoundError", "No module named 'dotenv'", "")))
    assert w.found.step == 0 and "python-dotenv" in w.found.fix


@pytest.mark.parametrize("kind", ["", None, "ValueError", "KeyboardInterrupt"])
def test_anything_else_gets_no_guess(kind):
    assert _crash.explain(kind, None) is None
    assert _crash.explain(kind, "something odd") is None


def test_a_tool_that_the_program_does_not_have(tmp_path):
    """TOOLS[call.name] fails, so the advice is about the program's own tools and not about the arguments."""
    r = run(tmp_path, step("", ("find_places", {"city": "Oslo"}), unanswered=True), crash=("KeyError", "'find_places'"))
    got = _crash.explain("KeyError", "'find_places'", "", r)
    assert got.rule == "no_tool" and "Add find_places there" in got.fix and "args.get" not in got.fix
    assert "(find_places)" in _why.at_end(r) and "args.get" not in _why.at_end(r)
    places = {"name": "find_places", "description": "Find places", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}
    r = run(tmp_path, step("", ("find_places", {"town": "Oslo"}), unanswered=True), tools=(places,), crash=("KeyError", "'city'"))
    assert 'args.get("city")' in _crash.explain("KeyError", "'city'", "", r).fix
