"""Keys in code, prompt caching, long waits, what was spent, and advice that fits the way the program was started."""

import asyncio
import json
import subprocess
import sys
import time

import pytest
from test_features import notes, run
from test_lookafter import JSON, KEY, SRC, anthropic, anthropic_stream, ask, http, loop_messages, story

import lookafter
from lookafter import _core, _explain

__all__ = ["http"]  # a fixture
MODEL = "claude-haiku-4-5"


def program(http, service, tmp_path, body, name="agent.py"):
    (tmp_path / name).write_text(f"""
import {http.__name__} as h
c = h.Client()
def ask(messages, key="short", **more):
    return c.post("{service.url}/messages", headers={{"x-api-key": key}}, json={{"model": "{MODEL}", "messages": messages, **more}})
{body}
""")


# Advice that fits


def test_advice_is_a_command_when_it_was_started_with_one(http, service, tmp_path):
    service.default = anthropic()
    program(http, service, tmp_path, "for i in range(9): ask([{'role': 'user', 'content': str(i)}])")
    p = run(tmp_path, "run", "--max-calls", "2", "agent.py")
    assert "raise it: lookafter run --max-calls 10 agent.py" in p.stderr and "lookafter.start(" not in p.stderr
    assert "Re-run without paying again: lookafter run --max-calls 2 --replay agent.py" in p.stderr
    p = run(tmp_path, "run", "--max-calls", "2", "-m", "agent")
    assert "raise it: lookafter run --max-calls 10 -m agent" in p.stderr


def test_the_advice_works_when_it_is_copied(http, service, tmp_path):
    service.default = anthropic()
    program(http, service, tmp_path, f"for i in range(8): ask({loop_messages(6)!r})")
    advice = run(tmp_path, "run", "agent.py").stderr.split("If repeating is expected, allow more: ")[1].splitlines()[0]
    assert advice == "lookafter run --max-repeats 20 agent.py"
    assert run(tmp_path, *advice.split()[1:]).returncode == 0


def test_the_advice_keeps_what_was_typed(http, service, tmp_path):
    service.default = anthropic()
    program(http, service, tmp_path, "import sys\nprint(sys.argv)\nfor i in range(9): ask([{'role': 'user', 'content': str(i)}])", "my agent.py")
    p = run(tmp_path, "run", "--max-calls", "2", "--max-usd", "none", "my agent.py", "two words", "--fast")
    assert 'lookafter run --max-calls 10 --max-usd none "my agent.py" "two words" --fast' in p.stderr
    assert 'lookafter run --max-calls 2 --max-usd none --replay "my agent.py" "two words" --fast' in p.stderr


def test_advice_is_code_when_it_was_started_in_code(http, service):
    service.default = anthropic()
    lookafter.start(max_calls=1)
    with http.Client() as c:
        ask(c, service)
        with pytest.raises(lookafter.Stopped, match=r"raise it: lookafter\.start\(max_calls=5\)"):
            ask(c, service, "again")


# A key in the code


def test_a_key_in_the_code_gets_a_warning_without_the_key(http, service, tmp_path):
    service.default = anthropic()
    program(http, service, tmp_path, "import settings\nask([{'role': 'user', 'content': 'hi'}], settings.KEY)\nask([{'role': 'user', 'content': 'ho'}], settings.KEY)")
    (tmp_path / "settings.py").write_text(f"# mine\nKEY = '{KEY}'\n")
    p = run(tmp_path, "run", "agent.py")
    assert p.stderr.count("Your API key is written in settings.py, line 2.") == 1
    assert KEY not in p.stderr + (tmp_path / ".lookafter" / "last.md").read_text("utf-8")


def test_no_warning_for_a_key_from_the_environment_or_a_stand_in_key(http, service, tmp_path):
    service.default = anthropic()
    program(http, service, tmp_path, "import os\nask([{'role': 'user', 'content': 'hi'}], os.environ['MY_KEY'])")
    assert "Your API key is written" not in run(tmp_path, "run", "agent.py", MY_KEY=KEY).stderr
    program(http, service, tmp_path, "ask([{'role': 'user', 'content': 'hi'}], 'not-needed-here')")
    assert "Your API key is written" not in run(tmp_path, "run", "agent.py").stderr


# Prompt caching


@pytest.fixture
def prices(service, monkeypatch):
    def price(model, host, usage):
        read, write = usage["cache_read"], usage["cache_write"]
        return ((usage["input"] - read - write) + read * 0.1 + write * 1.25 + usage["output"] * 5) / 1e6

    monkeypatch.setattr(_core, "_price", price)
    monkeypatch.setattr(_core, "_CACHING", (service.url.removeprefix("http://").split("/")[0],))


def talk(http, service, size=20_000, steps=6, first="hi", **extra):
    messages = [{"role": "user", "content": first}]
    with http.Client() as c:
        for i in range(steps):
            service.replies = [anthropic(f"answer {i}", usage=(size + i * 100, 10))]
            ask(c, service, messages, **extra)
            messages = [*messages, {"role": "assistant", "content": f"answer {i}"}, {"role": "user", "content": f"and {i}?"}]


def test_says_what_prompt_caching_would_save(http, service, prices, capsys):
    lookafter.start()
    talk(http, service)
    # paid: 6 answers of 10 tokens and 121,500 tokens of input. With caching: 20,000 written, then 100 more each time, and the rest read.
    cached = (20_000 * 1.25 + 5 * 100 * 1.25 + (20_000 * 5 + 100 * 10) * 0.1 + 300) / 1e6
    note = next(n for n in notes(capsys) if "Prompt caching" in n)
    assert f"from about ${(121_500 + 300) / 1e6:.2f} to ${cached:.2f}" in note and "cache_control={'type': 'ephemeral'}" in note


@pytest.mark.parametrize("why", ["already on", "too short", "too slow", "other questions", "another service", "one call"])
def test_no_word_about_caching_when_it_would_not_help(http, service, prices, monkeypatch, capsys, why):
    if why == "too slow":
        monkeypatch.setattr(_core, "_CACHE_SECONDS", 0)
    if why == "another service":
        monkeypatch.setattr(_core, "_CACHING", ("api.anthropic.com",))
    lookafter.start()
    if why == "other questions":
        for i in range(6):
            talk(http, service, steps=1, first=f"question {i}")
    else:
        talk(http, service, size=3000 if why == "too short" else 20_000, steps=1 if why == "one call" else 6, **({"cache_control": {"type": "ephemeral"}} if why == "already on" else {}))
    assert not [n for n in notes(capsys) if "caching" in n]


def test_an_odd_request_never_breaks_the_program(http, service, prices):
    service.default = anthropic()
    lookafter.start()
    with http.Client() as c:
        for messages in ([], [None], [{"role": "user"}], [1, 2]):
            assert ask(c, service, messages).status_code == 200


# Long waits


class Slow(list):
    def pop(self, i):
        time.sleep(0.4)
        return super().pop(i)


def test_says_when_an_answer_takes_long(http, service, monkeypatch, capsys):
    monkeypatch.setattr(_core, "_WAIT", 0.15)
    service.replies = Slow([anthropic(), anthropic()])
    lookafter.start()
    with http.Client() as c:
        ask(c, service)

    async def go():
        async with http.AsyncClient() as c:
            await ask(c, service)

    asyncio.run(go())
    shown = capsys.readouterr().err
    assert [f"step {n}: no answer from {MODEL} yet" in shown for n in (1, 2)] == [True, True]
    time.sleep(0.3)
    assert "no answer" not in capsys.readouterr().err  # it stops when the answer is there


def test_quiet_while_an_answer_streams_and_in_quiet_mode(http, service, monkeypatch, capsys):
    monkeypatch.setattr(_core, "_WAIT", 0.15)
    service.replies = [anthropic_stream()]
    lookafter.start()
    with http.Client() as c, c.stream("POST", service.url + "/messages", json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}) as r:
        time.sleep(0.4)
        r.read()
    lookafter.start(quiet=True)
    service.replies = Slow([anthropic()])
    with http.Client() as c:
        ask(c, service)
    assert "no answer" not in capsys.readouterr().err


# Spending and color


def test_spend_adds_up_each_day(tmp_path):
    def spend():
        return subprocess.run([sys.executable, "-m", "lookafter", "spend"], check=True, cwd=tmp_path, env={"PYTHONPATH": SRC, "SYSTEMROOT": "C:\\Windows"}, capture_output=True, text=True).stdout

    assert "Nothing spent yet" in spend()
    (tmp_path / ".lookafter").mkdir()
    (tmp_path / ".lookafter" / "spend.txt").write_text("2026-12-23 0.500000\nbroken\n2026-12-24 1.000000\n2026-12-24 0.250000\n2026-12-24 x\n")
    out = spend()
    assert "2026-12-23   $0.50\n2026-12-24   $1.25\nAll days     $1.75\n" in out and "estimates" in out


def test_color_only_in_a_terminal(http, service, monkeypatch, capsys):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("WT_SESSION", "1")
    assert _core._color("x", 33) == "x"
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    assert _core._color("x", 33) == "\033[33mx\033[0m"
    service.default = anthropic(stop="max_tokens")
    lookafter.start()
    with http.Client() as c:
        ask(c, service)
    assert "\033[33m         ! The answer was cut off" in capsys.readouterr().err and "\033" not in story()
    monkeypatch.setenv("NO_COLOR", "1")
    assert _core._color("x", 33) == "x"


# What services really answer, and what to do about it


@pytest.mark.parametrize("status,text,says,never", [
    (400, "`max_tokens` must be greater than `thinking.budget_tokens`. Please consult our documentation", "Raise max_tokens above budget_tokens", "Lower it"),
    (403, "Your organization must be verified to use the model `gpt-5`. Please go to: https://platform.openai.com/settings", "Your key is fine", "refused"),
    (400, "Your organization must be verified to stream this model.", "Your key is fine", "refused"),
    (400, "Function call is missing a thought_signature in functionCall parts. This is required for tools to work correctly", "with its thought_signature", None),
    (400, "messages.1.content.0: `thinking` or `redacted_thinking` blocks in the latest assistant message cannot be modified. These blocks must remain as they were", "exactly as it came", None),
    (400, "Item 'rs_1' of type 'reasoning' was provided without its required following item.", "belong together", None),
    (400, "Item 'fc_1' of type 'function_call' was provided without its required 'reasoning' item: 'rs_1'.", "belong together", None),
    (400, "Unsupported value: 'temperature' does not support 0.2 with this model. Only the default (1) value is supported.", "Remove temperature", None),
    (400, "Invalid parameter: messages with role 'tool' must be a response to a preceding message with 'tool_calls'.", "just before it", None),
    (400, "registry.ollama.ai/library/gemma:2b does not support tools", "can't call tools", None),
    (400, "The response was filtered due to the prompt triggering Azure OpenAI's content management policy.", "content filter", None),
    (401, "Incorrect API key provided: sk-abc", "key was refused", None),
    (400, "max_tokens: 100000 > 8192, which is the maximum allowed number of output tokens", "Lower it", None),
])
def test_errors_are_explained(status, text, says, never):
    got = _explain.explain(status, json.dumps({"error": {"message": text}}), "api.example.com")
    assert says in got and (never is None or never not in got)


# What a first-time user stumbles over


def test_a_limit_after_the_file_name(http, service, tmp_path):
    service.default = anthropic()
    program(http, service, tmp_path, "for i in range(3): ask([{'role': 'user', 'content': str(i)}])")
    shown = run(tmp_path, "run", "--replay", "agent.py", "--max-calls", "2", "--name", "x y").stderr
    first = shown.splitlines()[0]
    assert first == 'lookafter: --max-calls 2 comes after agent.py, so it went to your program and is not a limit for lookafter. To set the limit: lookafter run --max-calls 2 agent.py --name "x y"'
    assert "3 model calls" in shown
    assert "comes after" in run(tmp_path, "run", "-m", "agent", "--max-usd=2").stderr
    assert "comes after" not in run(tmp_path, "run", "--max-calls", "9", "agent.py", "--max-tokens", "2").stderr


@pytest.mark.parametrize("limit", ["five", "-1", "nan", "inf"])
def test_a_limit_that_is_no_number(tmp_path, limit):
    (tmp_path / "agent.py").write_text("print('ran')")
    p = run(tmp_path, "run", f"--max-usd={limit}", "agent.py")
    assert p.returncode == 2 and "isn't a number that can be a limit" in p.stderr and "ran" not in p.stdout


def test_a_limit_of_nothing_suggests_one_that_helps(http, service, tmp_path):
    program(http, service, tmp_path, "ask([{'role': 'user', 'content': 'hi'}])")
    assert "lookafter run --max-usd 1 agent.py" in run(tmp_path, "run", "--max-usd", "0", "agent.py").stderr


def test_a_refused_key_is_explained_after_the_long_error(http, service, tmp_path):
    service.default = 401, JSON, {"error": {"type": "authentication_error", "message": "invalid x-api-key"}}
    program(http, service, tmp_path, "ask([{'role': 'user', 'content': 'hi'}]).raise_for_status()")
    shown = run(tmp_path, "run", "agent.py").stderr
    end = shown.partition("Traceback")[2]
    assert "lookafter: The last model call failed. The API key was refused." in end and "Where: agent.py, line " in end
    assert "Re-run without paying" not in shown


def test_ctrl_c_is_not_a_crash(http, service, tmp_path):
    service.default = anthropic()
    program(http, service, tmp_path, "ask([{'role': 'user', 'content': 'hi'}])\nraise KeyboardInterrupt")
    shown = run(tmp_path, "run", "agent.py").stderr
    assert "1 model call" in shown and "What ended it" not in shown
    assert "you ended it" in run(tmp_path, "runs").stdout


def test_the_file_name_alone(tmp_path):
    p = run(tmp_path, "agent.py")
    assert p.returncode == 2 and "lookafter run agent.py" in p.stderr


def test_why_after_a_run_that_went_well(tmp_path):
    from recorded import run as record
    from recorded import step

    from lookafter import _why

    r = record(tmp_path, step("Hi! How can I help you today?"), task="Hello")
    assert "Nothing ended it early" in _why.text(r) and "probably" not in _why.text(r)


def test_lookafter_away_from_the_packages_of_the_agent(monkeypatch):
    from lookafter import _crash

    monkeypatch.setattr(sys, "prefix", "/home/me/.local/share/pipx/venvs/lookafter")
    got = _crash.explain("ModuleNotFoundError", "No module named 'anthropic'")
    assert "installed on its own" in got.why and "pip install lookafter" in got.fix


@pytest.mark.parametrize(("system", "line"), [("darwin", 'export ANTHROPIC_API_KEY="your key"'), ("win32", '$env:ANTHROPIC_API_KEY="your key"')])
def test_how_to_set_a_key(monkeypatch, system, line):
    from lookafter import _crash

    monkeypatch.setattr(sys, "platform", system)
    text = '"Could not resolve authentication method. Expected one of api_key, auth_token, or credentials to be set."'
    got = _crash.explain("TypeError", text, 'File "/x/lib/site-packages/anthropic/_client.py", line 3')
    assert got.why.startswith("Your program has no API key") and line in got.fix
