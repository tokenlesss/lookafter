"""The run command, free re-runs, the limit for the day, and the notes about usual first mistakes."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from test_lookafter import JSON, KEY, SRC, anthropic, ask, http, loop_messages, story

import lookafter
from lookafter import _core

__all__ = ["http"]  # a fixture
TOOLS = [{"name": "read_file", "input_schema": {"type": "object", "properties": {"path": {}}, "required": ["path"]}}]


def run(tmp_path, *args, **env):
    return subprocess.run([sys.executable, "-m", "lookafter", *args], check=False, cwd=tmp_path, env={**os.environ, "PYTHONPATH": SRC, "NO_PROXY": "*", **env}, capture_output=True, text=True, timeout=180)


def notes(capsys):
    lookafter.stop()
    return [line.strip()[2:] for line in capsys.readouterr().err.splitlines() if line.startswith("         ! ") and "no known price" not in line]  # genai-prices may be missing here


# lookafter run


def test_run_watches_a_program_that_never_mentions_lookafter(http, service, tmp_path):
    service.default = anthropic("Hi")
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "helper.py").write_text("WORD = 'from helper'")
    (tmp_path / "app" / "agent.py").write_text(f"""
import sys, helper, {http.__name__} as h
from dataclasses import dataclass
@dataclass
class A:
    x: int = 1
if __name__ == "__main__":
    print(sys.argv, helper.WORD, __file__, A())
    h.Client().post("{service.url}/messages", json={{"model": "claude-haiku-4-5", "messages": [{{"role": "user", "content": "hi"}}]}})
    sys.exit(3)
""")
    p = run(tmp_path, "run", "--max-usd", "none", "app/agent.py", "--max-usd", "7", "x y")
    assert p.returncode == 3, p.stderr
    assert "['app/agent.py', '--max-usd', '7', 'x y'] from helper app/agent.py A(x=1)" in p.stdout
    assert "step 1  claude-haiku-4-5" in p.stderr and 'lookafter run --max-usd none --replay app/agent.py --max-usd 7 "x y"' in p.stderr
    assert (tmp_path / ".lookafter" / "last.md").exists()


def test_run_a_module_or_with_the_word_python(tmp_path):
    (tmp_path / "tool.py").write_text("import sys; print(__name__, sys.argv[1:])")
    for args in (["-m", "tool", "a"], ["python", "tool.py", "a"], ["python", "-m", "tool", "a"]):
        p = run(tmp_path, "run", *args)
        assert p.stdout.strip() == "__main__ ['a']", p.stderr


def test_a_crash_shows_only_the_program(tmp_path):
    (tmp_path / "agent.py").write_text("def f():\n    raise ValueError('mine')\nf()\n")
    for args in (["agent.py"], ["-m", "agent"]):
        p = run(tmp_path, "run", *args)
        assert p.returncode == 1 and "ValueError: mine" in p.stderr and p.stderr.count("  File ") == 2, p.stderr
    (tmp_path / "typo.py").write_text("print('a'\n")
    p = run(tmp_path, "run", "typo.py")
    assert "SyntaxError" in p.stderr and "_launch" not in p.stderr
    p = run(tmp_path, "run", "nothere.py")
    assert p.returncode == 2 and "there is no file nothere.py" in p.stderr


def test_a_stop_names_the_line_in_the_program(http, service, tmp_path):
    service.default = anthropic()
    (tmp_path / "agent.py").write_text(f"""import lookafter, {http.__name__} as h
lookafter.start(max_calls=50)
c = h.Client()
while True:
    c.post("{service.url}/messages", json={{"messages": []}})
""")
    p = run(tmp_path, "run", "--max-calls", "2", "agent.py")
    assert "made 2 model calls" in p.stderr and "agent.py, line 5" in p.stderr and "Traceback" not in p.stderr
    assert service.paid == 2, "the command line wins over the program's own settings"


def test_help_and_version(tmp_path):
    assert "lookafter run agent.py" in run(tmp_path, "--help").stdout
    assert run(tmp_path, "--version").stdout.strip() == lookafter.__version__
    assert "--max-usd-per-day" in run(tmp_path, "run", "--help").stdout


# Free re-runs


def test_the_next_run_can_be_free(http, service, capsys):
    service.replies = [anthropic("Once")]
    for replay in (False, True):
        lookafter.start(replay=replay)
        with http.Client() as c:
            assert ask(c, service).json()["content"][0]["text"] == "Once"
        lookafter.stop()
    assert service.paid == 1 and "1 replayed for free" in capsys.readouterr().err


def test_without_replay_every_call_is_real(http, service):
    service.replies = [anthropic("A"), anthropic("B")]
    for expected in "AB":
        lookafter.start()
        with http.Client() as c:
            assert ask(c, service).json()["content"][0]["text"] == expected
        lookafter.stop()


def test_answers_with_keys_are_not_saved(http, service):
    service.replies = [anthropic(f"your key is {KEY}")]
    lookafter.start()
    with http.Client() as c:
        ask(c, service)
    assert not list(Path(".lookafter").rglob("*.json"))


def test_only_the_answers_in_use_are_kept(http, service, monkeypatch):
    monkeypatch.setattr(_core, "_MAX_SAVED", 3)
    service.default = anthropic()
    for n in range(3):
        lookafter.start(replay=True)
        with http.Client() as c:
            for text in ("always", f"{n}a", f"{n}b"):
                ask(c, service, text)
                time.sleep(0.02)
        lookafter.stop()
    assert service.paid == 7
    assert len(list(Path(".lookafter/replay").glob("*.json"))) == 3


# The limit for the day


def test_limit_for_the_day_counts_earlier_runs(http, service, monkeypatch, capsys):
    monkeypatch.setattr(_core, "_price", lambda model, host, usage: 0.4)
    service.default = anthropic()
    for n in range(3):
        lookafter.start(max_usd_per_day=1)
        with http.Client() as c:
            ask(c, service, str(n))
        assert f"{(n + 1) * 0.4:.2f} together" in lookafter.stop() or n == 0
    lookafter.start(max_usd_per_day=1)
    with http.Client() as c, pytest.raises(lookafter.Stopped, match=r"about \$1\.20 today.*max_usd_per_day=5"):
        ask(c, service, "x")
    lookafter.start(max_usd_per_day=None)
    with http.Client() as c:
        ask(c, service, "x")
    assert service.paid == 4


def test_another_program_in_the_folder_counts_at_once_and_yesterday_does_not(http, service):
    service.default = anthropic()
    Path(".lookafter").mkdir()
    spend = Path(".lookafter/spend.txt")
    spend.write_text("2020-01-01 500.0\nodd line\n")
    lookafter.start(max_usd_per_day=1)
    with http.Client() as c:
        ask(c, service, "a")
        with spend.open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%d')} 2.5\n")
        with pytest.raises(lookafter.Stopped, match="today"):
            ask(c, service, "b")


# Notes about usual first mistakes


def test_note_when_the_program_ends_before_the_tool_result(http, service, capsys):
    call = anthropic("", tool=("read_file", {"path": "a"}, "t0"))
    service.replies = [call]
    lookafter.start()
    with http.Client() as c:
        ask(c, service)
    assert any("still waiting for the result of read_file" in n for n in notes(capsys))

    service.replies = [call, anthropic("Done")]
    lookafter.start()
    with http.Client() as c:
        ask(c, service)
        ask(c, service, loop_messages(1))
    assert not notes(capsys)


@pytest.mark.parametrize("path,body,reply", [
    ("/messages", {"messages": [], "tool_choice": {"type": "tool", "name": "read_file"}}, anthropic("", tool=("read_file", {"path": "a"}, "t0"))),
    ("/chat/completions", {"messages": [], "tool_choice": "required"}, (200, JSON, {"choices": [{"message": {"tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "{}"}}]}}]})),
    ("/models/g:generateContent", {"contents": [], "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}, (200, JSON, {"candidates": [{"content": {"parts": [{"functionCall": {"name": "h", "args": {}}}]}, "finishReason": "STOP"}]})),
])
def test_no_note_when_a_tool_call_is_the_answer(http, service, capsys, path, body, reply):
    service.replies = [reply]
    lookafter.start(max_usd=None)
    with http.Client() as c:
        c.post(service.url + path, json={"model": "m", **body})
    assert not notes(capsys)


def test_no_waiting_note_after_a_crash(http, service, tmp_path):
    service.default = anthropic("", tool=("read_file", {"path": "a"}, "t0"))
    (tmp_path / "agent.py").write_text(f"import {http.__name__} as h\nh.Client().post('{service.url}/messages', json={{'messages': []}})\nraise ValueError('mine')")
    p = run(tmp_path, "run", "agent.py")
    assert "ValueError: mine" in p.stderr and "still waiting" not in p.stderr


@pytest.mark.parametrize("tool,words", [
    (("reed_file", {"path": "a"}, "t0"), '"reed_file", which isn\'t one of the tools you gave it (read_file)'),
    (("read_file", {"file": "a"}, "t0"), "read_file without path"),
    (("read_file", {"path": "a"}, "t0"), None),
])
def test_wrong_tool_calls(http, service, capsys, tool, words):
    service.replies = [anthropic("", tool=tool), anthropic("Done")]
    lookafter.start()
    with http.Client() as c:
        ask(c, service, tools=TOOLS)
        ask(c, service, loop_messages(1), tools=TOOLS)
    found = notes(capsys)
    assert (len(found) == 1 and words in found[0]) if words else not found


@pytest.mark.parametrize("path,body", [
    ("/chat/completions", {"messages": [], "tools": [{"function": "x"}], "tool_choice": 5}),
    ("/models/g:generateContent", {"contents": 1, "tools": [{"functionDeclarations": [{"name": "f", "parameters": "x"}]}], "toolConfig": "ANY"}),
    ("/models/g:generateContent", {"toolConfig": {"functionCallingConfig": 7}}),
    ("/api/chat", {"model": 1, "messages": [{"role": "tool"}, {"role": "assistant", "tool_calls": [{"function": 1}]}]}),
])
def test_odd_tools_never_break_the_program(http, service, path, body):
    service.default = (200, JSON, {"message": 5, "candidates": [3], "choices": [{"message": {"tool_calls": [{"function": {"name": "f", "arguments": "{"}}]}}]})
    lookafter.start()
    with http.Client() as c:
        for _ in range(2):
            assert c.post(service.url + path, json=body).status_code == 200


def test_provider_tools_give_no_false_alarm(http, service, capsys):
    service.replies = [anthropic("", tool=("web_fetch", {}, "t0")), anthropic("Done")]
    lookafter.start()
    with http.Client() as c:
        ask(c, service, tools=[{"type": "something_new"}, *TOOLS])
        ask(c, service, loop_messages(1))
    assert not notes(capsys)


@pytest.mark.parametrize("path,tool,call", [
    ("/chat/completions", {"type": "function", "function": {"name": "f", "parameters": {"required": ["a"]}}}, {"choices": [{"message": {"tool_calls": [{"id": "z", "function": {"name": "f", "arguments": '{"b": 1}'}}]}}]}),
    ("/responses", {"type": "function", "name": "f", "parameters": {"required": ["a"]}}, {"output": [{"type": "function_call", "name": "f", "arguments": "{}", "call_id": "z"}]}),
    ("/models/g:generateContent", {"functionDeclarations": [{"name": "f", "parameters": {"required": ["a"]}}]}, {"candidates": [{"content": {"parts": [{"functionCall": {"name": "f", "args": {}}}]}, "finishReason": "STOP"}]}),
])
def test_missing_argument_in_other_formats(http, service, capsys, path, tool, call):
    service.replies = [(200, JSON, call)]
    lookafter.start(max_usd=None)
    with http.Client() as c:
        c.post(service.url + path, json={"model": "m", "messages": [], "input": [], "contents": [], "tools": [tool]})
    assert any("called f without a," in n for n in notes(capsys))


@pytest.mark.parametrize("texts,shown", [
    (["My name is Ana", "What did I just tell you?", "So who am I?"], True),
    (["Translate to French: dog", "Translate to French: cat", "Translate to French: cow"], False),
    (["My name is Ana", "What did I just tell you?"], False),
])
def test_note_when_the_model_cannot_remember(http, service, capsys, texts, shown):
    service.default = anthropic()
    lookafter.start()
    with http.Client() as c:
        for t in texts:
            ask(c, service, t)
    assert any("couldn't see the earlier ones" in n for n in notes(capsys)) is shown


def test_no_memory_note_for_a_real_chat(http, service, capsys):
    service.default = anthropic()
    messages = []
    lookafter.start()
    with http.Client() as c:
        for t in ("My name is Ana", "What did I just tell you?", "So who am I?"):
            messages.append({"role": "user", "content": t})
            messages.append({"role": "assistant", "content": ask(c, service, messages).json()["content"]})
        for n in range(3):
            c.post(service.url + "/responses", json={"model": "claude-haiku-4-5", "input": f"{n} thing", "previous_response_id": "r"})
    assert not any("earlier ones" in n for n in notes(capsys))


@pytest.mark.parametrize("tokens,shown", [(150_000, False), (170_000, True), (900_000, False)])
def test_note_when_the_conversation_is_nearly_full(http, service, capsys, tokens, shown):
    pytest.importorskip("genai_prices")
    service.default = anthropic(usage=(tokens, 10))
    lookafter.start()
    with http.Client() as c:
        ask(c, service)
    assert any("85% of what claude-haiku-4-5 can read" in n for n in notes(capsys)) is shown


@pytest.mark.parametrize("size,tokens,shown", [(50_000, 15_000, True), (50_000, 100, False), (100, 15_000, False)])
def test_note_when_one_tool_fills_the_conversation(http, service, capsys, size, tokens, shown):
    service.default = anthropic(usage=(tokens, 10))
    lookafter.start()
    with http.Client() as c:
        for n in range(1, 4):
            ask(c, service, loop_messages(n, result=lambda i: f"{i}" + "x" * size))
    found = [n for n in notes(capsys) if "results of read_file" in n]
    assert bool(found) is shown and (not shown or "About 99%" in found[0])


def test_the_story_has_the_notes_too(http, service):
    service.replies = [anthropic("", tool=("read_file", {"path": "a"}, "t0"))]
    lookafter.start(quiet=True)
    with http.Client() as c:
        ask(c, service)
    lookafter.stop()
    assert "**Note:** Your program ended" in story() and story().index("**Note:**") < story().index("## Summary")
