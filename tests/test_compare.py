"""A bad run next to a good one."""

import json

import pytest
from recorded import READ, run, step, write

from lookafter import _compare

LOOK = step("", ("read_file", {"path": "notes.txt"}), back=["total: 42"])


@pytest.fixture
def two(tmp_path):
    def make(bad, good, **more):
        bad_only, good_only = more.pop("bad_only", {}), more.pop("good_only", {})
        return _compare.compare(run(tmp_path, *bad, name="20261224-130000-2", **more, **bad_only), run(tmp_path, *good, name="20261224-120000-1", **more, **good_only))

    return make


@pytest.mark.parametrize("api", ["anthropic", "chat"])
def test_other_arguments(two, api):
    d = two([LOOK, step("", ("save_file", {"path": "out.txt", "text": "24"}), back=["ok"]), step("Done.")], [LOOK, step("", ("save_file", {"path": "out.txt", "text": "42"}), back=["ok"]), step("Done.")], api=api)
    assert (d.step, d.other, d.kind, d.same) == (2, 2, "arguments", 1) and "different text" in d.what


@pytest.mark.parametrize(("odd", "name"), [("web_search", ""), (None, ""), ({"functionDeclarations": 3}, ""), ({"function": "x"}, "function"), ({"googleSearch": {}}, "googleSearch")])
def test_tools_in_an_odd_form(two, odd, name):
    d = two([LOOK, step("The total is 24.")], [LOOK, step("The total is 42.")], bad_only={"tools": (odd, READ)}, good_only={"tools": (READ,)})
    assert d.step == 2 and d.setup == ([f"Only the bad run had the tool {name}."] if name else [])


def test_the_same_call_that_failed_once(two):
    d = two([step("", ("read_file", {"path": "notes.txt"}), back=["TimeoutError: no answer"]), step("No idea.")], [LOOK, step("42")])
    assert (d.step, d.kind) == (1, "result") and "failed in the bad one" in d.what


def test_something_only_the_bad_run_did(two):
    d = two([LOOK, step("", ("delete_file", {"path": "notes.txt"}), back=["ok"]), step("Done.")], [LOOK, step("42")])
    assert (d.step, d.kind) == (2, "extra") and "delete_file" in d.what


def test_something_the_bad_run_never_did(two):
    d = two([LOOK, step("Done, I saved it.")], [LOOK, step("", ("save_file", {"path": "o", "text": "42"}), back=["ok"]), step("Done.")])
    assert (d.step, d.other, d.kind) == (2, 2, "missing") and "never did" in d.what


def test_a_number_from_nowhere(two):
    d = two([LOOK, step("The total is 47.")], [LOOK, step("The total is 42.")])
    assert (d.step, d.kind) == (2, "number") and "47" in d.what


def test_the_order_of_looking_things_up_does_not_matter(two):
    a, b = step("", ("read_file", {"path": "a.txt"}), back=["1"]), step("", ("read_file", {"path": "b.txt"}), back=["2"])
    d = two([a, b, step("Both are fine.")], [b, a, step("Both are ok.")])
    assert d.kind == "answer"


def test_times_and_ids_do_not_count(two):
    def at(when):
        return [step("", ("read_file", {"path": "log"}), back=[f'{{"at": "{when}", "ok": true}}']), step("Fine.")]

    assert two(at("2026-12-24T10:00:00Z"), at("2026-12-25T11:30:01Z")).kind == "none"


def test_the_same_answer_is_not_a_difference(two):
    look = step("", ("read_file", {"path": "a.txt"}), back=["42"])
    d = two([look, step("The total is 42.")], [look, step("The total is 42.")])
    assert (d.step, d.kind) == (None, "none") and "the same answer" in d.what
    assert two([step("Paris.")], [step("Paris.")]).kind == "none"
    d = two([look, step("The total is forty.")], [look, step("The total is 42.")])
    assert (d.kind, d.step, d.other) == ("answer", 2, 2) and "forty" in d.bad and "42" in d.good


def test_a_retry_that_worked_is_not_the_difference(two):
    slip = step("", ("save_file", {"path": "?", "text": "42"}), back=["Error: bad path"])
    save = step("", ("save_file", {"path": "o", "text": "42"}), back=["ok"])
    assert two([slip, save, step("Done.")], [save, step("Done.")]).kind != "arguments"


def test_what_was_different_from_the_start(two):
    d = two([step("x")], [step("x")], bad_only={"model": "m-2", "system": "You are a pirate.", "options": {"temperature": 1}, "tools": (READ,)}, good_only={"options": {"temperature": 0}})
    text = "\n".join(d.setup)
    assert "m-2" in text and "pirate" in text and "save_file" in text and "temperature was 1" in text


def test_empty_runs(two):
    assert two([], [step("x")]).kind == "none"


def test_command(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(tmp_path, LOOK, step("The total is 42."), name="20261224-110000-1")
    write(tmp_path, LOOK, step("cut", cut_off=True), name="20261224-120000-2")
    write(tmp_path, LOOK, step("Hi"), task="Something else entirely.", name="20261224-123000-2")
    write(tmp_path, LOOK, step("The total is 47."), name="20261224-130000-3")
    assert _compare.main([]) == 0  # finds the good one by itself, and not the cut-off run or the other task
    out = capsys.readouterr().out
    assert "47" in out and "in step 2 of the bad run" in out and "The first tool call was the same." in out
    assert _compare.main(["20261224-12", "--json"]) == 0 and json.loads(capsys.readouterr().out)["kind"]
    assert _compare.main(["nope"]) == 1 and "no run called nope" in capsys.readouterr().err


def test_command_without_a_good_run(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(tmp_path, LOOK, step("The total is 47."))
    assert _compare.main([]) == 1 and "no earlier run" in capsys.readouterr().err
