"""lookafter demo: a pretend agent that lookafter stops, with no key, no network and no cost."""

import os
import socket

import pytest

import lookafter
from lookafter import _core, _demo, _hooks, _usage


def demo(capsys, *args):
    code = _demo.main(list(args), pause=0)
    out, err = capsys.readouterr()
    return code, out, err


def test_shows_the_loop_the_stop_and_the_fix(capsys):
    code, out, err = demo(capsys)
    assert code == 0
    assert out.index("pretend agent") < out.index("lookafter stopped this run") < out.index("What went wrong") < out.index("lookafter run agent.py")
    assert "6 times in a row" in out
    assert "lookafter  step 6  " in err
    assert "step 7" not in err
    assert "<- read_file: Error: notes.txt not found" in err
    assert (out + err).count("lookafter stopped this run") == 1
    assert "Re-run" not in err


def test_uses_no_network_and_no_key(capsys, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("the demo tried to use the network")

    for name in ("connect", "connect_ex", "sendto", "bind"):
        monkeypatch.setattr(socket.socket, name, refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    for name in [n for n in os.environ if n.endswith("_API_KEY")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    assert demo(capsys)[0] == 0


def test_leaves_real_runs_alone(capsys, tmp_path):
    real = tmp_path / ".lookafter"
    real.mkdir()
    (real / "last.md").write_text("my real run")
    (real / "spend.txt").write_text("2026-01-01 1.500000\n")
    demo(capsys)
    assert (real / "last.md").read_text() == "my real run"
    assert (real / "spend.txt").read_text() == "2026-01-01 1.500000\n"
    assert "Result of read_file" in (real / "demo" / "last.md").read_text("utf-8")


def test_runs_again_even_after_many_demos_today(capsys, tmp_path):
    demo(capsys)
    with open(tmp_path / ".lookafter" / "demo" / "spend.txt", "a") as f:
        f.write(f"{_core.time.strftime('%Y-%m-%d')} 500\n")
    code, out, err = demo(capsys)
    assert code == 0
    assert "6 times in a row" in out
    assert "replayed" not in err


@pytest.mark.parametrize("before", [None, "0", "1"])
def test_isnt_counted_as_use(capsys, monkeypatch, before):
    if before is not None:
        monkeypatch.setenv("DO_NOT_TRACK", before)
    counted = []
    monkeypatch.setattr(_usage, "count", lambda used: counted.append(_usage._blocked()))
    demo(capsys)
    assert set(counted) == {"DO_NOT_TRACK"}
    assert os.environ.get("DO_NOT_TRACK") == before


def test_cleans_up(capsys):
    demo(capsys)
    assert _core.current is None
    assert not _hooks._originals


def test_says_so_when_lookafter_is_off(capsys, monkeypatch):
    monkeypatch.setenv("LOOKAFTER", "off")
    code, out, err = demo(capsys)
    assert code == 1
    assert "turned off" in out
    assert "step" not in err


def test_ends_even_if_nothing_stops_it(capsys, monkeypatch):
    monkeypatch.setattr(lookafter, "start", lambda **k: None)
    code, out, _ = demo(capsys)
    assert code == 1
    assert f"after {_demo._ENOUGH} calls" in out


def test_works_in_a_folder_it_cant_write_to(capsys, tmp_path):
    (tmp_path / ".lookafter").write_text("a file, so no folder can be made here")
    code, out, err = demo(capsys)
    assert code == 0
    assert "6 times in a row" in out
    assert "can't write the run log" in err


def test_ctrl_c_ends_it_quietly(capsys, monkeypatch):
    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(_demo.time, "sleep", interrupt)
    code, out, _ = demo(capsys)
    assert code == 130
    assert "What went wrong" not in out
    assert _core.current is None


def test_help(capsys):
    with pytest.raises(SystemExit) as end:
        _demo.main(["--help"])
    assert end.value.code == 0
    assert "lookafter demo" in capsys.readouterr().out
