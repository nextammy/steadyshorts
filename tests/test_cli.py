import argparse

import pytest

from steadyshorts import __version__
from steadyshorts.cli import _range, build_parser, main


def test_range_parses():
    assert _range("1:02-1:40") == (62, 100)
    assert _range("5-20.5") == (5, 20.5)


@pytest.mark.parametrize("bad", ["1:40-1:02", "abc", "10"])
def test_range_rejects(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        _range(bad)


def test_video_alone_means_make(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main([str(tmp_path / "missing.mp4")])
    assert "video not found" in capsys.readouterr().err


def test_parser_has_commands():
    p = build_parser()
    a = p.parse_args(["plan", "v.mp4", "-n", "3", "--clip", "0:10-0:40", "--layout", "follow"])
    assert a.command == "plan" and a.count == 3 and a.clip == [(10, 40)] and a.layout == "follow"


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out


def test_render_needs_plan(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["render", str(tmp_path)])
    assert "no plan.json" in capsys.readouterr().err


def test_doctor_runs(capsys):
    code = main(["doctor"])
    out = capsys.readouterr().out
    assert "ffmpeg" in out and "cv2" in out
    assert code in (0, 1)


def test_no_args_prints_help(capsys):
    assert main([]) == 2
    assert "steadyshorts" in capsys.readouterr().out
