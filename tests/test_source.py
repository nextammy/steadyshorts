"""Video links. Every download here is faked: no test touches the network."""

import subprocess
import sys
import types
from pathlib import Path

import pytest

from steadyshorts import cli, source


def fake_yt_dlp(info, record):
    """A stand-in for the yt_dlp module that writes a tiny file instead of downloading."""

    class YoutubeDL:
        def __init__(self, opts):
            record["opts"] = opts

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            record.setdefault("calls", []).append((url, download))
            if not download:
                return dict(info)
            dest = Path(record["opts"]["outtmpl"]).parent
            path = dest / f"My_talk [{info['id']}].mp4"
            path.write_bytes(b"video")
            return dict(info, requested_downloads=[{"filepath": str(path)}])

        def prepare_filename(self, info):
            return str(Path(record["opts"]["outtmpl"]).parent / f"x [{info['id']}].webm")

    return types.SimpleNamespace(YoutubeDL=YoutubeDL)


@pytest.fixture
def no_yt_dlp(monkeypatch):
    monkeypatch.setitem(sys.modules, "yt_dlp", None)  # makes "import yt_dlp" fail
    monkeypatch.setattr(source.shutil, "which", lambda name: None)


@pytest.mark.parametrize("value,expected", [
    ("https://www.youtube.com/watch?v=abc", True),
    ("http://youtu.be/abc", True),
    ("  HTTPS://example.com/v  ", True),
    ("talk.mp4", False),
    ("/videos/https.mp4", False),
    ("ftp://example.com/v.mp4", False),
])
def test_is_link(value, expected):
    assert source.is_link(value) is expected


def test_downloads_with_module(tmp_path, monkeypatch):
    record = {}
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_yt_dlp({"id": "abc123", "title": "My talk"}, record))
    logs = []
    path = source.fetch("https://youtu.be/abc123", tmp_path / "dl", log=logs.append)
    assert path == tmp_path / "dl" / "My_talk [abc123].mp4" and path.exists()
    assert record["calls"] == [("https://youtu.be/abc123", False), ("https://youtu.be/abc123", True)]
    opts = record["opts"]
    assert opts["noplaylist"] and opts["merge_output_format"] == "mp4" and "1080" in opts["format"]
    assert source.RIGHTS_NOTE in logs


def test_reuses_earlier_download(tmp_path, monkeypatch):
    dest = tmp_path / "dl"
    dest.mkdir()
    old = dest / "Old_name [abc123].mp4"
    old.write_bytes(b"video")
    (dest / "Other [zzz].mp4").write_bytes(b"video")
    record = {}
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_yt_dlp({"id": "abc123", "title": "My talk"}, record))
    assert source.fetch("https://youtu.be/abc123", dest, log=lambda m: None) == old
    assert record["calls"] == [("https://youtu.be/abc123", False)]


def test_refuses_playlist(tmp_path, monkeypatch):
    record = {}
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_yt_dlp({"_type": "playlist", "id": "PL1"}, record))
    with pytest.raises(RuntimeError, match="playlist"):
        source.fetch("https://www.youtube.com/playlist?list=PL1", tmp_path, log=lambda m: None)
    assert record["calls"] == [("https://www.youtube.com/playlist?list=PL1", False)]


def test_yt_dlp_error_is_friendly(tmp_path, monkeypatch):
    class Broken:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            raise ValueError("Video unavailable")

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=Broken))
    with pytest.raises(RuntimeError, match="could not read .*Video unavailable"):
        source.fetch("https://youtu.be/gone", tmp_path, log=lambda m: None)


def test_uses_command_when_module_missing(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "yt_dlp", None)
    monkeypatch.setattr(source.shutil, "which", lambda name: "/usr/bin/yt-dlp")
    saved = tmp_path / "Talk [abc].mp4"
    seen = {}

    def run(cmd, **kw):
        seen["cmd"] = cmd
        saved.write_bytes(b"video")
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{saved}\n", stderr="")

    monkeypatch.setattr(source.subprocess, "run", run)
    assert source.fetch("https://youtu.be/abc", tmp_path, log=lambda m: None) == saved
    cmd = seen["cmd"]
    assert cmd[0] == "/usr/bin/yt-dlp" and "--no-playlist" in cmd
    assert cmd[-2:] == ["--", "https://youtu.be/abc"]  # the link can never be read as an option


def test_command_failure_is_reported(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "yt_dlp", None)
    monkeypatch.setattr(source.shutil, "which", lambda name: "/usr/bin/yt-dlp")
    monkeypatch.setattr(source.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: Private video"))
    with pytest.raises(RuntimeError, match="Private video"):
        source.fetch("https://youtu.be/abc", tmp_path, log=lambda m: None)


def test_missing_yt_dlp_explains_how_to_add_it(tmp_path, no_yt_dlp):
    with pytest.raises(RuntimeError) as err:
        source.fetch("https://youtu.be/abc", tmp_path, log=lambda m: None)
    msg = str(err.value)
    assert "steadyshorts[youtube]" in msg and source.RIGHTS_NOTE in msg


def test_cli_link_fetches_then_plans(tmp_path, monkeypatch, capsys):
    local = tmp_path / "dl" / "Talk [abc].mp4"
    calls = {}

    def fake_fetch(url, dest):
        calls["fetch"] = (url, dest)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(b"video")
        return local

    def fake_plan(video, out, options):
        calls["plan"] = video
        return tmp_path / "out"

    monkeypatch.setattr(cli, "fetch", fake_fetch)
    monkeypatch.setattr(cli, "plan", fake_plan)
    assert cli.main(["plan", "https://youtu.be/abc", "--download-dir", str(tmp_path / "dl")]) == 0
    assert calls["fetch"] == ("https://youtu.be/abc", tmp_path / "dl")
    assert calls["plan"] == local
    assert "Saved to" in capsys.readouterr().out


def test_cli_link_without_yt_dlp_fails_cleanly(tmp_path, no_yt_dlp, capsys):
    assert cli.main(["plan", "https://youtu.be/abc", "--download-dir", str(tmp_path)]) != 0
    assert "steadyshorts[youtube]" in capsys.readouterr().err


def test_help_mentions_rights(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert source.RIGHTS_NOTE in capsys.readouterr().out
