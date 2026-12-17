"""Video links: fetch a video you own, or have the rights to clip, with yt-dlp.

steadyshorts has no downloader of its own. A link works only when yt-dlp is
installed (pip install 'steadyshorts[youtube]'), and only for videos you own
or have permission to reuse. Respect the site's terms and the creator's rights.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

RIGHTS_NOTE = "Only use links to videos you own or have the rights to clip."

# Best video up to 1080p plus best audio, merged to MP4. Higher is wasted on a 1080x1920 crop.
FORMAT = "bv*[height<=1080]+ba/b[height<=1080]/b"
TEMPLATE = "%(title).80B [%(id)s].%(ext)s"


def is_link(value: str) -> bool:
    return bool(re.match(r"^https?://", str(value).strip(), re.I))


def _existing(dest: Path, video_id: Optional[str]) -> Optional[Path]:
    if not video_id:
        return None
    for p in sorted(dest.glob(f"*[[]{video_id}[]].*")):
        if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov") and not p.name.endswith(".part"):
            return p
    return None


def fetch(url: str, dest: Path, log=print) -> Path:
    """Download one video into ``dest`` and return its path. Reuses an earlier download."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    log(RIGHTS_NOTE)
    try:
        import yt_dlp  # type: ignore
    except ImportError:
        yt_dlp = None
    if yt_dlp is not None:
        return _fetch_with_module(yt_dlp, url, dest, log)
    exe = shutil.which("yt-dlp")
    if exe:
        return _fetch_with_command(exe, url, dest, log)
    raise RuntimeError(
        "Video links need yt-dlp, which is not installed. Install it with:\n"
        "  pip install 'steadyshorts[youtube]'\n"
        "or download the video yourself and pass the file. " + RIGHTS_NOTE
    )


class _Quiet:
    """yt-dlp prints its own errors too; we report them once, ourselves."""

    def debug(self, msg):
        pass

    info = warning = error = debug


def _options(dest: Path) -> dict:
    return {
        "format": FORMAT,
        "merge_output_format": "mp4",
        "outtmpl": str(dest / TEMPLATE),
        "noplaylist": True,
        "restrictfilenames": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "logger": _Quiet(),
    }


def _short(exc: Exception) -> str:
    text = str(exc).replace("ERROR: ", "", 1)
    return text.split("; please report this issue")[0].strip()


def _fetch_with_module(yt_dlp, url: str, dest: Path, log) -> Path:
    opts = _options(dest)
    with yt_dlp.YoutubeDL(opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
        except Exception as exc:
            raise RuntimeError(f"yt-dlp could not read {url}: {_short(exc)}") from exc
        if info.get("_type") == "playlist":
            raise RuntimeError("That link is a playlist. Pass the link of one video.")
        found = _existing(dest, info.get("id"))
        if found:
            log(f"Using the earlier download: {found.name}")
            return found
        log(f"Downloading '{info.get('title', url)}' with yt-dlp...")
        try:
            info = ydl.extract_info(url, download=True)
        except Exception as exc:
            raise RuntimeError(f"yt-dlp could not download {url}: {_short(exc)}") from exc
        paths = [d.get("filepath") for d in info.get("requested_downloads") or [] if d.get("filepath")]
        path = Path(paths[0]) if paths else Path(ydl.prepare_filename(info)).with_suffix(".mp4")
    if not path.exists():
        found = _existing(dest, info.get("id"))
        if not found:
            raise RuntimeError(f"yt-dlp finished but the file was not found in {dest}")
        path = found
    return path


def _fetch_with_command(exe: str, url: str, dest: Path, log) -> Path:
    log("Downloading with the yt-dlp command...")
    cmd = [exe, "--no-playlist", "--restrict-filenames", "-f", FORMAT, "--merge-output-format", "mp4",
           "-o", str(dest / TEMPLATE), "--no-progress", "--quiet", "--no-warnings",
           "--print", "after_move:filepath", "--no-simulate", "--", url]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp could not download {url}: {proc.stderr.strip()[-500:]}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines or not Path(lines[-1]).exists():
        raise RuntimeError(f"yt-dlp finished but did not report the file it saved in {dest}")
    return Path(lines[-1])
