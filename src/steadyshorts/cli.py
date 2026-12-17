"""Command line: steadyshorts make | plan | render | doctor."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .framing import LAYOUTS
from .media import MediaError
from .pipeline import Options, default_out_dir, plan, render
from .source import RIGHTS_NOTE, fetch, is_link
from .transcript import parse_time

COMMANDS = ("make", "plan", "render", "doctor")

EPILOG = """examples:
  steadyshorts podcast.mp4                      find 5 clips and render them
  steadyshorts plan podcast.mp4 -n 8            only pick clips and write plan.json
  steadyshorts render podcast_shorts/           render again after editing plan.json or an .srt
  steadyshorts podcast.mp4 --clip 12:05-12:48   render the part you choose
  steadyshorts podcast.mp4 --transcript talk.srt   skip speech to text
  steadyshorts "https://www.youtube.com/watch?v=..."   a video you own (needs yt-dlp)

""" + RIGHTS_NOTE + """ Links need yt-dlp: pip install 'steadyshorts[youtube]'
"""


def _range(value: str):
    try:
        a, b = value.split("-", 1)
        s, e = parse_time(a), parse_time(b)
    except ValueError:
        raise argparse.ArgumentTypeError(f"use START-END, like 1:02-1:40 (got {value!r})")
    if e <= s:
        raise argparse.ArgumentTypeError(f"the end must come after the start: {value}")
    return s, e


def _plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("video", help="your video file, or a link to a video you own or have the rights to clip (needs yt-dlp)")
    p.add_argument("--download-dir", type=Path, default=Path("downloads"),
                   help="where linked videos are saved (default: ./downloads)")
    p.add_argument("-o", "--out", type=Path, help="output folder (default: <video name>_shorts next to the video)")
    p.add_argument("-n", "--count", type=int, default=5, help="how many clips to pick (default 5)")
    p.add_argument("--min", dest="min_len", type=float, default=15.0, help="shortest clip in seconds (default 15)")
    p.add_argument("--max", dest="max_len", type=float, default=60.0, help="longest clip in seconds (default 60)")
    p.add_argument("--target", type=float, default=35.0, help="clip length to aim for in seconds (default 35)")
    p.add_argument("--clip", action="append", type=_range, default=[], metavar="START-END",
                   help="use this part of the video instead of picking (repeat for more)")
    p.add_argument("--layout", choices=LAYOUTS, default="auto",
                   help="auto: close-up on the speaker, split screen for fast back-and-forth, whole frame when nobody is on screen. "
                        "follow: never split. split: always two people. fit: whole frame, no crop")
    p.add_argument("--min-shot", type=float, default=2.0, help="shortest time between camera cuts in seconds (default 2)")
    p.add_argument("--transcript", type=Path, help="use this transcript (.srt, .vtt or Whisper .json) instead of speech to text")
    p.add_argument("--model", default="small", help="Whisper model: tiny, base, small, medium, large-v3 (default small)")
    p.add_argument("--language", help="spoken language code, like en or hi (default: detect)")
    p.add_argument("--face-model", type=Path, help="optional YuNet .onnx face model for harder videos")
    p.add_argument("--no-captions", action="store_true", help="do not burn captions in (the .srt files are still written)")
    p.add_argument("--upper", action="store_true", help="captions in capital letters")
    p.add_argument("--font", default="DejaVu Sans", help="caption font installed on your system")
    p.add_argument("--crf", type=int, default=20, help="video quality, lower is better and bigger (default 20)")


def _options(a) -> Options:
    return Options(count=a.count, min_len=a.min_len, max_len=a.max_len, target=a.target, layout=a.layout,
                   min_shot=a.min_shot, transcript=a.transcript, model=a.model, language=a.language,
                   clips=a.clip, yunet=a.face_model, captions=not a.no_captions, upper=a.upper, font=a.font, crf=a.crf)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="steadyshorts",
        description="Turn a long talking video into steady vertical shorts with captions. Runs on your machine.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"steadyshorts {__version__}")
    sub = parser.add_subparsers(dest="command")
    _plan_args(sub.add_parser("make", help="pick clips and render them (the default)", epilog=RIGHTS_NOTE))
    _plan_args(sub.add_parser("plan", help="pick clips and write plan.json, transcript.txt and report.md, no video",
                              epilog=RIGHTS_NOTE))
    r = sub.add_parser("render", help="render the clips in an output folder's plan.json")
    r.add_argument("folder", type=Path, help="the output folder, or the video (its _shorts folder is used)")
    r.add_argument("--only", action="append", default=[], metavar="CLIP_ID", help="render just this clip, like clip_02")
    r.add_argument("--fresh-captions", action="store_true", help="throw away edited .srt files and make new ones")
    r.add_argument("--face-model", type=Path, help="optional YuNet .onnx face model")
    sub.add_parser("doctor", help="check that ffmpeg, OpenCV and Whisper are ready")
    return parser


def doctor() -> int:
    ok = True
    for tool in ("ffmpeg", "ffprobe"):
        found = shutil.which(tool)
        print(f"{'ok ' if found else 'MISSING'} {tool}: {found or 'install from https://ffmpeg.org/download.html'}")
        ok &= bool(found)
    for mod, why, needed in (("numpy", "math", True), ("cv2", "face finder (opencv-python-headless)", True),
                             ("faster_whisper", "speech to text: pip install 'steadyshorts[whisper]'", False),
                             ("yt_dlp", "video links: pip install 'steadyshorts[youtube]'", False)):
        found = importlib.util.find_spec(mod) is not None
        mark = "ok " if found else ("MISSING" if needed else "optional")
        print(f"{mark} {mod}: {why}")
        ok &= found or not needed
    print("Ready." if ok else "Fix the MISSING lines above.")
    return 0 if ok else 1


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        argv = ["make"] + argv
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    try:
        if args.command == "doctor":
            return doctor()
        if args.command == "render":
            folder = args.folder
            if folder.is_file():
                folder = default_out_dir(folder.resolve())
            if not (folder / "plan.json").exists():
                parser.error(f"no plan.json in {folder}. Run 'steadyshorts plan <video>' first.")
            made = render(folder, only=args.only, fresh_captions=args.fresh_captions, yunet=args.face_model)
            print(f"Done: {len(made)} clip{'s' if len(made) != 1 else ''} in {folder}")
            return 0
        if is_link(args.video):
            video = fetch(args.video, args.download_dir)
            print(f"Saved to {video}")
        else:
            video = Path(args.video)
            if not video.exists():
                parser.error(f"video not found: {video}")
        out = plan(video, args.out, _options(args))
        if args.command == "plan":
            print(f"Next: read {out / 'report.md'}, edit plan.json if you like, then run: steadyshorts render {out}")
            return 0
        made = render(out, yunet=args.face_model)
        print(f"Done: {len(made)} clip{'s' if len(made) != 1 else ''} in {out}")
        print("Fix any caption word in the .srt files, then run: steadyshorts render " + str(out))
        return 0
    except (MediaError, RuntimeError, ValueError) as exc:
        print(f"steadyshorts: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
