"""The two steps: plan (find clips and shots) and render (make the MP4s)."""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import __version__
from .captions import chunk_words, read_srt, write_ass, write_srt
from .faces import (Detector, FrameFaces, find_seats, measure_motion, scan_ranges, seats_from_json,
                    seats_to_json)
from .framing import Shot, plan_shots
from .media import VideoInfo, extract_audio, loudness_envelope, probe, require_ffmpeg
from .picker import Candidate, pad_range, pick_clips
from .render import render_clip
from .transcript import (Word, drop_sound_tags, fmt_time, load_transcript, save_words, split_sentences, transcribe,
                         transcript_text, words_between)

PLAN = "plan.json"


@dataclass
class Options:
    count: int = 5
    min_len: float = 15.0
    max_len: float = 60.0
    target: float = 35.0
    layout: str = "auto"
    min_shot: float = 2.0
    transcript: Optional[Path] = None
    model: str = "small"
    language: Optional[str] = None
    clips: List[Tuple[float, float]] = field(default_factory=list)
    yunet: Optional[Path] = None
    captions: bool = True
    upper: bool = False
    font: str = "DejaVu Sans"
    crf: int = 20


def default_out_dir(video: Path) -> Path:
    return video.with_name(video.stem + "_shorts")


def _title(text: str, limit: int = 70) -> str:
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0].strip()
    return first if len(first) <= limit else first[: limit - 3].rsplit(" ", 1)[0] + "..."


def _get_words(video: Path, info: VideoInfo, out: Path, wav: Optional[Path], opts: Options, log) -> List[Word]:
    cached = out / "transcript.json"
    if opts.transcript:
        words = load_transcript(opts.transcript)
        source = f"file:{Path(opts.transcript).name}"
    elif cached.exists():
        log("Using the transcript from last time (delete transcript.json to make a new one).")
        return load_transcript(cached)
    else:
        if wav is None:
            raise RuntimeError("This video has no audio track, so there is nothing to transcribe. Pass --transcript.")
        words = transcribe(wav, model=opts.model, language=opts.language, log=log)
        source = f"faster-whisper:{opts.model}"
    words = drop_sound_tags(words)
    if not words:
        raise RuntimeError("The transcript is empty. Is there speech in the video? Try --language.")
    save_words(words, cached, source=source)
    return words


def _snap(start: float, end: float, sentences) -> Tuple[float, float]:
    """Move a hand-picked range out to whole sentences."""
    s = max((x.start for x in sentences if x.start <= start + 0.3), default=start)
    e = min((x.end for x in sentences if x.end >= end - 0.3), default=end)
    return s, e


def plan(video: Path, out: Optional[Path] = None, opts: Optional[Options] = None, log=print) -> Path:
    opts = opts or Options()
    require_ffmpeg()
    video = Path(video).resolve()
    out = Path(out or default_out_dir(video)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = out / ".work"
    work.mkdir(exist_ok=True)
    t0 = time.time()

    info = probe(video)
    log(f"{video.name}: {info.width}x{info.height}, {fmt_time(info.duration)}")
    wav = extract_audio(video, work / "audio.wav") if info.has_audio else None
    loud, hop = loudness_envelope(wav) if wav else (None, 0.1)

    words = _get_words(video, info, out, wav, opts, log)
    sentences = split_sentences(words)
    (out / "transcript.txt").write_text(transcript_text(sentences), encoding="utf-8")
    log(f"Transcript: {len(words)} words, {len(sentences)} sentences.")

    if opts.clips:
        picked = []
        for a, b in opts.clips:
            s, e = _snap(a, b, sentences)
            text = " ".join(w.clean for w in words_between(words, s, e))
            picked.append(Candidate(s, e, text, 0.0, ["your range, moved out to whole sentences"]))
    else:
        picked = pick_clips(sentences, words, count=opts.count, min_len=opts.min_len, max_len=opts.max_len,
                            target=opts.target, loud=loud, hop=hop)
        if 0 < len(picked) < opts.count:
            log(f"Only {len(picked)} of the {opts.count} clips you asked for were worth making; the other parts "
                "have long silences or very slow talk. Use --clip START-END to add a part yourself.")
    if not picked:
        raise RuntimeError("No clips found. Try a lower --min length.")
    ranges = [pad_range(c.start, c.end, words, info.duration) for c in picked]
    log(f"Picked {len(picked)} clips. Looking at faces...")

    detector = Detector(opts.yunet)
    frames = scan_ranges(video, ranges, info.width, detector)
    seats = find_seats(frames)
    measure_motion(video, ranges, info.width, seats, frames)
    log(f"Found {len(seats)} {'person' if len(seats) == 1 else 'people'} on screen ({detector.name} face finder).")

    clips = []
    for i, (c, (s, e)) in enumerate(zip(picked, ranges), 1):
        shots = plan_shots(s, e, frames, seats, info.width, info.height, loud=loud, hop=hop,
                           layout=opts.layout, min_shot=opts.min_shot)
        clips.append({
            "id": f"clip_{i:02d}", "start": s, "end": e, "duration": round(e - s, 2),
            "title": _title(c.text), "score": round(c.score), "reasons": c.reasons, "text": c.text,
            "layout": opts.layout, "shots": [sh.to_json() for sh in shots],
            "shots_for": [s, e, opts.layout],
        })
    data = {
        "steadyshorts": __version__, "video": str(video),
        "source": {"width": info.width, "height": info.height, "duration": round(info.duration, 2), "audio": info.has_audio},
        "settings": {"min_shot": opts.min_shot, "captions": opts.captions, "upper": opts.upper, "font": opts.font, "crf": opts.crf},
        "seats": seats_to_json(seats),
        "clips": clips,
    }
    (out / PLAN).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    _write_report(out, data)
    log(f"Plan written to {out / PLAN} in {time.time() - t0:.0f}s.")
    return out


def render(out: Path, *, only: Sequence[str] = (), fresh_captions: bool = False, yunet: Optional[Path] = None,
           log=print) -> List[Path]:
    require_ffmpeg()
    out = Path(out).resolve()
    data = json.loads((out / PLAN).read_text(encoding="utf-8"))
    video = Path(data["video"])
    if not video.exists():
        raise RuntimeError(f"The source video moved or was deleted: {video}. Fix the 'video' path in {out / PLAN}.")
    info = probe(video)
    words = load_transcript(out / "transcript.json")
    settings = data.get("settings", {})
    seats = seats_from_json(data.get("seats", []))
    loud, hop = (None, 0.1)
    wav = out / ".work" / "audio.wav"
    if info.has_audio:
        if not wav.exists():
            wav.parent.mkdir(exist_ok=True)
            extract_audio(video, wav)
        loud, hop = loudness_envelope(wav)

    made = []
    changed_plan = False
    for clip in data["clips"]:
        if only and clip["id"] not in only:
            continue
        if clip.get("skip"):
            continue
        s, e = float(clip["start"]), float(clip["end"])
        layout = clip.get("layout", "auto")
        if clip.get("shots") and clip.get("shots_for") == [s, e, layout]:
            shots = [Shot.from_json(d) for d in clip["shots"]]
        else:
            log(f"{clip['id']}: range or layout changed, framing it again...")
            frames = scan_ranges(video, [(s, e)], info.width, Detector(yunet))
            if not seats:
                seats = find_seats(frames)
                data["seats"] = seats_to_json(seats)
            measure_motion(video, [(s, e)], info.width, seats, frames)
            shots = plan_shots(s, e, frames, seats, info.width, info.height, loud=loud, hop=hop,
                               layout=layout, min_shot=float(settings.get("min_shot", 2.0)))
            clip["shots"] = [sh.to_json() for sh in shots]
            clip["shots_for"] = [s, e, layout]
            clip["duration"] = round(e - s, 2)
            changed_plan = True

        srt = out / f"{clip['id']}.srt"
        if srt.exists() and clip.get("captions_for") != [s, e] and not fresh_captions:
            backup = srt.with_name(srt.stem + ".old.srt")
            shutil.move(str(srt), str(backup))
            log(f"{clip['id']}: the clip's times changed, so its captions were remade (old file kept as {backup.name}).")
        if srt.exists() and not fresh_captions:
            cues = read_srt(srt)
        else:
            cues = chunk_words(words_between(words, s, e), s, e - s)
            write_srt(cues, srt)
            clip["captions_for"] = [s, e]
            changed_plan = True
        ass = None
        if settings.get("captions", True) and cues:
            # ffmpeg runs in the output folder, so a plain file name needs no escaping
            ass = out / f".{clip['id']}.ass"
            write_ass(cues, shots, ass, font=settings.get("font", "DejaVu Sans"), upper=bool(settings.get("upper")))
        mp4 = out / f"{clip['id']}.mp4"
        log(f"Rendering {mp4.name} ({fmt_time(s)} to {fmt_time(e)}, {len(shots)} shot{'s' if len(shots) != 1 else ''})...")
        try:
            render_clip(video, s, e, shots, mp4, ass, has_audio=info.has_audio, crf=int(settings.get("crf", 20)))
        finally:
            if ass is not None and ass.exists():
                ass.unlink()
        made.append(mp4)

    if changed_plan:
        (out / PLAN).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        _write_report(out, data)
    return made


def _write_report(out: Path, data: dict) -> None:
    lines = [f"# Clips from {Path(data['video']).name}", "",
             "Edit `plan.json` to change a clip's `start`, `end` or `layout` (auto, follow, split, fit), or set",
             "`\"skip\": true`. Fix caption words in the `.srt` files. Then run `steadyshorts render` on this folder.", ""]
    for c in data["clips"]:
        layouts = ", ".join(sorted({s["layout"] for s in c.get("shots", [])})) or "auto"
        start, end = float(c["start"]), float(c["end"])
        lines.append(f"## {c['id']}: {c.get('title') or _title(c.get('text', ''))}")
        lines.append("")
        score = f", score {c['score']}" if c.get("score") else ""
        lines.append(f"- Time: {fmt_time(start)} to {fmt_time(end)} ({end - start:.0f}s){score}"
                     + (" (skipped)" if c.get("skip") else ""))
        lines.append(f"- Shots: {len(c.get('shots', []))} ({layouts})")
        if c.get("reasons"):
            lines.append("- Why: " + "; ".join(c["reasons"]))
        if c.get("text"):
            lines += ["", f"> {c['text']}"]
        lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
