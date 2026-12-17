"""Turn a clip's shot list into a 1080x1920 MP4 with one ffmpeg call."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

from .framing import OUT_H, OUT_W, Shot
from .media import run_ffmpeg

HALF_H = OUT_H // 2


def build_filter(shots: Sequence[Shot], ass_name: Optional[str]) -> str:
    parts: List[str] = []
    n = len(shots)
    parts.append(f"[0:v]split={n}" + "".join(f"[in{i}]" for i in range(n)) if n > 1 else "[0:v]null[in0]")
    for i, sh in enumerate(shots):
        trim = f"[in{i}]trim=start={sh.start:.3f}:end={sh.end:.3f},setpts=PTS-STARTPTS"
        if sh.layout == "single":
            c = sh.crops[0]
            parts.append(f"{trim},crop={c.w}:{c.h}:{c.x}:{c.y},scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1[s{i}]")
        elif sh.layout == "split":
            a, b = sh.crops[0], sh.crops[1]
            parts.append(f"{trim},split[t{i}a][t{i}b]")
            parts.append(f"[t{i}a]crop={a.w}:{a.h}:{a.x}:{a.y},scale={OUT_W}:{HALF_H}:flags=lanczos,setsar=1[p{i}a]")
            parts.append(f"[t{i}b]crop={b.w}:{b.h}:{b.x}:{b.y},scale={OUT_W}:{HALF_H}:flags=lanczos,setsar=1[p{i}b]")
            parts.append(f"[p{i}a][p{i}b]vstack=inputs=2[s{i}]")
        else:  # fit: whole frame on a blurred copy of itself
            parts.append(f"{trim},split[f{i}a][f{i}b]")
            parts.append(f"[f{i}a]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},"
                         f"gblur=sigma=40,eq=brightness=-0.08[bg{i}]")
            parts.append(f"[f{i}b]scale={OUT_W}:-2:flags=lanczos[fg{i}]")
            parts.append(f"[bg{i}][fg{i}]overlay=(W-w)/2:(H-h)/2,setsar=1[s{i}]")
    joined = "".join(f"[s{i}]" for i in range(n))
    tail = f"{joined}concat=n={n}:v=1:a=0[cat]" if n > 1 else f"{joined}null[cat]"
    finish = f",ass={ass_name}" if ass_name else ""
    parts.append(f"{tail};[cat]fps=30{finish},format=yuv420p[vout]")
    return ";".join(parts)


def render_clip(video: Path, start: float, end: float, shots: Sequence[Shot], out_path: Path,
                ass_path: Optional[Path], *, has_audio: bool = True, crf: int = 20, preset: str = "veryfast") -> None:
    """Render one clip. Runs in the output folder so the captions path needs no escaping."""
    cwd = out_path.parent
    ass_name = ass_path.name if ass_path else None
    graph = build_filter(shots, ass_name)
    args = ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(Path(video).resolve()),
            "-filter_complex", graph, "-map", "[vout]"]
    if has_audio:
        args += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "160k", "-af", "afade=t=out:st={:.3f}:d=0.15".format(max(0, end - start - 0.15))]
    args += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-movflags", "+faststart", out_path.name]
    run_ffmpeg(args, cwd)
