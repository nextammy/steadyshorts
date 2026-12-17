"""Captions you can fix: a plain .srt per clip that you edit, then render again.

Burned-in captions are made from the .srt, so a typo fixed in a text editor is
fixed in the video. Captions sit under the speaker in a close-up and on the
seam of a split screen, so they never cover a face.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

from .framing import OUT_H, OUT_W, Shot, shot_at
from .transcript import Word, parse_cues

Cue = Tuple[float, float, str]


def chunk_words(words: Sequence[Word], offset: float, clip_len: float, *, max_words: int = 4,
                max_chars: int = 22, max_gap: float = 0.6) -> List[Cue]:
    """Short caption lines that follow speech closely. Times are clip-relative."""
    cues: List[Cue] = []
    cur: List[Word] = []

    def flush():
        if cur:
            s = max(0.0, cur[0].start - offset)
            e = min(clip_len, cur[-1].end - offset)
            text = " ".join(w.clean for w in cur)
            if e > s:
                cues.append((round(s, 3), round(e, 3), text))
            cur.clear()

    for w in words:
        if not w.clean:
            continue
        if cur:
            joined = len(" ".join(x.clean for x in cur)) + 1 + len(w.clean)
            if len(cur) >= max_words or joined > max_chars or w.start - cur[-1].end > max_gap:
                flush()
        cur.append(w)
        if w.clean.endswith((".", "!", "?", ",", ";", ":")):
            flush()
    flush()
    # Hold each line until the next one starts (up to 0.5 s) so captions don't flicker.
    held: List[Cue] = []
    for i, (s, e, t) in enumerate(cues):
        nxt = cues[i + 1][0] if i + 1 < len(cues) else clip_len
        held.append((s, round(min(max(e, min(nxt, e + 0.5)), clip_len), 3), t))
    return held


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: Sequence[Cue], path: Path) -> None:
    lines = []
    for i, (s, e, text) in enumerate(cues, 1):
        lines += [str(i), f"{_srt_time(s)} --> {_srt_time(e)}", text, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def read_srt(path: Path) -> List[Cue]:
    return [(s, e, t) for s, e, t in parse_cues(path.read_text(encoding="utf-8-sig"))]


def _ass_time(t: float) -> str:
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_text(text: str, upper: bool) -> str:
    text = text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")
    return text.upper() if upper else text


def write_ass(cues: Sequence[Cue], shots: Sequence[Shot], path: Path, *, font: str = "DejaVu Sans",
              size: int = 74, upper: bool = False) -> None:
    """ASS file for burning in. Style is picked per line from the shot under it."""
    # ASS colours are &HAABBGGRR. White text, black outline, soft shadow.
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Low,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,80,80,420,1
Style: Seam,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,5,80,80,0,1
Style: Fit,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,80,80,520,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    rows = []
    for s, e, text in cues:
        shot = shot_at(shots, (s + e) / 2) if shots else None
        style = {"split": "Seam", "fit": "Fit"}.get(shot.layout if shot else "", "Low")
        rows.append(f"Dialogue: 0,{_ass_time(s)},{_ass_time(e)},{style},,0,0,0,,{_ass_text(text, upper)}")
    path.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")
