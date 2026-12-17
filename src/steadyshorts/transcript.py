"""Transcripts: load them, make them with Whisper, and split them into sentences.

Every time in this module is in seconds from the start of the video.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

TERMINAL = (".", "!", "?", "…")


@dataclass
class Word:
    start: float
    end: float
    text: str

    @property
    def clean(self) -> str:
        return self.text.strip()


@dataclass
class Sentence:
    words: List[Word]

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end

    @property
    def text(self) -> str:
        return " ".join(w.clean for w in self.words).strip()


# ---------------------------------------------------------------------------
# Loading and saving


def save_words(words: Sequence[Word], path: Path, *, source: str = "") -> None:
    data = {"source": source, "words": [asdict(w) for w in words]}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_transcript(path: Path) -> List[Word]:
    """Load words from a steadyshorts JSON, a Whisper JSON, an SRT or a WebVTT file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    suffix = path.suffix.lower()
    if suffix == ".json":
        return _words_from_json(json.loads(text))
    if suffix in (".srt", ".vtt"):
        return words_from_cues(parse_cues(text))
    raise ValueError(f"unsupported transcript format: {path.name} (use .json, .srt or .vtt)")


def _words_from_json(data) -> List[Word]:
    if isinstance(data, dict) and "words" in data:
        return [Word(float(w["start"]), float(w["end"]), str(w.get("text", w.get("word", "")))) for w in data["words"]]
    segments = data.get("segments") if isinstance(data, dict) else data
    if not isinstance(segments, list):
        raise ValueError("JSON transcript needs a 'words' or 'segments' list")
    words: List[Word] = []
    cues = []
    for seg in segments:
        seg_words = seg.get("words") or []
        if seg_words:
            for w in seg_words:
                words.append(Word(float(w["start"]), float(w["end"]), str(w.get("word", w.get("text", "")))))
        else:
            cues.append((float(seg["start"]), float(seg["end"]), str(seg.get("text", ""))))
    if cues:
        words.extend(words_from_cues(cues))
        words.sort(key=lambda w: w.start)
    return words


_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


def _ts(value: str) -> float:
    m = _TS.search(value)
    if not m:
        raise ValueError(f"bad timestamp: {value!r}")
    h, mi, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def parse_cues(text: str):
    """Return (start, end, text) cues from SRT or WebVTT text."""
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = [ln for ln in block.strip().split("\n") if ln.strip()]
        for i, line in enumerate(lines):
            if "-->" in line:
                a, b = line.split("-->", 1)
                body = " ".join(lines[i + 1:])
                body = re.sub(r"<[^>]+>", "", body).strip()
                if body:
                    cues.append((_ts(a), _ts(b), body))
                break
    return cues


def words_from_cues(cues: Iterable) -> List[Word]:
    """Spread each cue's time over its words by length. Good enough for cutting.

    A cue much longer than its words (a short line, then screaming or music) would stretch
    each word over seconds, so the words get a normal talking pace from the cue's start instead.
    """
    words: List[Word] = []
    for start, end, body in cues:
        tokens = body.split()
        if not tokens:
            continue
        total = sum(len(t) + 1 for t in tokens)
        natural = sum(max(0.25, 0.08 * (len(t) + 1)) for t in tokens)
        span = min(end - start, 1.5 * natural)
        t = start
        for tok in tokens:
            dur = span * (len(tok) + 1) / total
            words.append(Word(round(t, 3), round(t + dur, 3), tok))
            t += dur
    return words


# ---------------------------------------------------------------------------
# Making a transcript


def transcribe(media: Path, *, model: str = "small", language: Optional[str] = None,
               device: str = "auto", log=print) -> List[Word]:
    """Transcribe with faster-whisper, on this machine. Word timestamps on."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on the user's install
        raise RuntimeError(
            "Speech to text needs faster-whisper. Install it with:\n"
            "  pip install 'steadyshorts[whisper]'\n"
            "or pass a transcript you already have with --transcript file.srt"
        ) from exc
    compute = "int8" if device in ("auto", "cpu") else "float16"
    log(f"Loading Whisper model '{model}' (downloaded once, then works offline)...")
    try:
        wm = WhisperModel(model, device=device, compute_type=compute)
    except Exception as exc:  # network, disk or a bad model name
        raise RuntimeError(
            f"Could not load the Whisper model '{model}': {exc}\n"
            "The first run downloads it once (tiny is about 75 MB, small about 480 MB). Check your internet "
            "connection, pass a folder with a downloaded model to --model, or use --transcript file.srt"
        ) from exc
    segments, info = wm.transcribe(str(media), language=language, word_timestamps=True, vad_filter=True)
    log(f"Language: {info.language}. Transcribing {info.duration:.0f}s of audio...")
    words: List[Word] = []
    for seg in segments:
        for w in seg.words or []:
            words.append(Word(round(w.start, 3), round(w.end, 3), w.word))
    return words


# ---------------------------------------------------------------------------
# Sentences


def split_sentences(words: Sequence[Word], *, max_gap: float = 1.2, max_len: float = 20.0) -> List[Sentence]:
    """Group words into sentences.

    A sentence ends at terminal punctuation, at a pause longer than ``max_gap``,
    or when it runs past ``max_len`` seconds (for transcripts with no punctuation).
    """
    sentences: List[Sentence] = []
    cur: List[Word] = []
    for i, w in enumerate(words):
        if not w.clean:
            continue
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        ends = w.clean.endswith(TERMINAL) or w.clean.endswith(('."', '!"', '?"'))
        gap = (nxt.start - w.end) if nxt else 0.0
        too_long = cur[-1].end - cur[0].start >= max_len
        if ends or nxt is None or gap > max_gap or too_long:
            sentences.append(Sentence(cur))
            cur = []
    if cur:
        sentences.append(Sentence(cur))
    return sentences


def words_between(words: Sequence[Word], start: float, end: float) -> List[Word]:
    return [w for w in words if w.end > start + 0.01 and w.start < end - 0.01]


def transcript_text(sentences: Sequence[Sentence]) -> str:
    """Readable transcript with timestamps, one sentence a line. Agents read this."""
    lines = []
    for s in sentences:
        lines.append(f"[{fmt_time(s.start)} - {fmt_time(s.end)}] {s.text}")
    return "\n".join(lines) + "\n"


def fmt_time(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    frac = int(round((t - int(t)) * 10)) % 10
    if h:
        return f"{h}:{m:02d}:{s:02d}.{frac}"
    return f"{m}:{s:02d}.{frac}"


def parse_time(value: str) -> float:
    """Parse 75, 75.5, 1:15, 1:15.5 or 1:01:15 into seconds."""
    value = value.strip()
    parts = value.split(":")
    if len(parts) > 3 or not all(parts):
        raise ValueError(f"bad time: {value!r}")
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    return total


_TAG_OPEN = {"[": "]", "(": ")", "*": "*"}


def drop_sound_tags(words: Sequence[Word]) -> List[Word]:
    """Remove sound notes like [Music], (laughs), *sigh* and music symbols. They are not speech."""
    out: List[Word] = []
    closing = None
    for w in words:
        text = w.text.strip()
        if closing:
            if text.endswith(closing):
                closing = None
            continue
        if not text or set(text) <= set("♪♫♬#-"):
            continue
        opener = text[0]
        if opener in _TAG_OPEN:
            close = _TAG_OPEN[opener]
            if len(text) > 1 and text.rstrip(".,!?").endswith(close):
                continue
            closing = close
            continue
        out.append(w)
    return out

