"""Pick clips that start and end on whole sentences, and say why each was picked.

The score is a plain sum of named parts, so you can read every reason and
disagree with it. It is a starting point; you (or your coding agent) make the
final call by editing plan.json.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .transcript import Sentence, Word

HOOK_WORDS = {
    "how", "why", "what", "secret", "mistake", "mistakes", "never", "nobody", "stop", "truth",
    "best", "worst", "actually", "biggest", "wrong", "lesson", "learned", "realized", "imagine",
    "here's", "heres", "problem", "surprising", "crazy", "simple", "easy", "hard", "first",
    "only", "everyone", "nobody's", "don't", "dont", "should", "must", "free", "money",
}
# A clip that opens with one of these usually depends on something said before it.
DANGLING_STARTS = {
    "and", "but", "so", "because", "or", "it", "that", "this", "these", "those", "he", "she",
    "they", "them", "which", "also", "then", "yeah", "yes", "no", "right", "um", "uh", "like",
}
FILLERS = {"um", "uh", "erm", "hmm", "mm", "uh-huh"}


@dataclass
class Candidate:
    start: float
    end: float
    text: str
    score: float = 0.0
    reasons: List[str] = field(default_factory=list)
    weak: bool = False    # mostly silence or very slow talk: only used when nothing better exists

    @property
    def duration(self) -> float:
        return self.end - self.start


def _norm(token: str) -> str:
    return re.sub(r"[^\w'-]", "", token.lower())


def build_candidates(sentences: Sequence[Sentence], *, min_len: float = 15.0, max_len: float = 60.0) -> List[Candidate]:
    out: List[Candidate] = []
    for i in range(len(sentences)):
        for j in range(i, len(sentences)):
            dur = sentences[j].end - sentences[i].start
            if dur > max_len:
                break
            if dur >= min_len:
                text = " ".join(s.text for s in sentences[i:j + 1])
                out.append(Candidate(sentences[i].start, sentences[j].end, text))
    return out


def score_candidate(c: Candidate, words: Sequence[Word], loud: Optional[np.ndarray], hop: float,
                    loud_median: float, target: float) -> Candidate:
    parts = []
    toks = [_norm(w.clean) for w in words if c.start - 0.01 <= w.start < c.end]
    toks = [t for t in toks if t]
    first_sentence = re.split(r"(?<=[.!?])\s", c.text, maxsplit=1)[0]
    first_toks = {_norm(t) for t in first_sentence.split()}

    if first_sentence.rstrip().endswith("?"):
        parts.append((12, "opens with a question"))
    hooks = sorted(first_toks & HOOK_WORDS)
    if hooks:
        parts.append((min(12, 4 * len(hooks)), "strong opening words: " + ", ".join(hooks[:3])))
    if re.search(r"\d", first_sentence):
        parts.append((6, "opens with a number"))
    if toks and toks[0] in DANGLING_STARTS:
        parts.append((-14, f"starts with '{toks[0]}', may need earlier context"))
    else:
        parts.append((8, "starts on a fresh sentence"))
    if c.text.rstrip().endswith("!"):
        parts.append((3, "ends on a strong line"))
    elif c.text.rstrip().endswith("?"):
        parts.append((-8, "ends on a question it does not answer"))

    if toks:
        wps = len(toks) / max(c.duration, 0.1)
        if 2.2 <= wps <= 3.8:
            parts.append((8, f"lively pace ({wps:.1f} words/s)"))
        elif wps < 1.6:
            parts.append((-10, f"slow pace ({wps:.1f} words/s)"))
        fillers = sum(1 for t in toks if t in FILLERS)
        if fillers / len(toks) > 0.04:
            parts.append((-6, f"{fillers} filler words"))

    gaps = [b.start - a.end for a, b in zip(words, words[1:]) if c.start <= a.start and b.end <= c.end]
    longest = max(gaps, default=0.0)
    if longest > 2.0:
        parts.append((-10, f"{longest:.1f}s of dead air"))
    c.weak = longest > 4.0 or (bool(toks) and len(toks) / max(c.duration, 0.1) < 1.0)

    if loud is not None and len(loud):
        a, b = int(c.start / hop), max(int(c.start / hop) + 1, int(c.end / hop))
        seg = loud[a:b]
        if len(seg):
            diff = float(np.median(seg) - loud_median)
            if diff > 1.5:
                parts.append((min(10, round(diff * 2)), f"louder than usual (+{diff:.1f} dB)"))
            spread = float(np.percentile(seg, 90) - np.percentile(seg, 10))
            if spread > 18:
                parts.append((4, "lively voice"))

    off = abs(c.duration - target) / target
    parts.append((round(10 * (1 - min(off, 1.0))), f"{c.duration:.0f}s long"))

    c.score = float(max(0, min(100, 40 + sum(p for p, _ in parts))))
    c.weak = c.weak or c.score < 30
    c.reasons = [f"{'+' if p >= 0 else ''}{p} {why}" for p, why in parts]
    return c


def pick_clips(sentences: Sequence[Sentence], words: Sequence[Word], *, count: int = 5, min_len: float = 15.0,
               max_len: float = 60.0, target: float = 35.0, loud: Optional[np.ndarray] = None,
               hop: float = 0.1, gap: float = 2.0) -> List[Candidate]:
    """Score every window of whole sentences and keep the best ones that do not overlap."""
    cands = build_candidates(sentences, min_len=min_len, max_len=max_len)
    if not cands and sentences:
        # Short video: take the whole thing as one clip.
        cands = [Candidate(sentences[0].start, sentences[-1].end, " ".join(s.text for s in sentences))]
    med = float(np.median(loud[loud > -60])) if loud is not None and np.any(loud > -60) else -30.0
    for c in cands:
        score_candidate(c, words, loud, hop, med, target)
    cands.sort(key=lambda c: (-c.score, c.start))
    if any(not c.weak for c in cands):
        cands = [c for c in cands if not c.weak]
    chosen: List[Candidate] = []
    for c in cands:
        if all(c.end + gap <= o.start or c.start >= o.end + gap for o in chosen):
            chosen.append(c)
        if len(chosen) >= count:
            break
    return sorted(chosen, key=lambda c: c.start)


def pad_range(start: float, end: float, words: Sequence[Word], duration: float,
              before: float = 0.15, after: float = 0.4) -> tuple:
    """Give the first and last word a little air without catching the next word."""
    prev_end = max((w.end for w in words if w.end <= start + 0.01), default=0.0)
    next_start = min((w.start for w in words if w.start >= end - 0.01), default=duration)
    s = max(0.0, prev_end, start - before)
    e = min(duration if duration > 0 else end + after, next_start - 0.05 if next_start > end else end + after, end + after)
    return round(s, 3), round(max(e, end), 3)
