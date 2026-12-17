"""Decide the shots of a clip: who is on screen, and where the crop sits.

The camera never drifts or wobbles. Inside a shot the crop is fixed, like a
camera on a tripod. It only changes on a cut, when the speaker changes and
the new speaker keeps talking for at least ``min_shot`` seconds. Quick
back-and-forth between two people becomes a split screen instead of a string
of jumpy cuts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .faces import Box, FrameFaces, Seat, match_seat

OUT_W, OUT_H = 1080, 1920
LAYOUTS = ("auto", "follow", "split", "fit")


@dataclass
class Crop:
    x: int
    y: int
    w: int
    h: int


@dataclass
class Shot:
    start: float          # seconds from the start of the clip
    end: float
    layout: str           # "single", "split" or "fit"
    seats: List[int] = field(default_factory=list)
    crops: List[Crop] = field(default_factory=list)

    def to_json(self) -> dict:
        d = asdict(self)
        d["start"], d["end"] = round(self.start, 2), round(self.end, 2)
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Shot":
        return cls(float(d["start"]), float(d["end"]), d["layout"], list(d.get("seats", [])),
                   [Crop(**c) for c in d.get("crops", [])])


def _even(v: float) -> int:
    return int(round(v / 2.0)) * 2


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def single_crop(face: Box, W: int, H: int) -> Crop:
    """A 9:16 crop with the face a little above the middle, like a framed close-up."""
    ch = _clamp(face.h * 4.5, 0.6 * H, H)
    cw = ch * 9 / 16
    if cw > W:
        cw = W
        ch = min(H, cw * 16 / 9)
    x = _clamp(face.cx - cw / 2, 0, W - cw)
    y = _clamp(face.cy - 0.38 * ch, 0, H - ch)
    return Crop(_even(x), _even(y), _even(cw), _even(ch))


def panel_crop(face: Box, W: int, H: int) -> Crop:
    """A 9:8 crop for one half of a split screen."""
    ch = _clamp(face.h * 3.0, 0.3 * H, H)
    cw = ch * 9 / 8
    if cw > W:
        cw = W
        ch = cw * 8 / 9
    x = _clamp(face.cx - cw / 2, 0, W - cw)
    y = _clamp(face.cy - 0.45 * ch, 0, H - ch)
    return Crop(_even(x), _even(y), _even(cw), _even(ch))


def speech_mask(times: Sequence[float], loud: Optional[np.ndarray], hop: float) -> List[bool]:
    if loud is None or not len(loud):
        return [True] * len(times)
    floor = float(np.percentile(loud, 10))
    voiced = loud[loud > floor + 6]
    level = float(np.median(voiced)) - 12 if len(voiced) else floor + 6
    out = []
    for t in times:
        i = min(len(loud) - 1, max(0, int(t / hop)))
        window = loud[max(0, i - 2): i + 3]
        out.append(bool(window.max() > max(level, floor + 6)))
    return out


def speaker_labels(frames: Sequence[FrameFaces], seats: Sequence[Seat], active: Sequence[bool],
                   smooth: int = 5) -> List[int]:
    """One seat id per frame: the seat whose mouth moves most while someone talks."""
    ids = [s.id for s in seats]
    m = np.array([[f.motion.get(i, 0.0) for i in ids] for f in frames], dtype=float)
    if len(m) == 0:
        return []
    kernel = np.ones(smooth) / smooth
    sm = np.stack([np.convolve(m[:, j], kernel, mode="same") for j in range(len(ids))], axis=1)
    talk = sm.sum(axis=0)
    current = ids[int(np.argmax(talk))] if talk.max() > 0 else max(seats, key=lambda s: s.hits).id
    labels = []
    for row, on in zip(sm, active):
        if on and row.max() > 0.3:
            order = np.argsort(row)[::-1]
            best = ids[int(order[0])]
            # Only switch when the new speaker clearly moves more than the current one.
            cur_val = row[ids.index(current)]
            if best != current and row[order[0]] > cur_val * 1.3 + 0.2:
                current = best
        labels.append(current)
    return labels


def _runs(times: Sequence[float], labels: Sequence[int], end: float) -> List[list]:
    runs: List[list] = []
    for i, (t, lab) in enumerate(zip(times, labels)):
        if runs and runs[-1][0] == lab:
            continue
        if runs:
            runs[-1][2] = t
        runs.append([lab, t, end])
    return runs


def plan_shots(clip_start: float, clip_end: float, frames: Sequence[FrameFaces], seats: Sequence[Seat],
               W: int, H: int, *, loud: Optional[np.ndarray] = None, hop: float = 0.1,
               layout: str = "auto", min_shot: float = 2.0) -> List[Shot]:
    """Plan the crops for one clip. When the source video itself cuts to another camera,
    each of its shots is framed on its own, so a crop never runs across an edit."""
    cuts: List[float] = []
    for f in frames:
        t = round(f.t - 0.1, 3)  # the edit happened between this sample and the one before
        if f.cut and clip_start + 0.3 < t < clip_end - 0.3 and (not cuts or t - cuts[-1] >= 0.3):
            cuts.append(t)
    if layout == "fit" or not cuts:
        return _plan_segment(clip_start, clip_end, frames, seats, W, H, loud=loud, hop=hop,
                             layout=layout, min_shot=min_shot)
    bounds = [clip_start] + cuts + [clip_end]
    shots: List[Shot] = []
    for a, b in zip(bounds, bounds[1:]):
        off = a - clip_start
        for sh in _plan_segment(a, b, frames, seats, W, H, loud=loud, hop=hop, layout=layout, min_shot=min_shot):
            sh.start, sh.end = round(sh.start + off, 3), round(sh.end + off, 3)
            if shots and shots[-1].layout == "fit" and sh.layout == "fit":
                shots[-1].end = sh.end
            else:
                shots.append(sh)
    return shots


def _plan_segment(clip_start: float, clip_end: float, frames: Sequence[FrameFaces], seats: Sequence[Seat],
                  W: int, H: int, *, loud: Optional[np.ndarray] = None, hop: float = 0.1,
                  layout: str = "auto", min_shot: float = 2.0) -> List[Shot]:
    dur = clip_end - clip_start
    inside = [f for f in frames if clip_start - 0.01 <= f.t < clip_end]
    visible = _visible_seats(inside, seats)

    if layout == "fit" or not visible:
        return [Shot(0.0, dur, "fit")]

    times = [f.t - clip_start for f in inside]
    active = speech_mask([f.t for f in inside], loud, hop)
    labels = speaker_labels(inside, visible, active)
    talk_time = {s.id: labels.count(s.id) for s in visible}
    by_talk = sorted(visible, key=lambda s: (-talk_time[s.id], s.id))

    if layout == "split" and len(visible) >= 2:
        pair = sorted(s.id for s in by_talk[:2])
        return [_make_shot(0.0, dur, "split", pair, inside, seats, clip_start, W, H)]
    if len(visible) == 1 or not labels:
        return [_make_shot(0.0, dur, "single", [by_talk[0].id], inside, seats, clip_start, W, H)]

    # Frames where nobody is on screen (a slide, b-roll, a screen share) show the whole frame.
    seen = [any(match_seat(b, visible) is not None for b in f.boxes) for f in inside]
    reach = int(round(0.4 * len(inside) / max(dur, 0.1)))  # about 0.4 s either side, for frames the face finder missed
    for i in range(len(labels)):
        if not any(seen[max(0, i - reach): i + reach + 1]):
            labels[i] = -1

    runs = _runs(times, labels, dur)
    runs[0][1] = 0.0
    shots: List[list] = []  # [layout, seats, start, end]
    i = 0
    while i < len(runs):
        lab, s, e = runs[i]
        if e - s >= min_shot:
            shots.append(["fit", [], s, e] if lab < 0 else ["single", [lab], s, e])
            i += 1
            continue
        j = i
        while j < len(runs) and runs[j][2] - runs[j][1] < min_shot:
            j += 1
        block = runs[i:j]
        span = block[-1][2] - block[0][1]
        people = {r[0] for r in block if r[0] >= 0}
        if span >= min_shot and len(people) >= 2 and layout != "follow":
            totals = {}
            for r in block:
                if r[0] >= 0:
                    totals[r[0]] = totals.get(r[0], 0) + r[2] - r[1]
            pair = sorted(sorted(totals, key=lambda k: -totals[k])[:2])
            shots.append(["split", pair, block[0][1], block[-1][2]])
        elif shots:
            shots[-1][3] = block[-1][2]  # too short to cut to: keep the previous shot running
        else:
            nxt = runs[j][0] if j < len(runs) else block[0][0]
            shots.append(["fit", [], block[0][1], block[-1][2]] if nxt < 0 else ["single", [nxt], block[0][1], block[-1][2]])
        i = j

    merged: List[list] = []
    for sh in shots:
        if merged and merged[-1][0] == sh[0] and merged[-1][1] == sh[1]:
            merged[-1][3] = sh[3]
        else:
            merged.append(sh)
    merged[-1][3] = dur
    return [_make_shot(s, e, lay, ids, inside, seats, clip_start, W, H) for lay, ids, s, e in merged]


def _visible_seats(frames: Sequence[FrameFaces], seats: Sequence[Seat]) -> List[Seat]:
    if not frames:
        return []
    counts = {s.id: 0 for s in seats}
    for f in frames:
        for b in f.boxes:
            sid = match_seat(b, seats)
            if sid is not None:
                counts[sid] += 1
    need = max(2, 0.1 * len(frames))
    return [s for s in seats if counts[s.id] >= need]


def _box_in_shot(seat: Seat, frames: Sequence[FrameFaces], t0: float, t1: float, W: int) -> Box:
    """The seat's usual box, unless the person sat somewhere else during this shot."""
    hits = [b for f in frames if t0 <= f.t < t1 for b in f.boxes if match_seat(b, [seat]) is not None]
    if len(hits) < 3:
        return seat.box
    med = Box(*(float(np.median([getattr(b, a) for b in hits])) for a in ("x", "y", "w", "h")))
    if abs(med.cx - seat.box.cx) > 0.08 * W:
        return med
    return seat.box


def _make_shot(s: float, e: float, layout: str, ids: List[int], frames, seats, clip_start, W, H) -> Shot:
    lookup = {st.id: st for st in seats}
    crops = []
    for sid in ids:
        box = _box_in_shot(lookup[sid], frames, clip_start + s, clip_start + e, W)
        crops.append(single_crop(box, W, H) if layout == "single" else panel_crop(box, W, H))
    if layout == "split":
        pairs = sorted(zip(ids, crops), key=lambda p: lookup[p[0]].box.cx)
        ids, crops = [p[0] for p in pairs], [p[1] for p in pairs]
    return Shot(round(s, 3), round(e, 3), layout, list(ids), crops)


def shot_at(shots: Sequence[Shot], t: float) -> Shot:
    for sh in shots:
        if sh.start <= t < sh.end:
            return sh
    return shots[-1]
