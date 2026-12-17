"""Find the people on screen and who is talking, without a GPU or a cloud API.

How it works:

1. Sample the clip's frames (5 a second, 640 px wide) and detect faces.
2. Group detections across *all* clips of the video into "seats": the places
   where people sit. A seat gets one fixed crop, so the same person is framed
   the same way in every clip.
3. For each seat and frame, measure how much the mouth area moves compared
   with the rest of the face. When the audio says someone is talking, the seat
   with the most mouth movement is the speaker.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

SAMPLE_FPS = 5.0
SAMPLE_WIDTH = 640


@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def scaled(self, k: float) -> "Box":
        return Box(self.x * k, self.y * k, self.w * k, self.h * k)


@dataclass
class Seat:
    """A place in the frame where a person is, in source video pixels."""
    id: int
    box: Box
    hits: int = 0


@dataclass
class FrameFaces:
    t: float
    boxes: List[Box]                       # detections, source pixels
    motion: Dict[int, float] = field(default_factory=dict)  # seat id -> mouth motion
    cut: bool = False                      # the source video cuts to a new shot at this frame


class Detector:
    """OpenCV face detector. Uses YuNet when a model file is given, else the built-in Haar cascade."""

    def __init__(self, yunet_model: Optional[Path] = None):
        import cv2  # imported here so the rest of the package loads without OpenCV

        self.cv2 = cv2
        self.yunet = None
        if yunet_model:
            self.yunet = cv2.FaceDetectorYN.create(str(yunet_model), "", (320, 320), 0.7, 0.3, 50)
            self.name = "yunet"
        else:
            path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            self.haar = cv2.CascadeClassifier(str(path))
            if self.haar.empty():
                raise RuntimeError(f"could not load OpenCV face model at {path}")
            self.name = "haar"

    def detect(self, gray: np.ndarray) -> List[Box]:
        h, w = gray.shape[:2]
        if self.yunet is not None:
            bgr = self.cv2.cvtColor(gray, self.cv2.COLOR_GRAY2BGR)
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(bgr)
            if faces is None:
                return []
            return [Box(float(f[0]), float(f[1]), float(f[2]), float(f[3])) for f in faces]
        eq = self.cv2.equalizeHist(gray)
        min_side = max(24, int(h * 0.08))
        found = self.haar.detectMultiScale(eq, scaleFactor=1.1, minNeighbors=6, minSize=(min_side, min_side))
        return [Box(float(x), float(y), float(bw), float(bh)) for (x, y, bw, bh) in found]


def _mouth_motion(prev: np.ndarray, cur: np.ndarray, box: Box) -> float:
    """Mouth movement minus whole-head movement, for one face box in sample pixels."""
    H, W = cur.shape[:2]
    x0, x1 = int(max(0, box.x + box.w * 0.22)), int(min(W, box.x + box.w * 0.78))
    m0, m1 = int(max(0, box.y + box.h * 0.62)), int(min(H, box.y + box.h * 1.02))
    e0, e1 = int(max(0, box.y + box.h * 0.15)), int(min(H, box.y + box.h * 0.45))
    if x1 - x0 < 4 or m1 - m0 < 3 or e1 - e0 < 3:
        return 0.0
    diff = np.abs(cur.astype(np.int16) - prev.astype(np.int16))
    mouth = float(diff[m0:m1, x0:x1].mean())
    eyes = float(diff[e0:e1, x0:x1].mean())
    return max(0.0, mouth - 0.8 * eyes)


def scan_ranges(video: Path, ranges: Sequence[tuple], src_width: int, detector: Detector) -> List[FrameFaces]:
    """Pass 1: detect faces in every (start, end) range. Boxes are in source pixels."""
    from .media import gray_frames

    k = src_width / SAMPLE_WIDTH
    frames: List[FrameFaces] = []
    for start, end in ranges:
        find_cut = CutFinder()
        for t, gray in gray_frames(video, start, end - start, SAMPLE_FPS, SAMPLE_WIDTH):
            cut = find_cut(gray)
            frames.append(FrameFaces(round(t, 3), [b.scaled(k) for b in detector.detect(gray)], cut=cut))
    return frames


def _signature(gray: np.ndarray):
    hist = np.bincount((gray >> 3).ravel(), minlength=32).astype(np.float64)
    hist /= max(hist.sum(), 1.0)
    h, w = gray.shape
    small = gray[: h - h % 8, : w - w % 8].reshape(h // 8, 8, w // 8, 8).mean(axis=(1, 3))
    return hist, small


class CutFinder:
    """Finds edits in the source (a cut to another camera), as opposed to movement inside one shot.

    A cut is a sudden jump: the frame changes a lot from the one before, and much more than
    the frame before that changed. Fast motion changes every frame, so it does not count.
    """

    def __init__(self):
        self.prev = None
        self.prev_mad = 0.0

    def __call__(self, gray: np.ndarray) -> bool:
        sig = _signature(gray)
        if self.prev is None:
            self.prev = sig
            return False
        hist_d = 0.5 * float(np.abs(self.prev[0] - sig[0]).sum())
        mad = float(np.abs(self.prev[1] - sig[1]).mean())
        cut = hist_d > 0.55 or (hist_d > 0.12 and mad > 30 and mad > 2.5 * self.prev_mad)
        self.prev, self.prev_mad = sig, mad
        return cut


def measure_motion(video: Path, ranges: Sequence[tuple], src_width: int, seats: Sequence[Seat],
                   frames: Sequence[FrameFaces]) -> None:
    """Pass 2: mouth movement for every seat in every frame, even where the detector missed the face."""
    from .media import gray_frames

    if not seats:
        return
    k = SAMPLE_WIDTH / src_width
    i = 0
    for start, end in ranges:
        prev = None
        for _t, gray in gray_frames(video, start, end - start, SAMPLE_FPS, SAMPLE_WIDTH):
            if i >= len(frames):
                return
            ff = frames[i]
            i += 1
            if prev is None or ff.cut:  # no motion across an edit in the source
                prev = gray
                continue
            for seat in seats:
                box = seat.box
                for b in ff.boxes:  # follow small moves of the head inside the seat
                    if match_seat(b, [seat]) is not None:
                        box = b
                        break
                ff.motion[seat.id] = round(_mouth_motion(prev, gray, box.scaled(k)), 3)
            prev = gray


def find_seats(frames: Sequence[FrameFaces], min_share: float = 0.15) -> List[Seat]:
    """Group face detections into seats by position. Drops rare ones (false positives)."""
    clusters: List[List[Box]] = []
    for ff in frames:
        for b in ff.boxes:
            best, best_d = None, 1e9
            for c in clusters:
                ref = c[len(c) // 2]
                d = ((b.cx - ref.cx) ** 2 + (b.cy - ref.cy) ** 2) ** 0.5
                if d < 0.6 * max(ref.w, b.w) and d < best_d:
                    best, best_d = c, d
            if best is None:
                clusters.append([b])
            else:
                best.append(b)
    if not clusters:
        return []
    top = max(len(c) for c in clusters)
    seats = []
    for c in clusters:
        if len(c) < max(3, min_share * top):
            continue
        med = Box(*(float(np.median([getattr(b, a) for b in c])) for a in ("x", "y", "w", "h")))
        seats.append(Seat(0, med, len(c)))
    seats.sort(key=lambda s: s.box.cx)  # left to right, so seat ids are stable and readable
    for i, s in enumerate(seats):
        s.id = i
    return seats


def match_seat(box: Box, seats: Sequence[Seat]) -> Optional[int]:
    best, best_d = None, 1e9
    for s in seats:
        d = ((box.cx - s.box.cx) ** 2 + (box.cy - s.box.cy) ** 2) ** 0.5
        if d < 0.8 * s.box.w and d < best_d:
            best, best_d = s.id, d
    return best


def seats_to_json(seats: Sequence[Seat]) -> list:
    return [{"id": s.id, "box": asdict(s.box), "hits": s.hits} for s in seats]


def seats_from_json(data: list) -> List[Seat]:
    return [Seat(int(d["id"]), Box(**d["box"]), int(d.get("hits", 0))) for d in data]
