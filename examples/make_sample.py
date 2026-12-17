"""Make a test video: a two-person "podcast" with real speech, moving mouths and a slide.

Everything is generated on your machine, so the test needs no download:

- voices: espeak-ng (pip install espeakng-loader)
- faces: scikit-image's public-domain astronaut photo (pip install scikit-image)

Usage:
    python examples/make_sample.py out_dir/

Writes sample.mp4 (1920x1080, about 75 s), sample_words.json (exact word times,
for --transcript) and sample_truth.json (who is talking when, for checks).
"""

from __future__ import annotations

import ctypes
import json
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

W, H, FPS = 1920, 1080, 30
RATE = 22050

# (speaker, line). Speaker "A" sits left, "B" right, "N" is a voice over a slide with nobody on screen.
SCRIPT = [
    ("A", "Why do most short clips fail?"),
    ("A", "Because they start in the middle of a thought, and the viewer has no idea what is going on."),
    ("A", "A good clip opens with a question or a strong claim, and it ends when the idea is finished."),
    ("A", "That one rule fixed more of my clips than any editing trick."),
    ("B", "Here is the mistake I made for a whole year."),
    ("B", "I let the camera follow every tiny movement, so the frame kept shaking."),
    ("B", "People told me the videos made them feel seasick."),
    ("B", "A steady frame that only cuts when the speaker changes looks far more professional."),
    ("A", "So what about two people?"),
    ("B", "Split the screen."),
    ("A", "Even for short answers?"),
    ("B", "Yes, when they talk fast."),
    ("A", "And captions?"),
    ("B", "Keep them off the faces."),
    ("A", "Fair enough."),
    ("B", "Exactly."),
    ("N", "Here are the three numbers that matter for a short."),
    ("N", "The first three seconds decide if people stay."),
    ("N", "Thirty to forty five seconds is long enough to land one idea."),
    ("A", "The biggest lesson is simple."),
    ("A", "Never pay for credits to cut your own video."),
    ("A", "Run it on your own laptop, keep your files private, and fix the captions in a text editor."),
    ("B", "And that is how you turn one long talk into a week of shorts."),
]

VOICES = {"A": b"en-us", "B": b"en-us+f3", "N": b"en-us+m3"}


class _Event(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("unique_identifier", ctypes.c_uint), ("text_position", ctypes.c_int),
                ("length", ctypes.c_int), ("audio_position", ctypes.c_int), ("sample", ctypes.c_int),
                ("user_data", ctypes.c_void_p), ("id", ctypes.c_char * 8)]


class Speaker:
    def __init__(self):
        import espeakng_loader

        self.lib = ctypes.cdll.LoadLibrary(espeakng_loader.get_library_path())
        rate = self.lib.espeak_Initialize(2, 0, espeakng_loader.get_data_path().encode(), 0)
        if rate != RATE:
            raise RuntimeError(f"unexpected espeak sample rate {rate}")
        self._cb_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.POINTER(_Event))
        self._cb = self._cb_type(self._collect)
        self.lib.espeak_SetSynthCallback(self._cb)
        self.lib.espeak_SetParameter(1, 165, 0)  # words per minute

    def _collect(self, wav, n, events):
        if n > 0:
            self._buf.append(np.ctypeslib.as_array(wav, (n,)).copy())
        i = 0
        while events[i].type != 0:
            if events[i].type == 1:  # word
                self._words.append((events[i].text_position, events[i].audio_position / 1000.0))
            i += 1
        return 0

    def say(self, voice: bytes, text: str):
        self._buf, self._words = [], []
        self.lib.espeak_SetVoiceByName(voice)
        data = text.encode()
        self.lib.espeak_Synth(data, len(data) + 1, 0, 0, 0, 0, None, None)
        self.lib.espeak_Synchronize()
        audio = np.concatenate(self._buf) if self._buf else np.zeros(1, np.int16)
        # trim espeak's trailing silence
        loud = np.nonzero(np.abs(audio) > 300)[0]
        audio = audio[: (loud[-1] + int(0.05 * RATE)) if len(loud) else len(audio)]
        # espeak skips events for some small words ("a", "the"), so place every token:
        # tokens with an event use its time, the rest share the gap before the next event.
        tokens = [(m.start() + 1, m.group(0)) for m in re.finditer(r"\S+", text)]
        starts = dict(self._words)
        known = [(i, starts[p]) for i, (p, _) in enumerate(tokens) if p in starts]
        end_all = len(audio) / RATE
        times = [None] * len(tokens)
        for i, t in known:
            times[i] = t
        for i in range(len(tokens)):
            if times[i] is None:
                prev_i = max((k for k, _ in known if k < i), default=None)
                next_i = min((k for k, _ in known if k > i), default=None)
                t0 = times[prev_i] if prev_i is not None else 0.0
                t1 = times[next_i] if next_i is not None else end_all
                span_from = prev_i if prev_i is not None else -1
                span_to = next_i if next_i is not None else len(tokens)
                times[i] = t0 + (t1 - t0) * (i - span_from) / (span_to - span_from)
        words = []
        for i, (_, tok) in enumerate(tokens):
            t = times[i]
            end = times[i + 1] if i + 1 < len(tokens) else end_all
            words.append([round(t, 3), round(max(t + 0.05, end - 0.03), 3), tok])
        return audio, words


def head_from_photo():
    from skimage import data

    img = data.astronaut()[20:240, 120:330].astype(np.float32)  # head and shoulders
    import cv2

    big = cv2.resize(img, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC)
    return np.clip(big, 0, 255).astype(np.uint8)


def build(out: Path):
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    spk = Speaker()
    track = []
    words, truth = [], []
    t = 0.6
    track.append(np.zeros(int(t * RATE), np.int16))
    prev = None
    for who, line in SCRIPT:
        gap = 0.0 if prev is None else (0.25 if prev == who else 0.45)
        if prev is not None and len(line) < 30 and who != prev:
            gap = 0.2
        track.append(np.zeros(int(gap * RATE), np.int16))
        t += gap
        audio, ws = spk.say(VOICES[who], line)
        for s, e, w in ws:
            words.append({"start": round(t + s, 3), "end": round(t + e, 3), "text": w})
        truth.append({"speaker": who, "start": round(t, 3), "end": round(t + len(audio) / RATE, 3), "text": line})
        track.append(audio)
        t += len(audio) / RATE
        prev = who
    track.append(np.zeros(int(1.0 * RATE), np.int16))
    pcm = np.concatenate(track)
    total = len(pcm) / RATE
    with wave.open(str(out / "sample.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(pcm.tobytes())

    head = head_from_photo()
    hh, hw = head.shape[:2]
    # astronaut mouth centre inside the crop, scaled
    mouth = (int((225 - 120) * 2.2), int((147 - 20) * 2.2))
    seats = {"A": (300, 250), "B": (1920 - 300 - hw, 250)}

    # background: warm wall and a desk
    yy = np.linspace(0, 1, H)[:, None, None]
    bg = ((np.array([40, 52, 70]) * (1 - yy) + np.array([20, 26, 38]) * yy) * np.ones((H, W, 3))).astype(np.uint8)
    bg[860:, :] = (52, 40, 32)
    slide = np.full((H, W, 3), (245, 240, 230), np.uint8)
    cv2.putText(slide, "3 numbers that matter", (360, 420), cv2.FONT_HERSHEY_DUPLEX, 3.2, (40, 40, 40), 6, cv2.LINE_AA)
    cv2.putText(slide, "3 s   |   30-45 s   |   1 idea", (380, 640), cv2.FONT_HERSHEY_DUPLEX, 2.4, (200, 80, 40), 5, cv2.LINE_AA)

    env = np.abs(pcm.astype(np.float32))
    hop = RATE // FPS
    nframes = int(total * FPS)
    level = np.array([env[i * hop:(i + 1) * hop].mean() if i * hop < len(env) else 0 for i in range(nframes)])
    level = np.clip(level / (np.percentile(level[level > 0], 95) + 1e-6), 0, 1)

    def speaker_at(time):
        for seg in truth:
            if seg["start"] <= time < seg["end"]:
                return seg["speaker"]
        return None

    proc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(FPS), "-i", "-", "-i", str(out / "sample.wav"), "-c:v", "libx264", "-preset",
                             "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                             str(out / "sample.mp4")], stdin=subprocess.PIPE)
    on_slide = [s for s in truth if s["speaker"] == "N"]
    slide_span = (on_slide[0]["start"] - 0.3, on_slide[-1]["end"] + 0.3)
    for i in range(nframes):
        tt = i / FPS
        if slide_span[0] <= tt < slide_span[1]:
            frame = slide
        else:
            frame = bg.copy()
            who = speaker_at(tt)
            for name, (x, y) in seats.items():
                dx = int(3 * np.sin(tt * 1.3 + (0 if name == "A" else 2)))  # gentle head sway
                cv2.rectangle(frame, (x - 40 + dx, y + hh - 40), (x + hw + 40 + dx, H), (90, 60, 50) if name == "A" else (50, 70, 100), -1)
                frame[y:y + hh, x + dx:x + dx + hw] = head
                if who == name:
                    openness = level[i]
                    cv2.ellipse(frame, (x + dx + mouth[0], y + mouth[1]), (26, int(4 + 16 * openness)), 0, 0, 360, (60, 20, 25), -1)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed to write the sample video")
    (out / "sample_words.json").write_text(json.dumps({"source": "espeak-ng", "words": words}, indent=1))
    (out / "sample_truth.json").write_text(json.dumps({"duration": round(total, 3), "lines": truth}, indent=1))
    (out / "sample.wav").unlink()
    return out / "sample.mp4"


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "sample")
    print(build(target))
