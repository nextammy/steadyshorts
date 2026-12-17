"""Thin wrappers around ffmpeg and ffprobe."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np


class MediaError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise MediaError(f"{tool} was not found. Install ffmpeg (https://ffmpeg.org/download.html) and try again.")


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool


def probe(path: Path) -> VideoInfo:
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)]
    try:
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    except subprocess.CalledProcessError as exc:
        raise MediaError(f"ffprobe could not read {path}: {exc.stderr.strip()}") from exc
    data = json.loads(out)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        raise MediaError(f"{path} has no video stream")
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    num, _, den = (video.get("avg_frame_rate") or "30/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 30.0
    width, height = int(video["width"]), int(video["height"])
    rotation = 0
    for side in video.get("side_data_list", []) or []:
        rotation = int(side.get("rotation", 0) or 0)
    rotation = int(video.get("tags", {}).get("rotate", rotation) or rotation)
    if abs(rotation) % 180 == 90:
        width, height = height, width
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    return VideoInfo(width, height, fps or 30.0, duration, has_audio)


def extract_audio(src: Path, dst: Path, rate: int = 16000) -> Path:
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise MediaError(f"ffmpeg could not extract audio: {proc.stderr.strip()[-500:]}")
    return dst


def loudness_envelope(wav_path: Path, hop: float = 0.1) -> Tuple[np.ndarray, float]:
    """RMS loudness per ``hop`` seconds, in dBFS. Returns (values, hop)."""
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    n = max(1, int(rate * hop))
    usable = (len(samples) // n) * n
    if usable == 0:
        return np.array([-90.0]), hop
    frames = samples[:usable].reshape(-1, n)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-9), hop


def gray_frames(src: Path, start: float, duration: float, fps: float, width: int) -> Iterator[Tuple[float, np.ndarray]]:
    """Yield (time, gray frame) for a part of the video, scaled to ``width``."""
    info = probe(src)
    height = int(round(info.height * width / info.width / 2)) * 2
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src),
        "-an", "-vf", f"fps={fps},scale={width}:{height},format=gray", "-f", "rawvideo", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = width * height
    i = 0
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield start + i / fps, np.frombuffer(buf, dtype=np.uint8).reshape(height, width)
            i += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait()


def run_ffmpeg(args, cwd: Path) -> None:
    proc = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        raise MediaError("ffmpeg failed:\n" + proc.stderr.strip()[-1500:])
