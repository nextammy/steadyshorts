"""Make a real two-person video with speech, run the whole tool on it and check the result.

Needs ffmpeg, scikit-image and espeakng-loader (pip install -e '.[test]' scikit-image espeakng-loader).
Skipped when they are missing.
"""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
needs = [importlib.util.find_spec(m) for m in ("skimage", "espeakng_loader")]
pytestmark = pytest.mark.skipif(not all(needs) or not shutil.which("ffmpeg"),
                                reason="needs ffmpeg, scikit-image and espeakng-loader")

SEAT = {"A": 0, "B": 1}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    sys.path.insert(0, str(ROOT / "examples"))
    import make_sample

    base = tmp_path_factory.mktemp("e2e")
    video = make_sample.build(base / "sample")
    out = base / "shorts"
    from steadyshorts.cli import main

    assert main(["make", str(video), "--transcript", str(base / "sample" / "sample_words.json"),
                 "-n", "3", "-o", str(out)]) == 0
    truth = json.loads((base / "sample" / "sample_truth.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    return {"video": video, "out": out, "truth": truth, "plan": plan}


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def test_clips_are_vertical_with_sound(made):
    clips = made["plan"]["clips"]
    assert len(clips) >= 2
    for c in clips:
        info = probe(made["out"] / f"{c['id']}.mp4")
        video = [s for s in info["streams"] if s["codec_type"] == "video"][0]
        assert (video["width"], video["height"]) == (1080, 1920)
        assert any(s["codec_type"] == "audio" for s in info["streams"])
        assert abs(float(info["format"]["duration"]) - (c["end"] - c["start"])) < 0.3


def test_clips_are_whole_sentences(made):
    for c in made["plan"]["clips"]:
        assert c["text"][0].isupper()
        assert c["text"].rstrip()[-1] in ".!?"


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def test_camera_shows_whoever_is_talking(made):
    shown = total = 0.0
    for c in made["plan"]["clips"]:
        for line in made["truth"]["lines"]:
            for shot in c["shots"]:
                s0, s1 = c["start"] + shot["start"], c["start"] + shot["end"]
                ov = overlap(line["start"], line["end"], s0, s1)
                if not ov:
                    continue
                total += ov
                if line["speaker"] == "N":
                    ok = shot["layout"] == "fit"
                else:
                    ok = shot["layout"] != "fit" and SEAT[line["speaker"]] in shot["seats"]
                shown += ov if ok else 0
    assert total > 30
    assert shown / total >= 0.9, f"right person on screen only {shown / total:.0%} of the time"


def test_cuts_are_not_jumpy(made):
    for c in made["plan"]["clips"]:
        for shot in c["shots"][:-1]:
            assert shot["end"] - shot["start"] >= 2.0


def test_same_person_same_crop_across_clips(made):
    crops = {}
    for c in made["plan"]["clips"]:
        for shot in c["shots"]:
            if shot["layout"] == "single":
                crops.setdefault(shot["seats"][0], set()).add(json.dumps(shot["crops"][0], sort_keys=True))
    assert crops and all(len(v) == 1 for v in crops.values())


def test_caption_fix_survives_render(made):
    from steadyshorts.cli import main

    out = made["out"]
    srt = out / "clip_01.srt"
    text = srt.read_text()
    first_line = text.splitlines()[2]
    srt.write_text(text.replace(first_line, "FIXED WORDS", 1))
    before = (out / "clip_01.mp4").stat().st_mtime
    assert main(["render", str(out), "--only", "clip_01"]) == 0
    assert "FIXED WORDS" in srt.read_text()
    assert (out / "clip_01.mp4").stat().st_mtime > before
    assert not (out / "clip_01.old.srt").exists()


def test_changing_a_range_reframes_and_remakes_captions(made):
    from steadyshorts.cli import main

    out = made["out"]
    plan = json.loads((out / "plan.json").read_text())
    clip = plan["clips"][-1]
    clip["end"] = round(clip["end"] - 3.0, 3)
    (out / "plan.json").write_text(json.dumps(plan))
    assert main(["render", str(out), "--only", clip["id"]]) == 0
    new = json.loads((out / "plan.json").read_text())["clips"][-1]
    assert new["shots_for"][1] == clip["end"]
    assert new["shots"][-1]["end"] == pytest.approx(clip["end"] - clip["start"], abs=0.01)
    assert (out / f"{clip['id']}.old.srt").exists()
    info = probe(out / f"{clip['id']}.mp4")
    assert abs(float(info["format"]["duration"]) - (clip["end"] - clip["start"])) < 0.3


def test_a_clip_added_by_hand_renders(made):
    """An agent or a person can add a clip with just an id, a start and an end."""
    from steadyshorts.cli import main

    out = made["out"]
    plan = json.loads((out / "plan.json").read_text())
    plan["clips"].append({"id": "clip_hand", "start": 16.7, "end": 31.6})
    (out / "plan.json").write_text(json.dumps(plan))
    assert main(["render", str(out), "--only", "clip_hand"]) == 0
    added = json.loads((out / "plan.json").read_text())["clips"][-1]
    assert [s["seats"] for s in added["shots"]] == [[1]]  # only the right-hand speaker talks here
    assert (out / "clip_hand.mp4").exists() and (out / "clip_hand.srt").exists()
    assert "clip_hand" in (out / "report.md").read_text()
