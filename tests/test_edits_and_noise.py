"""Things a real edited video brings: camera cuts in the source, sound notes in the transcript,
and long quiet stretches that should not become clips."""

import numpy as np

from helpers import LEFT, RIGHT, SEATS, frames, words_from_text
from steadyshorts.faces import Box, CutFinder
from steadyshorts.framing import plan_shots
from steadyshorts.picker import pick_clips
from steadyshorts.transcript import Word, drop_sound_tags, split_sentences

W, H = 1920, 1080


def _scene(seed, h=360, w=640):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(h // 40, w // 40), dtype=np.uint8)
    return np.kron(base, np.ones((40, 40), dtype=np.uint8))


def test_cut_finder_sees_an_edit():
    find = CutFinder()
    a, b = _scene(1), _scene(2)
    marks = [find(f) for f in [a, a, a, b, b, b]]
    assert marks == [False, False, False, True, False, False]


def test_cut_finder_ignores_small_changes_and_fast_motion():
    find = CutFinder()
    base = _scene(3)
    rng = np.random.default_rng(0)
    noisy = [np.clip(base.astype(int) + rng.integers(-6, 7, base.shape), 0, 255).astype(np.uint8) for _ in range(5)]
    assert not any(find(f) for f in noisy)
    find = CutFinder()
    wide = _scene(4, w=640 * 3)
    pan = [wide[:, x:x + 640] for x in range(0, 640 * 2, 160)]  # a fast pan: every frame moves a lot
    marks = [find(f) for f in pan]
    assert sum(marks[2:]) == 0


def test_crop_never_runs_across_an_edit_in_the_source():
    # One person talks the whole time, but the source cuts to another camera at 6 s,
    # where the same person sits further right.
    ff = frames([(0, 12, 0)])
    moved = Box(LEFT.x + 500, LEFT.y, LEFT.w, LEFT.h)
    for f in ff:
        if f.t >= 6.0:
            f.boxes = [moved, RIGHT]
        if abs(f.t - 6.0) < 1e-6:
            f.cut = True
    shots = plan_shots(0, 12, ff, SEATS, W, H)
    assert len(shots) >= 2
    assert any(abs(s.end - 5.9) < 0.15 for s in shots[:-1])
    before = [s for s in shots if s.end <= 6.0]
    after = [s for s in shots if s.start >= 5.8]
    assert before and after
    assert before[-1].crops != after[0].crops


def test_source_cut_to_nobody_shows_whole_frame():
    ff = frames([(0, 6, 0), (6, 12, "empty")])
    ff[30].cut = True  # t = 6.0
    shots = plan_shots(0, 12, ff, SEATS, W, H)
    assert shots[0].layout == "single" and shots[-1].layout == "fit"


def test_sound_notes_are_not_speech():
    ws = [Word(i, i + 0.5, t) for i, t in enumerate(
        ["Hello", "[Music]", "there.", "*sigh*", "[", "door", "slams", "]", "(laughs)", "♪", "Okay!", "#1", "fan."])]
    assert [w.text for w in drop_sound_tags(ws)] == ["Hello", "there.", "Okay!", "#1", "fan."]


def test_quiet_stretches_are_skipped_when_better_parts_exist():
    good = words_from_text("Why do most videos fail? Because nobody watches past three seconds. "
                           "So you need a strong first line. Start with the result, then show the steps. "
                           "It works every single time I try it. Here is the proof from last week.")
    quiet = []
    t = good[-1].end + 5
    for i, tok in enumerate("And then. Well. So. Hmm, right. Okay then. Fine. Yes.".split()):
        quiet.append(Word(t, t + 0.4, tok))
        t += 5.0  # long silences between single words
    words = good + quiet
    clips = pick_clips(split_sentences(words), words, count=3, min_len=10, max_len=40, target=20)
    assert clips and all(c.end <= good[-1].end + 0.01 for c in clips)
    assert not any(c.weak for c in clips)


def test_short_line_in_a_long_cue_keeps_a_talking_pace():
    from steadyshorts.transcript import words_from_cues

    ws = words_from_cues([(10.0, 17.0, "You broke my heart")])
    assert ws[0].start == 10.0
    assert ws[-1].end < 12.5  # not stretched over all 7 seconds
    tight = words_from_cues([(0.0, 2.0, "Look Celia, we have to follow our passions")])
    assert abs(tight[-1].end - 2.0) < 0.01  # a cue that fits its words is used as it is
