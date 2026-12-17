import numpy as np

from helpers import words_from_text
from steadyshorts.picker import build_candidates, pad_range, pick_clips, score_candidate
from steadyshorts.transcript import Word, split_sentences

TALK = (
    "Why do most videos fail? Because nobody watches past three seconds. "
    "So you need a strong first line. And it has to be short. "
    "Here's the biggest mistake I see. People explain before they hook. "
    "Um, uh, so, yeah, anyway. That is it. "
    "What should you do instead? Start with the result, then show how you got there. "
    "It works every single time I try it. "
) * 3


def test_candidates_start_and_end_on_sentences():
    words = words_from_text(TALK)
    sents = split_sentences(words)
    starts = {s.start for s in sents}
    ends = {s.end for s in sents}
    cands = build_candidates(sents, min_len=10, max_len=30)
    assert cands
    for c in cands:
        assert c.start in starts and c.end in ends
        assert 10 <= c.duration <= 30


def test_picks_do_not_overlap_and_explain_themselves():
    words = words_from_text(TALK)
    sents = split_sentences(words)
    clips = pick_clips(sents, words, count=4, min_len=10, max_len=30, target=20)
    assert 1 <= len(clips) <= 4
    for a, b in zip(clips, clips[1:]):
        assert a.end <= b.start
    for c in clips:
        assert c.reasons
        assert 0 <= c.score <= 100


def _scored(text):
    words = words_from_text(text)
    cands = build_candidates(split_sentences(words), min_len=0, max_len=60)
    whole = max(cands, key=lambda c: c.duration)
    return score_candidate(whole, words, None, 0.1, -30.0, whole.duration)


def test_dangling_start_scores_lower():
    fresh = _scored("Why does this work? People love stories.")
    dangling = _scored("It works because people love stories.")
    assert fresh.score > dangling.score
    assert any("earlier context" in r for r in dangling.reasons)


def test_unanswered_question_at_end_is_marked():
    c = _scored("This is the point. Do you agree?")
    assert any("does not answer" in r for r in c.reasons)


def test_short_video_becomes_one_clip():
    words = words_from_text("Just one short line.")
    sents = split_sentences(words)
    clips = pick_clips(sents, words, count=3, min_len=15, max_len=60)
    assert len(clips) == 1


def test_loudness_bonus():
    words = words_from_text(TALK)
    sents = split_sentences(words)
    hop = 0.1
    loud = np.full(int(words[-1].end / hop) + 10, -30.0)
    loud[: int(20 / hop)] = -18.0  # first 20 s louder
    clips = pick_clips(sents, words, count=1, min_len=10, max_len=20, target=15, loud=loud, hop=hop)
    assert clips[0].start < 20
    assert any("louder" in r for r in clips[0].reasons)


def test_pad_range_does_not_catch_neighbour_words():
    words = [Word(0, 1, "a."), Word(1.1, 2, "b."), Word(2.05, 3, "c.")]
    s, e = pad_range(1.1, 2.0, words, 10)
    assert s >= 1.0 and s <= 1.1
    assert e <= 2.05 and e >= 2.0


def test_pad_range_adds_air_when_there_is_room():
    words = [Word(0, 1, "a."), Word(5, 6, "b."), Word(10, 11, "c.")]
    s, e = pad_range(5, 6, words, 20)
    assert s < 5 and e > 6
