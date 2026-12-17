import json

import pytest

from steadyshorts.transcript import (Word, fmt_time, load_transcript, parse_cues, parse_time, split_sentences,
                                     transcript_text, words_between, words_from_cues)

SRT = """1
00:00:01,000 --> 00:00:03,000
Hello there, friend.

2
00:00:03,500 --> 00:00:05,000
<i>How are you?</i>
"""

VTT = """WEBVTT

00:01.000 --> 00:03.000
Hello there, friend.

00:03.500 --> 00:05.000
How are you?
"""


def test_parse_srt_and_vtt_match():
    assert parse_cues(SRT) == parse_cues(VTT) == [(1.0, 3.0, "Hello there, friend."), (3.5, 5.0, "How are you?")]


def test_words_from_cues_cover_the_cue():
    words = words_from_cues([(1.0, 3.0, "Hello there, friend.")])
    assert [w.text for w in words] == ["Hello", "there,", "friend."]
    assert words[0].start == 1.0
    assert abs(words[-1].end - 3.0) < 0.01
    assert all(a.end <= b.start + 1e-6 for a, b in zip(words, words[1:]))


def test_load_srt(tmp_path):
    p = tmp_path / "t.srt"
    p.write_text(SRT)
    words = load_transcript(p)
    assert len(words) == 6
    assert words[3].text == "How"


def test_load_whisper_json_with_and_without_words(tmp_path):
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"segments": [
        {"start": 0, "end": 1, "text": " Hi.", "words": [{"start": 0.1, "end": 0.5, "word": " Hi."}]},
        {"start": 2, "end": 3, "text": "No words here."},
    ]}))
    words = load_transcript(p)
    assert [w.clean for w in words] == ["Hi.", "No", "words", "here."]


def test_load_rejects_unknown_format(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("hello")
    with pytest.raises(ValueError):
        load_transcript(p)


def test_split_sentences_on_punctuation_and_pauses():
    words = [Word(0, 0.3, "One"), Word(0.4, 0.7, "two."), Word(0.8, 1.0, "Three"),
             Word(3.0, 3.3, "four"), Word(3.4, 3.6, "five?")]
    sents = split_sentences(words)
    assert [s.text for s in sents] == ["One two.", "Three", "four five?"]


def test_split_sentences_caps_length_without_punctuation():
    words = [Word(i * 0.5, i * 0.5 + 0.4, "word") for i in range(100)]
    sents = split_sentences(words, max_len=10)
    assert all(s.end - s.start <= 10.5 for s in sents)
    assert sum(len(s.words) for s in sents) == 100


def test_words_between():
    words = [Word(0, 1, "a"), Word(1, 2, "b"), Word(2, 3, "c")]
    assert [w.text for w in words_between(words, 1.0, 2.0)] == ["b"]


@pytest.mark.parametrize("text,value", [("75", 75), ("75.5", 75.5), ("1:15", 75), ("1:01:15", 3675), ("0:02.5", 2.5)])
def test_parse_time(text, value):
    assert parse_time(text) == value


@pytest.mark.parametrize("bad", ["", "1::2", "a:b", "1:2:3:4"])
def test_parse_time_rejects(bad):
    with pytest.raises(ValueError):
        parse_time(bad)


def test_fmt_time():
    assert fmt_time(75.25) == "1:15.2" or fmt_time(75.25) == "1:15.3"
    assert fmt_time(3675) == "1:01:15.0"


def test_transcript_text_has_times():
    sents = split_sentences([Word(0, 0.5, "Hi."), Word(1, 1.5, "Bye.")])
    assert transcript_text(sents).splitlines()[1] == "[0:01.0 - 0:01.5] Bye."
