from helpers import words_from_text
from steadyshorts.captions import chunk_words, read_srt, write_ass, write_srt
from steadyshorts.framing import Crop, Shot
from steadyshorts.render import build_filter


def test_chunks_are_short_and_in_order():
    words = words_from_text("This is a fairly long sentence that should become several short caption lines. Next one!", start=10)
    cues = chunk_words(words, 10, 30)
    assert len(cues) >= 4
    for s, e, text in cues:
        assert len(text.split()) <= 4
        assert len(text) <= 30
        assert 0 <= s < e <= 30
    assert all(a[0] < b[0] for a, b in zip(cues, cues[1:]))
    assert all(a[1] <= b[0] + 1e-6 for a, b in zip(cues, cues[1:]))


def test_chunks_break_after_punctuation():
    cues = chunk_words(words_from_text("Yes. No way, really?"), 0, 10)
    assert [c[2] for c in cues] == ["Yes.", "No way,", "really?"]


def test_srt_round_trip(tmp_path):
    cues = [(0.0, 1.25, "Hello there"), (1.25, 2.5, "friend")]
    p = tmp_path / "c.srt"
    write_srt(cues, p)
    assert "00:00:01,250 --> 00:00:02,500" in p.read_text()
    assert read_srt(p) == cues


def test_ass_picks_style_from_shot(tmp_path):
    shots = [Shot(0, 2, "single", [0], [Crop(0, 0, 606, 1080)]),
             Shot(2, 4, "split", [0, 1], [Crop(0, 0, 900, 800), Crop(1000, 0, 900, 800)]),
             Shot(4, 6, "fit")]
    cues = [(0.5, 1.0, "one"), (2.5, 3.0, "two {x}"), (4.5, 5.0, "three")]
    p = tmp_path / "c.ass"
    write_ass(cues, shots, p, upper=True)
    rows = [ln for ln in p.read_text().splitlines() if ln.startswith("Dialogue")]
    assert ",Low," in rows[0] and ",Seam," in rows[1] and ",Fit," in rows[2]
    assert rows[1].endswith("TWO (X)")
    assert "PlayResX: 1080" in p.read_text()


def test_filter_graph_for_each_layout():
    shots = [Shot(0, 2, "single", [0], [Crop(10, 0, 606, 1080)]),
             Shot(2, 4, "split", [0, 1], [Crop(0, 0, 900, 800), Crop(1000, 0, 900, 800)]),
             Shot(4, 6, "fit")]
    g = build_filter(shots, ".clip_01.ass")
    assert "split=3[in0][in1][in2]" in g
    assert "crop=606:1080:10:0" in g
    assert "vstack=inputs=2" in g
    assert "gblur" in g and "overlay" in g
    assert "concat=n=3:v=1:a=0" in g
    assert g.endswith("ass=.clip_01.ass,format=yuv420p[vout]")


def test_filter_graph_single_shot_without_captions():
    g = build_filter([Shot(0, 5, "fit")], None)
    assert "concat" not in g and "ass=" not in g
    assert g.startswith("[0:v]null[in0]")
