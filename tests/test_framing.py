import pytest

from helpers import LEFT, RIGHT, SEATS, frames
from steadyshorts.faces import Box, FrameFaces, find_seats
from steadyshorts.framing import OUT_H, OUT_W, Shot, panel_crop, plan_shots, shot_at, single_crop

W, H = 1920, 1080


def layouts(shots):
    return [(s.layout, s.seats) for s in shots]


def test_cuts_to_the_new_speaker_and_holds_still():
    ff = frames([(0, 10, 0), (10, 20, 1)])
    shots = plan_shots(0, 20, ff, SEATS, W, H)
    assert layouts(shots) == [("single", [0]), ("single", [1])]
    assert 9 <= shots[0].end <= 11
    assert shots[0].start == 0 and shots[-1].end == 20


def test_same_person_gets_the_same_crop_in_every_clip():
    ff = frames([(0, 40, 0)])
    a = plan_shots(0, 10, ff, SEATS, W, H)
    b = plan_shots(25, 35, ff, SEATS, W, H)
    assert a[0].crops == b[0].crops


def test_short_interruptions_do_not_cause_cuts():
    ff = frames([(0, 8, 0), (8, 9, 1), (9, 18, 0)])
    shots = plan_shots(0, 18, ff, SEATS, W, H, min_shot=2.0)
    assert layouts(shots) == [("single", [0])]


def test_fast_back_and_forth_becomes_split_screen():
    timeline = [(0, 6, 0)]
    t = 6.0
    for k in range(8):
        timeline.append((t, t + 1.0, k % 2))
        t += 1.0
    timeline.append((t, t + 6, 1))
    ff = frames(timeline)
    shots = plan_shots(0, t + 6, ff, SEATS, W, H, min_shot=2.0)
    assert ("split", [0, 1]) in layouts(shots)
    assert layouts(shots)[0] == ("single", [0])
    assert layouts(shots)[-1] == ("single", [1])


def test_follow_layout_never_splits():
    timeline = [(i * 1.0, i * 1.0 + 1.0, i % 2) for i in range(12)]
    shots = plan_shots(0, 12, frames(timeline), SEATS, W, H, layout="follow")
    assert all(s.layout == "single" for s in shots)


def test_split_layout_forced():
    shots = plan_shots(0, 10, frames([(0, 10, 0)]), SEATS, W, H, layout="split")
    assert layouts(shots) == [("split", [0, 1])]


def test_nobody_on_screen_shows_whole_frame():
    shots = plan_shots(0, 10, frames([(0, 10, "empty")]), SEATS, W, H)
    assert layouts(shots) == [("fit", [])]


def test_slide_in_the_middle_gets_its_own_shot():
    ff = frames([(0, 6, 0), (6, 14, "empty"), (14, 20, 0)])
    shots = plan_shots(0, 20, ff, SEATS, W, H)
    assert [s.layout for s in shots] == ["single", "fit", "single"]
    assert 5 <= shots[1].start <= 7 and 13 <= shots[1].end <= 15


def test_one_person_is_one_shot():
    one = frames([(0, 10, 0)], boxes=(LEFT,))
    shots = plan_shots(0, 10, one, SEATS[:1], W, H)
    assert layouts(shots) == [("single", [0])]


@pytest.mark.parametrize("box", [LEFT, RIGHT, Box(0, 0, 150, 150), Box(1800, 900, 120, 120), Box(800, 300, 600, 600)])
def test_crops_stay_inside_and_keep_shape(box):
    c = single_crop(box, W, H)
    assert 0 <= c.x and c.x + c.w <= W and 0 <= c.y and c.y + c.h <= H
    assert c.w % 2 == 0 and c.h % 2 == 0
    assert abs(c.w / c.h - OUT_W / OUT_H) < 0.01
    p = panel_crop(box, W, H)
    assert 0 <= p.x and p.x + p.w <= W and 0 <= p.y and p.y + p.h <= H
    assert abs(p.w / p.h - 9 / 8) < 0.01


def test_crop_contains_the_face():
    c = single_crop(LEFT, W, H)
    assert c.x <= LEFT.x and LEFT.x + LEFT.w <= c.x + c.w
    assert c.y <= LEFT.y and LEFT.y + LEFT.h <= c.y + c.h


def test_vertical_source_is_not_squashed():
    c = single_crop(Box(400, 600, 300, 300), 1080, 1920)
    assert c.w <= 1080 and c.h <= 1920
    assert abs(c.w / c.h - 9 / 16) < 0.01


def test_find_seats_groups_and_drops_noise():
    ff = [FrameFaces(i / 5, [Box(420 + i % 3, 350, 200, 200), Box(1280, 352, 198, 198)]) for i in range(50)]
    ff.append(FrameFaces(10.0, [Box(50, 50, 60, 60)]))  # a one-off false hit
    seats = find_seats(ff)
    assert [round(s.box.cx) for s in seats] == [521, 1379]
    assert [s.id for s in seats] == [0, 1]


def test_shot_json_round_trip():
    shot = plan_shots(0, 10, frames([(0, 10, 0)]), SEATS, W, H)[0]
    assert Shot.from_json(shot.to_json()) == shot


def test_shot_at():
    shots = [Shot(0, 5, "single", [0]), Shot(5, 9, "fit")]
    assert shot_at(shots, 4.9).layout == "single"
    assert shot_at(shots, 5).layout == "fit"
    assert shot_at(shots, 99).layout == "fit"
