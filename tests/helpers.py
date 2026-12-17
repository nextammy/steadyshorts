"""Small builders for tests: words, sentences and fake face frames."""

from steadyshorts.faces import Box, FrameFaces, Seat
from steadyshorts.transcript import Word

LEFT = Box(420, 350, 200, 200)
RIGHT = Box(1280, 350, 200, 200)
SEATS = [Seat(0, LEFT, 100), Seat(1, RIGHT, 100)]


def words_from_text(text, start=0.0, wps=3.0, pause_after_sentence=0.3):
    out, t = [], start
    for tok in text.split():
        out.append(Word(round(t, 3), round(t + 0.8 / wps, 3), tok))
        t += 1 / wps
        if tok.endswith((".", "!", "?")):
            t += pause_after_sentence
    return out


def frames(timeline, fps=5.0, boxes=(LEFT, RIGHT)):
    """timeline: list of (start, end, who) with who in {0, 1, None, 'empty'}.

    who=0/1: that seat's mouth moves; None: silence with both faces; 'empty': nobody on screen.
    """
    out = []
    end = max(e for _, e, _ in timeline)
    n = int(end * fps)
    for i in range(n):
        t = i / fps
        who = next((w for s, e, w in timeline if s <= t < e), None)
        if who == "empty":
            out.append(FrameFaces(t, []))
            continue
        ff = FrameFaces(t, list(boxes))
        ff.motion = {0: 0.2, 1: 0.2}
        if who in (0, 1):
            ff.motion[who] = 4.0 if i % 2 else 2.5
        out.append(ff)
    return out
