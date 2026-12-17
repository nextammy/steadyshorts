"""transcribe() with a stand-in for faster-whisper, so the test needs no model download."""

import sys
import types

from steadyshorts.transcript import transcribe


class _W:
    def __init__(self, start, end, word):
        self.start, self.end, self.word = start, end, word


class _Model:
    def __init__(self, name, device, compute_type):
        self.args = (name, device, compute_type)

    def transcribe(self, path, language=None, word_timestamps=False, vad_filter=False):
        assert word_timestamps and vad_filter
        seg = types.SimpleNamespace(words=[_W(0.0, 0.4, " Hello"), _W(0.5, 0.9, " world.")])
        return iter([seg]), types.SimpleNamespace(language="en", duration=1.0)


def test_transcribe_uses_word_times(monkeypatch, tmp_path):
    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = _Model
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    words = transcribe(tmp_path / "a.wav", model="tiny", log=lambda *_: None)
    assert [(w.start, w.end, w.clean) for w in words] == [(0.0, 0.4, "Hello"), (0.5, 0.9, "world.")]
