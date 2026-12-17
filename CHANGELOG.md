# Changelog

## 0.1.0 (2026-12-17)

First release.

- `steadyshorts make`, `plan`, `render` and `doctor` commands.
- Clips start and end on whole sentences, with a score you can read and a `plan.json` you can edit.
- Steady framing: a fixed crop per shot, cuts only when the speaker changes, the same crop for the same person in every clip.
- Follows camera cuts that are already in the video: each shot of an edited source is framed on its own.
- Skips parts that are mostly silence or slow talk, and says so when fewer clips are worth making. Drops sound notes like [Music] or *sigh* from transcripts.
- Split screen for quick back-and-forth, whole frame on a blurred background when nobody is on screen.
- Captions from an editable `.srt` per clip, placed off the faces.
- Speech to text with faster-whisper on your own machine, or bring your own `.srt`, `.vtt` or Whisper JSON.
- Video links (YouTube and other sites) through yt-dlp, as the optional `youtube` extra, for videos you own or have the rights to clip.
- Agent skill for Claude Code and other coding agents.
