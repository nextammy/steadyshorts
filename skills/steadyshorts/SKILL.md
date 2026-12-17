---
name: steadyshorts
description: Turn a long talking video (podcast, interview, talk, webinar, stream, lesson) into vertical 9:16 shorts for TikTok, Reels and YouTube Shorts, on the user's own machine. Use when the user asks to clip, cut, repurpose or make shorts or reels from a video file, wants better clip picks than an AI clipper gave them, or wants to fix framing or captions on clips.
---

# steadyshorts: you pick the moments, the tool does the video work

The `steadyshorts` command line tool does the parts that need ffmpeg and a face finder: transcript, steady framing on whoever is talking, split screen for quick back-and-forth, captions burned in, 1080x1920 MP4s. Its own clip picker is a simple, explained score. **You are better at picking clips than the score**, because you can read the transcript and judge which moments make sense on their own. So the workflow is: let the tool plan, read its transcript, choose the clips yourself, then render.

Everything runs locally. Nothing is uploaded, and no API key is needed.

## 1. Get the tool

```bash
pipx install 'steadyshorts[whisper]'     # or: pip install 'steadyshorts[whisper]'
steadyshorts doctor
```

It needs Python 3.9+ and ffmpeg. If `doctor` says ffmpeg is missing, tell the user how to install it for their system (for example `brew install ffmpeg`, `sudo apt install ffmpeg`, `winget install ffmpeg`) and ask before installing anything yourself. The first transcription downloads a Whisper model once (`small` is about 480 MB). If the user already has subtitles, pass them with `--transcript file.srt` and skip that.

The user can give a video file or a link (YouTube or another site yt-dlp supports). Links need yt-dlp: if it is missing, the tool says so; ask before installing `steadyshorts[youtube]`. Only use links to videos the user owns or has the rights to clip. If it is not clear that they do, ask before you run it. Never pass cookies or a sign-in to get around a site's limits. A link downloads once into `./downloads/` (change with `--download-dir`), and the clips go next to that file.

## 2. Plan

```bash
steadyshorts plan <video> -n 8
```

This writes a folder next to the video (`<name>_shorts/`) with:

- `transcript.txt`: one sentence a line, with `[start - end]` times. Read this.
- `plan.json`: the clips the tool picked, with `start`, `end`, `layout`, a `score` and the `reasons`.
- `report.md`: the same clips, readable.

## 3. Choose the clips yourself

Read `transcript.txt` from start to end. Pick the moments that would work for someone who never saw the full video:

- It opens with a hook in the first sentence: a question, a surprising claim, a number, a strong opinion, the start of a story.
- It makes sense alone. Avoid openings that point back ("and that's why", "like he said", "it", "this").
- It ends when the idea lands: the answer, the punchline, the result. Never end on a question nobody answers.
- 20 to 60 seconds unless the user asked otherwise. Fewer, better clips beat many weak ones.
- Spread them across the video, with no overlaps.

Then edit `plan.json`. For each clip keep `id` unique (`clip_01`, `clip_02`, ...) and set `start` and `end` in seconds, taken from the sentence times in `transcript.txt` (start a little before the first word, end a little after the last). Update `title` and `text` so the user can see what each clip is. You can delete clips you don't want, add new ones (copy an existing entry and change it), or set `"skip": true`. Leave `shots` and `shots_for` as they are; the tool reframes any clip whose times changed.

`layout` per clip: `auto` (default: close-up on the speaker, split screen for quick back-and-forth, whole frame when nobody is on screen), `follow` (never split), `split` (always two people), `fit` (whole frame on a blurred background, good for screen recordings and slides).

## 4. Render

```bash
steadyshorts render <video name>_shorts/
```

You get `clip_01.mp4` and `clip_01.srt` and so on. Look at the `.srt` files: fix misheard words, names and brand names in the text (keep the timing lines as they are). Then render again; the captions in the video follow the `.srt`. Render one clip with `--only clip_03`.

## 5. Report

Tell the user, for each clip: the file name, its time range in the source video, a one-line summary and why you picked it. Mention anything you could not check, such as caption spellings of names. Do not post the clips anywhere unless the user asks.

## Useful options

- `--clip 12:05-12:48` (repeat it): use exact ranges instead of picking. Ranges are moved out to whole sentences.
- `--min 20 --max 45 --target 30`: clip length limits for the built-in picker.
- `--language hi`, `--model medium`: Whisper language and model. `base` is faster, `medium` more accurate.
- `--upper`: captions in capitals. `--font "Inter"`: any installed font. `--no-captions`: no burned captions.
- `--min-shot 3`: fewer camera cuts.
- `--face-model face_detection_yunet_2023mar.onnx`: a stronger face finder for side angles and small faces (OpenCV's YuNet model file).
