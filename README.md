# steadyshorts

**Turn a long talking video into steady vertical shorts with captions you can fix. Free, offline, no account.** Give it a podcast, interview, talk or lesson; get 1080x1920 clips for TikTok, Reels and YouTube Shorts. Works as a command line tool and as an agent skill for Claude Code, Codex and Cursor.

[Install](#install) · [How it works](#how-it-works) · [Use it with your coding agent](#use-it-with-your-coding-agent) · [Options](#options) · [Compared with other tools](#compared-with-other-tools)

![A two-person video becomes three vertical shots: a close-up on the speaker, a split screen for quick replies, and the whole frame for a slide.](https://raw.githubusercontent.com/nextammy/steadyshorts/main/docs/hero.png)

## Why

People pay for AI clippers and still spend their evening fixing the clips. The complaints are the same everywhere:

- **Clips start or stop in the middle of a thought.** Vizard called clips cut off mid-sentence "the most common complaint we received about our clipping model", and OpusClip reviewers on G2 say clips "start in the middle of a thought".
- **The crop jumps around, follows the wrong person, or sits between two people.** One OpusClip feature request asks for the same crop across clips from the same video, because every clip comes out framed differently and has to be recropped by hand.
- **Captions have mistakes and are hard to fix** inside the web editor.
- **Credits run out.** Clippers usually charge per minute of upload, so a few long podcasts can use a month's allowance, and free plans add a watermark.
- **Your video has to be uploaded** to someone else's server.

steadyshorts fixes those five things and nothing more. It is not a cloud app, a scheduler or a B-roll generator.

## What it does

- **Whole sentences only.** Every clip starts on the first word of a sentence and ends after the last word of one. Hand-picked ranges are moved out to whole sentences too.
- **A steady camera.** Inside a shot the crop does not move at all, like a camera on a tripod. It cuts only when a new person starts talking and keeps talking for 2 seconds or more. Quick back-and-forth becomes a split screen instead of a string of jumpy cuts. Slides and b-roll with nobody on screen are shown whole, on a blurred background. If your video is already edited with several cameras, each of its camera cuts gets its own framing, so a crop never runs across a cut.
- **The same person, the same framing, in every clip.** People are found once for the whole video, so your guest is framed the same way in clip 1 and clip 9.
- **Captions you fix in a text file.** Each clip gets a plain `.srt`. Fix a name or a misheard word, run `steadyshorts render` again, and the burned-in captions follow. Captions sit below the face in a close-up and on the seam of a split screen, never over a face.
- **Picks you can argue with.** Each clip comes with its score and the reasons, like `+12 opens with a question` or `-14 starts with 'so', may need earlier context`. Change any clip in `plan.json` and render again.
- **Yours.** Runs on a normal laptop CPU, no GPU, no account, no API key, no watermark, no length limit. After the speech-to-text model is downloaded once, nothing goes over the network, unless you give it a link.

## Install

You need Python 3.9 or newer and [ffmpeg](https://ffmpeg.org/download.html).

```bash
pipx install 'steadyshorts[whisper]'      # or: pip install 'steadyshorts[whisper]'
steadyshorts doctor
```

If pip can't find it yet, install straight from GitHub:

```bash
pip install 'steadyshorts[whisper] @ git+https://github.com/nextammy/steadyshorts'
```

The `[whisper]` part adds [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for speech to text. Leave it out if you will always bring your own subtitles (`--transcript talk.srt`).

## Use it

```bash
steadyshorts podcast.mp4
```

That finds 5 clips and writes them next to the video, in `podcast_shorts/`:

```text
podcast_shorts/
  clip_01.mp4   clip_01.srt
  clip_02.mp4   clip_02.srt
  ...
  plan.json         the clips: times, layout, score, reasons
  report.md         the same, readable
  transcript.txt    every sentence with its time
  transcript.json   word timings
```

Then fix what you want and render again:

```bash
# fix a caption: edit podcast_shorts/clip_02.srt, then
steadyshorts render podcast_shorts/ --only clip_02

# change a clip: edit start, end or layout in plan.json, then
steadyshorts render podcast_shorts/
```

Other ways to start:

```bash
steadyshorts plan podcast.mp4 -n 10          # pick and explain, no video yet
steadyshorts podcast.mp4 --clip 12:05-12:48 --clip 31:10-31:55   # your own ranges
steadyshorts podcast.mp4 --transcript podcast.srt                # skip speech to text
```

### From a YouTube link

Only use links to videos you own or have the rights to clip, like your own channel's uploads or a guest spot you have permission to repost.

Links need [yt-dlp](https://github.com/yt-dlp/yt-dlp), which steadyshorts does not include. Add it with the `youtube` extra:

```bash
pipx install 'steadyshorts[whisper,youtube]'
steadyshorts "https://www.youtube.com/watch?v=VIDEO_ID"
steadyshorts plan "https://youtu.be/VIDEO_ID" --download-dir ~/Videos
```

steadyshorts hands the link to yt-dlp, which saves the video (up to 1080p) in `./downloads/`, then clips it like any other file. Running the same link again reuses the saved file. Playlists are refused, one video at a time. Any site yt-dlp supports works the same way, under the same rule.
steadyshorts lesson.mp4 --layout fit         # screen recordings: whole frame, no crop
```

## Use it with your coding agent

The repository includes an agent skill. Your agent runs the tool, reads the transcript, picks the moments that stand on their own (better than any keyword score), edits `plan.json`, renders, and fixes caption spellings. Your agent is the language model, so there is still no API key.

```bash
npx skills add nextammy/steadyshorts
```

Or in Claude Code: `/plugin marketplace add nextammy/steadyshorts`, then `/plugin install steadyshorts`. Then ask: *"make 6 shorts from ~/Videos/episode-42.mp4"*.

## How it works

1. **Transcript.** faster-whisper with word timestamps, on your CPU. Or your own `.srt`, `.vtt` or Whisper `.json`.
2. **Clips.** Every run of whole sentences between `--min` and `--max` seconds is scored on plain signals: a question or strong words in the first sentence, a number, a fresh start (not "and", "so", "it"), speaking pace, loudness compared with the rest of the video, dead air, filler words, length. The best ones that don't overlap win.
3. **People.** Faces are found in the chosen clips only (OpenCV, 5 frames a second), then grouped into seats: where each person sits. Each seat gets one crop.
4. **Edits in the source.** A sudden change in the whole picture (not just movement) marks a cut to another camera. Every one of those shots is framed on its own.
5. **Who is talking.** For each seat, the tool measures how much the mouth moves compared with the rest of the head, while the audio says someone is speaking. A new speaker gets the camera only after holding it for `--min-shot` seconds.
6. **Render.** One ffmpeg command per clip: crop and scale each shot, stack split screens, blur-fill slides, join, burn captions, H.264 and AAC.

## Options

| Option | What it does |
| --- | --- |
| `-n 5` | How many clips to pick |
| `--min 15 --max 60 --target 35` | Clip length limits and the length to aim for, in seconds |
| `--clip 1:02-1:40` | Use this range instead of picking (repeat it) |
| `--layout auto` | `auto`, `follow` (never split), `split` (always two people), `fit` (whole frame) |
| `--min-shot 2` | Shortest time between camera cuts |
| `--transcript file` | Use subtitles you already have |
| `--model small` | Whisper model: `tiny`, `base`, `small`, `medium`, `large-v3`, or a local folder |
| `--language en` | Spoken language, if detection gets it wrong |
| `--upper`, `--font "Inter"` | Caption style |
| `--no-captions` | Don't burn captions in (the `.srt` is still written) |
| `--face-model yunet.onnx` | A stronger face finder for side angles and small faces: OpenCV's [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) model file |
| `-o folder` | Where to write the clips |
| `--download-dir folder` | Where a linked video is saved (default `./downloads`) |

## Compared with other tools

| | steadyshorts | Paid clippers | Other open source clippers |
| --- | --- | --- | --- |
| Cost | Free | Per-minute credits | Free, but most need a paid or free-tier API key (Gemini, OpenAI, Groq) or a Hugging Face token |
| Your video leaves your computer | No | Yes | Often (LLM API) |
| Clip ends on a whole sentence | Always | Sometimes | Depends on the LLM |
| Same crop for the same person across clips | Yes | Asked for by users | Not a listed feature |
| Fix captions in a text file and re-render | Yes | In a web editor | Varies |
| Says why a clip was picked | Yes, point by point | A single virality score | An LLM's opinion |

Being honest about the limits:

- The built-in picker reads words, not meaning. It skips parts that are mostly silence or very slow talk, so on a video with little speech you may get fewer clips than you asked for. It finds good candidates; for the best picks, let your coding agent choose from `transcript.txt`, or pass `--clip`.
- The default face finder (OpenCV's Haar model) is fast and needs no download, but it misses side profiles and very small faces. In a wide shot where it finds only one of two people, it can frame the one who is listening. Use `--face-model` with YuNet for those videos.
- Subtitles without word times (most `.srt` files) give captions that are close but not exact. Whisper's word times are exact.
- Speaker detection is built for people sitting still and facing the camera (podcasts, interviews, talks). It does not track someone walking across a stage.
- Speech to text runs on your CPU. A one-hour video takes a while; `--model base` is faster.

## Development

```bash
git clone https://github.com/nextammy/steadyshorts && cd steadyshorts
python -m pip install -e '.[test]' scikit-image espeakng-loader
pytest
```

The end-to-end test builds its own two-person video with real speech and moving mouths (`examples/make_sample.py`, using espeak-ng voices and scikit-image's public-domain astronaut photo), runs the whole tool on it, and checks that every clip is 1080x1920 with sound, starts and ends on whole sentences, cuts no faster than every 2 seconds, keeps the same crop per person across clips, and shows the person who is talking at least 90% of the time.

It was also run on [Tears of Steel](https://mango.blender.org), the Blender Foundation's 12-minute live action film (CC BY 3.0), with a real Whisper transcript: a hard case with fast camera cuts, close-ups, wide shots and long stretches without speech.

## License

MIT. Made by [nextammy](https://github.com/nextammy).
