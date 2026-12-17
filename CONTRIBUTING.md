# Contributing

Thanks for helping. Bug reports with a short description of the video (layout, number of people, length) are the most useful thing you can send.

## Set up

```bash
git clone https://github.com/nextammy/steadyshorts
cd steadyshorts
python -m pip install -e '.[test]' scikit-image espeakng-loader
pytest
```

You also need ffmpeg on your PATH. The end-to-end test makes its own two-person video with speech (`examples/make_sample.py`), runs the whole tool on it and checks that the right person is on screen at least 90% of the time.

## Ground rules

- Everything must run offline on a normal laptop CPU once models are downloaded.
- Links go through yt-dlp only, as an optional extra. No downloader code of our own, and no way around a site's sign-in or paywall.
- Keep the clip score explainable: every point comes with a reason a person can read.
