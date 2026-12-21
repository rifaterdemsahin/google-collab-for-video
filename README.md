# google-collab-for-video

Turn a horizontal podcast or interview into captioned vertical Reels, Shorts and TikToks with **Google Colab**. You only need a browser and a free Google account. A phone works.

## 🔗 Links

| | |
|---|---|
| 🌐 Live guide (Fly.io) | https://google-collab-for-video.fly.dev/ |
| 🏗️ Architecture & 💻 MacBook Pro vs ☁️ Colab | https://google-collab-for-video.fly.dev/docs/architecture.html |
| 🧠 Notebook explained | https://google-collab-for-video.fly.dev/docs/notebook.html |
| 📱 Quick start explained | https://google-collab-for-video.fly.dev/docs/quickstart.html |
| ▶️ Open the notebook in Colab | https://colab.research.google.com/github/rifaterdemsahin/google-collab-for-video/blob/main/phone-reels.ipynb |
| 📓 Notebook in this repo | [phone-reels.ipynb](phone-reels.ipynb) · [explained](https://google-collab-for-video.fly.dev/docs/notebook.html) |
| 📱 Phone quick-start | [phone-reels-quickstart.md](phone-reels-quickstart.md) · [explained](https://google-collab-for-video.fly.dev/docs/quickstart.html) |
| 🧠 Engine source (commented) | [src/phone_reels_engine.py](src/phone_reels_engine.py) |
| 🔧 Notebook build script | [scripts/build_notebook.py](scripts/build_notebook.py) |
| ✅ Equivalence test | [tests/test_equivalence.py](tests/test_equivalence.py) |
| 🎬 Sample input video (CC0) | [media/sample-podcast.mp4](media/sample-podcast.mp4) · [live](https://google-collab-for-video.fly.dev/media/sample-podcast.mp4) |
| 📲 Sample vertical Reel | [media/sample-reel.mp4](media/sample-reel.mp4) · [live](https://google-collab-for-video.fly.dev/media/sample-reel.mp4) |
| 💻 GitHub repo | https://github.com/rifaterdemsahin/google-collab-for-video |
| 🛠 Fly.io dashboard | https://fly.io/apps/google-collab-for-video |
| ❓ Colab limits FAQ | https://research.google.com/colaboratory/faq.html |

The live guide has an animated colour-shifting header, gradient text, scroll-reveal sections, colour-coded steps and a scroll progress bar. Animations switch off automatically when *reduce motion* is turned on.

## 📂 Files

| File | What it is | Explained |
|---|---|---|
| `phone-reels.ipynb` | The Colab notebook: 6 text cells and 5 play-button code cells (Set up, Add video, Find clips, Make Reels, Download). Renamed from `Phone Reels.ipynb` | [docs/notebook.html](https://google-collab-for-video.fly.dev/docs/notebook.html) |
| `phone-reels-quickstart.md` | One-page phone guide: what to tap and choose, plus quick fixes. Renamed from `Phone Reels pack.md` | [docs/quickstart.html](https://google-collab-for-video.fly.dev/docs/quickstart.html) |
| `src/phone_reels_engine.py` | All the notebook logic, refactored into 7 commented sections with docstrings and named constants. **Edit this, not the notebook** | [docs/notebook.html](https://google-collab-for-video.fly.dev/docs/notebook.html#refactor) |
| `scripts/build_notebook.py` | Copies the engine into the notebook's Set up cell and regenerates the short cells. `--check` fails if the notebook is stale | |
| `tests/test_equivalence.py` | Runs the original notebook code (from git history) next to the refactored engine and checks they give identical results, including real ffmpeg renders | |
| `docs/architecture.html` | 🏗️ System diagram, data flow, render pipeline, build and deploy, and the MacBook Pro vs Colab comparison | [live](https://google-collab-for-video.fly.dev/docs/architecture.html) |
| `index.html`, `docs/` | 🌐 The guide website | [live](https://google-collab-for-video.fly.dev/) |
| `media/` | CC0 sample video and example Reel | |

### 🔧 Changing the notebook

```bash
# 1. edit src/phone_reels_engine.py
# 2. confirm behaviour is unchanged (needs pillow, numpy, matplotlib, ffmpeg)
python tests/test_equivalence.py
# 3. rebuild the notebook and check it is in sync
python scripts/build_notebook.py
python scripts/build_notebook.py --check
```

## 🎬 How to use Google Colab to create videos

1. **Open the notebook.** Use the *Open in Colab* link above. You can also go to [colab.research.google.com](https://colab.research.google.com/), choose **Upload notebook** and pick `phone-reels.ipynb`. Choose the free **CPU** runtime.
2. **Set up.** Run cell 1 and wait for **Ready**. It installs Whisper, FFmpeg tools, face detection and a small Qwen model.
3. **Add video.** Pick **1 Phone upload** for files up to 250 MB, or **2 Google Drive** for files up to 12 GB. The video should be a horizontal English MP4 or MOV, SDR, H.264 or HEVC.
4. **Find clips.** Pick **1 Automatic** to transcribe with Whisper. Set **Target clips** (1–5) and, if you like, write a **Direction** in up to 180 characters. For example:
   > Find three clips for somebody who wants to start a business but doesn't know what to sell. Keep the practical advice and the reason behind it together.
5. **Make Reels.** Pick a style: `1` bold checklist, `2` white and red editorial, `3` phone message or `4` split screen. Then pick framing: `1` automatic, `2` single speaker or `3` two-person podcast. Check each preview.
6. **Download.** Save the ZIP of 720×1280 MP4s, then disconnect and delete the runtime.

To change the look, run **Make Reels** again with another style number. To pick a different moment, run **Find clips** again with the words you remember in Direction.

## 🎞️ Example video (no copyright)

`media/sample-podcast.mp4` is an original 34-second clip made for this repo, released under **CC0 1.0 (public domain)**. The narration is computer-generated and the background is a generated gradient, so it contains no third-party footage or music. Use it as your first test upload.

`media/sample-reel.mp4` shows what a vertical 720×1280 output looks like. It is a mock-up of style 1 with full-width framing.

## 💻 MacBook Pro vs ☁️ Colab

In short: Colab is free, needs no setup and works from a phone. A MacBook Pro is faster, keeps footage private and has no session limits, but the notebook needs a small port to run on macOS. The full comparison, porting steps and a decision guide are on the [architecture page](https://google-collab-for-video.fly.dev/docs/architecture.html#compare).

## ⚖️ Pros and cons

**👍 Pros**
- Free. The CPU runtime costs nothing, and there are no subscriptions or watermarks.
- Works on a phone, Chromebook or any browser, because Google's machine does the processing.
- Nothing to install. Python, FFmpeg, Whisper and the LLM are set up for you.
- Open and hackable. You can fork the notebook, change it and keep it under version control.
- Repeatable. The same steps give consistent output for every episode.
- AI built in. Whisper writes the transcript and Qwen ranks the clips, with no API keys.

**👎 Cons**
- Sessions don't last. The runtime disconnects when idle or after a few hours, and its files are deleted.
- CPU is slow. Long episodes take a while to transcribe without a GPU.
- Privacy. Your video is processed on Google's servers. Mounting Drive can let the notebook read your other files.
- Limited editing. There is no timeline, B-roll, music or colour grading.
- Free quotas vary and can change without notice.
- This notebook only handles English, horizontal input, and it doesn't track speakers.

## 🧭 When to use it, where and how

| Situation | Use Colab? | Where / how |
|---|---|---|
| Repurposing a podcast or interview into 1–5 short clips | ✅ Best fit | Phone or laptop browser, free CPU runtime, Phone Reels notebook |
| No powerful computer, or you're on a phone or Chromebook | ✅ Yes | Colab does the heavy work, and you download the ZIP |
| Batch processing many episodes | ✅ Yes | Google Drive input (option 2). Colab Pro gives longer sessions and a GPU |
| Learning video and AI pipelines (Whisper, FFmpeg, LLMs) | ✅ Yes | Fork the notebook and change the cells |
| Confidential, client or unreleased footage | ⚠️ Careful | Check your policy first. Run Jupyter locally or on an approved cloud |
| Polished brand edits with B-roll, music and grading | ❌ No | Use DaVinci Resolve, Premiere or CapCut. Colab can make the rough cut |
| Long 4K or HDR renders, or real-time work | ❌ No | Use a local GPU workstation or a render service |

## 🪂 Deploying the guide site

The site is a static `index.html` plus `docs/` pages, served by nginx on Fly.io (see `Dockerfile` and `fly.toml`):

```bash
fly deploy --ha=false
```
