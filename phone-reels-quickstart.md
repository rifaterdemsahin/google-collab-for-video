<!--
  phone-reels-quickstart.md
  The short, phone-first guide that ships next to phone-reels.ipynb.
  Keep it to what a first-time user needs. Background and limits live in the
  notebook's own text cells and on the website (docs/quickstart.html explains this file).
-->

# Phone Reels quick start

Turn a podcast or interview into short vertical videos, using only your phone and a free Google account.

**You need:** a phone browser, a Google account, and one video file you have permission to use.

## Before you start

| | |
|---|---|
| **Get the notebook** | Download **phone-reels.ipynb**, or open it directly: [Open in Colab](https://colab.research.google.com/github/rifaterdemsahin/google-collab-for-video/blob/main/phone-reels.ipynb) |
| **Open Colab** | Go to [colab.research.google.com](https://colab.research.google.com/) in your phone browser, sign in, choose **Upload notebook** and pick **phone-reels.ipynb** |
| **Pick a video** | An MP4 or MOV file, horizontal, in English. A YouTube link won't work, because you need the file itself |
| **First try** | Record yourself answering one question for about a minute. Hold the phone sideways and turn HDR off. Or use the free sample video: [sample-podcast.mp4](media/sample-podcast.mp4) |

<!-- Why these rules: the notebook rejects HDR, vertical video and files without a soundtrack. See info() in src/phone_reels_engine.py. -->

## Tap the five play buttons in order

Wait for each step to finish before you tap the next one.

### 1. Set up
Use the free **CPU** runtime and wait for **Ready**. Keep the tab open. Free session time varies, so stop if Colab asks you to pay.

### 2. Add video
- **1 Phone upload:** for files up to 250 MB. Pick your video and wait for **Video ready**.
- **2 Google Drive:** for bigger files, up to 12 GB. Drive asks for read-only access, which also lets the notebook see your other Drive files. To keep Drive disconnected, use a smaller file and option 1.

### 3. Find clips
- **Transcript:** choose **1 Automatic**.
- **Target clips:** 1 for a one-minute recording, 3 for a longer interview (5 at most).
- **Direction (optional):** say who the clip is for and what question they want answered. You can also leave it blank.

  Example for a business podcast:
  > Find three clips for somebody who wants to start a business but doesn't know what to sell. Keep the practical advice and the reason behind it together.

### 4. Make Reels
| Style | Look | | Framing | Use when |
|---|---|---|---|---|
| **1** | Bold captions, checklist | | **1 Automatic** | You aren't sure. It crops to a face only when it's confident |
| **2** | White and red editorial | | **2 Single speaker** | One person, centred |
| **3** | Phone message bubble | | **3 Two-person podcast** | Two people, slides or changing cameras. Keeps the full width |
| **4** | Split screen | | | |

Play each preview. Check the opening, the last sentence, names and captions.

### 5. Download
Save the ZIP **before** you close Colab. Open Downloads, tap the ZIP (or choose **Extract**) and play an MP4. When you have your clips, disconnect and delete the Colab session.

## If you want to change something

| Problem | Fix |
|---|---|
| **Wrong moment** | Run **3. Find clips** again and put words you remember hearing into Direction. Read the suggested passages before **Make Reels** |
| **Right moment, different look** | Download the first version, run **4. Make Reels** again with another style number, then **5. Download**. The clips stay the same |
| **Colab disconnected** | Start again from **1. Set up**. Files from the old session are gone |

<!-- Privacy note kept short on purpose. The full version is the notebook's first text cell. -->
**Privacy:** your video and transcript are processed on Google's computers. Only upload footage you have permission to use.
