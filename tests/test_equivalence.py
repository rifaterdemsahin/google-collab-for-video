#!/usr/bin/env python3
"""Check that the refactored engine behaves exactly like the original notebook code.

The original "1. Set up" cell is read from git history (commit 15fb9b4) and run next to
src/phone_reels_engine.py. Both get the same inputs and must give identical results:
  * pure functions on random and edge-case inputs
  * caption artwork pixels for every style and framing
  * the full pipeline on media/sample-podcast.mp4: prepare, find clips (with and without
    an uploaded SRT), render Reels with real ffmpeg, and compare decoded frame/audio hashes

Whisper and Qwen are replaced with deterministic stand-ins, because they only run inside
Colab. Needs Python 3.10+ with pillow, numpy and matplotlib, plus ffmpeg on PATH.

    python tests/test_equivalence.py
"""
import inspect, json, os, random, subprocess, sys, tempfile, wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
ORIGINAL_COMMIT = '15fb9b4'
RENAMED = {'receive': 'add_video', 'choose': 'find_clips_interactive',
           'style_picker': 'make_reels_interactive', 'setup': 'setup_runtime'}
failures = []


def load_original():
    raw = subprocess.check_output(['git', 'show', f'{ORIGINAL_COMMIT}:Phone Reels.ipynb'], cwd=REPO)
    cell = next(c for c in json.loads(raw)['cells'] if c.get('metadata', {}).get('id') == 'setup')
    src = ''.join(cell['source'])
    src = src.rsplit('setup()\nREADY=True', 1)[0]          # define everything, but don't run setup
    ns = {'__name__': 'original'}
    exec(compile(src, 'original_setup_cell', 'exec'), ns)
    return ns


def load_refactored():
    ns = {'__name__': 'refactored'}
    path = Path(os.environ.get('ENGINE', REPO/'src'/'phone_reels_engine.py'))
    exec(compile(path.read_text(), str(path), 'exec'), ns)
    for old, new in RENAMED.items():
        assert new in ns, new
        ns[old] = ns[new]
    return ns


OLD, NEW = load_original(), load_refactored()


def same(label, fn):
    """Run fn on both namespaces and compare results (or the exception type and message)."""
    out = []
    for ns in (OLD, NEW):
        try:
            out.append(('ok', fn(ns)))
        except Exception as e:  # noqa: BLE001
            out.append(('err', type(e).__name__, str(e)))
    a, b = (json.dumps(x, default=repr, sort_keys=True) for x in out)
    if a != b:
        failures.append(label)
        print('FAIL', label, '\n  original  :', a[:300], '\n  refactored:', b[:300])
    return out[0]


# ── synthetic speech ──────────────────────────────────────────────────────────
VOCAB = ('how why what most never first stop every imagine the problem is that people learn too late because '
         'they build before they ask instead try a small test then measure the result without guessing money '
         'feedback customers price business idea sell week friends honest signal page sample start learn fast '
         'and so but it that yeah um mistake trick after before value simple real').split()


def fake_rows(rng, n_words, start=0.0):
    rows, t = [], start
    for k in range(n_words):
        w = rng.choice(VOCAB)
        if rng.random() < .09:
            w += rng.choice(['.', '.', '?', '!', ','])
        dur = rng.uniform(.15, .45)
        rows.append([round(t, 3), round(t + dur, 3), w])
        t += dur + (rng.choice([.05, .1, .2, .7, 1.3]) if w[-1] in '.?!' else rng.uniform(.02, .25))
    return rows


def to_srt(rows, per=7):
    out = []
    for n, k in enumerate(range(0, len(rows), per), 1):
        chunk = rows[k:k+per]
        def tc(s):
            ms = round(s*1000); return f'{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}'
        out.append(f'{n}\n{tc(chunk[0][0])} --> {tc(chunk[-1][1])}\n<i>{" ".join(r[2] for r in chunk)}</i>\n')
    return '\n'.join(out).encode()


# ── 1. pure helpers ───────────────────────────────────────────────────────────
for t in ['3:12', '00:03:12', '1:02:03.5', '00:00:59,999', '0:61', '1:60:00', '12:34']:
    same(f'seconds({t})', lambda ns: ns['seconds'](t))
for t in [0, .4, 59.5, 3599.6, 7322.2]:
    same(f'clock({t})', lambda ns: ns['clock'](t))
for s in ['<b>Hi</b> &amp; [Music] there', '  [LAUGHTER] ok ', 'plain']:
    same(f'clean({s})', lambda ns: ns['clean'](s))
    same(f'norm({s})', lambda ns: ns['norm'](s))

rng = random.Random(1)
for trial in range(40):
    rows = fake_rows(rng, rng.randint(5, 80), rng.uniform(0, 5))
    noisy = [[a + rng.uniform(-.3, .3), b + rng.uniform(-.3, .3), w if rng.random() > .05 else '...'] for a, b, w in rows]
    same(f'wordlist#{trial}', lambda ns: ns['wordlist'](noisy, rows[-1][1] - 1))
    cut = rng.uniform(rows[0][0], rows[-1][1])
    right = [r for r in rows if r[1] > cut - 4]
    right = [[a + rng.uniform(-.2, .2), b, w] for a, b, w in right]
    same(f'join_at#{trial}', lambda ns: ns['join_at'](rows, right, cut))

# ── 2. transcript parsing ─────────────────────────────────────────────────────
rng = random.Random(2)
rows = fake_rows(rng, 300)
dur = rows[-1][1] + 2
srt = to_srt(rows)
vtt = b'WEBVTT\n\n' + srt.replace(b',', b'.')
txt = '\n'.join(f'[{int(r[0])//60:02}:{int(r[0])%60:02}] {r[2]}' for r in rows[::4]).encode()
for name, raw in [('srt', srt), ('vtt', vtt), ('txt', txt), ('bad', b'hello'), ('empty', b'')]:
    same(f'parse({name})', lambda ns: ns['parse'](raw, dur))

# ── 3. candidate scoring ──────────────────────────────────────────────────────
for seed in range(12):
    rng = random.Random(100 + seed)
    rows = fake_rows(rng, rng.choice([60, 200, 700, 1500]))
    d = rows[-1][1] + 1
    for direction in ['', 'business price customers', 'learn fast']:
        same(f'candidates#{seed}/{direction}', lambda ns: ns['candidates']([r[:] for r in rows], direction, d))
    for i, j in [(0, 40), (5, 60), (10, 30), (0, len(rows))]:
        same(f'trimmed#{seed}/{i}-{j}', lambda ns: ns['trimmed'](rows, i, min(j, len(rows)), d, .9))

# ── 4. caption layout and artwork pixels ──────────────────────────────────────
rng = random.Random(3)
clip_words = fake_rows(rng, 70, 10.0)
clip = dict(start=9.8, end=clip_words[-1][1] + .2, words=clip_words, ratio=9/16)
same('phrases', lambda ns: ns['phrases'](clip))
for style in (1, 2, 3, 4):
    for wide in (True, False):
        levels = np.linspace(0, 1, 60)
        def frames(ns):
            top, h, at = ns['artwork'](dict(clip), style, 2, 3, wide, levels)
            import hashlib
            return [top, h] + [hashlib.md5(at(t).tobytes()).hexdigest() for t in (0, .5, 3.3, 7.77, 12, 99)]
        same(f'artwork style={style} wide={wide}', frames)
same('line_layout', lambda ns: [ns['line_layout'](['HELLO', 'WORLD', 'THIS', 'FITS'], 588, 76, 'bold')[0].size,
                                ns['line_layout'](['HELLO', 'WORLD', 'THIS', 'FITS'], 588, 76, 'bold')[1]])
same('line_layout too long', lambda ns: ns['line_layout'](['X'*200], 588, 76, 'bold'))

# ── 5. full pipeline on the sample video with stand-in Whisper and Qwen ──────
SAMPLE = REPO/'media'/'sample-podcast.mp4'
SCRIPT = ('What is the best way to start a small business when you do not know what to sell? Start with a problem '
          'you already understand. Write down three things that annoy you every week. Then ask five friends if the '
          'same things annoy them too. If they say yes, that is your first signal. Do not build anything yet. Make '
          'the smallest test you can, like a simple page or a handmade sample, and ask people to pay for it. The '
          'reason is simple. Money is the most honest feedback. Compliments are free, but a payment tells you the '
          'problem is real. Start small, learn fast, and keep the advice and the reason together.').split()
DURATION = 34.0
STEP = (DURATION - 1) / len(SCRIPT)   # keep every word inside the video
TRUTH = [[round(.3 + k*STEP, 3), round(.3 + k*STEP + STEP*.8, 3), w] for k, w in enumerate(SCRIPT)]


def fake_whisper(wav=None):
    """Stand-in for Whisper: the true words inside the window that listen() is cutting."""
    if wav is None:
        return b'[]'
    lo = inspect.currentframe().f_back.f_locals['lo'] / 16000
    with wave.open(str(wav)) as w:
        hi = lo + w.getnframes()/16000
    return json.dumps([[s - lo, e - lo, x] for s, e, x in TRUTH if s >= lo and e <= hi]).encode()


def fake_qwen(prompt, grammar, n):
    letters = sorted(set(l for l in grammar if l.isupper()))
    return ' '.join(reversed(letters))   # deterministic, and differs from transcript order


def frame_hashes(path):
    return subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'framemd5', '-'],
                                   text=True).split('\n', 4)[-1]


def pipeline(ns, raw, style, mode, count=2):
    tmp = Path(tempfile.mkdtemp(prefix=f'eq_{ns["__name__"]}_'))
    ns.update(ROOT=tmp, whisper=fake_whisper, qwen=fake_qwen, display=print)
    home = tmp/'episode'; home.mkdir()
    import shutil; shutil.copy(SAMPLE, home/'master.mp4')
    ep = ns['prepare'](home/'master.mp4', home)
    picks = ns['find'](ep, count, 'business money', raw)
    zip_path = ns['make'](ep, json.loads(json.dumps(picks)), style, mode, preview=False)
    import zipfile
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        z.extractall(tmp/'out')
    return dict(info={k: v for k, v in ep.items() if k not in ('src', 'home', 'wav')}, picks=picks,
                names=names, frames=[frame_hashes(tmp/'out'/n) for n in names])


same('info(sample)', lambda ns: ns['info'](SAMPLE))
srt_sample = to_srt(TRUTH, 6)
# count=1 with the SRT takes the transcript shortcut, which checks the clip with aligned().
for raw, style, mode, count in [(None, 1, 3, 2), (None, 2, 2, 2), (srt_sample, 3, 1, 2), (srt_sample, 1, 2, 1), (None, 4, 1, 1)]:
    label = f'pipeline raw={"srt" if raw else "none"} style={style} mode={mode} count={count}'
    print('…', label, flush=True)
    same(label, lambda ns: pipeline(ns, raw, style, mode, count))

print()
print(f'{len(failures)} difference(s)' if failures else 'All checks passed: refactored engine matches the original.')
sys.exit(1 if failures else 0)
