#!/usr/bin/env python3
"""Rebuild phone-reels.ipynb from src/phone_reels_engine.py.

The notebook's text cells are kept as they are. Its five code cells are regenerated:
  * "1. Set up" = the whole engine source + a call to setup_runtime()
  * "2." to "5." = the short cells that call one engine function each

Usage:  python3 scripts/build_notebook.py          (writes the notebook)
        python3 scripts/build_notebook.py --check  (exit 1 if the notebook is out of date)
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ENGINE = REPO / 'src' / 'phone_reels_engine.py'
NOTEBOOK = REPO / 'phone-reels.ipynb'

# Each code cell, keyed by its Colab cell id. '#@title ... form' makes Colab hide the code
# behind a single play button, which is what keeps the notebook usable on a phone.
SETUP_HEAD = '''#@title 1. Set up { display-mode: "form" }
# Generated from src/phone_reels_engine.py by scripts/build_notebook.py. Edit the source, not this cell.
# These globals record progress, so each later cell can check that the step before it finished.
READY = False
EPISODE = PICKS = LATEST = None
# Working files stay in the temporary Colab session.
'''
SETUP_TAIL = '''

setup_runtime()
READY = True
print('Ready')
'''
CELLS = {
    'add': '''#@title 2. Add video { display-mode: "form" }
# Upload or copy one video, validate it and extract its audio. Resets later steps.
if not globals().get('READY'): raise RuntimeError('Run Set up first.')
EPISODE = PICKS = LATEST = None
EPISODE = add_video()
''',
    'find': '''#@title 3. Find clips { display-mode: "form" }
# Transcribe, score candidate passages and let Qwen rank them. Rerun to change the focus.
if not globals().get('EPISODE'): raise RuntimeError('Run Add video first.')
PICKS = LATEST = None
PICKS = find_clips_interactive(EPISODE)
''',
    'make': '''#@title 4. Make Reels { display-mode: "form" }
# Render the picked clips in one style. Rerun with another style number on the same picks.
if not globals().get('PICKS'): raise RuntimeError('Run Find clips first.')
LATEST = None
LATEST = make_reels_interactive(EPISODE, PICKS)
''',
    'download': '''#@title 5. Download { display-mode: "form" }
# Send the newest ZIP to this device. It also stays in the runtime until the session ends.
if not globals().get('LATEST') or not LATEST.is_file(): raise RuntimeError('Finish Make Reels first.')
print('ZIP in this runtime', LATEST)
files.download(str(LATEST))
''',
}


def lines(text):
    """Notebook JSON stores source as a list of lines that keep their newline characters."""
    return text.splitlines(keepends=True)


def build():
    nb = json.loads(NOTEBOOK.read_text(encoding='utf8'))
    CELLS['setup'] = SETUP_HEAD + ENGINE.read_text(encoding='utf8').rstrip('\n') + SETUP_TAIL
    seen = set()
    for cell in nb['cells']:
        cid = cell.get('metadata', {}).get('id')
        if cell['cell_type'] == 'code' and cid in CELLS:
            cell['source'] = lines(CELLS[cid])
            cell['outputs'] = []
            cell['execution_count'] = None
            seen.add(cid)
    missing = set(CELLS) - seen
    if missing:
        sys.exit(f'Notebook is missing code cells with ids: {sorted(missing)}')
    nb['metadata'].setdefault('colab', {})['name'] = NOTEBOOK.name
    return json.dumps(nb, ensure_ascii=False, indent=1) + '\n'


if __name__ == '__main__':
    text = build()
    if '--check' in sys.argv:
        current = NOTEBOOK.read_text(encoding='utf8')
        sys.exit(0 if current == text else 'phone-reels.ipynb is out of date: run scripts/build_notebook.py')
    NOTEBOOK.write_text(text, encoding='utf8')
    print('Wrote', NOTEBOOK.relative_to(REPO))
