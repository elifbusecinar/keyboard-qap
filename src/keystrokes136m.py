"""Extract key-pair inter-key intervals from the 136M Keystrokes dataset.

Dhakal, Feit, Kristensson, Oulasvirta: Observations on Typing from 136 Million
Keystrokes, CHI 2018. https://userinterfaces.aalto.fi/136Mkeystrokes/
(free for non-commercial research use with attribution).

The 1.4 GB Keystrokes.zip is NOT part of this repository. Download it to any
folder and pass its path:

    python src/keystrokes136m.py C:/path/to/Keystrokes.zip  -> data/keystroke_pairs.csv

Selection: QWERTY layout, 9-10 fingers (touch typists), full or laptop keyboard;
the first N such participants in file order. For each pair of consecutive key
presses k -> l on the 34 letter keys of our model (same sentence, no other key
in between, not followed by Backspace) we record the inter-key interval (IKI,
press-to-press). IKIs are divided by the participant's median IKI and multiplied
by the overall median, so fast and slow typists count equally. Only aggregates
per key pair are saved (count, mean, median).
"""
from __future__ import annotations

import csv
import io
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "keystroke_pairs.csv"

# JavaScript keyCode -> position index in layout.POSITIONS (top 12, home 12, bottom 10)
_TOP = [81, 87, 69, 82, 84, 89, 85, 73, 79, 80, 219, 221]          # Q..P [ ]
_HOME = [65, 83, 68, 70, 71, 72, 74, 75, 76, 186, 222, None]        # A..L ; '  (ISO key: ambiguous, dropped)
_BOT = [90, 88, 67, 86, 66, 78, 77, 188, 190, 191]                  # Z..M , . /
KEYCODE_POS = {}
for off, row in ((0, _TOP), (12, _HOME), (24, _BOT)):
    for i, kc in enumerate(row):
        if kc is not None:
            KEYCODE_POS[kc] = off + i
KEYCODE_POS[59] = KEYCODE_POS[186]  # Firefox reports ';' as 59
BACKSPACE = 8


def eligible(z: zipfile.ZipFile, n_max: int) -> list[str]:
    meta = z.read("Keystrokes/files/metadata_participants.txt").decode("utf-8", "replace")
    ids = []
    for row in csv.DictReader(io.StringIO(meta), delimiter="\t"):
        if (row.get("LAYOUT", "").lower() == "qwerty" and row.get("FINGERS") == "9-10"
                and row.get("KEYBOARD_TYPE", "").lower() in ("full", "laptop")):
            ids.append(row["PARTICIPANT_ID"])
    names = set(z.namelist())
    files = [f"Keystrokes/files/{i}_keystrokes.txt" for i in ids]
    return [f for f in files if f in names][:n_max]


def participant_pairs(text: str, lo=30.0, hi=1500.0):
    # Fields are tab separated; sentences may contain odd characters, so the
    # numeric fields are read from the end: ... PRESS RELEASE LETTER KEYCODE.
    by_sec = defaultdict(list)
    for line in text.splitlines()[1:]:
        r = line.split("\t")
        if len(r) < 9:
            continue
        try:
            by_sec[r[1]].append((float(r[-4]), int(r[-1])))
        except ValueError:
            continue
    out = []
    for ev in by_sec.values():
        ev.sort()
        for a, b, c in zip(ev, ev[1:], ev[2:] + [(0.0, -1)]):
            if a[1] in KEYCODE_POS and b[1] in KEYCODE_POS and c[1] != BACKSPACE:
                dt = b[0] - a[0]
                if lo <= dt <= hi:
                    out.append((KEYCODE_POS[a[1]], KEYCODE_POS[b[1]], dt))
    return out


def main(zip_path: str, n_max: int = 3000):
    z = zipfile.ZipFile(zip_path)
    files = eligible(z, n_max)
    print(f"{len(files)} eligible participants")
    per = []
    for i, f in enumerate(files):
        pr = participant_pairs(z.read(f).decode("utf-8", "replace"))
        if len(pr) >= 100:
            per.append(pr)
        if (i + 1) % 500 == 0:
            print(f"  read {i + 1}/{len(files)}")
    med_all = float(np.median([np.median([p[2] for p in pr]) for pr in per]))
    cells = defaultdict(list)
    for pr in per:
        m = np.median([p[2] for p in pr])
        for k, l, dt in pr:
            cells[(k, l)].append(dt / m * med_all)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "l", "n", "mean_ms", "median_ms"])
        for (k, l), v in sorted(cells.items()):
            w.writerow([k, l, len(v), f"{np.mean(v):.2f}", f"{np.median(v):.2f}"])
    n_pairs = sum(len(v) for v in cells.values())
    print(f"{len(per)} participants, {n_pairs} key pairs, {len(cells)} distinct, median IKI {med_all:.1f} ms -> {OUT}")
    (ROOT / "data" / "keystroke_pairs_meta.txt").write_text(
        f"participants={len(per)}\npairs={n_pairs}\ndistinct_pairs={len(cells)}\nmedian_iki_ms={med_all:.2f}\n",
        encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
