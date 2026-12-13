"""Graphical abstract: corpus -> QAP model -> solver -> layout + result.

    python src/graphical_abstract.py   (needs results/results.json)
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from corpus import ALPHABET, tr_upper  # noqa: E402
from layout import POSITIONS, ROW_STAGGER, layout_to_perm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
# numbers of the extensions are taken from the paper's macros so both always agree (run make_tables.py first)
NUM = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}",
                      (ROOT / "paper" / "generated" / "numbers.tex").read_text(encoding="utf-8")))

plt.rcParams.update({"font.family": "serif", "font.size": 11, "mathtext.fontset": "dejavuserif"})
fig = plt.figure(figsize=(13, 5.2))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 13); ax.set_ylim(0, 5.2); ax.axis("off")


def box(x, y, w, h, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=color, ec="#444444", lw=1))


def arrow(x0, x1, y=2.6):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=22, lw=2, color="#444444"))


ax.text(6.5, 4.85, "Optimizing a Turkish keyboard layout as a Quadratic Assignment Problem",
        ha="center", fontsize=16, fontweight="bold")

# 1. data
box(0.2, 0.5, 3.0, 3.9, "#eef3fb")
ax.text(1.7, 4.1, "1  Data", ha="center", fontweight="bold", fontsize=13)
c = R["corpus"]
ax.text(1.7, 3.65, f"{c['articles']} Turkish Wikipedia articles", ha="center", fontsize=10)
ax.text(1.7, 3.35, f"{(c['train_symbols'] + c['test_symbols']) / 1e6:.1f} M letters, 50/50 train/test",
        ha="center", fontsize=10)
top = sorted(c["freq"].items(), key=lambda kv: -kv[1])[:10]
for i, (s, f) in enumerate(top):
    y = 3.0 - i * 0.225
    ax.add_patch(plt.Rectangle((1.0, y - 0.08), 1.6 * f / top[0][1], 0.17, color="#4c72b0"))
    ax.text(0.85, y, s, ha="right", va="center", fontsize=10, fontweight="bold")
    ax.text(1.05 + 1.6 * f / top[0][1], y, f"{100 * f:.1f}%", va="center", fontsize=8)
ax.text(1.7, 0.62, "+ 34x34 bigram counts", ha="center", fontsize=10, style="italic")
arrow(3.3, 3.8)

# 2. model
box(3.9, 0.5, 3.5, 3.9, "#fdf1e6")
ax.text(5.65, 4.1, "2  Model (QAP)", ha="center", fontweight="bold", fontsize=13)
ax.text(5.65, 3.4, r"$\min_{\pi\in S_{34}}\;\sum_i u_i\,c_{\pi(i)}$", ha="center", fontsize=14)
ax.text(5.65, 2.85, r"$+\sum_{i,j} b_{ij}\,d_{\pi(i)\pi(j)}$", ha="center", fontsize=14)
ax.text(5.65, 2.2, "c: finger travel + finger strength", ha="center", fontsize=9.5)
ax.text(5.65, 1.9, "d: same-finger, same-hand,", ha="center", fontsize=9.5)
ax.text(5.65, 1.62, "row-jump transitions", ha="center", fontsize=9.5)
ax.text(5.65, 1.1, "NP-hard, 34! ≈ 3·10³⁸ layouts", ha="center", fontsize=10, color="#a0461b")
ax.text(5.65, 0.75, "Gilmore–Lawler bound, exact MILP up to n = " + NUM["milpMaxSolved"], ha="center", fontsize=9.5)
arrow(7.5, 8.0)

# 3. result
box(8.1, 0.5, 4.7, 3.9, "#eef7ee")
ax.text(10.45, 4.1, "3  Solve and check", ha="center", fontweight="bold", fontsize=13)
p = layout_to_perm(tuple(R["best_layout"]))
inv = [0] * 34
for s_, k in enumerate(p):
    inv[k] = s_
sc, x0, y0 = 0.345, 8.32, 3.55
for k, (r, col) in enumerate(POSITIONS):
    x, y = x0 + (col + ROW_STAGGER[r]) * sc, y0 - r * sc
    home = r == 1 and col in (0, 1, 2, 3, 6, 7, 8, 9)
    ax.add_patch(plt.Rectangle((x, y), sc * 0.92, sc * 0.92, fc="#ffd9a8" if home else "white", ec="#333333", lw=0.8))
    sym = ALPHABET[inv[k]]
    ax.text(x + sc * 0.46, y + sc * 0.46, tr_upper(sym) if sym not in ".," else sym, ha="center", va="center",
            fontsize=9, fontweight="bold")
ax.add_patch(plt.Rectangle((8.35, 2.45), 0.2, 0.2, fc="#ffd9a8", ec="#333333", lw=0.8))
ax.text(8.62, 2.55, "home keys (resting fingers)", va="center", fontsize=9)
cost = {m["method"]: m["test"] for m in R["methods"]}
best = cost[R["best_method"]]
F, Q = cost["Turkish-F"], cost["Turkish-Q"]
mt = R["metrics_test"]
lines = [f"effort / keystroke (test):  Q {Q:.3f}   F {F:.3f}   opt {best:.3f}",
         f"−{100 * (Q - best) / Q:.0f}% vs Turkish-Q,  −{100 * (F - best) / F:.0f}% vs Turkish-F",
         f"same-finger bigrams: {100 * mt['Turkish-F']['same_finger_bigrams']:.1f}% (F) → "
         f"{100 * mt['Optimized']['same_finger_bigrams']:.1f}%",
         f"moving only 10 keys of Turkish-F gives {NUM['famFTen']}% of the gain",
         f"measured typing (136M Keystrokes): ~{NUM['tySaveFpct']}% faster than F",
         f"same time: tabu search ≈ restarts > SA (p < 0.001)",
         f"tabu search on QAPLIB: best known on {NUM['qlHits']}/{NUM['qlN']} instances"]
for i, t in enumerate(lines):
    ax.text(10.45, 2.2 - i * 0.255, t, ha="center", fontsize=9.2, fontweight="bold" if i == 1 else None)

fig.savefig(ROOT / "graphical_abstract.png", dpi=200)
fig.savefig(ROOT / "graphical_abstract.pdf")
print("saved graphical_abstract.png/.pdf")
