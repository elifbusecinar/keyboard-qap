"""Lower bounds on the keyboard QAP (run after experiments.py):
Gilmore-Lawler, eigenvalue projection bound and dual ascent (Hahn-Grant style).

    python src/bounds.py   -> results/bounds.json, figures/bounds.pdf
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis import qaplib_instance  # noqa: E402
from corpus import ngram_counts  # noqa: E402
from experiments import split_corpus  # noqa: E402
from layout import Weights, build_qap  # noqa: E402
from solvers import dual_ascent_bound, gilmore_lawler_bound, projection_bound  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "savefig.bbox": "tight", "savefig.dpi": 300})
DA_ITERS = 1000
NUG20_ITERS = 200


def main():
    R = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    best = min(m["train"] for m in R["methods"])
    _, train, _ = split_corpus()
    u, B = ngram_counts(train)
    q = build_qap(u, B, Weights())
    out = {"best_known": best, "glb": gilmore_lawler_bound(q), "pb": projection_bound(q)}
    t0 = time.perf_counter()
    da, trace = dual_ascent_bound(q, iters=DA_ITERS, record=True)
    out.update({"da": da, "da_iters": DA_ITERS, "da_time_s": time.perf_counter() - t0, "da_trace": trace})
    print({k: v for k, v in out.items() if k != "da_trace"})

    # check of the bound code against published values on nug20 (BKS 2570; GLB 2057, PB 2196)
    qn, bks = qaplib_instance("nug20")
    dn = dual_ascent_bound(qn, iters=NUG20_ITERS)
    out["nug20"] = {"bks": bks, "glb": gilmore_lawler_bound(qn), "pb": projection_bound(qn),
                    "da": dn, "da_iters": NUG20_ITERS}
    print(out["nug20"])
    (RES / "bounds.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    plot(out)


def plot(out):
    best, tr = out["best_known"], np.array(out["da_trace"])
    fig, ax = plt.subplots(figsize=(3.5, 1.7))
    ax.plot(np.arange(1, len(tr) + 1), tr, color="#4c72b0", lw=1.2, label="dual ascent bound")
    ax.axhline(best, color="#55a868", ls="--", lw=0.9, label="best layout found")
    ax.axhline(out["glb"], color="#999999", ls=":", lw=0.9, label="Gilmore–Lawler bound")
    ax.set_xscale("log")
    ax.set_xlabel("dual ascent iteration")
    ax.set_ylabel("effort / keystroke")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax.grid(lw=0.3, alpha=0.5)
    fig.savefig(FIG / "bounds.pdf"); fig.savefig(FIG / "bounds.png"); plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--figure-only" in sys.argv:
        plot(json.loads((RES / "bounds.json").read_text(encoding="utf-8")))
    else:
        main()
