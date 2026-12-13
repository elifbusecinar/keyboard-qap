"""Fit the effort-model weights to measured inter-key intervals (IKI).

Data: data/keystroke_pairs.csv, made by src/keystrokes136m.py from the 136M
Keystrokes dataset (3000 QWERTY touch typists). One row per key pair k -> l on
the 34 letter keys, with the number of observations and the median IKI.

We regress the median IKI of each key pair (weighted by its count) on the
features of our effort model:
    travel(l), pinky(l), ring(l), same-finger*(1+dist), same-hand, same-hand*row-jump,
plus two controls that are not layout costs: a same-key repeat indicator and
log(count) - frequent pairs are practised more and are typed faster.
The coefficients are the model weights in milliseconds, so the QAP objective
becomes "predicted milliseconds per keystroke". We then re-optimize.

    python src/typing_model.py  -> results/typing.json, figures/typing_fit.pdf
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from corpus import load_corpus, ngram_counts  # noqa: E402
from layout import (FINGER, HAND, HOME_XY, LAYOUTS, ROW, XY, Weights, build_qap,  # noqa: E402
                    layout_to_perm, metrics, perm_to_rows)
from solvers import robust_tabu_search  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.bbox": "tight", "savefig.dpi": 300})
FEATS = ["intercept", "travel", "pinky", "ring", "same_finger", "same_hand", "row_jump", "repeat", "log_count"]
MODEL = ["travel", "pinky", "ring", "same_finger", "same_hand", "row_jump"]
MIN_COUNT = 20


def features(k: int, l: int) -> list[float]:
    travel = np.linalg.norm(XY[l] - HOME_XY[FINGER[l]])
    sf = float(FINGER[k] == FINGER[l] and k != l)
    sh = float(HAND[k] == HAND[l] and FINGER[k] != FINGER[l])
    return [1.0, travel, float(FINGER[l] in (0, 7)), float(FINGER[l] in (1, 6)),
            sf * (1.0 + np.linalg.norm(XY[k] - XY[l])), sh, sh * abs(ROW[k] - ROW[l]), float(k == l)]


def load_cells():
    X, y, n = [], [], []
    with (ROOT / "data" / "keystroke_pairs.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            c = int(r["n"])
            if c < MIN_COUNT:
                continue
            k, l = int(r["k"]), int(r["l"])
            X.append(features(k, l) + [np.log(c)])
            y.append(float(r["median_ms"]))
            n.append(c)
    return np.array(X), np.array(y), np.array(n, dtype=float)


def wls(X, y, w):
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return beta


def wr2(y, yhat, w):
    m = np.average(y, weights=w)
    return 1.0 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - m) ** 2)


def cv_r2(X, y, w, cols, k=10, seed=0):
    idx = np.random.default_rng(seed).permutation(len(y))
    pred = np.empty_like(y)
    for f in np.array_split(idx, k):
        tr = np.setdiff1d(idx, f)
        pred[f] = X[np.ix_(f, cols)] @ wls(X[np.ix_(tr, cols)], y[tr], w[tr])
    return float(wr2(y, pred, w))


def main():
    X, y, w = load_cells()
    meta = dict(l.split("=") for l in (ROOT / "data" / "keystroke_pairs_meta.txt").read_text().split())
    beta = wls(X, y, w)
    yhat = X @ beta
    # hand-set default weights as one feature (same controls)
    d = Weights()
    eff_def = (d.travel * X[:, 1] + 1.0 * X[:, 2] + 0.5 * X[:, 3] + d.same_finger * X[:, 4]
               + d.same_hand * X[:, 5] + d.row_jump * X[:, 6])
    Xd = np.column_stack([np.ones(len(y)), eff_def, X[:, 7], X[:, 8]])
    all_cols = list(range(len(FEATS)))
    out = {"source": "136M Keystrokes (Dhakal et al., CHI 2018)", **{k: float(v) for k, v in meta.items()},
           "cells_used": int(len(y)), "pairs_used": int(w.sum()), "min_count": MIN_COUNT,
           "coef_ms": dict(zip(FEATS, map(float, beta))), "r2_in_sample": float(wr2(y, yhat, w)),
           "cv_r2_full": cv_r2(X, y, w, all_cols),
           "cv_r2_default_weights": cv_r2(Xd, y, w, [0, 1, 2, 3]),
           "cv_r2_controls_only": cv_r2(X, y, w, [0, 7, 8])}
    rng = np.random.default_rng(0)
    bs = np.array([wls(X[s], y[s], w[s]) for s in (rng.integers(0, len(y), len(y)) for _ in range(1000))])
    out["coef_ci95_ms"] = {f: [float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))]
                           for i, f in enumerate(FEATS)}
    b = {k: max(0.0, out["coef_ms"][k]) for k in MODEL}  # effort weights cannot be negative
    wf = Weights(travel=b["travel"], finger=(b["pinky"], b["ring"], 0, 0, 0, 0, b["ring"], b["pinky"]),
                 same_finger=b["same_finger"], same_hand=b["same_hand"], row_jump=b["row_jump"])
    out["fitted_weights_ms"] = b
    out["clipped_to_zero"] = [k for k in MODEL if out["coef_ms"][k] < 0]
    # ratio to travel, comparable to the default weights (travel = 1)
    out["fitted_relative"] = {k: (b[k] / b["travel"] if b["travel"] > 0 else None) for k in MODEL}
    print(json.dumps(out, indent=1))

    # re-optimize with the measured weights
    arts = load_corpus()
    idx = np.random.default_rng(0).permutation(len(arts)); h = len(arts) // 2
    u_tr, B_tr = ngram_counts([arts[i]["text"] for i in idx[:h]])
    u_te, B_te = ngram_counts([arts[i]["text"] for i in idx[h:]])
    q, q_te = build_qap(u_tr, B_tr, wf), build_qap(u_te, B_te, wf)
    q_te_def = build_qap(u_te, B_te, Weights())
    runs = [robust_tabu_search(q, iters=20_000, seed=s) for s in range(5)]
    p_fit = min(runs, key=lambda r: r["cost"])["p"]
    main_res = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    p_def = layout_to_perm(tuple(main_res["best_layout"]))
    lay = {"Turkish-Q": layout_to_perm(LAYOUTS["Turkish-Q"]), "Turkish-F": layout_to_perm(LAYOUTS["Turkish-F"]),
           "opt. default weights": p_def, "opt. fitted weights": p_fit}
    out["test_ms_per_keystroke"] = {k: q_te.cost(p) for k, p in lay.items()}  # layout-dependent part only
    out["test_default_effort"] = {k: q_te_def.cost(p) for k, p in lay.items()}
    out["sfb_test"] = {k: metrics(p, u_te, B_te)["same_finger_bigrams"] for k, p in lay.items()}
    out["fitted_layout"] = perm_to_rows(p_fit)
    out["moved_vs_default_opt"] = int((p_fit != p_def).sum())
    out["fit_hits"] = sum(abs(r["cost"] - q.cost(p_fit)) < 1e-9 for r in runs)
    print(json.dumps({k: out[k] for k in ("test_ms_per_keystroke", "test_default_effort", "fitted_layout",
                                          "moved_vs_default_opt")}, indent=1, ensure_ascii=False))

    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    ci = np.array([out["coef_ci95_ms"][n] for n in MODEL])
    est = np.array([out["coef_ms"][n] for n in MODEL])
    ax.bar(range(len(MODEL)), est, yerr=[est - ci[:, 0], ci[:, 1] - est], color="#4c72b0", capsize=2,
           error_kw={"lw": 0.7})
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(range(len(MODEL)), ["travel\n(per key)", "pinky", "ring", "same\nfinger",
                                      "same\nhand", "row\njump"], fontsize=6.5)
    ax.set_ylabel("effect on IKI [ms]"); ax.grid(axis="y", alpha=0.25, lw=0.4)
    fig.savefig(FIG / "typing_fit.pdf"); fig.savefig(FIG / "typing_fit.png"); plt.close(fig)
    (RES / "typing.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
