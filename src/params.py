"""Sensitivity of RoTS and SA to their own parameters (run after experiments.py).

One parameter is changed at a time from the defaults used in the paper; every
setting gets RUNS runs with new seeds.

    python src/params.py   -> results/params.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from corpus import ngram_counts
from experiments import split_corpus
from layout import Weights, build_qap
from solvers import robust_tabu_search, simulated_annealing

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RUNS = 10
TS_ITERS = 20_000
SA_ITERS = 250_000      # the equal-time budget of src/analysis.py


def run(name, value, fn, best):
    costs, times = [], []
    for s in range(RUNS):
        r = fn(2000 + s)
        costs.append(r["cost"]); times.append(r["time"])
    c = np.array(costs)
    row = {"method": name, "setting": value, "mean_gap_pct": float(100 * (c.mean() - best) / best),
           "worst_gap_pct": float(100 * (c.max() - best) / best),
           "hits": int(np.sum(c < best + 1e-9)), "time_s": float(np.mean(times))}
    print(row)
    return row


def main():
    R = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    best = min(m["train"] for m in R["methods"])
    _, train, _ = split_corpus()
    u, B = ngram_counts(train)
    q = build_qap(u, B, Weights())
    n = q.n
    rows = []
    for lo, hi in ((0.1, 0.2), (0.45, 0.55), (0.9, 1.1), (1.8, 2.2), (3.6, 4.4)):
        rows.append(run("RoTS", f"tenure [{lo}n, {hi}n]", lambda s, lo=lo, hi=hi: robust_tabu_search(
            q, iters=TS_ITERS, seed=s, record_every=10**9, tenure=(lo, hi)), best))
    for f in (0.5, 8):
        rows.append(run("RoTS", f"diversification after {f:g}n^2", lambda s, f=f: robust_tabu_search(
            q, iters=TS_ITERS, seed=s, record_every=10**9, aspiration=int(f * n * n)), best))
    for a0 in (0.1, 0.3, 0.5, 0.8):
        rows.append(run("SA", f"initial acceptance {a0:g}", lambda s, a0=a0: simulated_annealing(
            q, iters=SA_ITERS, seed=s, record_every=10**9, accept0=a0), best))
    for te in (1e-3, 1e-7):
        rows.append(run("SA", f"final temperature {te:g}", lambda s, te=te: simulated_annealing(
            q, iters=SA_ITERS, seed=s, record_every=10**9, t_end=te), best))
    for it in (62_500, 1_000_000):
        rows.append(run("SA", f"{it:,} iterations", lambda s, it=it: simulated_annealing(
            q, iters=it, seed=s, record_every=10**9), best))
    (RES / "params.json").write_text(json.dumps({"best_known": best, "runs": RUNS, "ts_iters": TS_ITERS,
                                                 "sa_iters": SA_ITERS, "rows": rows}, indent=1),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
