"""Algorithm analysis (run after experiments.py):

  1. equal-time comparison: SA, RoTS and multi-start LS with the same wall-clock
     budget, 30 runs each, Mann-Whitney U tests on the final costs
  2. fitness-distance analysis of 2-exchange local optima (landscape structure)
  3. validation of our RoTS on symmetric QAPLIB instances against the best known
     solutions (instances are downloaded once into data/qaplib/, not committed)

    python src/analysis.py   -> results/analysis.json, figures/analysis.pdf
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu, pearsonr  # noqa: E402

from corpus import ngram_counts  # noqa: E402
from experiments import split_corpus  # noqa: E402
from layout import QAP, Weights, build_qap, layout_to_perm  # noqa: E402
from solvers import local_search, robust_tabu_search, simulated_annealing  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, QDIR = ROOT / "results", ROOT / "figures", ROOT / "data" / "qaplib"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "savefig.bbox": "tight", "savefig.dpi": 300})

RUNS = 30
TS_ITERS = 20_000          # ~1.3 s on our machine
SA_ITERS = 250_000         # chosen so that SA gets the same time as RoTS
LS_STARTS = 1_000          # multi-start LS with the same time
QAPLIB = ["chr25a", "had20", "nug20", "nug30", "kra30a", "tai30a", "tai30b", "tho30", "ste36a"]
QAPLIB_URL = "https://coral.ise.lehigh.edu/wp-content/uploads/2014/07/"
QAPLIB_RUNS, QAPLIB_ITERS = 10, 50_000


# --------------------------------------------------------------------------- QAPLIB
def qaplib_instance(name: str) -> tuple[QAP, int]:
    """Read QAPLIB instance `name` (min sum_ij a_ij b_p(i)p(j)) into our QAP form."""
    QDIR.mkdir(parents=True, exist_ok=True)
    for ext, sub in (("dat", "data.d"), ("sln", "soln.d")):
        f = QDIR / f"{name}.{ext}"
        if not f.exists():
            urllib.request.urlretrieve(f"{QAPLIB_URL}{sub}/{name}.{ext}", f)
    nums = np.array((QDIR / f"{name}.dat").read_text().split(), dtype=float)
    n = int(nums[0])
    A = nums[1:1 + n * n].reshape(n, n)
    B = nums[1 + n * n:1 + 2 * n * n].reshape(n, n)
    bks = int((QDIR / f"{name}.sln").read_text().split()[1])
    if not np.allclose(B, B.T):
        A, B = B, A          # the trace of A X B X^T is unchanged when A, B swap roles with X^T
        assert np.allclose(B, B.T), f"{name}: neither matrix is symmetric"
        transpose = True
    else:
        transpose = False
    # sum_ij a_ij b_p(i)p(j) with B symmetric = 1/2 sum_ij (a_ij + a_ji) b_p(i)p(j)
    G = A + A.T
    C = np.outer(np.diag(A), np.diag(B))      # diagonal terms are linear
    np.fill_diagonal(G, 0.0)
    D = B.copy()
    np.fill_diagonal(D, 0.0)
    del transpose
    return QAP(C=C, G=G, D=D), bks


def timed_multistart(q: QAP, seconds: float, seed: int) -> float:
    """Multi-start 2-exchange local search from random permutations for a fixed time."""
    rng = np.random.default_rng(seed)
    t0, best = time.perf_counter(), np.inf
    while time.perf_counter() - t0 < seconds:
        best = min(best, local_search(q, rng.permutation(q.n))[1])
    return best


def qaplib_validation() -> list[dict]:
    """RoTS on QAPLIB, and multi-start LS with the same time per run as a control."""
    rows = []
    for name in QAPLIB:
        q, bks = qaplib_instance(name)
        row = {"instance": name, "n": q.n, "bks": bks}
        costs, times = [], []
        for s in range(QAPLIB_RUNS):
            r = robust_tabu_search(q, iters=QAPLIB_ITERS, seed=s, record_every=10**9)
            costs.append(round(r["cost"])); times.append(r["time"])
        ls = [round(timed_multistart(q, t, 500 + s)) for s, t in enumerate(times)]
        for tag, cs in (("", costs), ("ls_", ls)):
            gaps = [100 * (c - bks) / bks for c in cs]
            row.update({f"{tag}best": min(cs), f"{tag}mean_gap_pct": float(np.mean(gaps)),
                        f"{tag}best_gap_pct": float(min(gaps)), f"{tag}hits": int(sum(c == bks for c in cs))})
        row["time_s"] = float(np.mean(times))
        rows.append(row)
        print(row)
    return rows


def draw_figure(res, dist, cost, r_fdc):
    """(a) equal-time distributions, (b) fitness-distance plot of local optima."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw={"width_ratios": [1, 1.25]})
    names = ["RoTS", "SA", "MS-LS"]
    cols = ["#55a868", "#dd8452", "#4c72b0"]
    rng = np.random.default_rng(0)
    for i, (k, c) in enumerate(zip(names, cols)):
        y = np.array(res[k])
        a1.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=6, color=c, alpha=0.75, lw=0)
        a1.plot([i - 0.28, i + 0.28], [y.mean()] * 2, color="black", lw=0.8)
    a1.set_xticks(range(3)); a1.set_xticklabels(names)
    a1.set_ylabel("final effort (train)")
    a1.set_title(f"(a) same time, {RUNS} runs", fontsize=8)
    a1.grid(axis="y", lw=0.3, alpha=0.5)
    a2.scatter(dist, cost, s=3, color="#4c72b0", alpha=0.4, lw=0)
    a2.set_xlabel("symbols placed differently")
    a2.set_ylabel("effort")
    a2.set_title(f"(b) local optima, r = {r_fdc:.2f}", fontsize=8)
    a2.grid(lw=0.3, alpha=0.5)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG / "analysis.pdf"); fig.savefig(FIG / "analysis.png"); plt.close(fig)


def plot_figure():
    """Redraw the figure from analysis.json; the local optima are recomputed (same seeds)."""
    A = json.loads((RES / "analysis.json").read_text(encoding="utf-8"))
    _, train, _ = split_corpus()
    u, B = ngram_counts(train)
    q = build_qap(u, B, Weights())
    rng = np.random.default_rng(1000)
    optima = [local_search(q, rng.permutation(q.n)) for _ in range(LS_STARTS)]
    best_p = robust_tabu_search(q, iters=TS_ITERS, seed=0, record_every=10**9)["p"]
    dist = np.array([int(np.sum(p != best_p)) for p, _ in optima])
    cost = np.array([c for _, c in optima])
    assert abs(pearsonr(dist, cost)[0] - A["landscape"]["fdc"]) < 1e-9
    draw_figure(A["equal_time"]["costs"], dist, cost, A["landscape"]["fdc"])


# --------------------------------------------------------------------------- main
def main():
    _, train, _ = split_corpus()
    u, B = ngram_counts(train)
    q = build_qap(u, B, Weights())
    out: dict = {"budgets": {"runs": RUNS, "ts_iters": TS_ITERS, "sa_iters": SA_ITERS, "ls_starts": LS_STARTS,
                             "qaplib_runs": QAPLIB_RUNS, "qaplib_iters": QAPLIB_ITERS}}

    # ---- 1. equal-time comparison ---------------------------------------------------
    res = {"RoTS": [], "SA": [], "MS-LS": []}
    tim = {k: [] for k in res}
    optima = []                                 # local optima of the first MS-LS run, for part 2
    for s in range(RUNS):
        seed = 1000 + s
        r = robust_tabu_search(q, iters=TS_ITERS, seed=seed, record_every=10**9)
        res["RoTS"].append(r["cost"]); tim["RoTS"].append(r["time"])
        r = simulated_annealing(q, iters=SA_ITERS, seed=seed, record_every=10**9)
        res["SA"].append(r["cost"]); tim["SA"].append(r["time"])
        rng = np.random.default_rng(seed)
        t0, best = time.perf_counter(), np.inf
        for _ in range(LS_STARTS):
            p, c = local_search(q, rng.permutation(q.n))
            best = min(best, c)
            if s == 0:
                optima.append((p, c))
        res["MS-LS"].append(best); tim["MS-LS"].append(time.perf_counter() - t0)
        print(s, {k: round(v[-1], 5) for k, v in res.items()})
    best_known = min(min(v) for v in res.values())
    eq = {}
    for k, v in res.items():
        a = np.array(v)
        eq[k] = {"mean": float(a.mean()), "std": float(a.std()), "worst": float(a.max()),
                 "hits": int(np.sum(a < best_known + 1e-9)), "time_s": float(np.mean(tim[k]))}
    tests = {}
    for a, b in (("RoTS", "SA"), ("RoTS", "MS-LS"), ("SA", "MS-LS")):
        tests[f"{a}<{b}"] = float(mannwhitneyu(res[a], res[b], alternative="less").pvalue)
    out["equal_time"] = {"best_known": best_known, "methods": eq, "p_values": tests, "costs": res}

    # ---- 2. fitness-distance analysis -------------------------------------------------
    best_p = robust_tabu_search(q, iters=TS_ITERS, seed=0, record_every=10**9)["p"]
    dist = np.array([int(np.sum(p != best_p)) for p, _ in optima])
    cost = np.array([c for _, c in optima])
    r_fdc, p_fdc = pearsonr(dist, cost)
    distinct = len({tuple(p) for p, _ in optima})
    near = int(np.sum(cost <= cost.min() * 1.01))
    out["landscape"] = {"local_optima": len(optima), "distinct": distinct, "fdc": float(r_fdc),
                        "fdc_p": float(p_fdc), "mean_dist": float(dist.mean()),
                        "mean_dist_top10pct": float(dist[cost <= np.quantile(cost, 0.1)].mean()),
                        "hits_best": int(np.sum(dist == 0)), "within_1pct": near}
    print(out["landscape"])

    # ---- 3. QAPLIB ---------------------------------------------------------------------
    out["qaplib"] = qaplib_validation()

    (RES / "analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    draw_figure(res, dist, cost, r_fdc)
    print("saved analysis.json and analysis.pdf")


if __name__ == "__main__":
    import sys
    if "--figure-only" in sys.argv:
        plot_figure()
    elif "--qaplib-only" in sys.argv:       # recompute part 3 only and keep the rest of analysis.json
        A = json.loads((RES / "analysis.json").read_text(encoding="utf-8"))
        A["qaplib"] = qaplib_validation()
        (RES / "analysis.json").write_text(json.dumps(A, indent=1), encoding="utf-8")
    else:
        main()
