"""Extension experiments (run after experiments.py):

  1. familiarity: effort vs. number of symbols moved away from Turkish-F / -Q
     (penalty lambda per moved symbol, still a QAP) -> Pareto curve
  2. exact MILP (Kaufman-Broeckx linearization, HiGHS) on growing sub-instances
  3. robustness: 20 random train/test splits + article bootstrap of the test gain

    python src/extensions.py   -> results/extensions.json, figures/pareto.pdf, figures/milp.pdf
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402
from scipy.sparse import lil_matrix  # noqa: E402

from corpus import load_corpus, ngram_counts  # noqa: E402
from layout import LAYOUTS, QAP, Weights, build_qap, layout_to_perm, perm_to_rows  # noqa: E402
from solvers import brute_force, robust_tabu_search  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "savefig.bbox": "tight", "savefig.dpi": 300})
TS_ITERS = 20_000


def split(arts, seed):
    idx = np.random.default_rng(seed).permutation(len(arts))
    h = len(arts) // 2
    return [arts[i]["text"] for i in idx[:h]], [arts[i]["text"] for i in idx[h:]]


def best_rots(q, seeds=3, iters=TS_ITERS, p0=None):
    runs = [robust_tabu_search(q, iters=iters, seed=s, p0=p0) for s in range(seeds)]
    return min(runs, key=lambda r: r["cost"])


# ------------------------------------------------------------------ 1. familiarity
def familiarity(q, q_te):
    out = {}
    lams = [0.0, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2]
    for base in ("Turkish-F", "Turkish-Q"):
        pb = layout_to_perm(LAYOUTS[base])
        stay = np.zeros((q.n, q.n)); stay[np.arange(q.n), pb] = 1.0
        pts = []
        for lam in lams:
            qq = QAP(C=q.C + lam * (1.0 - stay), G=q.G, D=q.D)
            r = best_rots(qq, p0=pb.copy())
            moved = int((r["p"] != pb).sum())
            pts.append({"lambda": lam, "moved": moved, "train": q.cost(r["p"]), "test": q_te.cost(r["p"]),
                        "layout": perm_to_rows(r["p"])})
            print(f"  {base} lambda={lam}: moved {moved}, test {pts[-1]['test']:.4f}")
        out[base] = {"base_test": q_te.cost(pb), "points": pts}
    return out


# ------------------------------------------------------------------ 2. exact MILP
def kaufman_broeckx(q: QAP, time_limit: float, relax: bool = False):
    """min sum a_ik x_ik + sum w_ik  s.t. assignment,
    M_ik x_ik + sum_jl q_ijkl x_jl - w_ik <= M_ik,  w >= 0,  q_ijkl = G_ij D_kl / 2."""
    n = q.n
    nx = n * n
    c = np.concatenate([q.C.ravel(), np.ones(nx)])
    A = lil_matrix((2 * n + nx, 2 * nx))
    lb, ub = [], []
    for i in range(n):  # each symbol on one key
        A[i, [i * n + k for k in range(n)]] = 1; lb.append(1); ub.append(1)
    for k in range(n):  # each key one symbol
        A[n + k, [i * n + k for i in range(n)]] = 1; lb.append(1); ub.append(1)
    Q4 = 0.5 * np.einsum("ij,kl->ikjl", q.G, q.D)  # Q4[i,k,j,l]
    for i in range(n):
        for k in range(n):
            row = 2 * n + i * n + k
            coef = Q4[i, k].ravel().copy()
            M = coef.sum()
            coef[i * n + k] += M
            A[row, :nx] = coef
            A[row, nx + i * n + k] = -1
            lb.append(-np.inf); ub.append(M)
    integrality = np.concatenate([np.zeros(nx) if relax else np.ones(nx), np.zeros(nx)])
    bounds = Bounds(np.zeros(2 * nx), np.concatenate([np.ones(nx), np.full(nx, np.inf)]))
    t = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lb, ub), integrality=integrality, bounds=bounds,
               options={"time_limit": time_limit, "disp": False})
    el = time.perf_counter() - t
    return {"status": int(res.status), "obj": float(res.fun) if res.fun is not None else None,
            "bound": float(getattr(res, "mip_dual_bound", np.nan) or np.nan) if not relax else None,
            "gap": float(getattr(res, "mip_gap", np.nan) or np.nan) if not relax else None,
            "time": el}


def milp_scaling(q, sizes=(6, 8, 10, 12, 14, 16, 18, 20, 34), time_limit=300.0):
    rng = np.random.default_rng(7)
    rows = []
    for n in sizes:
        syms = np.sort(rng.choice(q.n, n, replace=False))
        locs = np.sort(rng.choice(q.n, n, replace=False))
        qs = QAP(C=q.C[np.ix_(syms, locs)], G=q.G[np.ix_(syms, syms)], D=q.D[np.ix_(locs, locs)])
        ex = kaufman_broeckx(qs, time_limit)
        lp = kaufman_broeckx(qs, time_limit, relax=True)
        t = time.perf_counter(); ts = robust_tabu_search(qs, iters=max(200, 20 * n * n), seed=0)
        ts_time = time.perf_counter() - t
        bf = brute_force(qs)[1] if n <= 9 else None
        rows.append({"n": n, "milp": ex, "lp_bound": lp["obj"], "rots": ts["cost"], "rots_time": ts_time,
                     "brute_force": bf})
        print(f"  n={n}: MILP {ex['time']:.1f}s status {ex['status']} obj {ex['obj']} | LP {lp['obj']:.4f} | "
              f"RoTS {ts['cost']:.4f} in {ts_time:.2f}s | BF {bf}")
    return rows


# ------------------------------------------------------------------ 3. robustness
def robustness(arts, n_splits=20):
    pf, pq = layout_to_perm(LAYOUTS["Turkish-F"]), layout_to_perm(LAYOUTS["Turkish-Q"])
    rows = []
    for s in range(n_splits):
        tr, te = split(arts, 100 + s)
        q, q_te = build_qap(*ngram_counts(tr)), build_qap(*ngram_counts(te))
        r = best_rots(q)
        rows.append({"seed": 100 + s, "test_opt": q_te.cost(r["p"]), "test_F": q_te.cost(pf), "test_Q": q_te.cost(pq),
                     "train_opt": r["cost"]})
    impF = np.array([100 * (x["test_F"] - x["test_opt"]) / x["test_F"] for x in rows])
    impQ = np.array([100 * (x["test_Q"] - x["test_opt"]) / x["test_Q"] for x in rows])
    gen = np.array([100 * (x["test_opt"] - x["train_opt"]) / x["train_opt"] for x in rows])
    return rows, {"impF_mean": impF.mean(), "impF_std": impF.std(), "impF_min": impF.min(),
                  "impQ_mean": impQ.mean(), "impQ_std": impQ.std(), "impQ_min": impQ.min(),
                  "gen_gap_mean": gen.mean(), "gen_gap_max": gen.max()}


def bootstrap(arts, p_opt, B=2000):
    """Resample test articles with replacement; CI of the relative gain over F and Q."""
    _, te_idx = None, np.random.default_rng(0).permutation(len(arts))[len(arts) // 2:]
    w = Weights()
    q1 = build_qap(np.ones(34), np.zeros((34, 34)), w)  # just for c and D
    c_key = q1.C[0] * q1.total  # = key costs c_k
    D = q1.D
    layouts = {"opt": p_opt, "F": layout_to_perm(LAYOUTS["Turkish-F"]), "Q": layout_to_perm(LAYOUTS["Turkish-Q"])}
    num = {k: [] for k in layouts}
    den = []
    for i in te_idx:
        u, Bm = ngram_counts([arts[i]["text"]])
        den.append(u.sum())
        for k, p in layouts.items():
            num[k].append(float(u @ c_key[p] + np.sum(Bm * D[np.ix_(p, p)])))
    den = np.array(den); num = {k: np.array(v) for k, v in num.items()}
    rng = np.random.default_rng(1)
    gF, gQ = [], []
    for _ in range(B):
        s = rng.integers(0, len(den), len(den))
        e = {k: num[k][s].sum() / den[s].sum() for k in layouts}
        gF.append(100 * (e["F"] - e["opt"]) / e["F"]); gQ.append(100 * (e["Q"] - e["opt"]) / e["Q"])
    return {"impF_ci": [float(np.percentile(gF, 2.5)), float(np.percentile(gF, 97.5))],
            "impQ_ci": [float(np.percentile(gQ, 2.5)), float(np.percentile(gQ, 97.5))]}


def main():
    arts = load_corpus()
    tr, te = split(arts, 0)
    q, q_te = build_qap(*ngram_counts(tr)), build_qap(*ngram_counts(te))
    main_res = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    p_opt = layout_to_perm(tuple(main_res["best_layout"]))
    out = {}
    print("1. familiarity"); out["familiarity"] = familiarity(q, q_te)
    print("2. MILP"); out["milp"] = milp_scaling(q)
    print("3. robustness"); rows, summ = robustness(arts)
    out["robustness"] = {"splits": rows, "summary": summ, "bootstrap": bootstrap(arts, p_opt)}
    print(summ, out["robustness"]["bootstrap"])

    # Pareto figure
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    for base, col in (("Turkish-F", "#4c72b0"), ("Turkish-Q", "#8c8c8c")):
        d = out["familiarity"][base]
        pts = sorted({(p["moved"], p["test"]) for p in d["points"]})
        front, best = [], np.inf  # keep the non-dominated points
        for m, e in pts:
            if e < best - 1e-9:
                front.append((m, e)); best = e
        ax.plot([0] + [m for m, _ in front], [d["base_test"]] + [e for _, e in front], "o-", ms=3, lw=1,
                color=col, label=f"starting from {base}")
    ax.axhline(q_te.cost(p_opt), color="#dd8452", ls="--", lw=0.8, label="unconstrained optimum")
    ax.set_xlabel("symbols moved from the original layout"); ax.set_ylabel("effort / keystroke (test)")
    ax.grid(alpha=0.25, lw=0.4); ax.legend(frameon=False, fontsize=6.5)
    fig.savefig(FIG / "pareto.pdf"); fig.savefig(FIG / "pareto.png"); plt.close(fig)

    # MILP figure
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    m = out["milp"]
    ax.semilogy([r["n"] for r in m], [r["milp"]["time"] for r in m], "s-", ms=3, lw=1, color="#c44e52",
                label="MILP (Kaufman–Broeckx, HiGHS)")
    ax.semilogy([r["n"] for r in m], [r["rots_time"] for r in m], "o-", ms=3, lw=1, color="#55a868", label="RoTS")
    for r in m:
        if r["milp"]["status"] != 0:
            ax.annotate("time limit", (r["n"], r["milp"]["time"]), fontsize=6, xytext=(-30, 6),
                        textcoords="offset points")
    ax.set_xlabel("instance size n"); ax.set_ylabel("time [s]"); ax.grid(alpha=0.25, lw=0.4, which="both")
    ax.legend(frameon=False, fontsize=6.5)
    fig.savefig(FIG / "milp.pdf"); fig.savefig(FIG / "milp.png"); plt.close(fig)

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.generic):
            return o.item()
        return o
    (RES / "extensions.json").write_text(json.dumps(clean(out), indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved results/extensions.json")


if __name__ == "__main__":
    main()
