"""Runs every experiment of the paper and writes results/ and figures/.

    python src/experiments.py          # full run (a few minutes)
    python src/experiments.py --quick  # smaller budgets, for a smoke test
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from corpus import ALPHABET, fetch_corpus, ngram_counts, tr_upper  # noqa: E402
from layout import (FINGER_NAMES, LAYOUTS, POSITIONS, ROW_STAGGER, Weights,  # noqa: E402
                    build_qap, layout_to_perm, metrics, perm_to_rows)
from solvers import (brute_force, gilmore_lawler_bound, greedy, linear_assignment,  # noqa: E402
                     local_search, multistart_local_search, robust_tabu_search,
                     simulated_annealing)

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
QUICK = "--quick" in sys.argv
SA_ITERS = 40_000 if QUICK else 1_000_000
TS_ITERS = 500 if QUICK else 20_000
RUNS = 3 if QUICK else 10
LS_STARTS = 20 if QUICK else 1000

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "savefig.bbox": "tight", "savefig.dpi": 300})
COL = {"Turkish-Q": "#9e9e9e", "Turkish-F": "#4c72b0", "Optimized": "#dd8452"}


def split_corpus(seed=0):
    arts = fetch_corpus()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(arts))
    half = len(arts) // 2
    train = [arts[i]["text"] for i in idx[:half]]
    test = [arts[i]["text"] for i in idx[half:]]
    return arts, train, test


def summarize(costs):
    a = np.array(costs)
    return {"best": float(a.min()), "mean": float(a.mean()), "std": float(a.std()), "worst": float(a.max())}


# --------------------------------------------------------------------------- drawing
def draw_keyboard(ax, p, u, title):
    freq = u / u.sum()
    inv = np.empty(len(p), dtype=int); inv[p] = np.arange(len(p))
    cmap = plt.get_cmap("YlOrRd")
    vmax = freq.max()
    for k, (r, c) in enumerate(POSITIONS):
        sym = ALPHABET[inv[k]]
        x, y = c + ROW_STAGGER[r], -r
        f = freq[inv[k]]
        lvl = 0.08 + 0.85 * f / vmax
        ax.add_patch(plt.Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, facecolor=cmap(lvl),
                                   edgecolor="#333333", lw=0.5))
        if r == 1 and c in (0, 1, 2, 3, 6, 7, 8, 9):  # home key of a finger
            ax.plot([x + 0.3, x + 0.7], [y + 0.1, y + 0.1], color="#1f3b73", lw=1.0, solid_capstyle="butt")
        tc = "white" if lvl > 0.7 else "black"
        ax.text(x + 0.5, y + 0.64, tr_upper(sym) if sym not in ".," else sym, ha="center", va="center",
                fontsize=6.5, fontweight="bold", color=tc)
        ax.text(x + 0.5, y + 0.3, f"{100 * f:.1f}", ha="center", va="center", fontsize=3.8, color=tc)
    ax.set_xlim(-0.1, 12.4); ax.set_ylim(-2.1, 1.1); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=8.5, loc="left")


def plot_layouts(pq, pf, p_opt, u_tr, q_te):
    """Fig. 1: the three layouts side by side; titles give the effort on held-out text."""
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.45))
    fig.subplots_adjust(wspace=0.05)
    for ax, (n, p) in zip(axs, (("Turkish-Q", pq), ("Turkish-F", pf), ("Optimized (this work)", p_opt))):
        draw_keyboard(ax, p, u_tr, f"{n}: {q_te.cost(p):.3f}")
    fig.savefig(FIG / "layouts.pdf"); fig.savefig(FIG / "layouts.png"); plt.close(fig)


def layouts_figure_only():
    """Redraw Fig. 1 from results/results.json without rerunning the solvers."""
    import json
    R = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    _, train, test = split_corpus()
    u_tr, _ = ngram_counts(train)
    u_te, B_te = ngram_counts(test)
    q_te = build_qap(u_te, B_te, Weights())
    plot_layouts(layout_to_perm(LAYOUTS["Turkish-Q"]), layout_to_perm(LAYOUTS["Turkish-F"]),
                 layout_to_perm(R["best_layout"]), u_tr, q_te)


# --------------------------------------------------------------------------- main
def main():
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    out: dict = {"hardware": {"python": platform.python_version(), "machine": platform.machine(),
                              "processor": platform.processor(), "system": platform.platform()},
                 "budgets": {"sa_iters": SA_ITERS, "ts_iters": TS_ITERS, "runs": RUNS, "ls_starts": LS_STARTS}}

    arts, train, test = split_corpus()
    u_tr, B_tr = ngram_counts(train)
    u_te, B_te = ngram_counts(test)
    out["corpus"] = {"articles": len(arts), "train_articles": len(train), "test_articles": len(test),
                     "train_symbols": int(u_tr.sum()), "test_symbols": int(u_te.sum()),
                     "train_bigrams": int(B_tr.sum()), "test_bigrams": int(B_te.sum()),
                     "freq": {ALPHABET[i]: float(u_tr[i] / u_tr.sum()) for i in range(len(ALPHABET))}}
    print("corpus:", out["corpus"]["train_symbols"], "train symbols")

    w = Weights()
    q, q_te = build_qap(u_tr, B_tr, w), build_qap(u_te, B_te, w)

    # ---- baselines and methods -------------------------------------------------
    methods = {}
    for name, rows in LAYOUTS.items():
        p = layout_to_perm(rows)
        methods[name] = {"p": p, "cost": q.cost(p), "time": 0.0}
    t = time.perf_counter(); p = linear_assignment(q)
    methods["Hungarian (unigram only)"] = {"p": p, "cost": q.cost(p), "time": time.perf_counter() - t}
    t = time.perf_counter(); p = greedy(q)
    methods["Greedy"] = {"p": p, "cost": q.cost(p), "time": time.perf_counter() - t}
    t = time.perf_counter(); p, c = local_search(q, methods["Greedy"]["p"])
    methods["Greedy + 2-swap LS"] = {"p": p, "cost": c, "time": time.perf_counter() - t + methods["Greedy"]["time"]}
    ms = multistart_local_search(q, LS_STARTS, seed=1)
    methods[f"Multi-start LS ({LS_STARTS})"] = {"p": ms["p"], "cost": ms["cost"], "time": ms["time"],
                                                "runs": summarize(ms["all"])}
    print("LS done")

    sa_runs = [simulated_annealing(q, iters=SA_ITERS, seed=s) for s in range(RUNS)]
    ts_runs = [robust_tabu_search(q, iters=TS_ITERS, seed=s) for s in range(RUNS)]
    ts_nodiv = [robust_tabu_search(q, iters=TS_ITERS, seed=s, aspiration=10**12) for s in range(RUNS)]
    for label, runs in (("Simulated annealing", sa_runs), ("Robust tabu search", ts_runs),
                        ("RoTS w/o diversification", ts_nodiv)):
        b = min(runs, key=lambda r: r["cost"])
        methods[label] = {"p": b["p"], "cost": b["cost"], "time": float(np.mean([r["time"] for r in runs])),
                          "runs": summarize([r["cost"] for r in runs])}
    print("SA/TS done")

    best_name = min((k for k in methods if k not in LAYOUTS), key=lambda k: methods[k]["cost"])
    p_opt = methods[best_name]["p"]
    best_cost = methods[best_name]["cost"]
    glb = gilmore_lawler_bound(q)
    lin_only = float(q.C[np.arange(q.n), linear_assignment(q)].sum())  # optimum of the linear part alone

    table = []
    for name, m in methods.items():
        row = {"method": name, "train": m["cost"], "test": q_te.cost(m["p"]), "time": m["time"],
               "gap_best_pct": 100 * (m["cost"] - best_cost) / best_cost}
        if "runs" in m:
            row["runs"] = m["runs"]
        table.append(row)
    out["methods"] = table
    out["best_method"] = best_name
    out["best_layout"] = perm_to_rows(p_opt)
    out["bounds"] = {"gilmore_lawler": glb, "linear_part_only": lin_only, "best_known": best_cost,
                     "gap_to_glb_pct": 100 * (best_cost - glb) / best_cost}
    out["distinct_best_layouts_ts"] = len({tuple(r["p"]) for r in ts_runs if abs(r["cost"] - best_cost) < 1e-9})
    out["ts_hits_best"] = sum(abs(r["cost"] - best_cost) < 1e-9 for r in ts_runs)
    out["sa_hits_best"] = sum(abs(r["cost"] - best_cost) < 1e-9 for r in sa_runs)

    # ---- interpretable metrics -------------------------------------------------------
    pq, pf = layout_to_perm(LAYOUTS["Turkish-Q"]), layout_to_perm(LAYOUTS["Turkish-F"])
    out["metrics_test"] = {n: metrics(p, u_te, B_te) for n, p in
                           (("Turkish-Q", pq), ("Turkish-F", pf), ("Optimized", p_opt))}
    out["cost_breakdown_test"] = {}
    for n, p in (("Turkish-Q", pq), ("Turkish-F", pf), ("Optimized", p_opt)):
        lin = float(q_te.C[np.arange(q_te.n), p].sum())
        out["cost_breakdown_test"][n] = {"key": lin, "transition": q_te.cost(p) - lin, "total": q_te.cost(p)}

    # ---- exactness on small sub-instances ------------------------------------------------
    rng = np.random.default_rng(42)
    small = []
    for t_ in range(10):
        syms = np.sort(rng.choice(q.n, 9, replace=False))
        locs = np.sort(rng.choice(q.n, 9, replace=False))
        from layout import QAP
        qs = QAP(C=q.C[np.ix_(syms, locs)], G=q.G[np.ix_(syms, syms)], D=q.D[np.ix_(locs, locs)])
        _, opt = brute_force(qs)
        ts = robust_tabu_search(qs, iters=300, seed=t_)["cost"]
        sa = simulated_annealing(qs, iters=30000, seed=t_)["cost"]
        ls = multistart_local_search(qs, 5, seed=t_)["cost"]
        small.append({"opt": opt, "ts": ts, "sa": sa, "ls5": ls, "glb": gilmore_lawler_bound(qs)})
    out["small_exact"] = small
    print("small exact done")

    # ---- weight sensitivity: optimize under each model, evaluate under all ---------------
    settings = {
        "default": Weights(),
        "SFB-heavy": Weights(same_finger=6.0),
        "travel-heavy": Weights(travel=2.0, same_finger=1.5),
        "alternation-heavy": Weights(same_hand=1.0, row_jump=1.0),
    }
    qs_tr = {k: build_qap(u_tr, B_tr, v) for k, v in settings.items()}
    qs_te = {k: build_qap(u_te, B_te, v) for k, v in settings.items()}
    opt_layouts = {}
    for k, qq in qs_tr.items():
        rr = [robust_tabu_search(qq, iters=TS_ITERS, seed=s) for s in range(max(2, RUNS // 3))]
        opt_layouts[k] = min(rr, key=lambda r: r["cost"])["p"]
    cross = {}
    for a, pa in opt_layouts.items():
        cross[a] = {b: qs_te[b].cost(pa) for b in settings}
    cross["Turkish-F"] = {b: qs_te[b].cost(pf) for b in settings}
    cross["Turkish-Q"] = {b: qs_te[b].cost(pq) for b in settings}
    out["sensitivity"] = {"cross_test_cost": cross,
                          "layouts": {k: perm_to_rows(v) for k, v in opt_layouts.items()}}
    print("sensitivity done")

    # ---- figures ------------------------------------------------------------------------
    plot_layouts(pq, pf, p_opt, u_tr, q_te)

    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    T_sa = np.mean([r["time"] for r in sa_runs]); T_ts = np.mean([r["time"] for r in ts_runs])
    for r in sa_runs:
        tr = r["trace"]; ax.plot(tr[:, 0] / SA_ITERS * T_sa, tr[:, 2], color="#dd8452", lw=0.6, alpha=0.7)
    for r in ts_runs:
        tr = r["trace"]; ax.plot(tr[:, 0] / TS_ITERS * T_ts, tr[:, 2], color="#55a868", lw=0.6, alpha=0.7)
    ax.axhline(methods["Turkish-F"]["cost"], color=COL["Turkish-F"], ls="--", lw=0.8)
    ax.text(0.01, methods["Turkish-F"]["cost"], " Turkish-F", va="bottom", fontsize=6.5, color=COL["Turkish-F"],
            transform=ax.get_yaxis_transform())
    ax.plot([], [], color="#dd8452", label="SA (best so far)"); ax.plot([], [], color="#55a868", label="RoTS (best so far)")
    ax.set_xscale("log"); ax.set_xlabel("wall-clock time [s]"); ax.set_ylabel("effort / keystroke")
    lo = best_cost; ax.set_ylim(lo - 0.02, methods["Turkish-F"]["cost"] + 0.12)
    ax.legend(frameon=False, fontsize=6.5); ax.grid(alpha=0.25, lw=0.4)
    fig.savefig(FIG / "convergence.pdf"); fig.savefig(FIG / "convergence.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 1.8))
    xs = np.arange(8); wdt = 0.27
    for j, n in enumerate(("Turkish-Q", "Turkish-F", "Optimized")):
        ax.bar(xs + (j - 1) * wdt, 100 * np.array(out["metrics_test"][n]["finger_load"]), wdt,
               color=COL[n], label=n)
    ax.set_xticks(xs, FINGER_NAMES); ax.set_ylabel("share of keystrokes [%]")
    ax.set_ylim(0, 31); ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center")
    ax.grid(axis="y", alpha=0.25, lw=0.4)
    fig.savefig(FIG / "finger_load.pdf"); fig.savefig(FIG / "finger_load.png"); plt.close(fig)

    names = list(cross.keys()); cols = list(settings.keys())
    col_best = {b: min(cross[a][b] for a in names) for b in cols}
    Mx = np.array([[100 * (cross[a][b] - col_best[b]) / col_best[b] for b in cols] for a in names])
    out["sensitivity"]["excess_pct"] = {a: dict(zip(cols, Mx[i].tolist())) for i, a in enumerate(names)}
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    im = ax.imshow(Mx, cmap="Blues", aspect="auto", vmin=0, vmax=np.percentile(Mx, 85))
    for i in range(len(names)):
        for j in range(len(cols)):
            ax.text(j, i, f"{Mx[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if Mx[i, j] > np.percentile(Mx, 70) else "black")
    ax.set_xticks(range(len(cols)), cols, rotation=20, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(names)), [f"opt. for {n}" if n in settings else n for n in names], fontsize=6.5)
    ax.set_xlabel("evaluated under model"); fig.colorbar(im, ax=ax, label="excess effort [%]", shrink=0.9)
    fig.savefig(FIG / "sensitivity.pdf"); fig.savefig(FIG / "sensitivity.png"); plt.close(fig)

    # ---- save ------------------------------------------------------------------------------
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o
    (RES / ("results_quick.json" if QUICK else "results.json")).write_text(
        json.dumps(clean(out), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(clean({k: out[k] for k in ("methods", "bounds", "best_layout", "ts_hits_best",
                                                  "sa_hits_best")}), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if "--layouts-figure" in sys.argv:
        layouts_figure_only()
    else:
        main()
