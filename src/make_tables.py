"""Turn results/results.json into LaTeX macros and tables for the paper.

    python src/make_tables.py   ->  paper/generated/{numbers,methods,metrics,small}.tex
"""
import json
from pathlib import Path

from corpus import tr_upper

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
OUT = ROOT / "paper" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

M = {m["method"]: m for m in R["methods"]}
best = M[R["best_method"]]
Q, F = M["Turkish-Q"], M["Turkish-F"]
mt = R["metrics_test"]
c = R["corpus"]
b = R["bounds"]


def pct(x):
    return f"{100 * x:.1f}"


def tex_layout(rows):
    esc = {",": "{,}", ".": "."}
    return [" ".join(esc.get(ch, tr_upper(ch)) for ch in r) for r in rows]


nums = {
    "nArticles": c["articles"], "nTrainArticles": c["train_articles"], "nTestArticles": c["test_articles"],
    "nTrainSym": f"{c['train_symbols'] / 1e6:.2f}", "nTestSym": f"{c['test_symbols'] / 1e6:.2f}",
    "nTrainBig": f"{c['train_bigrams'] / 1e6:.2f}",
    "costQ": f"{Q['test']:.3f}", "costF": f"{F['test']:.3f}", "costOpt": f"{best['test']:.3f}",
    "costOptTrain": f"{best['train']:.4f}", "costFTrain": f"{F['train']:.3f}",
    "impQ": f"{100 * (Q['test'] - best['test']) / Q['test']:.1f}",
    "impF": f"{100 * (F['test'] - best['test']) / F['test']:.1f}",
    "glb": f"{b['gilmore_lawler']:.4f}", "linOnly": f"{b['linear_part_only']:.4f}",
    "gapGLB": f"{b['gap_to_glb_pct']:.1f}",
    "bestMethod": R["best_method"],
    "tsHits": R["ts_hits_best"], "saHits": R["sa_hits_best"], "runs": R["budgets"]["runs"],
    "saIters": f"{R['budgets']['sa_iters']:,}".replace(",", "{,}"),
    "tsIters": f"{R['budgets']['ts_iters']:,}".replace(",", "{,}"),
    "lsStarts": f"{R['budgets']['ls_starts']:,}".replace(",", "{,}"),
    "sfbQ": pct(mt["Turkish-Q"]["same_finger_bigrams"]), "sfbF": pct(mt["Turkish-F"]["same_finger_bigrams"]),
    "sfbOpt": pct(mt["Optimized"]["same_finger_bigrams"]),
    "altF": pct(mt["Turkish-F"]["hand_alternation"]), "altOpt": pct(mt["Optimized"]["hand_alternation"]),
    "altQ": pct(mt["Turkish-Q"]["hand_alternation"]),
    "homeQ": pct(mt["Turkish-Q"]["home_row"]), "homeF": pct(mt["Turkish-F"]["home_row"]),
    "homeOpt": pct(mt["Optimized"]["home_row"]),
    "trainTestGap": f"{100 * abs(best['test'] - best['train']) / best['train']:.1f}",
    "python": R["hardware"]["python"],
    "smallHitsTS": sum(abs(s["ts"] - s["opt"]) < 1e-9 for s in R["small_exact"]),
    "smallHitsSA": sum(abs(s["sa"] - s["opt"]) < 1e-9 for s in R["small_exact"]),
    "smallHitsLS": sum(abs(s["ls5"] - s["opt"]) < 1e-9 for s in R["small_exact"]),
    "smallN": len(R["small_exact"]),
    "smallGLBgap": f"{100 * sum((s['opt'] - s['glb']) / s['opt'] for s in R['small_exact']) / len(R['small_exact']):.1f}",
}
for k in ("Hungarian (unigram only)", "Greedy", "Greedy + 2-swap LS"):
    key = {"Hungarian (unigram only)": "Hung", "Greedy": "Greedy", "Greedy + 2-swap LS": "GreedyLS"}[k]
    nums[f"gap{key}"] = f"{M[k]['gap_best_pct']:.1f}"
sa, ts, nd = M["Simulated annealing"], M["Robust tabu search"], M["RoTS w/o diversification"]
pretty = {"Simulated annealing": "simulated annealing", "Robust tabu search": "robust tabu search"}
finders = [pretty.get(k, "multi-start local search" if k.startswith("Multi") else k)
           for k, m in M.items() if k not in ("Turkish-Q", "Turkish-F") and m["gap_best_pct"] < 1e-9]
nums["bestFinders"] = ", ".join(finders[:-1]) + " and " + finders[-1] if len(finders) > 1 else finders[0]
nums["nFinders"] = len(finders)
nums["tsWorstGap"] = f"{100 * (ts['runs']['worst'] - best['train']) / best['train']:.2f}"
nums.update({"ndMean": f"{nd['runs']['mean']:.4f}", "ndStd": f"{nd['runs']['std']:.4f}",
             "ndBestGap": f"{nd['gap_best_pct']:.2f}",
             "lsMean": f"{M[[k for k in M if k.startswith('Multi')][0]]['runs']['mean']:.4f}"})
nums.update({"saMean": f"{sa['runs']['mean']:.4f}", "saStd": f"{sa['runs']['std']:.4f}",
             "tsMean": f"{ts['runs']['mean']:.4f}", "tsStd": f"{ts['runs']['std']:.4f}",
             "saTime": f"{sa['time']:.1f}", "tsTime": f"{ts['time']:.1f}"})
ex = R["sensitivity"]["excess_pct"]
nums["sensWorstOpt"] = f"{max(v for a, row in ex.items() if a not in ('Turkish-F', 'Turkish-Q') for v in row.values()):.1f}"
nums["sensBestF"] = f"{min(ex['Turkish-F'].values()):.1f}"
rows = tex_layout(R["best_layout"])
nums.update({"optTop": rows[0], "optHome": rows[1], "optBottom": rows[2]})

with (OUT / "numbers.tex").open("w", encoding="utf-8") as f:
    for k, v in nums.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---- methods table
lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r"Method & Train & Test & Gap [\%] & Time [s] \\", r"\midrule"]
for name in M:
    m = M[name]
    lines.append(f"{name} & {m['train']:.4f} & {m['test']:.4f} & {m['gap_best_pct']:.2f} & {m['time']:.2f} \\\\")
lines += [r"\midrule", f"Gilmore--Lawler bound & {b['gilmore_lawler']:.4f} & -- & -- & -- \\\\",
          r"\bottomrule", r"\end{tabular}"]
(OUT / "methods.tex").write_text("\n".join(lines), encoding="utf-8")

# ---- interpretable metrics
rows_ = [("Same-finger bigrams [\\%]", "same_finger_bigrams"), ("Hand alternation [\\%]", "hand_alternation"),
         ("Home row [\\%]", "home_row"), ("Top row [\\%]", "top_row"), ("Bottom row [\\%]", "bottom_row"),
         ("Pinky load [\\%]", "pinky_load"), ("Left hand [\\%]", "left_hand")]
lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r"Metric (test text) & Q & F & Opt. \\", r"\midrule"]
for lab, k in rows_:
    lines.append(f"{lab} & " + " & ".join(pct(mt[n][k]) for n in ("Turkish-Q", "Turkish-F", "Optimized")) + r" \\")
cb = R["cost_breakdown_test"]
lines.append(r"\midrule")
for lab, k in (("Key effort", "key"), ("Transition effort", "transition"), ("Total effort", "total")):
    lines.append(f"{lab} & " + " & ".join(f"{cb[n][k]:.3f}" for n in ("Turkish-Q", "Turkish-F", "Optimized")) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "metrics.tex").write_text("\n".join(lines), encoding="utf-8")
print("wrote", ", ".join(p.name for p in OUT.iterdir()))
