"""Turn results/results.json into LaTeX macros and tables for the paper.

    python src/make_tables.py   ->  paper/generated/{numbers,methods,metrics,small}.tex
"""
import json

import numpy as np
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

# ---- extension experiments (src/extensions.py)
X = json.loads((ROOT / "results" / "extensions.json").read_text(encoding="utf-8"))
rob, bsci = X["robustness"]["summary"], X["robustness"]["bootstrap"]
nums.update({"nSplits": len(X["robustness"]["splits"]),
             "robFmean": f"{rob['impF_mean']:.1f}", "robFstd": f"{rob['impF_std']:.1f}",
             "robFmin": f"{rob['impF_min']:.1f}", "robQmean": f"{rob['impQ_mean']:.1f}",
             "robQstd": f"{rob['impQ_std']:.1f}", "robGenMax": f"{rob['gen_gap_max']:.1f}",
             "ciFlo": f"{bsci['impF_ci'][0]:.1f}", "ciFhi": f"{bsci['impF_ci'][1]:.1f}",
             "ciQlo": f"{bsci['impQ_ci'][0]:.1f}", "ciQhi": f"{bsci['impQ_ci'][1]:.1f}"})
mil = {r["n"]: r for r in X["milp"]}
solved = [n for n, r in mil.items() if r["milp"]["status"] == 0]
nums.update({"milpMaxSolved": max(solved), "milpMaxSolvedTime": f"{mil[max(solved)]['milp']['time']:.0f}",
             "milpFirstFail": min(n for n in mil if n not in solved),
             "milpFailGap": f"{100 * mil[min(n for n in mil if n not in solved)]['milp']['gap']:.1f}",
             "milpFullObj": f"{mil[34]['milp']['obj']:.4f}", "milpFullBound": f"{mil[34]['milp']['bound']:.4f}",
             "milpFullWorse": f"{100 * (mil[34]['milp']['obj'] - mil[34]['rots']) / mil[34]['rots']:.1f}",
             "milpFullGap": f"{100 * mil[34]['milp']['gap']:.1f}", "rotsFullTime": f"{mil[34]['rots_time']:.1f}",
             "milpAllMatch": "all" if all(abs(mil[n]["milp"]["obj"] - mil[n]["rots"]) < 1e-7 for n in solved) else "not all",
             "milpLim": f"{round(mil[34]['milp']['time'], -1):.0f}"})
fam = X["familiarity"]
for base, tag in (("Turkish-F", "F"), ("Turkish-Q", "Q")):
    d = fam[base]
    full = d["base_test"] - best["test"]
    for k in (5, 10):
        e = min([p["test"] for p in d["points"] if p["moved"] <= k] + [d["base_test"]])
        nums[f"fam{tag}{'Five' if k == 5 else 'Ten'}"] = f"{100 * (d['base_test'] - e) / full:.0f}"
        nums[f"fam{tag}{'Five' if k == 5 else 'Ten'}Imp"] = f"{100 * (d['base_test'] - e) / d['base_test']:.0f}"
    nums[f"fam{tag}Ninety"] = min(p["moved"] for p in d["points"] if d["base_test"] - p["test"] >= 0.9 * full)
pF8 = min((p for p in fam["Turkish-F"]["points"] if p["moved"] <= 8), key=lambda p: p["test"])
nums["famFEightMoved"] = pF8["moved"]
nums["famFEightImp"] = f"{100 * (F['test'] - pF8['test']) / F['test']:.0f}"
famrows = tex_layout(pF8["layout"])
nums.update({"famTop": famrows[0], "famHome": famrows[1], "famBottom": famrows[2]})

# ---- measured typing weights (src/typing_model.py)
T = json.loads((ROOT / "results" / "typing.json").read_text(encoding="utf-8"))
cm, ci, ms = T["coef_ms"], T["coef_ci95_ms"], T["test_ms_per_keystroke"]
med = T["median_iki_ms"]
nums.update({"tyParticipants": f"{int(T['participants']):,}".replace(",", "{,}"),
             "tyPairs": f"{T['pairs_used'] / 1e6:.2f}", "tyCells": T["cells_used"], "tyMinCount": T["min_count"],
             "tyMedian": f"{med:.0f}", "tyRtwoFull": f"{T['cv_r2_full']:.2f}",
             "tyRtwoDef": f"{T['cv_r2_default_weights']:.2f}", "tyRtwoCtl": f"{T['cv_r2_controls_only']:.2f}",
             "tyLogCount": f"{-cm['log_count']:.1f}", "tyLogTen": f"{-cm['log_count'] * np.log(10):.0f}",
             "tyMsQ": f"{ms['Turkish-Q']:.1f}", "tyMsF": f"{ms['Turkish-F']:.1f}",
             "tyMsDef": f"{ms['opt. default weights']:.1f}", "tyMsFit": f"{ms['opt. fitted weights']:.1f}",
             "tySaveF": f"{ms['Turkish-F'] - ms['opt. fitted weights']:.1f}",
             "tySaveQ": f"{ms['Turkish-Q'] - ms['opt. fitted weights']:.1f}",
             "tySaveFpct": f"{100 * (ms['Turkish-F'] - ms['opt. fitted weights']) / med:.1f}",
             "tySaveQpct": f"{100 * (ms['Turkish-Q'] - ms['opt. fitted weights']) / med:.1f}",
             "tyDefWorse": f"{100 * (ms['opt. default weights'] - ms['opt. fitted weights']) / ms['opt. fitted weights']:.0f}",
             "tyMoved": T["moved_vs_default_opt"],
             "tyRelSH": f"{T['fitted_relative']['same_hand']:.1f}", "tyRelSF": f"{T['fitted_relative']['same_finger']:.1f}",
             "tyRatioSHSF": f"{cm['same_hand'] / cm['same_finger']:.2f}"})
for f_ in ("travel", "pinky", "ring", "same_finger", "same_hand", "row_jump"):
    key = "".join(x.capitalize() for x in f_.split("_"))
    nums[f"tyC{key}"] = f"{cm[f_]:.1f}"
    nums[f"tyC{key}Lo"] = f"{ci[f_][0]:.1f}"
    nums[f"tyC{key}Hi"] = f"{ci[f_][1]:.1f}"
fr = tex_layout(T["fitted_layout"])
nums.update({"fitTop": fr[0], "fitHome": fr[1], "fitBottom": fr[2]})

# ---- algorithm analysis (src/analysis.py)
AN = json.loads((ROOT / "results" / "analysis.json").read_text(encoding="utf-8"))
et, ls_ = AN["equal_time"], AN["landscape"]
em = et["methods"]
nums.update({"eqRuns": AN["budgets"]["runs"], "eqTime": f"{em['RoTS']['time_s']:.1f}",
             "eqSaIters": f"{AN['budgets']['sa_iters']:,}".replace(",", "{,}"),
             "eqTsHits": em["RoTS"]["hits"], "eqSaHits": em["SA"]["hits"], "eqLsHits": em["MS-LS"]["hits"],
             "eqTsMean": f"{em['RoTS']['mean']:.4f}", "eqSaMean": f"{em['SA']['mean']:.4f}",
             "eqLsMean": f"{em['MS-LS']['mean']:.4f}",
             "eqTsWorst": f"{100 * (em['RoTS']['worst'] - et['best_known']) / et['best_known']:.1f}",
             "eqSaWorst": f"{100 * (em['SA']['worst'] - et['best_known']) / et['best_known']:.1f}",
             "eqLsWorst": f"{100 * (em['MS-LS']['worst'] - et['best_known']) / et['best_known']:.1f}",
             "pTsSa": (lambda m, e: f"{m}\\cdot10^{{{int(e)}}}")(*f"{et['p_values']['RoTS<SA']:.0e}".split("e")),
             "pTsLs": f"{et['p_values']['RoTS<MS-LS']:.2f}",
             "lsOptima": ls_["local_optima"], "lsDistinct": ls_["distinct"], "fdc": f"{ls_['fdc']:.2f}",
             "lsMeanDist": f"{ls_['mean_dist']:.1f}", "lsTopDist": f"{ls_['mean_dist_top10pct']:.1f}",
             "lsWithinOne": ls_["within_1pct"]})
QL = AN["qaplib"]
nums.update({"qlN": len(QL), "qlHits": sum(r["hits"] > 0 for r in QL),
             "qlLsHits": sum(r["ls_hits"] > 0 for r in QL),
             "qlRuns": AN["budgets"]["qaplib_runs"], "qlTotalRuns": len(QL) * AN["budgets"]["qaplib_runs"],
             "qlRunHits": sum(r["hits"] for r in QL), "qlLsRunHits": sum(r["ls_hits"] for r in QL),
             "qlIters": f"{AN['budgets']['qaplib_iters']:,}".replace(",", "{,}"),
             "qlMaxTime": f"{max(r['time_s'] for r in QL):.1f}"})

# ---- lower bounds (src/bounds.py)
BD = json.loads((ROOT / "results" / "bounds.json").read_text(encoding="utf-8"))
bk, tr_ = BD["best_known"], BD["da_trace"]
gap = lambda lb: f"{100 * (bk - lb) / bk:.1f}"
nums.update({"pb": f"{BD['pb']:.2f}", "da": f"{BD['da']:.4f}", "daIters": f"{BD['da_iters']:,}".replace(",", "{,}"),
             "daGap": gap(BD["da"]), "daTen": f"{tr_[9]:.4f}", "daTenGap": gap(tr_[9]),
             "daHundredGap": gap(tr_[99]), "daTime": f"{BD['da_time_s'] / 60:.0f}",
             "nugGLB": f"{BD['nug20']['glb']:.0f}", "nugPB": f"{BD['nug20']['pb']:.0f}",
             "nugDA": f"{BD['nug20']['da']:.0f}", "nugBKS": BD["nug20"]["bks"],
             "nugDAIters": BD["nug20"]["da_iters"]})

# ---- parameter sensitivity (src/params.py)
PR = json.loads((ROOT / "results" / "params.json").read_text(encoding="utf-8"))
nums.update({"prRuns": PR["runs"]})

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
# ---- QAPLIB validation table
lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{RoTS} & \multicolumn{2}{c}{MS-LS} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Instance & $n$ & BKS & hits & gap [\%] & hits & gap [\%] \\", r"\midrule"]
for r in QL:
    lines.append(f"{r['instance']} & {r['n']} & {r['bks']:,} & {r['hits']}/{AN['budgets']['qaplib_runs']} & "
                 f"{r['mean_gap_pct']:.2f} & {r['ls_hits']}/{AN['budgets']['qaplib_runs']} & "
                 f"{r['ls_mean_gap_pct']:.2f} \\\\".replace(",", "{,}"))
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "qaplib.tex").write_text("\n".join(lines), encoding="utf-8")
# ---- parameter table
lines = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
         r" & Setting & Mean gap [\%] & Worst [\%] & Hits \\", r"\midrule"]
last = None
for r in PR["rows"]:
    if last is not None and r["method"] != last:
        lines.append(r"\midrule")
    setting = r["setting"].replace("n^2", "$n^2$").replace("tenure [", "tenure $[").replace("n]", "n]$")
    setting = setting.replace("1e-07", "$10^{-7}$").replace("0.001", "$10^{-3}$").replace(",", "{,}")
    if (r["method"] == "RoTS" and "[0.9n" in r["setting"]) or (r["method"] == "SA" and "acceptance 0.5" in r["setting"]):
        setting += " (default)"
    lines.append(f"{r['method'] if r['method'] != last else ''} & {setting} & {r['mean_gap_pct']:.2f} & "
                 f"{r['worst_gap_pct']:.2f} & {r['hits']}/{PR['runs']} \\\\")
    last = r["method"]
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "params.tex").write_text("\n".join(lines), encoding="utf-8")
print("wrote", ", ".join(p.name for p in OUT.iterdir()))
