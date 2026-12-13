# Turkish keyboard layout optimization as a Quadratic Assignment Problem

Term project for the Optimization course (Fall 2026) — Elif Buse Çınar.

We place the 34 symbols of Turkish text (29 letters, q/w/x, `.` and `,`) on the
34 letter keys of a standard keyboard so that the expected typing effort,
estimated from a Turkish Wikipedia corpus, is minimal. Unigram (key) costs
and bigram (transition) costs make this a Koopmans–Beckmann Quadratic
Assignment Problem (QAP). We solve it with simulated annealing and robust
tabu search, compare with Turkish-Q and Turkish-F, bound it with the
Gilmore–Lawler bound and check the heuristics against exact enumeration on
small sub-instances.

## Layout

```
src/corpus.py              corpus download (cached) and n-gram counts
src/layout.py              keyboard geometry, effort model, QAP instance, metrics
src/solvers.py             Hungarian, greedy, 2-swap local search, SA, robust tabu search,
                           Gilmore–Lawler, projection and dual-ascent bounds, brute force
src/experiments.py         every experiment in the paper -> results/, figures/
src/extensions.py          relearning-cost Pareto, exact MILP scaling, robustness (splits, bootstrap)
src/analysis.py            equal-time SA/RoTS/LS comparison, fitness-distance analysis, QAPLIB validation
src/bounds.py              Gilmore-Lawler, projection and dual-ascent lower bounds
src/params.py              parameter sensitivity of RoTS and SA
src/keystrokes136m.py      key-pair typing times from the 136M Keystrokes dataset (zip not included)
src/typing_model.py        fit the effort weights to measured typing times, re-optimize
src/make_tables.py         every number and table of the paper -> paper/generated/
src/graphical_abstract.py  graphical abstract -> graphical_abstract.png/.pdf
tests/test_qap.py          correctness checks (swap deltas, bound, exact optimum)
data/trwiki_articles.jsonl cached corpus (Turkish Wikipedia, CC BY-SA 4.0)
paper/                     IEEE paper (LaTeX)
```

## Reproduce

```
pip install -r requirements.txt
python tests/test_qap.py
python src/experiments.py          # ~ a few minutes on a laptop
python src/experiments.py --layouts-figure   # only redraw Fig. 1 from results/results.json
python src/extensions.py           # ~ 15 minutes (MILP time limits)
python src/analysis.py             # ~ 10 minutes; downloads 9 QAPLIB instances once into data/qaplib/
python src/bounds.py               # ~ 5 minutes (1000 dual-ascent iterations)
python src/params.py               # ~ 4 minutes
python src/typing_model.py         # uses data/keystroke_pairs.csv
python src/make_tables.py
python src/graphical_abstract.py
cd paper && pdflatex main && pdflatex main
```

`data/trwiki_articles.jsonl` is included; delete it to download a fresh sample
(`python src/corpus.py`). Only `src/analysis.py` needs network access: it fetches the
QAPLIB instances (Burkard, Karisch and Rendl) from coral.ise.lehigh.edu once.

`data/keystroke_pairs.csv` holds only per-key-pair aggregates. To rebuild it,
download `Keystrokes.zip` (1.4 GB) from https://userinterfaces.aalto.fi/136Mkeystrokes/
and run `python src/keystrokes136m.py path/to/Keystrokes.zip`.

Corpus text: Turkish Wikipedia contributors, licensed CC BY-SA 4.0.
Typing data: Dhakal, Feit, Kristensson, Oulasvirta, "Observations on Typing from
136 Million Keystrokes", CHI 2018 (non-commercial research use with attribution).
