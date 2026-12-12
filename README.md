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
                           Gilmore–Lawler bound, brute force
src/experiments.py         every experiment in the paper -> results/, figures/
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
python src/graphical_abstract.py
cd paper && pdflatex main && pdflatex main
```

`data/trwiki_articles.jsonl` is included, so no network access is needed.
Delete it to download a fresh sample (`python src/corpus.py`).

Corpus text: Turkish Wikipedia contributors, licensed CC BY-SA 4.0.
