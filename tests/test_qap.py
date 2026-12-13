"""Correctness checks: fast swap deltas vs full recomputation, bound validity,
heuristics vs exact optimum on small instances. Run: python tests/test_qap.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from layout import LAYOUTS, QAP, Weights, layout_to_perm, pair_costs, perm_to_rows  # noqa: E402
from solvers import (brute_force, dual_ascent_bound, gilmore_lawler_bound, local_search,  # noqa: E402
                     projection_bound, robust_tabu_search, simulated_annealing)


def random_qap(n, rng):
    G = rng.random((n, n)); G = G + G.T; np.fill_diagonal(G, 0)
    D = rng.random((n, n)); D = D + D.T; np.fill_diagonal(D, 0)
    return QAP(C=rng.random((n, n)), G=G, D=D)


def test_deltas():
    rng = np.random.default_rng(1)
    q = random_qap(12, rng)
    p = rng.permutation(12)
    M = q.delta_matrix(p)
    for r in range(12):
        for s in range(12):
            if r == s:
                continue
            p2 = p.copy(); p2[r], p2[s] = p2[s], p2[r]
            true = q.cost(p2) - q.cost(p)
            assert abs(q.delta(p, r, s) - true) < 1e-9
            assert abs(M[r, s] - true) < 1e-9


def test_small_exact():
    rng = np.random.default_rng(7)
    for t in range(5):
        q = random_qap(8, rng)
        _, opt = brute_force(q)
        glb = gilmore_lawler_bound(q)
        assert glb <= opt + 1e-9
        assert projection_bound(q) <= opt + 1e-9
        da, tr = dual_ascent_bound(q, iters=20, record=True)
        assert abs(tr[0] - glb) < 1e-9 and da <= opt + 1e-9 and da >= glb - 1e-9
        sa = simulated_annealing(q, iters=20000, seed=t)["cost"]
        ts = robust_tabu_search(q, iters=300, seed=t)["cost"]
        assert sa >= opt - 1e-9 and ts >= opt - 1e-9
        assert abs(ts - opt) < 1e-9, (ts, opt)


def test_layouts():
    for rows in LAYOUTS.values():
        assert perm_to_rows(layout_to_perm(rows)) == rows
    D = pair_costs(Weights())
    assert np.allclose(D, D.T) and np.all(np.diag(D) == 0)


if __name__ == "__main__":
    test_deltas(); test_layouts(); test_small_exact()
    print("all tests passed")
