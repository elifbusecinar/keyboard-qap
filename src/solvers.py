"""Solvers and bounds for the symmetric Koopmans-Beckmann QAP in layout.QAP."""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from layout import QAP


# --------------------------------------------------------------------------- bounds
def gilmore_lawler_bound(q: QAP) -> float:
    """Gilmore-Lawler lower bound.

    For facility i on location k, the interaction cost 1/2 sum_j G_ij D[k, p_j]
    is bounded below by the minimum scalar product of G_i (without i) and
    D_k (without k): sort one ascending, the other descending. A linear
    assignment on these bounds gives a valid lower bound on the QAP optimum.
    """
    n = q.n
    L = np.empty((n, n))
    for i in range(n):
        g = np.sort(np.delete(q.G[i], i))             # ascending
        for k in range(n):
            d = np.sort(np.delete(q.D[k], k))[::-1]   # descending
            L[i, k] = q.C[i, k] + 0.5 * float(g @ d)
    r, c = linear_sum_assignment(L)
    return float(L[r, c].sum())


# --------------------------------------------------------------------------- constructive
def linear_assignment(q: QAP) -> np.ndarray:
    """Optimal layout if bigrams are ignored (Hungarian algorithm on C)."""
    r, c = linear_sum_assignment(q.C)
    p = np.empty(q.n, dtype=int)
    p[r] = c
    return p


def greedy(q: QAP) -> np.ndarray:
    """Place symbols by decreasing frequency, each on the free key with the
    smallest added cost given the symbols already placed."""
    n = q.n
    weight = q.C.sum(axis=1) + q.G.sum(axis=1)
    order = np.argsort(-weight)
    p = -np.ones(n, dtype=int)
    free = set(range(n))
    placed: list[int] = []
    for i in order:
        best, best_k = math.inf, None
        for k in free:
            add = q.C[i, k] + sum(q.G[i, j] * q.D[k, p[j]] for j in placed)
            if add < best:
                best, best_k = add, k
        p[i] = best_k
        free.remove(best_k)
        placed.append(i)
    return p


# --------------------------------------------------------------------------- local search
def local_search(q: QAP, p: np.ndarray) -> tuple[np.ndarray, float]:
    """Best-improvement 2-exchange descent until a local optimum."""
    p = p.copy()
    while True:
        M = q.delta_matrix(p)
        r, s = np.unravel_index(np.argmin(M), M.shape)
        if M[r, s] >= -1e-12:
            return p, q.cost(p)
        p[r], p[s] = p[s], p[r]


def multistart_local_search(q: QAP, starts: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_p, best = None, math.inf
    costs = []
    for _ in range(starts):
        p, c = local_search(q, rng.permutation(q.n))
        costs.append(c)
        if c < best:
            best_p, best = p, c
    return {"p": best_p, "cost": best, "all": costs, "time": time.perf_counter() - t0}


# --------------------------------------------------------------------------- simulated annealing
def simulated_annealing(q: QAP, iters: int = 200_000, seed: int = 0,
                        p0: np.ndarray | None = None, t_end: float = 1e-5,
                        record_every: int = 1000) -> dict:
    """Swap-neighbourhood SA with geometric cooling; T0 from the mean |delta|
    of random moves so that ~50% of uphill moves are accepted at the start."""
    rng = np.random.default_rng(seed)
    n = q.n
    p = rng.permutation(n) if p0 is None else p0.copy()
    cur = q.cost(p)
    sample = [abs(q.delta(p, *rng.choice(n, 2, replace=False))) for _ in range(500)]
    t0_temp = np.mean(sample) / math.log(2.0)
    alpha = (t_end / t0_temp) ** (1.0 / iters)
    T = t0_temp
    best_p, best = p.copy(), cur
    trace = []
    rs = rng.integers(0, n, size=iters)
    ss = rng.integers(0, n - 1, size=iters)
    us = rng.random(iters)
    t_start = time.perf_counter()
    for it in range(iters):
        r = rs[it]
        s = ss[it] + (ss[it] >= r)
        d = q.delta(p, r, s)
        if d <= 0 or us[it] < math.exp(-d / T):
            p[r], p[s] = p[s], p[r]
            cur += d
            if cur < best - 1e-12:
                best, best_p = cur, p.copy()
        T *= alpha
        if it % record_every == 0:
            trace.append((it, cur, best))
    p, best = local_search(q, best_p)  # polish
    return {"p": p, "cost": best, "trace": np.array(trace), "time": time.perf_counter() - t_start}


# --------------------------------------------------------------------------- robust tabu search
def robust_tabu_search(q: QAP, iters: int = 5000, seed: int = 0,
                       p0: np.ndarray | None = None, record_every: int = 10,
                       aspiration: int | None = None) -> dict:
    """Taillard's robust tabu search (1991): best non-tabu 2-exchange each step,
    a move is tabu if it puts both units back on locations they held recently,
    random tenure in [0.9n, 1.1n], aspiration by the best cost found, and
    long-term aspiration (default 2n^2 iterations) for diversification."""
    rng = np.random.default_rng(seed)
    n = q.n
    p = rng.permutation(n) if p0 is None else p0.copy()
    cur = q.cost(p)
    best_p, best = p.copy(), cur
    tabu = np.zeros((n, n), dtype=int)  # tabu[i, k]: iteration until which i may not return to k
    last = np.zeros((n, n), dtype=int)  # last[i, k]: last iteration at which i left location k
    lo, hi = int(0.9 * n), int(math.ceil(1.1 * n))
    asp = aspiration if aspiration is not None else 2 * n * n
    iu = np.triu_indices(n, 1)
    trace = []
    t_start = time.perf_counter()
    for it in range(1, iters + 1):
        M = q.delta_matrix(p)
        d = M[iu]
        r_all, s_all = iu
        # long-term diversification: a move that puts both units on locations they
        # have not held for `asp` iterations is forced (Taillard's aspiration rule)
        forced = (it - last[r_all, p[s_all]] > asp) & (it - last[s_all, p[r_all]] > asp)
        if forced.any():
            cand = np.flatnonzero(forced)
            m = int(cand[np.argmin(d[cand])])
        else:
            is_tabu = (tabu[r_all, p[s_all]] > it) & (tabu[s_all, p[r_all]] > it)
            aspire = cur + d < best - 1e-12
            allowed = ~is_tabu | aspire
            if not allowed.any():
                allowed[:] = True
            m = int(np.argmin(np.where(allowed, d, np.inf)))
        r, s = r_all[m], s_all[m]
        last[r, p[r]] = it
        last[s, p[s]] = it
        tabu[r, p[r]] = it + rng.integers(lo, hi + 1)
        tabu[s, p[s]] = it + rng.integers(lo, hi + 1)
        p[r], p[s] = p[s], p[r]
        cur += d[m]
        if cur < best - 1e-12:
            best, best_p = cur, p.copy()
        if it % record_every == 0:
            trace.append((it, cur, best))
    return {"p": best_p, "cost": q.cost(best_p), "trace": np.array(trace),
            "time": time.perf_counter() - t_start}


# --------------------------------------------------------------------------- exact (small n)
def brute_force(q: QAP) -> tuple[np.ndarray, float]:
    """Exact optimum by enumeration of all n! permutations (n <= 9)."""
    n = q.n
    perms = np.array(list(itertools.permutations(range(n))), dtype=np.int8)
    idx = np.arange(n)
    best, best_p = math.inf, None
    for chunk in np.array_split(perms, max(1, len(perms) // 40000)):
        lin = q.C[idx, chunk].sum(axis=1)
        Dp = q.D[chunk[:, :, None], chunk[:, None, :]]
        quad = 0.5 * np.einsum("ij,mij->m", q.G, Dp)
        tot = lin + quad
        m = int(np.argmin(tot))
        if tot[m] < best:
            best, best_p = float(tot[m]), chunk[m].astype(int)
    return best_p, best
