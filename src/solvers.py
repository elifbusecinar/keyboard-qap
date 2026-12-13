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


def projection_bound(q: QAP, alpha: np.ndarray | None = None, beta: np.ndarray | None = None) -> float:
    """Eigenvalue projection bound of Hadley, Rendl and Wolkowicz (1992).

    The objective is tr(C X^T) + tr(A X B X^T) with A = G/2, B = D. Writing a
    permutation matrix as X = ee^T/n + V Y V^T (V orthonormal basis of e^perp,
    Y orthogonal) splits it into a constant, a linear term in X and
    tr(A' Y B' Y^T), A' = V^T A V, B' = V^T B V, which is bounded below by the
    minimum scalar product of the eigenvalues of A' and B'. The linear part is
    minimized exactly by a linear assignment.

    alpha, beta: optional diagonal shifts. Adding diag(alpha) to A and diag(beta)
    to B and subtracting the matching linear terms leaves the objective on
    permutations unchanged but changes the bound, so they can be tuned.
    """
    n = q.n
    A = 0.5 * q.G.copy()
    B = q.D.copy()
    C = q.C.copy()
    if alpha is not None:
        A += np.diag(alpha)
        C -= np.outer(alpha, np.diag(q.D))            # alpha_i * B_kk (diag of D is 0 here)
    if beta is not None:
        B += np.diag(beta)
        C -= np.outer(np.diag(A), beta)              # A_ii * beta_k
    e = np.ones(n)
    # orthonormal basis of the complement of e
    Q, _ = np.linalg.qr(np.column_stack([e, np.eye(n)[:, :n - 1]]))
    V = Q[:, 1:]
    lam = np.linalg.eigvalsh(V.T @ A @ V)            # ascending
    mu = np.linalg.eigvalsh(V.T @ B @ V)[::-1]       # descending
    r, s_ = A @ e, B @ e
    L = C + (2.0 / n) * np.outer(r, s_)
    ri, ci = linear_sum_assignment(L)
    return float(lam @ mu - A.sum() * B.sum() / n ** 2 + L[ri, ci].sum())


def _lap_with_duals(M: np.ndarray) -> tuple[float, np.ndarray]:
    """Optimal value of the linear assignment on M and the reduced matrix
    M - u - w >= 0 for optimal duals u, w (from the optimal assignment by
    Bellman-Ford on the difference constraints w_l - w_sigma(j) <= M_jl - M_j,sigma(j))."""
    m = M.shape[0]
    r, c = linear_sum_assignment(M)
    sigma = np.empty(m, dtype=int); sigma[r] = c
    W = np.empty((m, m))
    W[sigma, :] = M - M[np.arange(m), sigma][:, None]   # arc sigma(j) -> l
    w = np.zeros(m)
    for _ in range(m):
        nw = np.minimum(w, (w[:, None] + W).min(axis=0))
        if np.allclose(nw, w, rtol=0, atol=1e-15):
            break
        w = nw
    u = M[np.arange(m), sigma] - w[sigma]
    R = M - u[:, None] - w[None, :]
    return float(M[r, c].sum()), np.maximum(R, 0.0)


def dual_ascent_bound(q: QAP, iters: int = 50, record: bool = False):
    """Lower bound by dual ascent in the style of Hahn and Grant (1998).

    The objective is written as sum B_ik x_ik + sum C_ikjl x_ik x_jl over i != j,
    k != l. Three cost-preserving moves are repeated: (1) for every (i, k), the
    assignment problem over C_ik.. is solved and its value moved into B_ik,
    leaving nonnegative reduced costs; (2) the assignment problem over B is
    solved and its value moved into a constant; (3) the remaining B is spread
    back over the quadratic costs and each pair C_ikjl, C_jlik is balanced.
    Since every remaining cost is nonnegative, the constant is a lower bound;
    iteration 1 equals the Gilmore-Lawler bound.
    """
    n = q.n
    B = q.C.copy()
    C = 0.5 * q.G[:, None, :, None] * q.D[None, :, None, :]     # C[i, k, j, l]
    idx = [np.delete(np.arange(n), i) for i in range(n)]
    const, trace = 0.0, []
    for it in range(iters):
        for i in range(n):
            ji = idx[i]
            for k in range(n):
                lk = idx[k]
                sub = C[i, k][np.ix_(ji, lk)]
                v, R = _lap_with_duals(sub)
                C[i, k][np.ix_(ji, lk)] = R
                B[i, k] += v
        v, RB = _lap_with_duals(B)
        const += v
        trace.append(const)
        # spread the reduced linear costs over the n-1 quadratic terms of each (i, k)
        share = RB / (n - 1)
        C += share[:, :, None, None]
        for i in range(n):
            C[i, :, i, :] = 0.0
        for k in range(n):
            C[:, k, :, k] = 0.0
        B = np.zeros((n, n))
        C = 0.5 * (C + C.transpose(2, 3, 0, 1))
    return (const, trace) if record else const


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
                        record_every: int = 1000, accept0: float = 0.5) -> dict:
    """Swap-neighbourhood SA with geometric cooling; T0 from the mean |delta|
    of random moves so that ~50% of uphill moves are accepted at the start."""
    rng = np.random.default_rng(seed)
    n = q.n
    p = rng.permutation(n) if p0 is None else p0.copy()
    cur = q.cost(p)
    sample = [abs(q.delta(p, *rng.choice(n, 2, replace=False))) for _ in range(500)]
    t0_temp = np.mean(sample) / math.log(1.0 / accept0)   # mean uphill move accepted w.p. accept0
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
                       aspiration: int | None = None, tenure: tuple[float, float] = (0.9, 1.1)) -> dict:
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
    lo, hi = max(1, int(tenure[0] * n)), int(math.ceil(tenure[1] * n))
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
