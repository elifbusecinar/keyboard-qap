"""Keyboard geometry, the typing-effort model and the QAP instance.

34 key positions: top row (12 keys), home row (12 keys), bottom row (10 keys)
of a standard staggered keyboard, typed with the usual touch-typing finger map.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from corpus import ALPHABET, SYMBOL_INDEX

ROW_LEN = (12, 12, 10)          # top, home, bottom
ROW_STAGGER = (0.0, 0.25, 0.75)  # horizontal offset of each row, in key widths
# finger ids: 0 L-pinky, 1 L-ring, 2 L-middle, 3 L-index, 4 R-index, 5 R-middle, 6 R-ring, 7 R-pinky
COL_FINGER = (0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 7, 7)
FINGER_HOME_COL = (0, 1, 2, 3, 6, 7, 8, 9)
FINGER_NAMES = ("L5", "L4", "L3", "L2", "R2", "R3", "R4", "R5")

# Positions, in order: top row, home row, bottom row; each left to right.
POSITIONS = [(r, c) for r, n in enumerate(ROW_LEN) for c in range(n)]
N = len(POSITIONS)
assert N == len(ALPHABET) == 34

# Reference layouts written row by row (34 symbols each).
LAYOUTS = {
    "Turkish-Q": ("qwertyuıopğü", "asdfghjklşi,", "zxcvbnmöç."),
    "Turkish-F": ("fgğıodrnhpqw", "uieaütkmlyşx", "jövcçzsb.,"),
}


def _xy(pos):
    r, c = pos
    return np.array([c + ROW_STAGGER[r], float(r)])


XY = np.array([_xy(p) for p in POSITIONS])
FINGER = np.array([COL_FINGER[c] for (_, c) in POSITIONS])
HAND = (FINGER >= 4).astype(int)
ROW = np.array([r for (r, _) in POSITIONS])
HOME_XY = np.array([_xy((1, FINGER_HOME_COL[f])) for f in range(8)])


@dataclass
class Weights:
    """Parameters of the effort model (all in 'effort units')."""
    travel: float = 1.0                     # per key-width of finger travel from its home key
    finger: tuple = (1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0)  # strength penalty per finger
    same_finger: float = 3.0                # same finger, two different keys in a row
    same_hand: float = 0.3                  # same hand, different fingers (no alternation)
    row_jump: float = 0.5                   # per row crossed, same hand, different fingers


def key_costs(w: Weights) -> np.ndarray:
    """Cost c_k of pressing key k once (distance from home + finger strength)."""
    dist = np.linalg.norm(XY - HOME_XY[FINGER], axis=1)
    return w.travel * dist + np.array(w.finger)[FINGER]


def pair_costs(w: Weights) -> np.ndarray:
    """Symmetric cost D_kl of pressing key l right after key k (D_kk = 0)."""
    D = np.zeros((N, N))
    for k in range(N):
        for l in range(N):
            if k == l:
                continue
            if FINGER[k] == FINGER[l]:
                D[k, l] = w.same_finger * (1.0 + np.linalg.norm(XY[k] - XY[l]))
            elif HAND[k] == HAND[l]:
                D[k, l] = w.same_hand + w.row_jump * abs(ROW[k] - ROW[l])
    assert np.allclose(D, D.T)
    return D


@dataclass
class QAP:
    """min_p  sum_i C[i, p_i] + 1/2 sum_{i,j} G_ij D[p_i, p_j]   over permutations p.

    C[i, k] = u_i c_k (linear part), G = B + B^T with zero diagonal (symmetric flow),
    D symmetric with zero diagonal. Costs are divided by the number of keystrokes,
    so the objective is the mean effort per keystroke.
    """
    C: np.ndarray
    G: np.ndarray
    D: np.ndarray
    total: float = 1.0
    n: int = field(init=False)

    def __post_init__(self):
        self.n = self.C.shape[0]

    def cost(self, p: np.ndarray) -> float:
        p = np.asarray(p)
        lin = self.C[np.arange(self.n), p].sum()
        quad = 0.5 * np.sum(self.G * self.D[np.ix_(p, p)])
        return float(lin + quad)

    def delta(self, p: np.ndarray, r: int, s: int) -> float:
        """Change of cost when facilities r and s exchange locations (O(n))."""
        pr, ps = p[r], p[s]
        lin = self.C[r, ps] + self.C[s, pr] - self.C[r, pr] - self.C[s, ps]
        quad = np.dot(self.G[r] - self.G[s], self.D[ps, p] - self.D[pr, p])
        return float(lin + quad + 2.0 * self.G[r, s] * self.D[pr, ps])

    def delta_matrix(self, p: np.ndarray) -> np.ndarray:
        """All pairwise swap deltas at once (O(n^3) via one matrix product)."""
        Dp = self.D[np.ix_(p, p)]
        A = self.G @ Dp
        d = np.diag(A)
        quad = A + A.T - d[:, None] - d[None, :] + 2.0 * self.G * Dp
        L = self.C[:, p]
        ld = np.diag(L)
        lin = L + L.T - ld[:, None] - ld[None, :]
        M = lin + quad
        np.fill_diagonal(M, 0.0)
        return M


def build_qap(u: np.ndarray, B: np.ndarray, w: Weights = Weights()) -> QAP:
    total = u.sum()
    c = key_costs(w)
    D = pair_costs(w)
    C = np.outer(u, c) / total
    G = (B + B.T) / total
    np.fill_diagonal(G, 0.0)
    return QAP(C=C, G=G, D=D, total=total)


def layout_to_perm(rows) -> np.ndarray:
    """Row strings -> permutation p (p[symbol] = position index)."""
    p = np.empty(N, dtype=int)
    pos = 0
    for r, s in enumerate(rows):
        assert len(s) == ROW_LEN[r], (r, s)
        for ch in s:
            p[SYMBOL_INDEX[ch]] = pos
            pos += 1
    assert sorted(p) == list(range(N))
    return p


def perm_to_rows(p: np.ndarray) -> tuple:
    inv = np.empty(N, dtype=int)
    inv[p] = np.arange(N)
    chars = [ALPHABET[i] for i in inv]
    out, k = [], 0
    for n in ROW_LEN:
        out.append("".join(chars[k:k + n]))
        k += n
    return tuple(out)


def metrics(p: np.ndarray, u: np.ndarray, B: np.ndarray) -> dict:
    """Interpretable statistics of a layout on a text (fractions)."""
    f, h, row = FINGER[p], HAND[p], ROW[p]
    tot_u, tot_b = u.sum(), B.sum()
    same_f = (f[:, None] == f[None, :]) & ~np.eye(N, dtype=bool)
    same_h = h[:, None] == h[None, :]
    load = np.array([u[f == k].sum() for k in range(8)]) / tot_u
    return {
        "same_finger_bigrams": float((B * same_f).sum() / tot_b),
        "hand_alternation": float((B * ~same_h).sum() / tot_b),
        "home_row": float(u[row == 1].sum() / tot_u),
        "top_row": float(u[row == 0].sum() / tot_u),
        "bottom_row": float(u[row == 2].sum() / tot_u),
        "pinky_load": float(load[0] + load[7]),
        "left_hand": float(u[h == 0].sum() / tot_u),
        "finger_load": load.tolist(),
    }
