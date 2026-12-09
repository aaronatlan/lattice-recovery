"""Decision rule of the verifier: lattice distance between candidates, neighbourhood confidence, threshold.

- `dist_F(A, B)`: the lattice distance d_F of lattice_fourier.lattice_distance, vectorized over two lists of bases.
- `Neighbors`: for a map and one of its candidates, the candidates within d_F < EPS of it (in either direction),
  computed on demand and cached. The full candidate-by-candidate matrix is never needed, only the row of the answer.
- `confidence`: the answer is the most probable candidate, and its confidence is the total probability of the
  candidates within d_F < EPS of it, i.e. the same lattice up to the label tolerance. The verifier often spreads its
  mass over several nearly identical candidates; summing them gives a confidence that matches the observed accuracy.
- `threshold_for(conf, ok, target)`: the lowest threshold whose rate of wrong answers (answer given and wrong, over
  all maps) is at most `target`. It is chosen on the calibration set, then applied unchanged to the test set.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fourier"))
from lattice_fourier import _SL2Z  # noqa: E402
from rule_match import EPS  # noqa: E402


def dist_F(A, Bm):
    """d_F between every basis of A [n, 2, 2] and every basis of Bm [m, 2, 2] -> [n, m]."""
    A = np.where((np.linalg.det(A) > 0)[:, None, None], A, A[:, :, ::-1])
    Bm = np.where((np.linalg.det(Bm) > 0)[:, None, None], Bm, Bm[:, :, ::-1])
    M = np.einsum("aij,gjk,bkl->abgil", A, _SL2Z, np.linalg.inv(Bm))
    return np.sqrt(((M - np.eye(2)) ** 2).sum((-1, -2))).min(-1)


class Neighbors:
    """Candidates within d_F < EPS of a given candidate, for a ragged data file (off, T)."""

    def __init__(self, data):
        self.off, self.T, self.cache = data["off"], data["T"], {}

    def row(self, i, j):
        if (i, j) not in self.cache:
            a, b = int(self.off[i]), int(self.off[i + 1])
            Tj, T = self.T[a + j][None], self.T[a:b]
            self.cache[(i, j)] = (dist_F(Tj, T)[0] < EPS) | (dist_F(T, Tj)[:, 0] < EPS)
        return self.cache[(i, j)]


def confidence(pc, data, nb):
    """(confidence, correct) per map, from the candidate probabilities pc [C] of a ragged file."""
    off, y = data["off"], data["y"]
    M = len(off) - 1
    conf, ok = np.full(M, -1.0), np.zeros(M, bool)
    for i in range(M):
        s = slice(int(off[i]), int(off[i + 1]))
        p = pc[s]
        if not len(p):
            continue
        j = int(p.argmax())
        conf[i] = float(nb.row(i, j) @ p)
        ok[i] = bool(y[s][j])
    return conf, ok


def threshold_for(conf, ok, target):
    o = np.argsort(-conf, kind="stable")
    c, bad = conf[o], np.cumsum(~ok[o]) / len(conf)
    last = np.r_[c[1:] != c[:-1], True]                   # only cut between two distinct values
    good = last & (bad <= target)
    return float(c[good].min()) if good.any() else np.inf
