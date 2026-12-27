"""Harmonic frames on (Z/2)^t whose frequency set contains the annihilator of a subgroup.

Checks: the coherence against (1-g)/(g(l-1)), and the extreme eigenvalues of
Y (d/n times the frame operator of a random subframe) against the edges of the
MANOVA law.
Usage: python check_edges.py
"""
import numpy as np


def walsh(t):
    h = np.array([[1.0]])
    for _ in range(t):
        h = np.block([[h, h], [h, -h]])
    return h


def edges(a, g):
    lo = (np.sqrt(a * (1 - g)) - np.sqrt(g * (1 - a))) ** 2
    hi = (np.sqrt(a * (1 - g)) + np.sqrt(g * (1 - a))) ** 2
    return lo, hi


def run(t, ell, g, a, rng, draws=8):
    n = 2 ** t
    chars = walsh(t)
    # subgroup L = {0..ell-1}; a character chi_s is trivial on L iff s has its low bits zero
    ann = np.arange(0, n, ell)
    rest = np.setdiff1d(np.arange(n), ann)
    d = int(np.floor(g * n))
    s = np.concatenate([ann, rng.choice(rest, d - ann.size, replace=False)])
    v = chars[:, s] / np.sqrt(d)                      # rows are the unit vectors
    mu = np.abs(chars[:, s].sum(axis=1))[1:].max() / d
    gn = d / n
    print("n=%d l=%d d=%d alpha=%.2f coherence=%.4f formula=%.4f" %
          (n, ell, d, a, mu, (1 - gn) / (gn * (ell - 1))))
    lo, hi = edges(a, gn)
    print("  MANOVA edges %.4f %.4f" % (lo, hi))
    for _ in range(draws):
        keep = rng.random(n) < a
        y = gn * v[keep].T @ v[keep]
        ev = np.linalg.eigvalsh(y)
        blocks = keep.reshape(n // ell, ell).sum(axis=1)
        k = int(keep.sum())
        nonzero = ev[-min(k, d):]
        print("  cosets kept %3d removed %3d  smallest %.4f largest %.6f  outside [lo,hi]: %d" %
              ((blocks == ell).sum(), (blocks == 0).sum(), nonzero[0], ev[-1],
               int(((nonzero > hi + 0.02) | (nonzero < lo - 0.02)).sum())))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    run(10, 4, 0.3, 0.5, rng)
    run(10, 8, 0.3, 0.5, rng)
    run(10, 8, 0.25, 0.4, rng, draws=4)
