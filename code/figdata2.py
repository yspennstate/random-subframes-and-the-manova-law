"""Data for the figures on Proposition prop:edges and Theorem thm:clt.

Writes figdata2.tex (pgfplots coordinate lists). numpy only.
Usage: python figdata2.py
"""
import numpy as np

import check_clt
import check_edges
import figdata

OUT = []


def define(name, pts):
    OUT.append("\\def\\%s{%s}" % (name, " ".join("(%.6g,%.6g)" % p for p in pts)))


def coset_frame(t, ell, g, rng):
    """Unit vectors (rows) of the frame of Proposition prop:edges on (Z/2)^t."""
    n = 2 ** t
    chars = check_edges.walsh(t)
    ann = np.arange(0, n, ell)
    rest = np.setdiff1d(np.arange(n), ann)
    d = int(np.floor(g * n))
    s = np.concatenate([ann, rng.choice(rest, d - ann.size, replace=False)])
    return chars[:, s] / np.sqrt(d)


def edge_data():
    rng = np.random.default_rng(3)
    n, g, bins = 1024, 0.3, 40
    at_one, at_zero, pooled = [], [], []
    for ell in (4, 8):
        v = coset_frame(10, ell, g, rng)
        gn = v.shape[1] / n
        for a in (0.4, 0.5, 0.6):
            for _ in range(8):
                keep = rng.random(n) < a
                ev = np.linalg.eigvalsh(gn * v[keep].T @ v[keep])
                whole = keep.reshape(n // ell, ell).sum(axis=1)
                ones, zeros = int((ev > 1 - 1e-8).sum()), int((ev < 1e-8).sum())
                at_one.append(((whole == ell).sum(), ones))
                at_zero.append(((whole == 0).sum(), zeros))
                if ell == 4 and a == 0.5:
                    pooled.append(ev)
    define("onepts", at_one)
    define("zeropts", at_zero)
    ev = np.clip(np.concatenate(pooled), 0.0, 1 - 1e-12)
    h, e = np.histogram(ev, bins=bins, range=(0.0, 1.0))
    define("edgehist", [(e[i], h[i] * bins / ev.size) for i in range(bins)] + [(1.0, 0.0)])
    gn = int(np.floor(g * n)) / n
    _, lo, hi = figdata.density(np.array([0.5]), 0.5, gn)
    x = (lo + hi) / 2 - (hi - lo) / 2 * np.cos(np.linspace(0.02, np.pi - 0.02, 120))
    define("edgecurve", list(zip(x, figdata.density(x, 0.5, gn)[0])))
    print("edges: max |ones - cosets kept| =", max(abs(a - b) for a, b in at_one),
          " max |zeros - cosets removed| =", max(abs(a - b) for a, b in at_zero))


def traces(V, a, trials, rng, top=4):
    """Q_1..Q_top for random subsets; V has orthonormal columns, rows index the frame."""
    out = np.zeros((trials, top))
    for t in range(trials):
        w = V[rng.random(V.shape[0]) < a]
        ev = np.linalg.eigvalsh(w.conj().T @ w) - a
        out[t] = [np.sum(ev ** r) for r in range(1, top + 1)]
    return out


def clt_data():
    rng = np.random.default_rng(11)
    n, d = 1024, 256
    gamma = d / n
    s = rng.choice(n, d, replace=False)
    chars = np.exp(2j * np.pi * np.outer(np.arange(n), s) / n) / np.sqrt(n)
    P = figdata.flat_diagonal(n)
    Q, _ = np.linalg.qr(P @ rng.standard_normal((n, d)))
    pairs = [(r, q) for r in range(1, 5) for q in range(r, 5)]
    pred = {p: check_clt.predicted(p[0], p[1], 0.3, gamma) for p in pairs}
    edges = np.linspace(-4, 4, 33)
    for key, V in (("chars", chars), ("rot", Q)):
        T = traces(V, 0.3, 3000, rng)
        cov = np.cov(T.T) / n
        define("cov" + key, [(abs(pred[p]), abs(cov[p[0] - 1, p[1] - 1])) for p in pairs])
        x = (T[:, 1] - T[:, 1].mean()) / np.sqrt(n * pred[(2, 2)])
        h, _ = np.histogram(x, bins=edges)
        define("clt" + key, [(edges[i], h[i] / (len(x) * 0.25)) for i in range(32)] + [(4.0, 0.0)])
        print(key, "var ratio Q2", x.var(), "largest rel. cov error",
              max(abs(cov[p[0] - 1, p[1] - 1] / pred[p] - 1) for p in pairs), flush=True)
    grid = np.linspace(0.05, 0.95, 91)
    shown = (((1, 1), "aa"), ((1, 3), "ac"), ((3, 3), "cc"))
    for (r, q), tag in shown:
        define("curve" + tag, [(a, check_clt.predicted(r, q, a, gamma)) for a in grid])
    obs = {tag: [] for _, tag in shown}
    for a in (0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9):
        cov = np.cov(traces(chars, a, 1000, rng, 3).T) / n
        for (r, q), tag in shown:
            obs[tag].append((a, cov[r - 1, q - 1]))
            print("alpha", a, tag, cov[r - 1, q - 1] / check_clt.predicted(r, q, a, gamma), flush=True)
    for tag, pts in obs.items():
        define("obs" + tag, pts)


if __name__ == "__main__":
    edge_data()
    clt_data()
    with open("figdata2.tex", "w", newline="\n") as fh:
        fh.write("\n".join(OUT) + "\n")
    print("wrote figdata2.tex")
