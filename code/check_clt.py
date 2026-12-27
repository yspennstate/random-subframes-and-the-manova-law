"""Covariance of the traces Q_r = tr (Y - alpha)^r against the predicted limit.

Prediction: cov(Q_r, Q_s) / n -> sum over partitions pi of the positions of two
cycles, without singletons and joining the cycles, of kappa_pi * gamma^h_pi,
where h_pi counts the series classes of edges of the graph H_pi.
Frame: a random set of n/4 characters of Z/n.
Usage: python check_clt.py
"""
from itertools import combinations

import numpy as np


def set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]
        yield [[first]] + part


def cumulants(alpha, order):
    """Cumulants of xi - alpha for a Bernoulli xi of mean alpha."""
    mom = [1.0] + [alpha * (1 - alpha) ** k + (1 - alpha) * (-alpha) ** k for k in range(1, order + 1)]
    kap = [0.0] * (order + 1)
    for n in range(1, order + 1):
        acc, binom = mom[n], 1
        for k in range(1, n):
            acc -= binom * kap[k] * mom[n - k]
            binom = binom * (n - k) // k
        kap[n] = acc
    return kap


def connected(nv, edges):
    parent = list(range(nv))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    return len({find(v) for v in range(nv)}) == 1


def series_classes(nv, edges):
    parent = list(range(len(edges)))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for i, j in combinations(range(len(edges)), 2):
        rest = [e for k, e in enumerate(edges) if k not in (i, j)]
        if not connected(nv, rest):
            parent[find(i)] = find(j)
    return len({find(i) for i in range(len(edges))})


def predicted(r, s, alpha, gamma):
    kap = cumulants(alpha, r + s)
    total = 0.0
    for part in set_partitions(list(range(r + s))):
        if any(len(b) == 1 for b in part):
            continue
        if not any(min(b) < r <= max(b) for b in part):
            continue
        block = {x: i for i, b in enumerate(part) for x in b}
        edges = [(block[i], block[(i + 1) % r]) for i in range(r)]
        edges += [(block[r + i], block[r + (i + 1) % s]) for i in range(s)]
        weight = 1.0
        for b in part:
            weight *= kap[len(b)]
        total += weight * gamma ** series_classes(len(part), edges)
    return total


def main():
    n, d, alpha, trials, top = 1024, 256, 0.3, 3000, 4
    gamma = d / n
    rng = np.random.default_rng(7)
    s = rng.choice(n, d, replace=False)
    v = np.exp(2j * np.pi * np.outer(np.arange(n), s) / n) / np.sqrt(d)
    gram = np.abs(v @ v.conj().T) ** 2
    np.fill_diagonal(gram, 0)
    print("n=%d d=%d alpha=%.2f eps=%.4f trials=%d" % (n, d, alpha, (gram ** 2).sum() / n, trials))
    traces = np.zeros((trials, top))
    for t in range(trials):
        w = v[rng.random(n) < alpha]
        ev = np.linalg.eigvalsh(gamma * (w.conj().T @ w)) - alpha
        traces[t] = [np.sum(ev ** r) for r in range(1, top + 1)]
    cov = np.cov(traces.T) / n
    print("  r s   predicted    observed   std.err")
    z = (traces - traces.mean(axis=0)) / np.sqrt(n)
    for r in range(1, top + 1):
        for q in range(r, top + 1):
            se = np.std(z[:, r - 1] * z[:, q - 1]) / np.sqrt(trials)
            print("  %d %d  %10.3e  %10.3e  %8.1e" % (r, q, predicted(r, q, alpha, gamma), cov[r - 1, q - 1], se))
    std = z / z.std(axis=0)
    print("  skewness        " + " ".join("%6.3f" % x for x in (std ** 3).mean(axis=0)))
    print("  excess kurtosis " + " ".join("%6.3f" % x for x in (std ** 4).mean(axis=0) - 3))


if __name__ == "__main__":
    main()
