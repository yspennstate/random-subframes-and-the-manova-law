"""Test S_pi/d against g^(h-1) on frames with and without group structure."""
import itertools

import numpy as np


def partitions_no_singletons(r):
    def rec(i, blocks):
        if i == r:
            if all(len(b) > 1 for b in blocks):
                yield [list(b) for b in blocks]
            return
        for b in blocks:
            b.append(i)
            yield from rec(i + 1, blocks)
            b.pop()
        blocks.append([i])
        yield from rec(i + 1, blocks)
        blocks.pop()
    yield from rec(0, [])


def edges_of(blocks, r):
    where = {}
    for v, b in enumerate(blocks):
        for i in b:
            where[i] = v
    return [(where[i], where[(i + 1) % r]) for i in range(r)]


def connected(nv, edges):
    seen, stack = {0}, [0]
    while stack:
        x = stack.pop()
        for a, b in edges:
            for u, w in ((a, b), (b, a)):
                if u == x and w not in seen:
                    seen.add(w)
                    stack.append(w)
    return len(seen) == nv


def series_classes(nv, edges):
    r = len(edges)
    root = list(range(r))

    def find(x):
        while root[x] != x:
            x = root[x]
        return x

    for i, j in itertools.combinations(range(r), 2):
        if edges[i][0] == edges[i][1] or edges[j][0] == edges[j][1]:
            continue
        if not connected(nv, [e for k, e in enumerate(edges) if k not in (i, j)]):
            root[find(i)] = find(j)
    return len({find(i) for i in range(r)})


def graph_sum(P, edges):
    letters = "abcdefgh"
    terms = ",".join(letters[a] + letters[b] for a, b in edges)
    return np.einsum(terms + "->", *([P] * len(edges)), optimize="greedy").real


def two_bases(m, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((m, m)))
    I = np.eye(m)
    return 0.5 * np.block([[I, Q], [Q.T, I]])


def constant_diagonal(n, d, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    P = Q[:, :d] @ Q[:, :d].T
    g = d / n
    for _ in range(n):
        diag = np.diag(P) - g
        i, j = int(np.argmax(diag)), int(np.argmin(diag))
        if diag[i] < 1e-13:
            break
        lo, hi = 0.0, np.pi / 2
        for _ in range(60):
            th = 0.5 * (lo + hi)
            c, s = np.cos(th), np.sin(th)
            val = c * c * P[i, i] + s * s * P[j, j] - 2 * c * s * P[i, j]
            lo, hi = (th, hi) if val > g else (lo, th)
        c, s = np.cos(lo), np.sin(lo)
        G = np.eye(n)
        G[i, i] = G[j, j] = c
        G[i, j], G[j, i] = -s, s
        P = G @ P @ G.T
    return P


def harmonic(N, size, rng, group2=False):
    A = rng.choice(N, size=size, replace=False)
    if group2:
        bits = N.bit_length() - 1
        chars = np.array([[(-1) ** bin(k & x).count("1") for x in A] for k in range(2 ** bits)])
        return chars @ chars.T / N
    chars = np.exp(2j * np.pi * np.outer(np.arange(N), A) / N)
    return chars @ chars.conj().T / N


def report(name, P, rmax):
    n = P.shape[0]
    d = int(round(np.trace(P).real))
    g = d / n
    assert np.abs(P @ P - P).max() < 1e-8, "not a projection"
    assert np.abs(np.diag(P) - g).max() < 1e-8, "diagonal not constant"
    off = np.abs(P - np.diag(np.diag(P)))
    mu = off.max() / g
    worst = {}
    for r in range(2, rmax + 1):
        worst[r] = 0.0
        for blocks in partitions_no_singletons(r):
            edges = edges_of(blocks, r)
            h = series_classes(len(blocks), edges)
            err = abs(graph_sum(P, edges) / d - g ** (h - 1))
            worst[r] = max(worst[r], err)
    print("%-26s n=%3d g=%.3f mu=%.3f  max err by r: %s  err/mu at r=%d: %.3f" % (
        name, n, g, mu, " ".join("%.4f" % worst[r] for r in worst), rmax, max(worst.values()) / mu),
        flush=True)


rng = np.random.default_rng(20261225)
for m in (16, 32, 64):
    report("two bases, random orth", two_bases(m, rng), 6)
for n in (24, 48, 96):
    report("constant diagonal, d=n/4", constant_diagonal(n, n // 4, rng), 6)
for N in (32, 64, 96):
    report("harmonic Z/N composite", harmonic(N, N // 4, rng), 6)
for N in (32, 64, 128):
    report("harmonic (Z/2)^k", harmonic(N, N // 4, rng, group2=True), 6)
for N in (24, 48):
    report("r=8 harmonic Z/N", harmonic(N, N // 3, rng), 8)
report("r=8 constant diagonal", constant_diagonal(36, 9, rng), 8)
