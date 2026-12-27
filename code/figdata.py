"""Data for the figures. Writes figdata.tex (pgfplots coordinate lists). numpy only."""
import itertools

import numpy as np

rng = np.random.default_rng(20261225)
OUT = []


def define(name, pts):
    OUT.append("\\def\\%s{%s}" % (name, " ".join("(%.6g,%.6g)" % p for p in pts)))


def harmonic(A, N):
    """Projection with entries (1/N) sum_{x in A} e(x(k-l)/N); diagonal |A|/N."""
    col = np.fft.ifft(np.bincount(A, minlength=N).astype(float))
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    return col[idx]


def random_set(N, g=0.25):
    return harmonic(rng.choice(N, size=int(g * N), replace=False), N)


def interval(N, g=0.25):
    return harmonic(np.arange(int(g * N)), N)


def paley(p):
    """Symmetric conference frame: n = p+1 vectors in dimension n/2, p = 1 mod 4 prime."""
    chi = np.full(p, -1.0)
    chi[(np.arange(1, p) ** 2) % p] = 1.0
    chi[0] = 0.0
    n = p + 1
    C = np.ones((n, n))
    C[1:, 1:] = chi[(np.arange(p)[:, None] - np.arange(p)[None, :]) % p]
    np.fill_diagonal(C, 0.0)
    return 0.5 * (np.eye(n) + C / np.sqrt(p))


def flat_diagonal(n, g=0.25):
    """Random real projection, then plane rotations until the diagonal is constant."""
    d = int(round(g * n))
    Q, _ = np.linalg.qr(rng.standard_normal((n, d)))
    P = Q @ Q.T
    g = d / n
    for _ in range(2 * n):
        diag = np.diag(P) - g
        i, j = int(np.argmax(diag)), int(np.argmin(diag))
        if diag[i] < 1e-12 or diag[j] > -1e-12:
            break
        a, b, c = P[i, i] - g, P[j, j] - g, P[i, j]
        # a cos^2 - 2 c cos sin + b sin^2 = 0 in t = tan
        t = (c + np.sign(c if c else 1.0) * -np.sqrt(c * c - a * b)) / b
        cs = 1.0 / np.sqrt(1 + t * t)
        sn = t * cs
        ri, rj = P[i].copy(), P[j].copy()
        P[i], P[j] = cs * ri - sn * rj, sn * ri + cs * rj
        ci, cj = P[:, i].copy(), P[:, j].copy()
        P[:, i], P[:, j] = cs * ci - sn * cj, sn * ci + cs * cj
    assert np.abs(np.diag(P) - g).max() < 1e-8
    return P


def blocks(n, size=4):
    return np.kron(np.eye(n // size), np.full((size, size), 1.0 / size))


def mostly_good(n):
    """Random set frame plus about sqrt(n) vectors in coherent blocks of four."""
    m = 4 * max(1, int(np.sqrt(n) / 4))
    P = np.zeros((n, n), complex)
    P[: n - m, : n - m] = random_set(n - m)
    P[n - m:, n - m:] = blocks(m)
    return P


def mu_eps(P):
    n = P.shape[0]
    g = np.trace(P).real / n
    off = np.abs(P - np.diag(np.diag(P))) / g
    return float(off.max()), float((off ** 4).sum() / n)


def frame(P):
    """Orthonormal columns spanning the range of the projection P."""
    n = P.shape[0]
    d = int(round(np.trace(P).real))
    Q, _ = np.linalg.qr(P @ rng.standard_normal((n, d)))
    assert np.abs(P @ Q - Q).max() < 1e-7
    return Q


def fourth_excess(P, a):
    """Exact E tr(P(D - a))^4 / d minus the value for a free compression."""
    g = float(np.trace(P).real) / P.shape[0]
    d = g * P.shape[0]
    sig = a * (1 - a)
    A2 = np.abs(P) ** 2
    diag = np.diag(P).real
    off = A2 - np.diag(np.diag(A2))
    same = sig * (1 - 3 * sig) * np.sum(diag ** 4)
    pairs = 2 * np.sum(off * np.outer(diag, diag)) + np.sum(off ** 2)
    base = sig * (1 - 6 * sig) * g ** 3 + sig ** 2 * (2 * g ** 2 + g ** 3)
    return float((same + sig ** 2 * pairs) / d - base)


def spectrum(V, a):
    """Eigenvalues of P D P on the range of P."""
    keep = rng.random(V.shape[0]) < a
    W = V[keep]
    return np.linalg.eigvalsh(W.conj().T @ W)


def density(x, a, g):
    lo = (np.sqrt(a * (1 - g)) - np.sqrt(g * (1 - a))) ** 2
    hi = (np.sqrt(a * (1 - g)) + np.sqrt(g * (1 - a))) ** 2
    y = np.zeros_like(x)
    ins = (x > lo) & (x < hi)
    y[ins] = np.sqrt((x[ins] - lo) * (hi - x[ins])) / (2 * np.pi * g * x[ins] * (1 - x[ins]))
    return y, lo, hi


def manova_cdf(a, g, grid):
    lo = density(np.array([0.5]), a, g)[1]
    hi = density(np.array([0.5]), a, g)[2]
    th = np.linspace(0, np.pi, 4001)
    x = (lo + hi) / 2 - (hi - lo) / 2 * np.cos(th)
    y, _, _ = density(x, a, g)
    f = np.nan_to_num(y * (hi - lo) / 2 * np.sin(th))
    cum = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(th))])
    atom0 = max(0.0, 1 - a / g)
    atom1 = max(0.0, (a + g - 1) / g)
    out = atom0 + np.interp(grid, x, cum, left=0.0, right=cum[-1])
    out[grid >= 1 - 1e-9] += atom1
    return out


def distance(ev, a, g):
    ev = np.sort(ev)
    d = len(ev)
    F = manova_cdf(a, g, ev)
    return float(max(np.abs(F - np.arange(1, d + 1) / d).max(), np.abs(F - np.arange(d) / d).max()))


def histogram(name, ev, lo=0.0, hi=1.0, bins=40):
    h, e = np.histogram(np.clip(ev.real, lo, hi - 1e-12), bins=bins, range=(lo, hi))
    w = (hi - lo) / bins
    define(name, [(e[i], h[i] / (len(ev) * w)) for i in range(bins)] + [(hi, 0.0)])


def curve(name, a, g):
    _, lo, hi = density(np.array([0.5]), a, g)
    x = (lo + hi) / 2 - (hi - lo) / 2 * np.cos(np.linspace(0.02, np.pi - 0.02, 120))
    y, _, _ = density(x, a, g)
    define(name, list(zip(x, y)))


FAMILIES = {
    "rand": (random_set, [64, 128, 256, 512, 1024]),
    "int": (interval, [64, 128, 256, 512, 1024]),
    "flat": (flat_diagonal, [64, 128, 256, 512, 1024]),
    "good": (mostly_good, [64, 128, 256, 512, 1024]),
    "blk": (blocks, [64, 128, 256, 512, 1024]),
    "pal": (paley, [61, 113, 257, 509, 1021]),
}


def main():
    excess = []
    for key, (make, sizes) in FAMILIES.items():
        mus, eps_, dist = [], [], []
        for s in sizes:
            P = make(s)
            n = P.shape[0]
            g = float(np.trace(P).real) / n
            mu, eps = mu_eps(P)
            mus.append((n, mu))
            eps_.append((n, eps))
            a = 0.5
            draws = 12
            V = frame(P)
            dist.append((n, float(np.mean([distance(spectrum(V, a), a, g) for _ in range(draws)]))))
            excess.append(((a * (1 - a)) ** 2 * g ** 3 * eps, fourth_excess(P, a)))
            print(key, n, round(g, 3), mu, eps, dist[-1][1], flush=True)
        define("mu" + key, mus)
        define("eps" + key, eps_)
        define("dist" + key, dist)
    define("excesspts", excess)

    for name, P, a in (("flat", flat_diagonal(1024), 0.5), ("pal", paley(1021), 0.3),
                       ("good", mostly_good(1024), 0.5), ("blk", blocks(1024), 0.5),
                       ("int", interval(1024), 0.5)):
        g = float(np.trace(P).real) / P.shape[0]
        V = frame(P)
        ev = np.concatenate([spectrum(V, a) for _ in range(3)])
        if name in ("blk", "good"):  # bins centred on the multiples of 1/4, where the atoms are
            histogram("hist" + name, ev, -0.0125, 1.0125, 41)
        else:
            histogram("hist" + name, ev)
        curve("curve" + name, a, g)

    # general matrix: a three valued diagonal turned by a Walsh matrix, against the unturned one
    k = 10
    n = 2 ** k
    H = np.array([[1.0]])
    for _ in range(k):
        H = np.block([[H, H], [H, -H]])
    H /= np.sqrt(n)
    lam = rng.permutation(np.repeat([-1.0, 0.0, 1.0], [n // 3, n - 2 * (n // 3), n // 3]))
    Q, R = np.linalg.qr(rng.standard_normal((n, n)))
    Q = Q * np.sign(np.diag(R))
    keep = (rng.random(n) < 0.5).astype(float)
    for name, A in (("walsh", (H * lam) @ H.T), ("haar", (Q * lam) @ Q.T), ("diagA", np.diag(lam))):
        ev = np.linalg.eigvalsh(A * np.outer(keep, keep))
        histogram("free" + name, ev, -1.001, 1.001, 33)  # odd count, so the atom at 0 is a bin centre

    open("figdata.tex", "w", newline="\n").write("\n".join(OUT) + "\n")
    print("written")


if __name__ == "__main__":
    main()
