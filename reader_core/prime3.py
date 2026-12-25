"""Prime three: the zero set of a rival, its parent, and the 146 x 4 interior lifts.

Every function works with exact integers and Fractions. A parent G is an even Gram matrix of rank nine; the lift
along a line <u> of R_G = ker(G mod 3) is L_u = Z^9 + Z u/3 with the form 3G, written in the basis given by the
columns of T (identity with column i replaced by u/3, i the first index with u_i = 1), so H_u = 3 T^T G T.
License: MIT (see LICENSES/MIT.txt).
"""
from fractions import Fraction
from itertools import product

from . import linalg as L

N = 9


def rank_one_mod3(h):
    """(c, l) with h = c l l^T mod 3 (l normalized: first nonzero entry 1), or None."""
    i = next((k for k in range(N) if h[k][k] % 3), None)  # c l_k^2 != 0 for some k when the rank is one
    if i is None:
        return None
    row = [x % 3 for x in h[i]]
    f = next(x for x in row if x)
    l_vec = [(x * pow(f, -1, 3)) % 3 for x in row]
    for c in (1, 2):
        if all((h[a][b] - c * l_vec[a] * l_vec[b]) % 3 == 0 for a in range(N) for b in range(N)):
            return c, l_vec
    return None


def radical_lines(g):
    """The four lines of the plane ker(g mod 3): representatives in {-1,0,1}^9 with first nonzero entry +1,
    sorted lexicographically (label l = position). Raises if the radical is not a plane."""
    ker = L.kernel_mod_p(g, 3)
    if len(ker) != 2:
        raise ValueError(f"ker(G mod 3) has dimension {len(ker)}, not 2")
    reps = set()
    for a, b in product(range(3), repeat=2):
        if (a, b) == (0, 0):
            continue
        v = [(a * x + b * y) % 3 for x, y in zip(ker[0], ker[1])]
        v = [x - 3 if x == 2 else x for x in v]
        if next(x for x in v if x) == -1:
            v = [-x for x in v]
        reps.add(tuple(v))
    reps = sorted(reps)
    if len(reps) != 4:
        raise AssertionError("a plane over F_3 has four lines")
    return [list(r) for r in reps]


def unit_value(g, u):
    """q(u) = (u^T G u / 2) / 3 mod 3 for u in the radical (well defined on the line)."""
    e = L.quad(g, u)
    if e % 2:
        raise ValueError("odd norm on an even lattice")
    e //= 2
    if e % 3:
        raise ValueError("u is not in the radical")
    return (e // 3) % 3


def lift(g, u):
    """(i, T, H_u) for the line <u>, u normalized with u_i = 1 at the first nonzero index i."""
    i = next(k for k in range(N) if u[k])
    if u[i] != 1:
        raise ValueError("representative not normalized")
    t = [[Fraction(int(r == c)) for c in range(N)] for r in range(N)]
    for r in range(N):
        t[r][i] = Fraction(u[r], 3)
    hf = L.gram_change(g, t)
    h = [[3 * x for x in r] for r in hf]
    if any(x.denominator != 1 for r in h for x in r):
        raise AssertionError("lift Gram not integral")
    return i, t, [[int(x) for x in r] for r in h]


def first_unequal(a, b):
    return next((k for k in range(len(a)) if a[k] != b[k]), None)


class ShortVectors:
    """Nonzero vectors with e <= T (T raised until they span rank nine) and an isometry-invariant fingerprint per
    vector: (e(x), sorted inner products with all short vectors)."""

    def __init__(self, h, t_min):
        self.h = h
        t = t_min
        while True:
            vs = [(x, e) for x, e in L.vectors_upto(h, t) if e > 0]
            if _rank([x for x, _ in vs]) == N:
                break
            t += 1
        self.T = t
        self.vs = [x for x, _ in vs]
        self.e = [e for _, e in vs]
        hv = [[sum(h[i][j] * x[j] for j in range(N)) for i in range(N)] for x in self.vs]
        self.ip = [[sum(a * b for a, b in zip(hx, y)) for y in self.vs] for hx in hv]
        self.fp = [(self.e[k], tuple(sorted(self.ip[k]))) for k in range(len(self.vs))]
        self.key = (self.T, tuple(sorted(self.fp)))


def _rank(vs):
    rows = [[Fraction(x) for x in v] for v in vs]
    r = 0
    for c in range(N):
        p = next((k for k in range(r, len(rows)) if rows[k][c] != 0), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        for k in range(len(rows)):
            if k != r and rows[k][c] != 0:
                f = rows[k][c] / rows[r][c]
                rows[k] = [a - f * b for a, b in zip(rows[k], rows[r])]
        r += 1
    return r


def find_isometry(a, b):
    """Integral Z with Z^T H_b Z = H_a and det Z = +-1 (a-coordinates -> b-coordinates), or None. Exhaustive over
    the images of nine independent short vectors of a, so None proves non-isometry."""
    if a.key != b.key:
        return None
    n_a = len(a.vs)
    count = {k: sum(1 for m in range(len(b.vs)) if b.fp[m] == a.fp[k]) for k in range(n_a)}
    order = sorted(range(n_a), key=lambda k: (count[k], a.e[k], k))
    basis = []
    for k in order:
        if _rank([a.vs[j] for j in basis] + [a.vs[k]]) > len(basis):
            basis.append(k)
        if len(basis) == N:
            break
    bm_inv = L.inverse([[a.vs[k][r] for k in basis] for r in range(N)])
    chosen = []

    def rec(d):
        if d == N:
            z = L.matmul([[b.vs[m][r] for m in chosen] for r in range(N)], bm_inv)
            if any(x.denominator != 1 for r in z for x in r):
                return None
            z = [[int(x) for x in r] for r in z]
            if L.gram_change(b.h, z) != a.h or abs(L.det_bareiss(z)) != 1:
                return None
            return z
        k = basis[d]
        for m in range(len(b.vs)):
            if b.fp[m] != a.fp[k] or any(b.ip[m][chosen[j]] != a.ip[k][basis[j]] for j in range(d)):
                continue
            chosen.append(m)
            r = rec(d + 1)
            chosen.pop()
            if r is not None:
                return r
        return None

    return rec(0)


def is_isometry(z, h_from, h_to):
    return (all(type(x) is int for r in z for x in r) and len(z) == N and all(len(r) == N for r in z)
            and abs(L.det_bareiss(z)) == 1 and L.gram_change(h_to, z) == h_from)
