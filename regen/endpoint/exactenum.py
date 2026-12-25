# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The authors. Licensed under the MIT License (see LICENSE.md at the package root).
"""Exact integer helpers: determinants, Schur-complement data and an exact enumerator of
short vectors (every leaf re-evaluated directly). No floating point."""

from fractions import Fraction
from math import isqrt


def det_int(G):
    """Exact determinant by Fraction elimination."""
    n = len(G)
    A = [[Fraction(v) for v in row] for row in G]
    det = Fraction(1)
    for c in range(n):
        piv = None
        for r in range(c, n):
            if A[r][c] != 0:
                piv = r
                break
        if piv is None:
            return 0
        if piv != c:
            A[c], A[piv] = A[piv], A[c]
            det = -det
        det *= A[c][c]
        for r in range(c + 1, n):
            if A[r][c] != 0:
                f = A[r][c] / A[c][c]
                for k in range(c, n):
                    A[r][k] -= f * A[c][k]
    assert det.denominator == 1
    return int(det)


def schur_data(G):
    """Return (D, N) with D[i] = det G[0:i,0:i] for i = 0..n and N[i] = D_i * S_i (integral),
    S_i indexed by original indices i..n-1 (stored as full n x n with zeros outside)."""
    n = len(G)
    D = [1] + [det_int([row[:i] for row in G[:i]]) for i in range(1, n + 1)]
    for i in range(1, n + 1):
        if D[i] <= 0:
            raise ValueError('not positive definite: leading minor %d = %d' % (i, D[i]))
    N = []
    for i in range(n):
        # S_i = G_tt - G_tf G_ff^{-1} G_ft with f = 0..i-1, t = i..n-1
        if i == 0:
            S = [[Fraction(G[a][b]) for b in range(n)] for a in range(n)]
        else:
            Gff = [[Fraction(G[a][b]) for b in range(i)] for a in range(i)]
            inv = mat_inv_frac(Gff)
            S = [[Fraction(0)] * n for _ in range(n)]
            for a in range(i, n):
                for b in range(i, n):
                    s = Fraction(G[a][b])
                    for u in range(i):
                        if G[a][u] == 0:
                            continue
                        for v in range(i):
                            if G[v][b] != 0 and inv[u][v] != 0:
                                s -= G[a][u] * inv[u][v] * G[v][b]
                    S[a][b] = s
        Ni = [[0] * n for _ in range(n)]
        for a in range(i, n):
            for b in range(i, n):
                val = S[a][b] * D[i]
                assert val.denominator == 1, 'N_i not integral'
                Ni[a][b] = int(val)
        assert Ni[i][i] == D[i + 1], 'pivot identity failed'
        N.append(Ni)
    return D, N


def mat_inv_frac(A):
    n = len(A)
    M = [list(map(Fraction, row)) + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(A)]
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        M[c] = [v / pv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [row[n:] for row in M]


def qform(G, x):
    n = len(G)
    return sum(G[a][b] * x[a] * x[b] for a in range(n) for b in range(n))


def short_vectors(G, bound, D=None, N=None):
    """All x in Z^n with x^T G x <= bound (signed, zero included). Returns list of (tuple x, norm)."""
    n = len(G)
    if D is None:
        D, N = schur_data(G)
    out = []
    x = [0] * n

    def rec(i, E_next):
        # E_next = E_{i+1} for the fixed tail x[i+1..n-1]
        Di, Di1 = D[i], D[i + 1]
        Delta = Di * (Di1 * bound - E_next)
        if Delta < 0:
            return
        r = isqrt(Delta)
        p = 0
        Ni = N[i]
        for j in range(i + 1, n):
            if x[j]:
                p += Ni[i][j] * x[j]
        # |Di1*xi + p| <= r  <=>  ceil((-p-r)/Di1) <= xi <= floor((r-p)/Di1)
        lo = -((p + r) // Di1)
        hi = (r - p) // Di1
        for xi in range(lo, hi + 1):
            t = Di1 * xi + p
            num = t * t + Di * E_next
            assert num % Di1 == 0
            Ei = num // Di1
            if Ei > Di * bound:
                raise AssertionError('range error')
            x[i] = xi
            if i == 0:
                out.append((tuple(x), Ei))
            else:
                rec(i - 1, Ei)
        x[i] = 0

    rec(n - 1, 0)
    # direct re-evaluation of every leaf
    for v, e in out:
        assert qform(G, v) == e and e <= bound
    return out


def upper_to_full(upper, n=9):
    G = [[0] * n for _ in range(n)]
    k = 0
    for i in range(n):
        for j in range(i, n):
            G[i][j] = G[j][i] = upper[k]
            k += 1
    assert k == len(upper)
    return G


def full_to_upper(G):
    n = len(G)
    return [G[i][j] for i in range(n) for j in range(i, n)]


def hnf_upper_columns(cols, n=9):
    """K3 key: the unique upper-triangular integer A whose columns generate the lattice spanned by
    the given integer column vectors (full rank), A_ii > 0, 0 <= A_ij < A_ii for j > i.
    Input: list of column vectors (each length n). Output: A as a list of rows."""
    # Work with row-style: we want columns generating L; transpose problem.
    # Build lattice basis by integer elimination from the bottom row up (column operations).
    vecs = [list(c) for c in cols]
    basis = [None] * n  # basis[i] = column with last nonzero entry in row i
    for i in range(n - 1, -1, -1):
        # among vecs with zero entries below row i, combine to gcd in row i
        cand = [v for v in vecs if all(v[k] == 0 for k in range(i + 1, n))]
        rest = [v for v in vecs if not all(v[k] == 0 for k in range(i + 1, n))]
        assert not rest
        # Euclid on row i
        nz = [v for v in cand if v[i] != 0]
        zero = [v for v in cand if v[i] == 0]
        while len(nz) > 1:
            nz.sort(key=lambda v: abs(v[i]))
            a = nz[0]
            newnz = [a]
            for v in nz[1:]:
                q = v[i] // a[i]
                w = [vv - q * aa for vv, aa in zip(v, a)]
                if w[i] != 0:
                    newnz.append(w)
                else:
                    zero.append(w)
            nz = newnz
        if not nz:
            raise ValueError('not full rank')
        b = nz[0]
        if b[i] < 0:
            b = [-v for v in b]
        basis[i] = b
        vecs = [v for v in zero if any(v)]
    # now vecs must be empty (all reduced to zero)
    assert not vecs
    # reduce: for j > i, 0 <= A_ij < A_ii, using column i (last nonzero at row i)
    A_cols = basis
    for j in range(n):
        for i in range(j - 1, -1, -1):
            q = A_cols[j][i] // A_cols[i][i]
            if q:
                A_cols[j] = [a - q * b for a, b in zip(A_cols[j], A_cols[i])]
    A = [[A_cols[j][i] for j in range(n)] for i in range(n)]
    for i in range(n):
        assert A[i][i] > 0
        for j in range(n):
            if j < i:
                assert A[i][j] == 0
            elif j > i:
                assert 0 <= A[i][j] < A[i][i]
    return A


def rref_f2_rows(rows, n=9):
    """K3 key of a binary subspace: rows given as int bitmasks with coordinate 0 = bit 2^(n-1).
    Returns sorted list of 9-char strings c0..c8 of the reduced row echelon form."""
    # Gaussian elimination with pivots = leading (most significant) bit = first coordinate
    M = [r for r in rows if r]
    piv_rows = []
    for bit in range(n - 1, -1, -1):
        mask = 1 << bit
        pr = None
        for k, r in enumerate(M):
            if r & mask:
                pr = k
                break
        if pr is None:
            continue
        p = M.pop(pr)
        M = [r ^ p if r & mask else r for r in M]
        piv_rows = [r ^ p if r & mask else r for r in piv_rows]
        piv_rows.append(p)
        M = [r for r in M if r]
    assert not M
    piv_rows.sort(reverse=True)  # larger int = earlier pivot (coordinate 0 is the top bit)
    return [format(r, '0%db' % n) for r in piv_rows]
