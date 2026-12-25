# SPDX-License-Identifier: MIT
# Copyright (c) 2026 bigjokker
"""Exact lattice helpers (standard library only; Fractions where division is needed).

Conventions: a Gram matrix A is a list of rows of Python ints (bilinear Gram in the stated basis).
Vectors are lists of ints. Column HNF: upper triangular A with columns generating,
A[i][i] > 0 and 0 <= A[i][j] < A[i][i] for j > i.
"""
from fractions import Fraction
import math


# ---------------------------------------------------------------- basic matrices
def upper_to_full(upper, n=9):
    A = [[0] * n for _ in range(n)]
    k = 0
    for i in range(n):
        for j in range(i, n):
            A[i][j] = A[j][i] = int(upper[k])
            k += 1
    if k != len(upper):
        raise ValueError("upper length %d != %d" % (len(upper), k))
    return A


def full_to_upper(A):
    n = len(A)
    return [A[i][j] for i in range(n) for j in range(i, n)]


def transpose(A):
    return [list(r) for r in zip(*A)]


def matmul(A, B):
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def congruence(T, A):
    """T^t A T."""
    return matmul(matmul(transpose(T), A), T)


def is_symmetric(A):
    n = len(A)
    return all(A[i][j] == A[j][i] for i in range(n) for j in range(n))


def det_int(A):
    """Exact determinant of an integer matrix (Bareiss)."""
    n = len(A)
    M = [list(map(int, r)) for r in A]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if M[k][k] == 0:
            sw = None
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    sw = i
                    break
            if sw is None:
                return 0
            M[k], M[sw] = M[sw], M[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
        prev = M[k][k]
    return sign * M[n - 1][n - 1]


def leading_minors(A):
    return [det_int([row[:k] for row in A[:k]]) for k in range(1, len(A) + 1)]


def is_pos_def(A):
    return is_symmetric(A) and all(m > 0 for m in leading_minors(A))


def is_even(A):
    return all(A[i][i] % 2 == 0 for i in range(len(A)))


def inverse_frac(A):
    n = len(A)
    M = [[Fraction(A[i][j]) for j in range(n)] + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [row[n:] for row in M]


# ---------------------------------------------------------------- modular linear algebra
def rref_mod_p(rows, p):
    """Row-reduce a list of integer rows mod p; returns (rref rows, pivot columns)."""
    M = [[x % p for x in r] for r in rows]
    piv = []
    r = 0
    ncol = len(M[0]) if M else 0
    for c in range(ncol):
        sel = None
        for i in range(r, len(M)):
            if M[i][c] % p:
                sel = i
                break
        if sel is None:
            continue
        M[r], M[sel] = M[sel], M[r]
        inv = pow(M[r][c], -1, p)
        M[r] = [(x * inv) % p for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(a - f * b) % p for a, b in zip(M[i], M[r])]
        piv.append(c)
        r += 1
        if r == len(M):
            break
    return M[:r], piv


def rank_mod_p(A, p):
    return len(rref_mod_p(A, p)[0])


def kernel_mod_p(A, p):
    """Basis (list of vectors) of {x : A x = 0 mod p}."""
    R, piv = rref_mod_p(A, p)
    n = len(A[0])
    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        x = [0] * n
        x[f] = 1
        for i, c in enumerate(piv):
            x[c] = (-R[i][f]) % p
        basis.append(x)
    return basis


# ---------------------------------------------------------------- HNF of a full-rank lattice in Z^n
def hnf_columns(gens, n):
    """gens: list of integer vectors (length n) generating a full-rank sublattice of Z^n.
    Returns the K3 column HNF as a matrix (list of rows) whose columns are the basis."""
    cols = [list(map(int, g)) for g in gens]
    basis = [None] * n
    rest = cols
    for i in range(n - 1, -1, -1):
        # combine the i-th coordinates of rest into one column with entry g = gcd, others 0
        piv = None
        newrest = []
        for c in rest:
            if c[i] == 0:
                newrest.append(c)
                continue
            if piv is None:
                piv = c
                continue
            a, b = piv[i], c[i]
            # extended gcd column operation
            g, s, t = _egcd(a, b)
            u, v = -b // g, a // g
            p2 = [s * x + t * y for x, y in zip(piv, c)]
            c2 = [u * x + v * y for x, y in zip(piv, c)]
            piv = p2
            if any(c2):
                newrest.append(c2)
        if piv is None:
            raise ValueError("not full rank")
        if piv[i] < 0:
            piv = [-x for x in piv]
        basis[i] = piv
        rest = newrest
    # reduce above-diagonal entries: for column j, rows i < j
    for j in range(n):
        for i in range(j - 1, -1, -1):
            q = basis[j][i] // basis[i][i]
            if q:
                basis[j] = [x - q * y for x, y in zip(basis[j], basis[i])]
    return transpose(basis)  # rows; column j = basis[j]


def _egcd(a, b):
    if b == 0:
        return (abs(a), (1 if a >= 0 else -1), 0)
    x0, y0, x1, y1 = 1, 0, 0, 1
    aa, bb = a, b
    while bb:
        q = aa // bb
        aa, bb = bb, aa - q * bb
        x0, x1 = x1, x0 - q * x1
        y0, y1 = y1, y0 - q * y1
    if aa < 0:
        aa, x0, y0 = -aa, -x0, -y0
    return aa, x0, y0


# ---------------------------------------------------------------- p-adic Jordan splitting (exact)
def vp(x, p):
    """p-adic valuation of a nonzero Fraction or int (denominators prime to p allowed)."""
    x = Fraction(x)
    if x == 0:
        return math.inf
    v = 0
    num, den = x.numerator, x.denominator
    while num % p == 0:
        num //= p
        v += 1
    while den % p == 0:
        den //= p
        v -= 1
    return v


def legendre(a, p):
    a %= p
    if a == 0:
        return 0
    return 1 if pow(a, (p - 1) // 2, p) == 1 else -1


def unit_class(x, p):
    """Legendre symbol of the unit part of a Fraction x with v_p(x) = v."""
    x = Fraction(x)
    v = vp(x, p)
    num, den = x.numerator, x.denominator
    if v >= 0:
        num //= p ** v
    else:
        den //= p ** (-v)
    return legendre(num * den, p)


def jordan(A, p):
    """Exact Jordan splitting over Z_p (p prime). Returns list of blocks (v, size, data):
    for 1x1 blocks data = unit Fraction u (block p^v u); for 2x2 blocks (p = 2 only) data = the 2x2 Fraction
    matrix divided by 2^v (off-diagonal unit, diagonal even)."""
    n = len(A)
    M = [[Fraction(A[i][j]) for j in range(n)] for i in range(n)]
    active = list(range(n))
    blocks = []
    while active:
        best = None
        for i in active:
            for j in active:
                if M[i][j] != 0:
                    v = vp(M[i][j], p)
                    if best is None or v < best[0] or (v == best[0] and i == j and best[1] != best[2]):
                        best = (v, i, j)
        if best is None:
            raise ValueError("singular")
        v, i, j = best
        diag = [k for k in active if M[k][k] != 0 and vp(M[k][k], p) == v]
        if diag:
            i = diag[0]
            u = M[i][i]
            for k in active:
                if k != i and M[i][k] != 0:
                    f = M[i][k] / u
                    # f_k -> f_k - f e_i  (congruence on row/col k)
                    for t in range(n):
                        M[k][t] -= f * M[i][t]
                    for t in range(n):
                        M[t][k] -= f * M[t][i]
            blocks.append((v, 1, u / Fraction(p) ** v))
            active.remove(i)
            continue
        if p != 2:
            # replace e_i by e_i + e_j: diagonal gets valuation v
            for t in range(n):
                M[i][t] += M[j][t]
            for t in range(n):
                M[t][i] += M[t][j]
            continue
        # p = 2: split off the plane (i, j)
        a, b, c = M[i][i], M[i][j], M[j][j]
        d = a * c - b * b
        for k in active:
            if k in (i, j):
                continue
            yi, yj = M[i][k], M[j][k]
            if yi == 0 and yj == 0:
                continue
            al = (c * yi - b * yj) / d
            be = (-b * yi + a * yj) / d
            for t in range(n):
                M[k][t] -= al * M[i][t] + be * M[j][t]
            for t in range(n):
                M[t][k] -= al * M[t][i] + be * M[t][j]
        s = Fraction(2) ** v
        blocks.append((v, 2, ((a / s, b / s), (b / s, c / s))))
        active.remove(i)
        active.remove(j)
    return blocks


def jordan_summary(A, p):
    """Per scale v: rank, and at p = 2 the type ('odd'/'even'); at odd p the Legendre symbol of the unit
    part of the constituent determinant. Returns dict v -> dict."""
    out = {}
    for v, size, data in jordan(A, p):
        e = out.setdefault(v, {"rank": 0, "odd": False, "units": []})
        e["rank"] += size
        if size == 1:
            e["odd"] = True
            e["units"].append(data)
        else:
            (a, b), (_, c) = data
            e["units"].append(a * c - b * b)
    res = {}
    for v in sorted(out):
        e = out[v]
        if p == 2:
            res[v] = {"rank": e["rank"], "type": "odd" if e["odd"] else "even"}
        else:
            prod = Fraction(1)
            for u in e["units"]:
                prod *= u
            res[v] = {"rank": e["rank"], "char": unit_class(prod, p)}
    return res


def string_2(A, maxv=None):
    js = jordan_summary(A, 2)
    top = max(js) if maxv is None else maxv
    return [js[v]["rank"] if v in js else 0 for v in range(top + 1)], sorted(v for v in js if js[v]["type"] == "odd")


# ---------------------------------------------------------------- exact short-vector counts (Fractions)
def ldl(A):
    n = len(A)
    Q = [[Fraction(A[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            Q[j][i] = Q[i][j]
            Q[i][j] = Q[i][j] / Q[i][i]
        for k in range(i + 1, n):
            for l in range(k, n):
                Q[k][l] -= Q[k][i] * Q[i][l]
    q = [Q[i][i] for i in range(n)]
    mu = [[Q[i][j] if j > i else Fraction(0) for j in range(n)] for i in range(n)]
    return q, mu


def enum_vectors(A, bound):
    """All x in Z^n with x^t A x <= bound (exact). Returns list of (norm, x)."""
    n = len(A)
    q, mu = ldl(A)
    out = []
    x = [0] * n

    def rec(i, rem):
        c = -sum(mu[i][j] * x[j] for j in range(i + 1, n))
        # integers t with q[i] (t - c)^2 <= rem; search outward from floor(c)
        t0 = math.floor(c)
        for direction in (0, 1):
            t = t0 + direction if direction else t0
            step = 1 if direction else -1
            while True:
                d = Fraction(t) - c
                val = q[i] * d * d
                if val > rem:
                    break
                x[i] = t
                if i == 0:
                    nm = sum(A[a][b] * x[a] * x[b] for a in range(n) for b in range(n))
                    out.append((nm, list(x)))
                else:
                    rec(i - 1, rem - val)
                t += step
        x[i] = 0

    rec(n - 1, Fraction(bound))
    return out


def theta_counts(A, max_exponent, half=True):
    """Counts a(t), t = 0..max_exponent, of x with exponent t; exponent = x^tAx/2 if half else x^tAx.
    Zero counted once, x and -x separately. Raises if a half-integral exponent occurs when half=True."""
    bound = 2 * max_exponent if half else max_exponent
    cnt = [0] * (max_exponent + 1)
    for nm, x in enum_vectors(A, bound):
        if half:
            if nm % 2:
                raise ValueError("odd norm in half convention")
            cnt[nm // 2] += 1
        else:
            cnt[nm] += 1
    return cnt
