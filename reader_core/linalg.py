"""Exact lattice arithmetic (standard library only; every quantity is an int or a Fraction).

A lattice is given by the bilinear Gram matrix B (list of rows of ints) of a basis of Z^n. The exponent is
e(x) = x^T B x / 2. Counts include the zero vector once and x, -x separately; "through T" is inclusive.
License: MIT (see LICENSES/MIT.txt).
"""
from fractions import Fraction
from math import isqrt


def from_upper(upper, n=9):
    if len(upper) != n * (n + 1) // 2:
        raise ValueError("upper triangle has the wrong length")
    m = [[0] * n for _ in range(n)]
    k = 0
    for i in range(n):
        for j in range(i, n):
            v = upper[k]
            if type(v) is not int:
                raise ValueError("non-integer entry")
            m[i][j] = m[j][i] = v
            k += 1
    return m


def to_upper(m):
    n = len(m)
    return [m[i][j] for i in range(n) for j in range(i, n)]


def transpose(a):
    return [list(r) for r in zip(*a)]


def matmul(a, b):
    bt = transpose(b)
    return [[sum(x * y for x, y in zip(r, c)) for c in bt] for r in a]


def gram_change(g, t):
    """t^T g t (t may hold Fractions)."""
    return matmul(transpose(t), matmul(g, t))


def identity(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def is_symmetric(m):
    n = len(m)
    return all(m[i][j] == m[j][i] for i in range(n) for j in range(n))


def is_even(m):
    return all(m[i][i] % 2 == 0 for i in range(len(m)))


def det_bareiss(m):
    a = [list(r) for r in m]
    n = len(a)
    sign, prev = 1, 1
    for k in range(n - 1):
        if a[k][k] == 0:
            for r in range(k + 1, n):
                if a[r][k] != 0:
                    a[k], a[r] = a[r], a[k]
                    sign = -sign
                    break
            else:
                return 0
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) // prev
        prev = a[k][k]
    return sign * a[n - 1][n - 1]


def inverse(m):
    n = len(m)
    a = [[Fraction(x) for x in r] + [Fraction(int(i == j)) for j in range(n)] for i, r in enumerate(m)]
    for c in range(n):
        p = next(r for r in range(c, n) if a[r][c] != 0)
        a[c], a[p] = a[p], a[c]
        pv = a[c][c]
        a[c] = [x / pv for x in a[c]]
        for r in range(n):
            if r != c and a[r][c] != 0:
                f = a[r][c]
                a[r] = [x - f * y for x, y in zip(a[r], a[c])]
    return [r[n:] for r in a]


def ldl_pivots(m):
    """Pivots d_i of the symmetric LDL^T decomposition (Fractions); positive definite iff all > 0."""
    n = len(m)
    a = [[Fraction(x) for x in r] for r in m]
    piv = []
    for k in range(n):
        d = a[k][k]
        piv.append(d)
        if d == 0:
            return piv
        for i in range(k + 1, n):
            f = a[i][k] / d
            for j in range(k + 1, n):
                a[i][j] -= f * a[k][j]
    return piv


def is_positive_definite(m):
    return all(d > 0 for d in ldl_pivots(m))


def kernel_mod_p(m, p):
    """Basis (reduced row echelon) of {x in F_p^n : m x = 0 mod p}; m symmetric so left = right kernel."""
    n = len(m)
    a = [[x % p for x in r] for r in m]
    piv_cols, r = [], 0
    for c in range(n):
        pr = next((i for i in range(r, n) if a[i][c] % p), None)
        if pr is None:
            continue
        a[r], a[pr] = a[pr], a[r]
        inv = pow(a[r][c], -1, p)
        a[r] = [(x * inv) % p for x in a[r]]
        for i in range(n):
            if i != r and a[i][c]:
                f = a[i][c]
                a[i] = [(x - f * y) % p for x, y in zip(a[i], a[r])]
        piv_cols.append(c)
        r += 1
    free = [c for c in range(n) if c not in piv_cols]
    basis = []
    for fc in free:
        v = [0] * n
        v[fc] = 1
        for i, pc in enumerate(piv_cols):
            v[pc] = (-a[i][fc]) % p
        basis.append(v)
    return basis


def lll_gram(g, delta=Fraction(3, 4)):
    """LLL reduction of a positive definite Gram matrix. Returns (u, g2) with g2 = u^T g u, u unimodular (columns =
    new basis in old coordinates). Exact rational arithmetic."""
    n = len(g)
    b = [list(r) for r in identity(n)]  # rows = basis vectors in old coordinates
    gg = [list(r) for r in g]

    def ip(x, y):
        return sum(x[i] * sum(gg[i][j] * y[j] for j in range(n)) for i in range(n))

    def gso():
        mu = [[Fraction(0)] * n for _ in range(n)]
        bstar = [Fraction(0)] * n
        for i in range(n):
            for j in range(i):
                s = Fraction(ip(b[i], b[j]))
                for k in range(j):
                    s -= mu[j][k] * mu[i][k] * bstar[k]
                mu[i][j] = s / bstar[j]
            s = Fraction(ip(b[i], b[i]))
            for k in range(i):
                s -= mu[i][k] * mu[i][k] * bstar[k]
            bstar[i] = s
        return mu, bstar

    mu, bstar = gso()
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            q = round(mu[k][j])
            if q:
                b[k] = [x - q * y for x, y in zip(b[k], b[j])]
                mu, bstar = gso()
        if bstar[k] >= (delta - mu[k][k - 1] ** 2) * bstar[k - 1]:
            k += 1
        else:
            b[k], b[k - 1] = b[k - 1], b[k]
            mu, bstar = gso()
            k = max(k - 1, 1)
    u = transpose(b)
    return u, gram_change(g, u)


def _fp_matrix(g):
    """Fincke-Pohst quadratic-form decomposition: x^T g x = sum_i q[i][i] (x_i + sum_{j>i} q[i][j] x_j)^2."""
    n = len(g)
    q = [[Fraction(x) for x in r] for r in g]
    for i in range(n):
        for j in range(i + 1, n):
            q[j][i] = q[i][j]
            q[i][j] = q[i][j] / q[i][i]
        for k in range(i + 1, n):
            for l in range(k, n):
                q[k][l] -= q[k][i] * q[i][l]
    for i in range(n):
        for j in range(i):
            q[i][j] = Fraction(0)
    return q


def enumerate_vectors(g, bound2):
    """All x in Z^n (zero included) with x^T g x <= bound2, exactly; g positive definite integral."""
    n = len(g)
    q = _fp_matrix(g)
    out = []
    x = [0] * n

    def rec(i, rem):
        c = Fraction(0)
        for j in range(i + 1, n):
            if x[j]:
                c += q[i][j] * x[j]
        s = rem / q[i][i]
        r = isqrt(s.numerator // s.denominator) + 1
        lo = -c - r
        hi = -c + r
        lo_i = lo.numerator // lo.denominator
        hi_i = -((-hi.numerator) // hi.denominator)
        for v in range(lo_i, hi_i + 1):
            t = v + c
            val = q[i][i] * t * t
            if val <= rem:
                x[i] = v
                if i == 0:
                    out.append(list(x))
                else:
                    rec(i - 1, rem - val)
        x[i] = 0

    rec(n - 1, Fraction(bound2))
    return out


def quad(g, x):
    n = len(g)
    return sum(x[i] * g[i][j] * x[j] for i in range(n) for j in range(n))


def bil(g, x, y):
    n = len(g)
    return sum(x[i] * g[i][j] * y[j] for i in range(n) for j in range(n))


def vectors_upto(g, T):
    """All x with e(x) = x^T g x / 2 <= T, in the ORIGINAL coordinates of g, with their exponents (ints).
    Uses an LLL-reduced basis for the search and maps back; checks every exponent exactly."""
    if not is_even(g):
        raise ValueError("even Gram required for integral exponents")
    u, g2 = lll_gram(g)
    ys = enumerate_vectors(g2, 2 * T)
    res = []
    for y in ys:
        x = [sum(u[i][j] * y[j] for j in range(len(y))) for i in range(len(y))]
        qq = quad(g, x)
        if qq > 2 * T or qq % 2:
            raise AssertionError("enumeration returned a vector outside the bound")
        res.append((x, qq // 2))
    return res


def theta(g, T):
    a = [0] * (T + 1)
    for _, e in vectors_upto(g, T):
        a[e] += 1
    return a
