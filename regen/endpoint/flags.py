# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The authors. Licensed under the MIT License (see LICENSE.md at the package root).
"""Binary filtration of a parent, parametrized first and second flags, carry-aware class map,
Hermite normal forms, the F operator and 2-adic Jordan types (exact)."""

from fractions import Fraction
from itertools import product

N9 = 9
FULL = (1 << N9) - 1


# ---------- bit helpers (coordinate i <-> bit 8-i) ----------
def bit(i):
    return 1 << (N9 - 1 - i)


def lam(v):
    """0/1 integer lift of v in F_2^9."""
    return [(v >> (N9 - 1 - i)) & 1 for i in range(N9)]


def to_bits(x):
    """x mod 2 as a bit vector (x an integer vector)."""
    b = 0
    for i in range(N9):
        if x[i] & 1:
            b |= bit(i)
    return b


def popcount(v):
    return bin(v).count('1')


# ---------- forms ----------
def bil(P, x, y):
    return sum(P[a][b] * x[a] * y[b] for a in range(N9) for b in range(N9) if x[a] and y[b])


def b0(P, u, v):
    return bil(P, lam(u), lam(v)) & 1


def b1(P, r, s):
    val = bil(P, lam(r), lam(s))
    assert val % 2 == 0, 'b1 on non-radical vectors'
    return (val // 2) & 1


# ---------- binary linear algebra on ints ----------
def span(vecs):
    S = {0}
    for v in vecs:
        S |= {s ^ v for s in S}
    return S


def rank2(vecs):
    basis = []
    for v in vecs:
        w = v
        for b in basis:
            w = min(w, w ^ b)
        if w:
            basis.append(w)
            basis.sort(reverse=True)
    return len(basis)


def rref_key(vecs):
    """K3 RREF key: list of 9-char strings, rows sorted by pivot (coordinate 0 first)."""
    M = [v for v in vecs if v]
    piv_rows = []
    for c in range(N9):
        m = bit(c)
        pr = next((k for k, r in enumerate(M) if r & m), None)
        if pr is None:
            continue
        p = M.pop(pr)
        M = [r ^ p if r & m else r for r in M]
        M = [r for r in M if r]
        piv_rows = [r ^ p if r & m else r for r in piv_rows]
        piv_rows.append(p)
    assert not M
    piv_rows.sort(reverse=True)
    return [format(r, '09b') for r in piv_rows]


# ---------- parent filtration ----------
class Parent:
    def __init__(self, P, label='P???'):
        self.P = [list(map(int, r)) for r in P]
        self.label = label
        P = self.P
        assert all(P[i][j] == P[j][i] for i in range(N9) for j in range(N9))
        allv = range(1 << N9)
        self.R = sorted(v for v in allv if all(b0(P, v, bit(i)) == 0 for i in range(N9)))
        self.Z = sorted(r for r in self.R if all(b1(P, r, s) == 0 for s in self.R))
        self.dimR = len(self.R).bit_length() - 1
        self.dimZ = len(self.Z).bit_length() - 1
        assert len(self.R) == 1 << self.dimR and len(self.Z) == 1 << self.dimZ
        assert (self.dimR, self.dimZ) == (5, 2), (self.dimR, self.dimZ)
        Rset, Zset = set(self.R), set(self.Z)
        # orthonormal x1..x4 for b0 (greedy with backtracking, increasing int order)
        self.xs = self._orthonormal(lambda u, v: b0(P, u, v), [v for v in allv if v not in Rset], 4, Rset)
        self.ys = self._orthonormal(lambda u, v: b1(P, u, v), [v for v in self.R if v not in Zset], 3, Zset)
        zb = rref_key(self.Z)
        self.zs = [int(s, 2) for s in zb]
        assert len(self.zs) == 2
        assert rank2(self.xs + self.ys + self.zs) == 9
        self.odd4 = [a for a in range(16) if popcount(a) % 2 == 1]
        assert len(self.odd4) == 8

    @staticmethod
    def _orthonormal(form, cands, n, sub):
        """n vectors e_1..e_n from cands with form(e_i, e_j) = delta_ij (independence mod sub follows)."""
        res = []

        def rec():
            if len(res) == n:
                return True
            for v in cands:
                if form(v, v) != 1:
                    continue
                if any(form(v, w) != 0 for w in res):
                    continue
                res.append(v)
                if rec():
                    return True
                res.pop()
            return False

        assert rec(), 'no orthonormal basis'
        return list(res)

    def abasis(self, ia):
        """basis of A = a^perp in F_2^4 (X-coordinates): the RREF of {alpha : alpha.a = 0}."""
        a = self.odd4[ia]
        Aperp = [al for al in range(16) if popcount(al & a) % 2 == 0]
        Ab = [int(s, 2) for s in rref_key_n(Aperp, 4)]
        assert len(Ab) == 3
        return Ab

    def xvec(self, alpha):  # alpha in F_2^4 as int, bit 3 = x1 ... bit 0 = x4
        v = 0
        for i in range(4):
            if (alpha >> (3 - i)) & 1:
                v ^= self.xs[i]
        return v

    # ----- first flag from label -----
    def first_flag(self, f):
        assert 0 <= f < 196608
        psi = f % 512
        rest = f // 512
        phi = rest % 16
        rest //= 16
        k = rest % 3
        ia = rest // 3
        a = self.odd4[ia]
        Abasis = self.abasis(ia)
        i, j = [t for t in range(3) if t != k]
        CW = [self.ys[k], self.zs[0], self.zs[1]]

        def comb3(q, basis):
            v = 0
            for t in range(3):
                if (q >> (2 - t)) & 1:
                    v ^= basis[t]
            return v

        def comb2(p):
            v = 0
            if p & 2:
                v ^= self.zs[0]
            if p & 1:
                v ^= self.zs[1]
            return v

        q = [(psi >> 6) & 7, (psi >> 3) & 7, psi & 7]
        p = [(phi >> 2) & 3, phi & 3]
        u = [self.xvec(Abasis[t]) ^ comb3(q[t], CW) for t in range(3)]
        u.append(self.ys[i] ^ comb2(p[0]))
        u.append(self.ys[j] ^ comb2(p[1]))
        v = [self.xvec(a), self.ys[k], self.zs[0], self.zs[1]]
        return FirstFlag(self, f, u, v, Abasis, a)


def rref_key_n(vecs, n):
    M = [v for v in vecs if v]
    piv_rows = []
    for c in range(n):
        m = 1 << (n - 1 - c)
        pr = next((kk for kk, r in enumerate(M) if r & m), None)
        if pr is None:
            continue
        p = M.pop(pr)
        M = [r ^ p if r & m else r for r in M]
        M = [r for r in M if r]
        piv_rows = [r ^ p if r & m else r for r in piv_rows]
        piv_rows.append(p)
    piv_rows.sort(reverse=True)
    return [format(r, '0%db' % n) for r in piv_rows]


class FirstFlag:
    def __init__(self, par, f, u, v, Abasis, a):
        self.par, self.f, self.u, self.v = par, f, u, v
        P = par.P
        basis = u + v
        assert rank2(basis) == 9
        # decomposition table: dec[w] = (eps (5 bits, u1 = bit 4), zeta (4 bits, v1 = bit 3))
        dec = [None] * 512
        for c in range(512):
            w = 0
            for t in range(9):
                if (c >> (8 - t)) & 1:
                    w ^= basis[t]
            dec[w] = (c >> 4, c & 15)
        assert all(d is not None for d in dec)
        self.dec = dec
        self.U = sorted(span(u))
        self.Uset = set(self.U)
        # carry table gamma[w] for w in U
        gamma = {}
        for w in self.U:
            eps = dec[w][0]
            s = [0] * 9
            for t in range(5):
                if (eps >> (4 - t)) & 1:
                    s = [x + y for x, y in zip(s, lam(u[t]))]
            assert to_bits(s) == w
            g = 0
            for i in range(9):
                if (s[i] >> 1) & 1:
                    g |= bit(i)
            gamma[w] = g
        self.gamma = gamma
        # even part E_U, W, a'_1, a'_2 (in eps coordinates)
        self.W = sorted(span(u[3:5]))
        self.EU = [w for w in self.U if b0(P, w, w) == 0]
        assert len(self.EU) == 16
        assert all(w in set(self.EU) for w in self.W)
        # even plane of A in A-coordinates (bits: u1 = 4, u2 = 2, u3 = 1 of the first three eps bits)
        evenA = []
        for al in range(1, 8):
            w = 0
            for t in range(3):
                if (al >> (2 - t)) & 1:
                    w ^= u[t]
            if b0(P, w, w) == 0:
                evenA.append(al)
        assert len(evenA) == 3
        ab = [int(s, 2) for s in rref_key_n(evenA, 3)]
        assert len(ab) == 2
        self.aprime_eps = [al << 2 for al in ab]   # eps with u4 = u5 = 0

    def eps_vec(self, eps):
        w = 0
        for t in range(5):
            if (eps >> (4 - t)) & 1:
                w ^= self.u[t]
        return w

    def zvec(self, z):
        w = 0
        for t in range(4):
            if (z >> (3 - t)) & 1:
                w ^= self.v[t]
        return w

    def cls(self, x):
        """class (eps, zeta) packed as eps*16 + zeta of an integer vector x in K (P-coordinates)."""
        xb = to_bits(x)
        assert xb in self.Uset
        t = 0
        for i in range(9):
            if ((x[i] % 4) >> 1) & 1:
                t |= bit(i)
        eps = self.dec[xb][0]
        zeta = self.dec[t ^ self.gamma[xb]][1]
        return eps * 16 + zeta

    def lift(self, c):
        """integer vector s(eps) + 2*lambda(v(z)) in K with class c."""
        eps, z = c >> 4, c & 15
        s = [0] * 9
        for t in range(5):
            if (eps >> (4 - t)) & 1:
                s = [x + y for x, y in zip(s, lam(self.u[t]))]
        vz = lam(self.zvec(z))
        return [s[i] + 2 * vz[i] for i in range(9)]

    def K_generators(self):
        return [lam(w) for w in self.u] + [[2 * int(i == j) for i in range(9)] for j in range(9)]

    # ----- second flag -----
    def second_flag(self, s):
        assert 0 <= s < 32768
        L = s % 4096
        rest = s // 4096
        sig = rest % 4
        jd = rest // 4
        s1, s2 = (sig >> 1) & 1, sig & 1
        zeta, z1, z2 = (L >> 8) & 15, (L >> 4) & 15, L & 15
        dp = (1 << 1) if jd == 0 else 1          # eps of u4 = bit 1, u5 = bit 0
        wo = 1 if jd == 0 else (1 << 1)
        e1 = self.aprime_eps[0] ^ (wo if s1 else 0)
        e2 = self.aprime_eps[1] ^ (wo if s2 else 0)
        basis = [dp * 16 + zeta, e1 * 16 + z1, e2 * 16 + z2]
        return basis

    def second_elements(self, s):
        b = self.second_flag(s)
        return sorted(span(b))  # classes (packed) of U'


# ---------- integer lattice tools ----------
def hnf_upper(cols):
    """K3 key: upper-triangular A (rows) with columns generating span(cols), A_ii > 0, 0 <= A_ij < A_ii (j > i)."""
    n = N9
    vecs = [list(c) for c in cols if any(c)]
    basis = [None] * n
    for i in range(n - 1, -1, -1):
        assert all(all(v[k] == 0 for k in range(i + 1, n)) for v in vecs)
        nz = [v for v in vecs if v[i] != 0]
        zero = [v for v in vecs if v[i] == 0]
        while len(nz) > 1:
            nz.sort(key=lambda v: abs(v[i]))
            a = nz[0]
            new = [a]
            for v in nz[1:]:
                q = v[i] // a[i]
                w = [vv - q * aa for vv, aa in zip(v, a)]
                (new if w[i] != 0 else zero).append(w)
            nz = new
        if not nz:
            raise ValueError('not full rank')
        b = nz[0] if nz[0][i] > 0 else [-t for t in nz[0]]
        basis[i] = b
        vecs = [v for v in zero if any(v)]
    assert not vecs
    for j in range(n):
        for i in range(j - 1, -1, -1):
            q = basis[j][i] // basis[i][i]
            if q:
                basis[j] = [a - q * b for a, b in zip(basis[j], basis[i])]
    A = [[basis[j][i] for j in range(n)] for i in range(n)]
    for i in range(n):
        assert A[i][i] > 0
        for j in range(n):
            assert (A[i][j] == 0) if j < i else (j == i or 0 <= A[i][j] < A[i][i])
    return A


def cols_of(A):
    return [[A[i][j] for i in range(N9)] for j in range(N9)]


def det_frac(M):
    n = len(M)
    A = [[Fraction(v) for v in r] for r in M]
    d = Fraction(1)
    for c in range(n):
        piv = next((r for r in range(c, n) if A[r][c] != 0), None)
        if piv is None:
            return Fraction(0)
        if piv != c:
            A[c], A[piv] = A[piv], A[c]
            d = -d
        d *= A[c][c]
        for r in range(c + 1, n):
            if A[r][c]:
                f = A[r][c] / A[c][c]
                for kk in range(c, n):
                    A[r][kk] -= f * A[c][kk]
    return d


def inv_frac(M):
    n = len(M)
    A = [[Fraction(v) for v in r] + [Fraction(int(i == j)) for j in range(n)] for i, r in enumerate(M)]
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        pv = A[c][c]
        A[c] = [x / pv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [r[n:] for r in A]


def gram_of(P, A):
    """A^T P A for A given as rows (columns = basis)."""
    n = N9
    PA = [[sum(P[i][k] * A[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    return [[sum(A[k][i] * PA[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def in_lattice(Ainv, x):
    y = [sum(Ainv[i][k] * x[k] for k in range(N9)) for i in range(N9)]
    return all(t.denominator == 1 for t in y)


def F_operator(P, A):
    """F(J) = J + (1/2)(J cap 4J#) for J with basis columns A (rows form), returned as HNF in P-coords."""
    G = gram_of(P, A)
    # Lambda = 4 Z^9 + G Z^9 (columns); J cap 4J# = 4 N^{-T} Z^9 (J-coords) with N a basis of Lambda
    gens = [[4 * int(i == j) for i in range(N9)] for j in range(N9)] + [[G[i][j] for i in range(N9)] for j in range(N9)]
    Nl = hnf_upper(gens)
    NinvT = [list(r) for r in zip(*inv_frac(Nl))]
    half = [[2 * NinvT[i][j] for j in range(N9)] for i in range(N9)]   # (1/2)(J cap 4J#), J-coords, columns
    # P-coordinates: A * half ; must be integral if F(J) lies in P
    cols = []
    for j in range(N9):
        col = [sum(A[i][k] * half[k][j] for k in range(N9)) for i in range(N9)]
        assert all(Fraction(c).denominator == 1 for c in col), 'F(J) not inside P coordinates'
        cols.append([int(c) for c in col])
    return hnf_upper(cols_of(A) + cols)


def v2(q):
    q = Fraction(q)
    if q == 0:
        return 10 ** 9
    n, d = q.numerator, q.denominator
    v = 0
    while n % 2 == 0:
        n //= 2
        v += 1
    while d % 2 == 0:
        d //= 2
        v -= 1
    return v


def jordan2(G):
    """2-adic Jordan decomposition: returns {scale j: (rank, 'odd'|'even')} over Z_(2)."""
    A = [[Fraction(x) for x in r] for r in G]
    blocks = []
    while A:
        n = len(A)
        vmin = min(v2(A[i][j]) for i in range(n) for j in range(n))
        diag = [i for i in range(n) if v2(A[i][i]) == vmin]
        if diag:
            i = diag[0]
            perm = [i] + [t for t in range(n) if t != i]
            A = [[A[p][q] for q in perm] for p in perm]
            a = A[0][0]
            rest = [[A[p][q] - A[p][0] * A[0][q] / a for q in range(1, n)] for p in range(1, n)]
            blocks.append((vmin, 1))
            A = rest
        else:
            i, j = next((i, j) for i in range(n) for j in range(n) if i != j and v2(A[i][j]) == vmin)
            perm = [i, j] + [t for t in range(n) if t not in (i, j)]
            A = [[A[p][q] for q in perm] for p in perm]
            T = [[A[0][0], A[0][1]], [A[1][0], A[1][1]]]
            dT = T[0][0] * T[1][1] - T[0][1] * T[1][0]
            Ti = [[T[1][1] / dT, -T[0][1] / dT], [-T[1][0] / dT, T[0][0] / dT]]
            rest = []
            for p in range(2, n):
                row = []
                for q in range(2, n):
                    # A_pq - X_p^T Ti X_q, X_p = (A[0][p], A[1][p])
                    s = A[p][q]
                    for r in range(2):
                        for t in range(2):
                            s -= A[p][r] * Ti[r][t] * A[t][q]
                    row.append(s)
                rest.append(row)
            blocks.append((vmin, 2))
            A = rest
    out = {}
    for (v, sz) in blocks:
        r, par = out.get(v, (0, 'even'))
        out[v] = (r + sz, 'odd' if (sz == 1 or par == 'odd') else 'even')
    return out


def jordan_string(G):
    J = jordan2(G)
    top = max(J)
    s = ''.join(str(J.get(j, (0, ''))[0]) for j in range(min(J), top + 1))
    even = [j for j in sorted(J) if J[j][1] == 'even']
    return s, even, min(J)
