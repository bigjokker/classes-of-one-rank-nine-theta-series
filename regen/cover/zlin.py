# SPDX-License-Identifier: MIT
# Copyright (c) 2026 bigjokker
"""Integer linear algebra: integer kernels, exact LLL, lattice bases from generators.
Stdlib only (Fractions in LLL)."""
from fractions import Fraction


def int_kernel(M, n):
    """Basis (list of integer vectors of length n) of {x in Z^n : M x = 0}, M a list of integer rows."""
    Mw = [list(map(int, r)) for r in M]
    V = [[int(i == j) for j in range(n)] for i in range(n)]  # columns are basis vectors
    k = len(Mw)
    pc = 0

    def colop(c, d, q):  # column c += q * column d
        for r in range(k):
            Mw[r][c] += q * Mw[r][d]
        for r in range(n):
            V[r][c] += q * V[r][d]

    def swap(c, d):
        for r in range(k):
            Mw[r][c], Mw[r][d] = Mw[r][d], Mw[r][c]
        for r in range(n):
            V[r][c], V[r][d] = V[r][d], V[r][c]

    for r in range(k):
        while True:
            nz = [c for c in range(pc, n) if Mw[r][c] != 0]
            if len(nz) <= 1:
                break
            cmin = min(nz, key=lambda c: abs(Mw[r][c]))
            for c in nz:
                if c != cmin:
                    q = Mw[r][c] // Mw[r][cmin]
                    if q:
                        colop(c, cmin, -q)
        nz = [c for c in range(pc, n) if Mw[r][c] != 0]
        if nz:
            swap(nz[0], pc)
            pc += 1
    return [[V[i][c] for i in range(n)] for c in range(pc, n)]


def gram_of(basis, A):
    """Gram matrix of the vectors in `basis` (list of coefficient vectors) under ambient Gram A."""
    m = len(basis)
    n = len(A)
    Ab = [[sum(A[i][j] * b[j] for j in range(n)) for i in range(n)] for b in basis]
    return [[sum(basis[s][i] * Ab[t][i] for i in range(n)) for t in range(m)] for s in range(m)]


def lll(basis, A, delta=Fraction(99, 100)):
    """Exact LLL reduction of the vectors `basis` (independent, coefficient vectors in the ambient with Gram A).
    Returns the reduced list of vectors (same lattice)."""
    b = [list(map(int, v)) for v in basis]
    m = len(b)

    def ip(u, v):
        n = len(A)
        return sum(u[i] * A[i][j] * v[j] for i in range(n) for j in range(n) if u[i] and v[j])

    def gso():
        mu = [[Fraction(0)] * m for _ in range(m)]
        Bn = [Fraction(0)] * m
        G = [[Fraction(ip(b[i], b[j])) for j in range(m)] for i in range(m)]
        for i in range(m):
            for j in range(i):
                s = G[i][j] - sum(mu[j][t] * mu[i][t] * Bn[t] for t in range(j))
                mu[i][j] = s / Bn[j]
            Bn[i] = G[i][i] - sum(mu[i][t] * mu[i][t] * Bn[t] for t in range(i))
        return mu, Bn

    k = 1
    mu, Bn = gso()
    while k < m:
        for j in range(k - 1, -1, -1):
            q = round(mu[k][j])
            if q:
                b[k] = [x - q * y for x, y in zip(b[k], b[j])]
                mu, Bn = gso()
        if Bn[k] >= (delta - mu[k][k - 1] ** 2) * Bn[k - 1]:
            k += 1
        else:
            b[k], b[k - 1] = b[k - 1], b[k]
            mu, Bn = gso()
            k = max(k - 1, 1)
    return b


def lll_gram(G, delta=0.99):
    """Float-guided LLL on an integer positive definite Gram G. All basis changes are exact integer unimodular
    operations applied to T and to Gc = T^t G T (exact ints); floats only choose the steps.
    Returns (T, Gc) with Gc = T^t G T, |det T| = 1."""
    n = len(G)
    Gc = [list(map(int, r)) for r in G]
    T = [[int(i == j) for j in range(n)] for i in range(n)]

    def gso():
        mu = [[0.0] * n for _ in range(n)]
        Bn = [0.0] * n
        for i in range(n):
            for j in range(i):
                s = float(Gc[i][j]) - sum(mu[j][t] * mu[i][t] * Bn[t] for t in range(j))
                mu[i][j] = s / Bn[j]
            Bn[i] = float(Gc[i][i]) - sum(mu[i][t] * mu[i][t] * Bn[t] for t in range(i))
        return mu, Bn

    def sub(k, j, q):  # b_k -= q b_j
        for r in range(n):
            T[r][k] -= q * T[r][j]
        for r in range(n):
            Gc[r][k] -= q * Gc[r][j]
        for c in range(n):
            Gc[k][c] -= q * Gc[j][c]

    def swap(k):
        for r in range(n):
            T[r][k], T[r][k - 1] = T[r][k - 1], T[r][k]
        Gc[k], Gc[k - 1] = Gc[k - 1], Gc[k]
        for r in range(n):
            Gc[r][k], Gc[r][k - 1] = Gc[r][k - 1], Gc[r][k]

    k = 1
    guard = 0
    while k < n:
        guard += 1
        if guard > 100000:
            raise RuntimeError("lll_gram did not terminate")
        mu, Bn = gso()
        for j in range(k - 1, -1, -1):
            q = int(round(mu[k][j]))
            if q:
                sub(k, j, q)
                mu, Bn = gso()
        if Bn[k] >= (delta - mu[k][k - 1] ** 2) * Bn[k - 1]:
            k += 1
        else:
            swap(k)
            k = max(k - 1, 1)
    return T, Gc
