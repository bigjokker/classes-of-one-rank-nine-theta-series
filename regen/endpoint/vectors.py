# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The authors. Licensed under the MIT License (see LICENSE.md at the package root).
"""Exact enumeration of the parent vectors with x^T P x <= 36 (numba int64 with checked a priori
bounds) and the shell/residue buckets used by the kernel."""

import os
import sys
from fractions import Fraction

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exactenum as ex  # noqa: E402

BOUND = 36          # P[x] <= 36  <=>  e(x) <= 18
NSHELL = 19
I62 = 1 << 62


def schur_int64(P, bound=BOUND):
    """Exact D, N from exactenum, with the a priori int64 bounds of every quantity in the recursion."""
    D, N = ex.schur_data(P)
    n = len(P)
    Pinv = ex.mat_inv_frac(P)
    box = [int(Fraction(bound) * Pinv[j][j]) for j in range(n)]   # x_j^2 <= bound*(P^-1)_jj
    xmax = [ex.isqrt(b) + 1 for b in box]
    maxD = max(D)
    bounds = {'maxD': maxD, 'xmax': xmax}
    # Delta <= D_i D_{i+1} bound; num = t^2 + D_i E <= 2 D_i D_{i+1} bound; |p| <= sum |N_i[i][j]| xmax_j
    worst = 0
    for i in range(n):
        worst = max(worst, 2 * D[i] * D[i + 1] * bound)
        p = sum(abs(N[i][i][j]) * xmax[j] for j in range(i + 1, n))
        worst = max(worst, (D[i + 1] * (xmax[i] + 1) + p) ** 2, D[i] * D[i + 1] * bound)
    bounds['worst_intermediate'] = worst
    assert worst < I62, 'int64 bound fails'
    Na = np.zeros((n, n, n), dtype=np.int64)
    for i in range(n):
        for a in range(n):
            for b in range(n):
                Na[i, a, b] = N[i][a][b]
    return np.array(D, dtype=np.int64), Na, bounds


@njit(cache=False)
def _isqrt(v):
    if v < 0:
        return -1
    r = np.int64(np.sqrt(np.float64(v)))
    while r * r > v:
        r -= 1
    while (r + 1) * (r + 1) <= v:
        r += 1
    return r


@njit(cache=False)
def _floordiv_ok():
    a = np.int64(-7)
    b = np.int64(2)
    return (a // b) == -4 and ((-a) // b) == 3 and (np.int64(-8) // b) == -4 and (a & 3) == 1


@njit(cache=False)
def _enum(D, N, bound, n, fill, X, E):
    """DFS over levels n-1 .. 0. If fill, write vectors into X (int16) and norms into E."""
    x = np.zeros(n, dtype=np.int64)
    Elev = np.zeros(n + 1, dtype=np.int64)
    lo = np.zeros(n, dtype=np.int64)
    hi = np.zeros(n, dtype=np.int64)
    cur = np.zeros(n, dtype=np.int64)
    pv = np.zeros(n, dtype=np.int64)
    count = 0
    bad = 0
    i = n - 1
    # set range for level i
    Di, Di1 = D[i], D[i + 1]
    Delta = Di * (Di1 * bound - Elev[i + 1])
    r = _isqrt(Delta)
    p = np.int64(0)
    pv[i] = p
    lo[i] = -((p + r) // Di1)
    hi[i] = (r - p) // Di1
    cur[i] = lo[i]
    while True:
        if cur[i] > hi[i]:
            x[i] = 0
            i += 1
            if i == n:
                break
            cur[i] += 1
            continue
        xi = cur[i]
        x[i] = xi
        Di, Di1 = D[i], D[i + 1]
        t = Di1 * xi + pv[i]
        num = t * t + Di * Elev[i + 1]
        if num % Di1 != 0:
            bad += 1
        Ei = num // Di1
        Elev[i] = Ei
        if Ei > Di * bound:
            bad += 1
        if i == 0:
            if fill:
                for k in range(n):
                    X[count, k] = x[k]
                E[count] = Ei
            count += 1
            cur[0] += 1
            continue
        # descend
        i -= 1
        Di, Di1 = D[i], D[i + 1]
        Delta = Di * (Di1 * bound - Elev[i + 1])
        if Delta < 0:
            lo[i] = 1
            hi[i] = 0
            cur[i] = 1
            continue
        r = _isqrt(Delta)
        p = np.int64(0)
        for j in range(i + 1, n):
            p += N[i, i, j] * x[j]
        pv[i] = p
        lo[i] = -((p + r) // Di1)
        hi[i] = (r - p) // Di1
        cur[i] = lo[i]
    return count, bad


def short_vectors_nb(P, bound=BOUND):
    assert _floordiv_ok()
    D, N, bounds = schur_int64(P, bound)
    n = len(P)
    dummyX = np.zeros((1, n), dtype=np.int16)
    dummyE = np.zeros(1, dtype=np.int64)
    m, bad = _enum(D, N, np.int64(bound), n, False, dummyX, dummyE)
    assert bad == 0
    X = np.zeros((m, n), dtype=np.int16)
    E = np.zeros(m, dtype=np.int64)
    m2, bad2 = _enum(D, N, np.int64(bound), n, True, X, E)
    assert m2 == m and bad2 == 0
    # direct re-evaluation of every norm (int64, entries tiny)
    Pa = np.array(P, dtype=np.int64)
    X64 = X.astype(np.int64)
    E2 = np.einsum('ij,jk,ik->i', X64, Pa, X64)
    assert np.array_equal(E, E2)
    assert int(np.abs(X64).max()) < 128
    return X, E, bounds


def residues(X):
    """xb = x mod 2 and t = high bit of x mod 4, both as 9-bit ints (coordinate 0 = bit 2^8)."""
    X64 = X.astype(np.int64)
    w = (1 << (8 - np.arange(9, dtype=np.int64)))
    xb = ((X64 & 1) * w).sum(axis=1)
    t = (((X64 & 3) >> 1) * w).sum(axis=1)
    return xb, t


def shell_buckets(X, E):
    """Even norms only, n = E/2 <= 18. Returns off (int64[19*512+1]) and vt (int64) sorted by (n, xb)."""
    sel = (E % 2 == 0) & (E <= BOUND)
    Xs, Es = X[sel], E[sel]
    xb, t = residues(Xs)
    nsh = Es // 2
    key = nsh * 512 + xb
    order = np.lexsort((t, key))
    key_s = key[order]
    vt = t[order].astype(np.int64)
    counts = np.bincount(key_s, minlength=NSHELL * 512)
    off = np.zeros(NSHELL * 512 + 1, dtype=np.int64)
    off[1:] = np.cumsum(counts)
    theta_P = np.bincount(nsh, minlength=NSHELL)
    return off, vt, theta_P
