# SPDX-License-Identifier: MIT
# Copyright (c) 2026 bigjokker
"""Exact isometry tools (numpy for speed, exact integer checks for every claim).

find_isometry(A_from, A_to): returns Z with Z^T A_to Z = A_from and |det Z| = 1 (checked exactly), or None when
the complete backtracking search over all vectors of the required norms finds none (a proof of non-isometry),
or raises NodeLimit if a node limit is set and reached (undecided, never reported as non-isometric).
"""
import math
from collections import Counter
from fractions import Fraction

import numpy as np

import lat
import zlin


class NodeLimit(Exception):
    pass


def short_vectors(A, bound):
    """All nonzero x in Z^n with x^T A x <= bound (both signs), as an int64 numpy array (m x n); exact norms
    checked with Python ints. Float-guided Fincke-Pohst with a safety margin."""
    n = len(A)
    q, mu = lat.ldl(A)
    qf = [float(v) for v in q]
    muf = [[float(mu[i][j]) for j in range(n)] for i in range(n)]
    out = []
    x = [0] * n
    eps = 1e-7 * (1.0 + bound)

    def rec(i, rem):
        c = -sum(muf[i][j] * x[j] for j in range(i + 1, n))
        r = math.sqrt(max(rem, 0.0) / qf[i]) + 1e-9
        lo = math.ceil(c - r - 1e-9)
        hi = math.floor(c + r + 1e-9)
        for t in range(lo, hi + 1):
            d = t - c
            val = qf[i] * d * d
            if val > rem + eps:
                continue
            x[i] = t
            if i == 0:
                if any(x):
                    nm = sum(A[a][b] * x[a] * x[b] for a in range(n) for b in range(n))
                    if nm <= bound:
                        out.append(list(x))
            else:
                rec(i - 1, rem - val)
        x[i] = 0

    rec(n - 1, float(bound))
    if not out:
        return np.zeros((0, n), dtype=np.int64)
    return np.array(out, dtype=np.int64)


def theta_norm_counts(A, bound):
    """Counts c[t], t = 0..bound, of x with x^T A x = t (zero once, both signs)."""
    V = short_vectors(A, bound)
    An = np.array(A, dtype=np.int64)
    c = [0] * (bound + 1)
    c[0] = 1
    if len(V):
        nm = np.einsum("ij,jk,ik->i", V, An, V)
        for t, k in zip(*np.unique(nm, return_counts=True)):
            c[int(t)] += int(k)
    return c


def profile(A, bound):
    """Isometry invariant: sorted multiset over x in S (nonzero, x^T A x <= bound) of
    (norm x, sorted Counter of (norm y, |x.y|) over y in S)."""
    V = short_vectors(A, bound)
    if len(V) == 0:
        return ()
    An = np.array(A, dtype=np.int64)
    W = V @ An
    nm = np.einsum("ij,ij->i", W, V)
    IP = np.abs(W @ V.T)
    recs = []
    for i in range(len(V)):
        cnt = Counter(zip(nm.tolist(), IP[i].tolist()))
        recs.append((int(nm[i]), tuple(sorted(cnt.items()))))
    recs.sort()
    return tuple(recs)


def _inverse_int(T):
    Ti = lat.inverse_frac(T)
    out = []
    for row in Ti:
        r = []
        for v in row:
            if v.denominator != 1:
                raise ValueError("not unimodular")
            r.append(int(v))
        out.append(r)
    return out


def find_isometry(A_from, A_to, node_limit=None):
    n = len(A_from)
    if lat.det_int(A_from) != lat.det_int(A_to):
        return None
    T, Ar = zlin.lll_gram(A_from)
    norms = [Ar[i][i] for i in range(n)]
    V = short_vectors(A_to, max(norms))
    if len(V) == 0:
        return None
    An = np.array(A_to, dtype=np.int64)
    W = V @ An
    nm = np.einsum("ij,ij->i", W, V)
    cand0 = [np.nonzero(nm == norms[i])[0] for i in range(n)]
    if any(len(c) == 0 for c in cand0):
        return None
    chosen = []
    ips = []
    nodes = [0]

    def rec(i):
        if i == n:
            return True
        c = cand0[i]
        for j in range(i):
            if len(c) == 0:
                break
            c = c[ips[j][c] == Ar[j][i]]
        for idx in c:
            nodes[0] += 1
            if node_limit is not None and nodes[0] > node_limit:
                raise NodeLimit()
            chosen.append(int(idx))
            ips.append(W @ V[idx])
            if rec(i + 1):
                return True
            chosen.pop()
            ips.pop()
        return False

    if not rec(0):
        return None
    Zr = [[int(V[chosen[c]][r]) for c in range(n)] for r in range(n)]  # columns = images of reduced basis
    Ti = _inverse_int(T)
    Z = lat.matmul(Zr, Ti)
    # exact checks
    if lat.congruence(Z, A_to) != [list(map(int, r)) for r in A_from]:
        raise AssertionError("isometry check failed")
    if abs(lat.det_int(Z)) != 1:
        raise AssertionError("not unimodular")
    return Z


def count_automorphisms(A, limit=10 ** 7):
    """Exact |Aut(A)| by complete backtracking (all solutions), for small groups. Raises NodeLimit beyond limit."""
    n = len(A)
    T, Ar = zlin.lll_gram(A)
    norms = [Ar[i][i] for i in range(n)]
    V = short_vectors(Ar, max(norms))
    An = np.array(Ar, dtype=np.int64)
    W = V @ An
    nm = np.einsum("ij,ij->i", W, V)
    cand0 = [np.nonzero(nm == norms[i])[0] for i in range(n)]
    ips = []
    count = [0]
    nodes = [0]

    def rec(i):
        if i == n:
            count[0] += 1
            return
        c = cand0[i]
        for j in range(i):
            if len(c) == 0:
                break
            c = c[ips[j][c] == Ar[j][i]]
        for idx in c:
            nodes[0] += 1
            if nodes[0] > limit:
                raise NodeLimit()
            ips.append(W @ V[idx])
            rec(i + 1)
            ips.pop()

    rec(0)
    return count[0]


class ClassList:
    """Isometry classes with explicit witnesses. add(A, tag) returns (class_index, Z or None, new?)."""

    def __init__(self, inv_bound, theta_bound=None, node_limit=None):
        self.inv_bound = inv_bound
        self.theta_bound = theta_bound if theta_bound is not None else inv_bound
        self.node_limit = node_limit
        self.reps = []      # (A, tag)
        self.buckets = {}   # invariant -> list of class indices
        self.undecided = []

    def invariant(self, A):
        return (lat.det_int(A), tuple(theta_norm_counts(A, self.theta_bound)), hash(profile(A, self.inv_bound)))

    def add(self, A, tag):
        inv = self.invariant(A)
        lst = self.buckets.setdefault(inv, [])
        for ci in lst:
            try:
                Z = find_isometry(A, self.reps[ci][0], node_limit=self.node_limit)
            except NodeLimit:
                self.undecided.append((tag, self.reps[ci][1]))
                continue
            if Z is not None:
                return ci, Z, False
        self.reps.append((A, tag))
        lst.append(len(self.reps) - 1)
        return len(self.reps) - 1, None, True


def random_automorphisms(A, count, seed=0, node_limit=200000, tries=None):
    """Distinct automorphisms g of A (g^T A g = A checked exactly; columns = images of basis vectors), found by
    backtracking with randomly shuffled candidate orders. Any such set generates a subgroup of Aut(A); orbits of
    that subgroup refine Aut-orbits, so taking one representative per orbit stays complete."""
    import random
    rng = random.Random(seed)
    n = len(A)
    T, Ar = zlin.lll_gram(A)
    Ti = _inverse_int(T)
    norms = [Ar[i][i] for i in range(n)]
    V = short_vectors(Ar, max(norms))
    An = np.array(Ar, dtype=np.int64)
    W = V @ An
    nm = np.einsum("ij,ij->i", W, V)
    cand0 = [np.nonzero(nm == norms[i])[0] for i in range(n)]
    out, seen = [], set()
    tries = tries if tries is not None else 4 * count
    for _ in range(tries):
        if len(out) >= count:
            break
        order = [c.copy() for c in cand0]
        for c in order:
            rng.shuffle(c)
        chosen, ips, nodes = [], [], [0]

        def rec(i):
            if i == n:
                return True
            c = order[i]
            for j in range(i):
                if len(c) == 0:
                    break
                c = c[ips[j][c] == Ar[j][i]]
            for idx in c:
                nodes[0] += 1
                if nodes[0] > node_limit:
                    return False
                chosen.append(int(idx))
                ips.append(W @ V[idx])
                if rec(i + 1):
                    return True
                chosen.pop()
                ips.pop()
            return False

        if not rec(0):
            continue
        Zr = [[int(V[chosen[c]][r]) for c in range(n)] for r in range(n)]
        g = lat.matmul(lat.matmul(T, Zr), Ti)
        if lat.congruence(g, [list(map(int, r)) for r in A]) != [list(map(int, r)) for r in A]:
            raise AssertionError("automorphism check failed")
        key = tuple(tuple(r) for r in g)
        if key not in seen:
            seen.add(key)
            out.append(g)
    return out


def subspace_key(rows):
    R, _ = lat.rref_mod_p([[int(x) % 2 for x in r] for r in rows], 2)
    return tuple(tuple(r) for r in R)


def orbit_reps_subspaces(keys, gens):
    """Orbits of binary subspaces (RREF keys of row bases in F_2^n) under the integer matrices gens acting on
    column vectors mod 2. keys must be closed under the group (checked). Returns list of (rep_key, orbit_size)."""
    keyset = set(keys)
    gm = [[[x % 2 for x in r] for r in g] for g in gens]
    seen = set()
    reps = []
    for k in keys:
        if k in seen:
            continue
        orbit = {k}
        stack = [k]
        while stack:
            cur = stack.pop()
            for g in gm:
                img = [[sum(g[i][j] * v[j] for j in range(len(v))) % 2 for i in range(len(v))] for v in cur]
                ik = subspace_key(img)
                if ik not in keyset:
                    raise AssertionError("candidate set not closed under the group")
                if ik not in orbit:
                    orbit.add(ik)
                    stack.append(ik)
        seen |= orbit
        reps.append((k, len(orbit)))
    return reps
