# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The authors. Licensed under the MIT License (see LICENSE.md at the package root).
"""Literal lattices of a labelled child (HNF keys of K and M) and two independent theta counts:
membership of every parent vector, and enumeration of the child's own Gram."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exactenum as ex  # noqa: E402
import flags as su  # noqa: E402

NSH = 19


def adjugate_int(A):
    """integer adjugate of an integer matrix (via Fraction inverse times det)."""
    d = su.det_frac(A)
    inv = su.inv_frac(A)
    adj = [[inv[i][j] * d for j in range(9)] for i in range(9)]
    assert all(x.denominator == 1 for r in adj for x in r)
    return np.array([[int(x) for x in r] for r in adj], dtype=np.int64), int(d)


def label_lattices(par, f, s):
    ff = par.first_flag(f)
    A_K = su.hnf_upper(ff.K_generators())
    basis = ff.second_flag(s)
    gens = [ff.lift(c) for c in basis] + [[2 * a for a in col] for col in su.cols_of(A_K)]
    A_M = su.hnf_upper(gens)
    # K3 keys
    Kinv = su.inv_frac(A_K)
    hb = []
    for c in basis:
        x = ff.lift(c)
        y = [sum(Kinv[i][k] * x[k] for k in range(9)) for i in range(9)]
        assert all(t.denominator == 1 for t in y)
        hb.append(su.to_bits([int(t) for t in y]))
    return ff, A_K, A_M, su.rref_key(ff.u), su.rref_key(hb)


def theta_by_membership(X, E, A_M):
    adj, d = adjugate_int(A_M)
    Y = X.astype(np.int64) @ adj.T
    inM = np.all(Y % d == 0, axis=1)
    sel = inM & (E <= 36)
    odd_in_M = int(np.sum(sel & (E % 2 == 1)))
    ev = E[sel & (E % 2 == 0)] // 2
    return [int(v) for v in np.bincount(ev, minlength=NSH)[:NSH]], odd_in_M


def theta_own_gram(P, A_M):
    G = su.gram_of(P, A_M)
    vecs = ex.short_vectors(G, 36)
    cnt = [0] * NSH
    odd = 0
    for v, e2 in vecs:
        if e2 % 2:
            odd += 1
        else:
            cnt[e2 // 2] += 1
    return cnt, odd, G


def su_upper(G):
    return {'n': 9, 'upper': [int(G[i][j]) for i in range(9) for j in range(i, 9)]}
