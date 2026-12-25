# SPDX-License-Identifier: MIT
# Copyright (c) 2026 bigjokker
"""Cover of the two parent lists: roots as orthogonal complements in odd unimodular lattices, the reverse dyadic
steps, and the interior binary-image step with the theta filter. Every condition is used only as a necessary one;
every passing candidate is checked exactly; orbit reductions use explicitly checked automorphisms.

Normalizations: endpoint lattices use the bilinear form b of the parent (exponent x^T A x / 2); interior
intermediates use beta = b/2 (exponent x^T A x).
"""
import itertools

import numpy as np

import iso
import lat
import zlin

T3_B = {0: (7, -1), 1: (2, 1)}       # 3-adic class of the parent in b-normalization
T3_BETA = {0: (7, 1), 1: (2, 1)}     # the same lattice class in beta = b/2 normalization
LABELS_BY_KPE = {(6, 2, 1): ["11511"], (5, 2, 2): ["21312"], (4, 2, 3): ["31113"],
                 (4, 4, 1): ["12321", "21231"], (3, 4, 2): ["13212", "22122"], (2, 6, 1): ["13131"]}
WEIGHTS = 1 << (8 - np.arange(9))


# ------------------------------------------------------------------ common helpers
def types(G):
    js2 = lat.jordan_summary(G, 2)
    js3 = lat.jordan_summary(G, 3)
    return ({v: (js2[v]["rank"], js2[v]["type"]) for v in js2}, {v: (js3[v]["rank"], js3[v]["char"]) for v in js3})


def bits_to_str(v):
    return "".join(str(int(x) % 2) for x in v)


def sub_from_conditions(A, conds):
    """Sublattice {x in Z^9 : c . x = 0 mod 2 for c in conds}: column HNF."""
    n = len(A)
    if conds:
        ker = lat.kernel_mod_p([[int(x) % 2 for x in c] for c in conds], 2)
    else:
        ker = [[int(i == j) for i in range(n)] for j in range(n)]
    gens = [[2 * int(i == j) for i in range(n)] for j in range(n)] + ker
    return lat.hnf_columns(gens, n), ker


def F_equals(GJ, HJ, n=9):
    """F(J) = L for J given by the basis HJ (columns, L-coordinates) with Gram GJ, from F(J) = J + (1/2)(J cap 4J#)."""
    M = [list(GJ[i]) + [4 * int(i == j) for j in range(n)] for i in range(n)]
    K = zlin.int_kernel(M, 2 * n)
    gens = [[2 * HJ[r][c] for r in range(n)] for c in range(n)]
    for k in K:
        c = k[:n]
        gens.append([sum(HJ[r][s] * c[s] for s in range(n)) for r in range(n)])
    return lat.hnf_columns(gens, n) == [[2 * int(i == j) for j in range(n)] for i in range(n)]


def add_reduced(classes, G, tag):
    Tl, Gr = zlin.lll_gram(G)
    ci, Z, new = classes.add(Gr, tag)
    return ci, Z, new, Gr, Tl


# ------------------------------------------------------------------ ambient unimodular lattices
def _ident(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def _perm(n, i, j):
    M = _ident(n)
    M[i][i] = M[j][j] = 0
    M[i][j] = M[j][i] = 1
    return M


def _sign(n, idxs):
    M = _ident(n)
    for i in idxs:
        M[i][i] = -1
    return M


def ambient(name, n):
    """(Gram, generators): each generator g satisfies g^T A g = A and |det g| = 1 (checked)."""
    if name == "Z":
        A = _ident(n)
        gens = [_perm(n, i, i + 1) for i in range(n - 1)] + [_sign(n, [0])]
    elif name == "E8Z":
        C = [[0] * 8 for _ in range(8)]
        for i in range(8):
            C[i][i] = 2
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (4, 7)]:
            C[i][j] = C[j][i] = -1
        m = n - 8
        A = [[0] * n for _ in range(n)]
        for i in range(8):
            for j in range(8):
                A[i][j] = C[i][j]
        for i in range(m):
            A[8 + i][8 + i] = 1
        gens = []
        for i in range(8):
            S = _ident(n)
            for c in range(8):
                S[i][c] -= C[i][c]
            gens.append(S)
        gens += [_perm(n, 8 + i, 9 + i) for i in range(m - 1)] + [_sign(n, [8])]
    elif name == "D12p":
        gd = []
        for i in range(11):
            v = [0] * 12
            v[i], v[i + 1] = 2, -2
            gd.append(v)
        v = [0] * 12
        v[10], v[11] = 2, 2
        gd.append(v)
        gd.append([1] * 12)
        Bd = lat.hnf_columns(gd, 12)
        BtB = lat.matmul(lat.transpose(Bd), Bd)
        assert all(x % 4 == 0 for r in BtB for x in r)
        A = [[x // 4 for x in r] for r in BtB]
        Bi = lat.inverse_frac(Bd)
        gens = []
        for g in [_perm(12, i, i + 1) for i in range(11)] + [_sign(12, [0, 1])]:
            M = lat.matmul(lat.matmul(Bi, g), Bd)
            assert all(x.denominator == 1 for r in M for x in r)
            gens.append([[int(x) for x in r] for r in M])
    else:
        raise ValueError(name)
    assert lat.det_int(A) == 1 and lat.is_pos_def(A)
    for g in gens:
        assert lat.congruence(g, A) == A and abs(lat.det_int(g)) == 1
    return A, gens


def pair_orbits(S, A, gens):
    """Orbit representatives of ordered pairs (i, j) of rows of S with S_i . S_j = 0 under the generators: each
    generator permutes the sorted pair codes (checked); labels are propagated along every generator and its inverse,
    with pointer jumping, until stable. The representative of an orbit is its first pair in code order."""
    An = np.array(A, dtype=np.int64)
    IP = S @ An @ S.T
    ii, jj = np.nonzero(IP == 0)
    del IP
    m = len(S)
    codes = ii.astype(np.int64) * m + jj.astype(np.int64)
    order = np.argsort(codes)
    codes, ii, jj = codes[order], ii[order], jj[order]
    idx = {tuple(int(t) for t in v): k for k, v in enumerate(S)}
    perms, invs = [], []
    for g in gens:
        img = S @ np.array(g, dtype=np.int64).T
        perm = np.array([idx[tuple(int(t) for t in r)] for r in img], dtype=np.int64)
        ic = perm[ii] * m + perm[jj]
        pos = np.searchsorted(codes, ic)
        assert np.all(codes[pos] == ic)
        pos = pos.astype(np.int32)
        inv = np.empty_like(pos)
        inv[pos] = np.arange(len(pos), dtype=np.int32)
        perms.append(pos)
        invs.append(inv)
        del img, ic
    lab = np.arange(len(codes), dtype=np.int32)
    while True:
        old = lab
        for pos, inv in zip(perms, invs):
            lab = np.minimum(lab, lab[pos])
            lab = np.minimum(lab, lab[inv])
        lab = lab[lab]
        if np.array_equal(lab, old):
            break
    reps, seen = [], set()
    for k in range(len(codes)):
        if int(lab[k]) not in seen:
            seen.add(int(lab[k]))
            reps.append((int(ii[k]), int(jj[k])))
    return reps, len(codes)


def complement(A, Tvecs):
    n = len(A)
    M = [[sum(t[i] * A[i][j] for i in range(n)) for j in range(n)] for t in Tvecs]
    K = zlin.int_kernel(M, n)
    T, Gr = zlin.lll_gram(zlin.gram_of(K, A))
    basis = [[sum(K[s][r] * T[s][c] for s in range(len(K))) for r in range(n)] for c in range(len(K))]
    assert zlin.gram_of(basis, A) == Gr
    return basis, Gr


def roots(mode, log):
    """mode 'endpoint': complements of a primitive diag(2,3,3) in Z^12, E8+Z^4, D12+ with det 18, type 81 and the
    target 3-adic class. mode 'interior': complements of diag(3,3) in Z^11, E8+Z^3 with det 9 and the target class.
    Returns (class representatives, stats)."""
    amb = [("Z", 12), ("E8Z", 12), ("D12p", 12)] if mode == "endpoint" else [("Z", 11), ("E8Z", 11)]
    det_want = 18 if mode == "endpoint" else 9
    classes = iso.ClassList(inv_bound=4, theta_bound=6, node_limit=3000000)
    stats = {"ambients": [], "kept": 0, "rejected": 0}
    for name, n in amb:
        A, gens = ambient(name, n)
        An = np.array(A, dtype=np.int64)
        V = iso.short_vectors(A, 3)
        nm = np.einsum("ij,jk,ik->i", V, An, V)
        S3, S2 = V[nm == 3], V[nm == 2]
        reps, npairs = pair_orbits(S3, A, gens)
        tried = 0
        for (i, j) in reps:
            b, c = S3[i], S3[j]
            if mode == "endpoint":
                avs = S2[((S2 @ An @ b) == 0) & ((S2 @ An @ c) == 0)].tolist()
                triples = [[a, b.tolist(), c.tolist()] for a in avs]
            else:
                triples = [[b.tolist(), c.tolist()]]
            for Tv in triples:
                tried += 1
                basis, Gr = complement(A, Tv)
                ok = lat.det_int(Gr) == det_want
                if ok:
                    t2, t3 = types(Gr)
                    want2 = {0: (8, "odd"), 1: (1, "odd")} if mode == "endpoint" else {0: (9, "odd")}
                    ok = (t2 == want2 and t3 == (T3_B if mode == "endpoint" else T3_BETA))
                if ok:
                    classes.add(Gr, "%s:%d" % (name, tried))
                    stats["kept"] += 1
                else:
                    stats["rejected"] += 1
        stats["ambients"].append({"name": name, "pair_orbits": len(reps), "ordered_pairs": npairs, "tried": tried})
        log("%s roots: ambient %s rank %d, pair orbits %d, tried %d, classes so far %d" %
            (mode, name, n, len(reps), tried, len(classes.reps)))
    stats["classes"] = len(classes.reps)
    stats["undecided"] = len(classes.undecided)
    return [G for G, _ in classes.reps], stats


# ------------------------------------------------------------------ endpoint reverse steps
def endpoint_middles(root_reps, log):
    classes = iso.ClassList(inv_bound=4, theta_bound=8, node_limit=3000000)
    kept = 0
    for r, A in enumerate(root_reps):
        for code in range(1, 512):
            phi = [(code >> (8 - i)) & 1 for i in range(9)]
            H, _ = sub_from_conditions(A, [phi])
            G = lat.congruence(H, A)
            t2, t3 = types(G)
            if lat.det_int(G) == 72 and t2 == {0: (6, "odd"), 1: (3, "odd")} and t3 == T3_B:
                add_reduced(classes, G, "R%d:%s" % (r, bits_to_str(phi)))
                kept += 1
    log("endpoint middles: kept %d hyperplanes, %d classes" % (kept, len(classes.reps)))
    return [G for G, _ in classes.reps], {"kept": kept, "classes": len(classes.reps),
                                          "undecided": len(classes.undecided)}


def alternating_planes(A):
    n = len(A)
    Am = [[x % 2 for x in r] for r in A]
    rad = lat.kernel_mod_p(Am, 2)
    span, comp = [list(r) for r in rad], []
    for i in range(n):
        e = [int(i == j) for j in range(n)]
        if len(lat.rref_mod_p(span + [e], 2)[0]) > len(lat.rref_mod_p(span, 2)[0]):
            span.append(e)
            comp.append(e)
    vecs = [[sum(b * c[j] for b, c in zip(bits, comp)) % 2 for j in range(n)]
            for bits in itertools.product((0, 1), repeat=len(comp)) if any(bits)]

    def bf(u, v):
        return sum(u[i] * Am[i][j] * v[j] for i in range(n) for j in range(n)) % 2

    def nrm(u):
        return sum(Am[i][i] * u[i] for i in range(n)) % 2

    seen, out = set(), []
    for u, v in itertools.combinations(vecs, 2):
        w = [(a + b) % 2 for a, b in zip(u, v)]
        key = frozenset([tuple(u), tuple(v), tuple(w)])
        if key in seen:
            continue
        seen.add(key)
        if nrm(u) == 0 and nrm(v) == 0 and bf(u, v) == 1:
            out.append((u, v))
    return out


def endpoint_parents(mid_reps, log):
    classes = iso.ClassList(inv_bound=3, theta_bound=8, node_limit=3000000)
    cand = kept = 0
    for m, A in enumerate(mid_reps):
        for (u, v) in alternating_planes(A):
            cand += 1
            cu = [sum(A[i][j] * u[j] for j in range(9)) for i in range(9)]
            cv = [sum(A[i][j] * v[j] for j in range(9)) for i in range(9)]
            H, _ = sub_from_conditions(A, [cu, cv])
            G = lat.congruence(H, A)
            t2, t3 = types(G)
            if (lat.det_int(G) == 1152 and t2 == {0: (4, "odd"), 1: (3, "odd"), 2: (2, "even")} and t3 == T3_B
                    and F_equals(G, H)):
                add_reduced(classes, G, "M%d:%s,%s" % (m, bits_to_str(u), bits_to_str(v)))
                kept += 1
    log("endpoint parents: %d candidates, %d kept, %d classes" % (cand, kept, len(classes.reps)))
    return [G for G, _ in classes.reps], {"candidates": cand, "kept": kept, "classes": len(classes.reps),
                                          "undecided": len(classes.undecided)}


# ------------------------------------------------------------------ interior: W -> H -> P
def _span(basis, n):
    return [[sum(b * v[j] for b, v in zip(bits, basis)) % 2 for j in range(n)]
            for bits in itertools.product((0, 1), repeat=len(basis))]


def iso_subspaces(Am, A, d):
    n = len(Am)
    allv = [list(b) for b in itertools.product((0, 1), repeat=n) if any(b)]

    def bf(u, v):
        return sum(u[i] * Am[i][j] * v[j] for i in range(n) for j in range(n) if u[i] and v[j]) % 2

    iso_v = [v for v in allv if bf(v, v) == 0]
    found = {}

    def rec(basis, start):
        if len(basis) == d:
            key = tuple(tuple(r) for r in lat.rref_mod_p(basis, 2)[0])
            found.setdefault(key, [list(r) for r in key])
            return
        for idx in range(start, len(iso_v)):
            v = iso_v[idx]
            if all(bf(v, u) == 0 for u in basis) and len(lat.rref_mod_p(basis + [v], 2)[0]) == len(basis) + 1:
                rec(basis + [v], idx + 1)

    rec([], 0)
    out = []
    for key, rows in found.items():
        if any(sum(A[i][j] * x[i] * x[j] for i in range(n) for j in range(n)) % 4 == 2 for x in _span(rows, n) if any(x)):
            out.append(rows)
    return out


def interior_H(W_reps, log):
    per_d = {d: iso.ClassList(inv_bound=2, theta_bound=6, node_limit=3000000) for d in (1, 2, 3)}
    stats = {}
    for w, A in enumerate(W_reps):
        Am = [[x % 2 for x in r] for r in A]
        gens = iso.random_automorphisms(A, 40, seed=1000 + w)
        for d in (1, 2, 3):
            Vs = iso_subspaces(Am, A, d)
            keys = [iso.subspace_key(V) for V in Vs]
            reps = iso.orbit_reps_subspaces(keys, gens)
            assert sum(sz for _, sz in reps) == len(keys)
            for key, _ in reps:
                V = [list(r) for r in key]
                conds = [[sum(A[i][j] * v[j] for j in range(9)) for i in range(9)] for v in V]
                H, _ = sub_from_conditions(A, conds)
                G = lat.congruence(H, A)
                t2, t3 = types(G)
                if t2 == {0: (9 - 2 * d, "odd"), 1: (2 * d, "odd")} and t3 == T3_BETA:
                    add_reduced(per_d[d], G, "W%d:d%d" % (w, d))
            stats["W%d_d%d" % (w, d)] = {"V": len(keys), "orbits": len(reps)}
        log("interior H: W class %d done; classes so far %s" % (w, [len(per_d[d].reps) for d in (1, 2, 3)]))
    stats["classes"] = {d: len(per_d[d].reps) for d in (1, 2, 3)}
    stats["undecided"] = sum(len(per_d[d].undecided) for d in (1, 2, 3))
    return {d: [G for G, _ in per_d[d].reps] for d in (1, 2, 3)}, stats


def _complete_basis(sub, m):
    span, added = [list(r) for r in sub], []
    for i in range(m):
        e = [int(i == j) for j in range(m)]
        if not span or len(lat.rref_mod_p(span + [e], 2)[0]) > len(lat.rref_mod_p(span, 2)[0]):
            span.append(e)
            added.append(e)
    return added


def good_subspaces(Gm, r):
    """r-dim subspaces S of F_2^m (form Gm) with Gm|S nondegenerate, S odd and S^perp odd (oddness is linear)."""
    m = len(Gm)
    vecs = [list(b) for b in itertools.product((0, 1), repeat=m) if any(b)]

    def bf(u, v):
        return sum(u[i] * Gm[i][j] * v[j] for i in range(m) for j in range(m)) % 2

    found = {}

    def rec(basis, start):
        if len(basis) == r:
            key = tuple(tuple(x) for x in lat.rref_mod_p(basis, 2)[0])
            if key in found:
                return
            B = [list(x) for x in key]
            if lat.rank_mod_p([[bf(u, v) for v in B] for u in B], 2) != r or all(bf(u, u) == 0 for u in B):
                return
            perp = lat.kernel_mod_p([[sum(Gm[i][j] * u[j] for j in range(m)) % 2 for i in range(m)] for u in B], 2)
            if not perp or all(bf(u, u) == 0 for u in perp):
                return
            found[key] = (B, perp)
            return
        for idx in range(start, len(vecs)):
            v = vecs[idx]
            if len(lat.rref_mod_p(basis + [v], 2)[0]) == len(basis) + 1:
                rec(basis + [v], idx + 1)

    rec([], 0)
    return list(found.values())


def interior_P(H_reps, theta, log):
    bound = {m: theta[4 * m] for m in range(1, 6)}
    out, stats = {}, {}
    for d in (1, 2, 3):
        p = 2 * d
        for e in sorted({k[2] for k in LABELS_BY_KPE if k[1] == p}):
            k = 9 - p - e
            key = (k, p, e)
            cl = iso.ClassList(inv_bound=3, theta_bound=8, node_limit=3000000)
            pruned = 0
            for h, A in enumerate(H_reps[d]):
                Am = [[x % 2 for x in r] for r in A]
                rad = lat.kernel_mod_p(Am, 2)
                assert len(rad) == p
                comp = _complete_basis(rad, 9)
                GX = [[sum(u[i] * Am[i][j] * v[j] for i in range(9) for j in range(9)) % 2 for v in comp] for u in comp]
                keys = []
                for C, perp in good_subspaces(GX, e):
                    Alift = [[sum(a[s] * comp[s][j] for s in range(len(comp))) % 2 for j in range(9)] for a in perp]
                    keys.append(iso.subspace_key(Alift + [list(r) for r in rad]))
                gens = iso.random_automorphisms(A, 40, seed=2000 + 100 * d + h)
                reps = iso.orbit_reps_subspaces(keys, gens)
                assert sum(sz for _, sz in reps) == len(keys)
                for skey, _ in reps:
                    S = [list(r) for r in skey]
                    Hm, _ = sub_from_conditions(A, lat.kernel_mod_p(S, 2))
                    G = lat.congruence(Hm, A)
                    t2, t3 = types(G)
                    if not (t2 == {0: (k, "odd"), 1: (p, "odd"), 2: (e, "odd")} and t3 == T3_BETA and F_equals(G, Hm)):
                        continue
                    cnt = iso.theta_norm_counts(G, 5)
                    if any(cnt[mm] > bound[mm] for mm in range(1, 6)):
                        pruned += 1
                        continue
                    add_reduced(cl, G, "H%d.%d" % (d, h))
            out[key] = [G for G, _ in cl.reps]
            stats["%d%d%d" % key] = {"classes": len(cl.reps), "pruned": pruned, "undecided": len(cl.undecided)}
            log("interior P_int type %s: %d classes (%d pruned by theta)" % (key, len(cl.reps), pruned))
    return out, stats


# ------------------------------------------------------------------ interior: P -> B with the theta filter
def class_arrays(A, N):
    V = iso.short_vectors(A, N)
    h = np.zeros((512, N + 1), dtype=np.int64)
    h[0, 0] = 1
    if len(V):
        An = np.array(A, dtype=np.int64)
        nm = np.einsum("ij,jk,ik->i", V, An, V)
        np.add.at(h, ((V & 1) @ WEIGHTS, nm), 1)
    return h


def _mask(v):
    return int(sum((int(x) & 1) << (8 - i) for i, x in enumerate(v)))


def _unmask(m):
    return [(m >> (8 - i)) & 1 for i in range(9)]


def _span_masks(basis):
    out = [0]
    for b in basis:
        out = out + [x ^ b for x in out]
    return out


def _lin(coeffs, basis):
    return [sum(c * b[j] for c, b in zip(coeffs, basis)) % 2 for j in range(9)]


def _structure(A):
    n = 9
    Am = [[x % 2 for x in r] for r in A]
    rad = lat.kernel_mod_p(Am, 2)

    def ip(u, v):
        return sum(u[i] * A[i][j] * v[j] for i in range(n) for j in range(n))

    B1 = [[(ip(u, v) // 2) % 2 for v in rad] for u in rad]
    zc = lat.kernel_mod_p(B1, 2)
    yc = _complete_basis(zc, len(rad))

    def comb(coeffs):
        return [sum(c * r[j] for c, r in zip(coeffs, rad)) % 2 for j in range(n)]

    Zv, Yv = [comb(c) for c in zc], [comb(c) for c in yc]
    Xv = _complete_basis(rad, n)
    GX = [[sum(u[i] * Am[i][j] * v[j] for i in range(n) for j in range(n)) % 2 for v in Xv] for u in Xv]
    GY = [[(ip(u, v) // 2) % 2 for v in Yv] for u in Yv]
    return Zv, Yv, Xv, GX, GY


def survivors(A, lab, theta, N, h):
    a, b, c, d, e = (int(ch) for ch in lab)
    Zv, Yv, Xv, GX, GY = _structure(A)
    p, ee = len(Yv), len(Zv)
    assert (len(Xv), p, ee) == (a + c, b + d, e)
    th = np.array(theta[:N + 1], dtype=np.int64)
    Ds, As = good_subspaces(GY, b), good_subspaces(GX, a)
    idx = np.arange(512)
    out, total = [], 0
    for Dbasis, _ in Ds:
        dvecs = [_lin(cf, Yv) for cf in Dbasis]
        dcomp = [_lin(cf, Yv) for cf in _complete_basis(Dbasis, p)]
        for phi in itertools.product((0, 1), repeat=b * ee):
            lifted = []
            for i in range(b):
                v = list(dvecs[i])
                for j in range(ee):
                    if phi[i * ee + j]:
                        v = [(x + y) % 2 for x, y in zip(v, Zv[j])]
                lifted.append(_mask(v))
            SW = np.zeros((512, N + 1), dtype=np.int64)
            for w in _span_masks(lifted):
                SW += h[idx ^ w]
            if np.any(SW[0] > th):
                total += len(As) * (2 ** (a * (p - b + ee)))
                continue
            lifts = np.array(_span_masks([_mask(v) for v in dcomp] + [_mask(z) for z in Zv]), dtype=np.int64)
            for Abasis, _ in As:
                avecs = [_mask(_lin(cf, Xv)) for cf in Abasis]
                grids = np.meshgrid(*([lifts] * a), indexing="ij")
                X_ = [np.bitwise_xor(g.ravel(), avecs[i]) for i, g in enumerate(grids)]
                ncomb = X_[0].shape[0]
                total += ncomb
                tot = np.zeros((ncomb, N + 1), dtype=np.int64)
                for s in range(2 ** a):
                    xs = np.zeros(ncomb, dtype=np.int64)
                    for i in range(a):
                        if (s >> i) & 1:
                            xs ^= X_[i]
                    tot += SW[xs]
                for t in np.nonzero(np.all(tot == th, axis=1))[0]:
                    out.append(lifted + [int(X_[i][t]) for i in range(a)])
    return out, total


def interior_B(P_reps, theta, parents_b, log, N=11):
    """Returns (hits: list index of the given parents -> count, stats). parents_b: the listed interior parents
    (b-Grams, even with all entries even); matching is done in beta-normalization."""
    pB = [[[x // 2 for x in r] for r in G] for G in parents_b]
    prof = {}
    for i, Bv in enumerate(pB):
        prof.setdefault(hash(iso.profile(Bv, 9)), []).append(i)
    hits, stats, maps = {}, {"U_total": 0, "survivors": 0, "orbits": 0, "rejected": 0, "unmatched": 0,
                               "type_or_F_fail": 0}, []
    for key, reps in P_reps.items():
        for pc, A in enumerate(reps):
            h = class_arrays(A, N)
            for lab in LABELS_BY_KPE[key]:
                surv, total = survivors(A, lab, theta, N, h)
                stats["U_total"] += total
                stats["survivors"] += len(surv)
                if not surv:
                    continue
                keys = [iso.subspace_key([_unmask(m) for m in bas]) for bas in surv]
                gens = iso.random_automorphisms(A, 30, seed=3000 + pc)
                orbs = iso.orbit_reps_subspaces(keys, gens)
                assert sum(sz for _, sz in orbs) == len(keys)
                stats["orbits"] += len(orbs)
                for skey, _ in orbs:
                    U = [list(r) for r in skey]
                    Hm, _ = sub_from_conditions(A, lat.kernel_mod_p(U, 2))
                    G = lat.congruence(Hm, A)
                    s2, _ = lat.string_2(G)
                    js2 = lat.jordan_summary(G, 2)
                    if not (s2 == [int(ch) for ch in lab] and all(js2[v]["type"] == "odd" for v in js2)
                            and F_equals(G, Hm)):
                        stats["type_or_F_fail"] += 1
                    th20 = iso.theta_norm_counts(G, 20)
                    if th20 != theta[:21]:
                        stats["rejected"] += 1
                        continue
                    Tl, Gr = zlin.lll_gram(G)
                    match = None
                    for vi in prof.get(hash(iso.profile(Gr, 9)), []):
                        Z = iso.find_isometry(Gr, pB[vi])
                        if Z is not None:
                            match = (vi, Z)
                            break
                    if match is None:
                        stats["unmatched"] += 1
                        continue
                    vi, Z = match
                    assert lat.congruence(Z, parents_b[vi]) == [[2 * x for x in r] for r in Gr]
                    hits[vi] = hits.get(vi, 0) + 1
                    maps.append({"parent_index": vi, "type": list(key), "label": lab, "U_rref": [bits_to_str(r) for r in U],
                                 "gram_b_upper": lat.full_to_upper([[2 * x for x in r] for r in Gr]), "Z": Z,
                                 "relation": "Gram_from = Z^T Gram_to Z (b-Grams; from = rebuilt, to = listed parent)"})
            log("interior B: type %s done; parents hit so far %d" % (key, len(hits)))
    return hits, stats, maps
