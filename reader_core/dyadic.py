"""Supplement to the endpoint calculation. Rebuild each dyadic dual in the
child's own basis and count all vectors through exponent eight. MIT license.
"""
from collections import Counter
from . import linalg as L, sublattice as S


def scaled_dual(g):
    """Gram of (L + 3 L#, 64B). The odd part of L#/L has exponent three."""
    det = (2 ** 27) * 9
    if (not L.is_symmetric(g) or not L.is_even(g) or L.det_bareiss(g) != det
            or not L.is_positive_definite(g) or len(L.kernel_mod_p(g, 3)) != 2):
        raise ValueError("unexpected source lattice")
    gens = S.columns(L.identity(9)) + [[3*x for x in col] for col in S.columns(L.inverse(g))]
    h = L.gram_change(g, S.hnf(gens))
    if any((64*x).denominator != 1 for row in h for x in row):
        raise ValueError("nonintegral scaled dual")
    d = [[int(64*x) for x in row] for row in h]
    if not L.is_even(d) or L.det_bareiss(d) != det or not L.is_positive_definite(d):
        raise ValueError("unexpected scaled dual")
    return d


def run(eparents, bank, cert):
    h = L.from_upper(bank["classes"][0]["matrix"]["upper"])
    if any(x % 3 != int(i == j == 0) for i, row in enumerate(h) for j, x in enumerate(row)):
        raise ValueError("unexpected reference residue")
    t = L.identity(9)
    t[0][0] = 3
    ref = [[x//3 for x in row] for row in L.gram_change(h, t)]
    if L.theta(scaled_dual(ref), 8) != [1, 0, 0, 0, 0, 4, 4, 8, 8]:
        raise ValueError("reference coefficients differ")
    grams = {f"P{p['index']:03d}": L.from_upper(p["matrix"]["upper"]) for p in eparents["parents"]}
    rows = cert["survivors"]
    if Counter(s["parent"] for s in rows) != {"P138": 128, "P144": 128}:
        raise ValueError("unexpected survivor counts")
    seen = set()
    for s in rows:
        m = s["M_hnf"]
        key = s["parent"], tuple(map(tuple, m))
        if key in seen or not S.is_hnf_key(m):
            raise ValueError("repeated or noncanonical survivor")
        seen.add(key)
        g = L.gram_change(grams[s["parent"]], m)
        if L.theta(scaled_dual(g), 8)[8] != 10:
            raise ValueError("incorrect dual coefficient for " + str(s["id"]))
    return len(seen)
