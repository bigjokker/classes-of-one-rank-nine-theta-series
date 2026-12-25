"""Stage `interior`: the reduction at three and the 584 interior lifts, recomputed and compared with the stored
certificate data/prime3_lifts.json. License: MIT (see LICENSES/MIT.txt).

What is recomputed from the matrices alone: the rank-one form of B000 modulo three; for each of the 146 parents its
evenness, positivity, determinant and radical plane; the four lines with their unit values; each lift Gram; the series
of each lift through T. What is checked against the certificate: every first unequal exponent with both counts, and,
for each lift whose series agrees through T, the stored integral map to a bank row (exact Gram identity, det +-1).
With --regen the maps are found again by an exhaustive short-vector search instead of being read.
"""
from collections import Counter

from . import linalg as L
from . import prime3 as P

N = 9
DET_G = 2 ** 27 * 3 ** 2
DET_H = 24 ** 9


def run(parents, bank, cert, regen=False, only=None):
    """Returns (ok, lines, metrics). `only`: optional list of parent indices (partial run, never a PASS)."""
    lines, problems = [], []
    hb = [L.from_upper(c["matrix"]["upper"]) for c in bank["classes"]]
    T = cert["T"]
    target = L.theta(hb[0], T)
    r1 = P.rank_one_mod3(hb[0])
    if r1 is None or r1[0] != 1:
        problems.append("B000 is not l l^T modulo 3")
    lines.append(f"  B000 mod 3 = l l^T with l = {r1[1] if r1 else None}: e(x) = 2 l(x)^2 mod 3, exponents 0 or 2 mod 3")
    lines.append(f"  Theta(B000) 0..{T} = {target}")
    recs = {r["id"]: r for r in cert["lifts"]}
    if len(recs) != len(cert["lifts"]):
        problems.append("duplicate lift id in certificate")
    plist = parents["parents"]
    if [p["index"] for p in plist] != list(range(len(plist))) or len(plist) != 146:
        problems.append("parent list is not G000-G145 in order")
    idx = range(len(plist)) if only is None else only
    verdicts, fu_hist, hit = Counter(), Counter(), {}
    seen = set()
    short_bank = {}
    for g in idx:
        G = L.from_upper(plist[g]["matrix"]["upper"])
        if not (L.is_symmetric(G) and L.is_even(G) and L.is_positive_definite(G)):
            problems.append(f"G{g:03d} not an even positive definite Gram")
            continue
        if L.det_bareiss(G) != DET_G:
            problems.append(f"G{g:03d} det {L.det_bareiss(G)}")
        try:
            lns = P.radical_lines(G)
        except ValueError as exc:
            problems.append(f"G{g:03d}: {exc}")
            continue
        for l, u in enumerate(lns):
            lid = f"G{g:03d}.l{l}"
            seen.add(lid)
            r = recs.get(lid)
            if r is None:
                problems.append(f"{lid} missing from certificate")
                continue
            q = P.unit_value(G, u)
            if r["u"] != u or r["q"] != q:
                problems.append(f"{lid} line or unit value differs from the certificate")
            _, _, h = P.lift(G, u)
            if not L.is_even(h) or L.det_bareiss(h) != DET_H:
                problems.append(f"{lid} lift not even of det 24^9")
            a = L.theta(h, T)
            fu = P.first_unequal(a, target)
            if fu is not None:
                verdicts["REJECT"] += 1
                fu_hist[fu] += 1
                if r["verdict"] != "REJECT" or (r.get("first_unequal"), r.get("got"), r.get("want")) != (fu, a[fu], target[fu]):
                    problems.append(f"{lid}: recomputed REJECT at {fu} ({a[fu]} vs {target[fu]}) differs from the certificate")
                continue
            if r["verdict"] != "ISOMETRIC":
                problems.append(f"{lid}: series agrees through {T} but the certificate says {r['verdict']}")
                continue
            k = int(r["bank"][1:])
            if regen:
                if k not in short_bank:
                    short_bank[k] = P.ShortVectors(hb[k], T)
                z = P.find_isometry(P.ShortVectors(h, T), short_bank[k])
                if z is None:
                    problems.append(f"{lid}: no isometry to {r['bank']} found by the exhaustive search")
                    continue
            else:
                z = r["Z"]
            if not P.is_isometry(z, h, hb[k]):
                problems.append(f"{lid}: map to {r['bank']} fails H_lift = Z^T H_B Z, det +-1")
                continue
            verdicts["ISOMETRIC"] += 1
            hit.setdefault(r["bank"], []).append(lid)
    if only is None and seen != set(recs):
        problems.append("certificate has lift ids that do not come from the parents")
    # repeats: every bank row reached twice has one repeat record with a checked parent isometry
    rep_banks = Counter(r["bank"] for r in cert["repeats"])
    for r in cert["repeats"]:
        b, f, o = r["bank"], r["first"], r["other"]
        if only is not None and not (int(f[1:4]) in idx and int(o[1:4]) in idx):
            continue
        if sorted(hit.get(b, [])) != sorted([f, o]):
            problems.append(f"repeat {b}: lifts {hit.get(b)} differ from the record ({f}, {o})")
            continue
        g1 = L.from_upper(plist[int(f[1:4])]["matrix"]["upper"])
        g2 = L.from_upper(plist[int(o[1:4])]["matrix"]["upper"])
        phi = r["phi"]
        u1, u2 = recs[f]["u"], recs[o]["u"]
        pu = [sum(phi[i][j] * u1[j] for j in range(N)) % 3 for i in range(N)]
        sgn = 1 if pu == [x % 3 for x in u2] else (-1 if pu == [(-x) % 3 for x in u2] else 0)
        if not (P.is_isometry(phi, g1, g2) and sgn == r["sign"] and sgn != 0):
            problems.append(f"repeat {b}: parent isometry or line sign fails")
    for b, ls in hit.items():
        if len(ls) > 1 and rep_banks.get(b) != len(ls) - 1:
            problems.append(f"{b} reached by {ls} without matching repeat records")
    metrics = {"lifts_checked": sum(verdicts.values()), "REJECT": verdicts["REJECT"],
               "ISOMETRIC": verdicts["ISOMETRIC"], "bank_rows_hit": len(hit),
               "first_unequal_histogram": dict(sorted(fu_hist.items())), "repeats": len(cert["repeats"])}
    full = only is None
    if full:
        s = cert["summary"]
        expect = (s["lifts"], s["REJECT"], s["ISOMETRIC"], s["bank_rows_hit"], s["repeats"])
        got = (metrics["lifts_checked"], metrics["REJECT"], metrics["ISOMETRIC"], metrics["bank_rows_hit"],
               metrics["repeats"])
        if got != expect or got != (584, 348, 236, 208, 28):
            problems.append(f"summary {got} differs from {expect}")
        if {str(k): v for k, v in metrics["first_unequal_histogram"].items()} != s["first_unequal_histogram"]:
            problems.append("first unequal histogram differs from the certificate")
    lines.append(f"  lifts={metrics['lifts_checked']} REJECT={metrics['REJECT']} ISOMETRIC={metrics['ISOMETRIC']} "
                 f"bank_rows_hit={metrics['bank_rows_hit']} repeat_records={metrics['repeats']} maps={'regenerated' if regen else 'stored, verified'}")
    lines.append(f"  first unequal exponents: {metrics['first_unequal_histogram']}")
    for p in problems[:20]:
        lines.append("  PROBLEM " + p)
    return not problems, lines, metrics
