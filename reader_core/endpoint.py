"""Stage `endpoint`: the certificate of the exclusion of the ninth string, checked from the matrices.

Recomputed here: the target theta(n) = Theta(3n), n = 0..18, from bank row B000; for every labelled child that agrees
with theta through 17 (stored as the HNFs of K and M in the coordinates of its parent P), the identities F(M) = K
and F(K) = P by exact sublattice arithmetic, the evenness and determinant of M, and theta_M through 18 by direct
enumeration. Checked for consistency only: the per-parent histograms of first failures produced by the full scan
(conservation of the labelled count at every exponent, no recorded count equal to the target at its exponent, no
survivor at 18, the survivor list equal in size to the count alive through 17). The scan itself is regenerated only
by the separate program of the full route. License: MIT (see LICENSES/MIT.txt).
"""
from fractions import Fraction

from . import linalg as L
from . import sublattice as S

N = 9
FIRST = 196608
SECOND = 32768
DET_M = 2 ** 27 * 3 ** 2


def target_theta(bank, T=18):
    h0 = L.from_upper(bank["classes"][0]["matrix"]["upper"])
    big = L.theta(h0, 3 * T)
    return [big[3 * n] for n in range(T + 1)]


def check_histograms(rec, target, labelled):
    """Problems of one parent record (list of strings)."""
    pr = []
    a = rec["alive_through"]
    T = len(target) - 1
    if len(a) != T + 1 or a[0] != labelled:
        pr.append("alive_through has the wrong length or does not start at the labelled count")
        return pr
    fu = {int(k): v for k, v in rec["first_unequal_counts"].items()}
    gh = {int(k): {int(g): c for g, c in v.items()} for k, v in rec["got_hist"].items()}
    for n in range(1, T + 1):
        drop = a[n - 1] - a[n]
        if drop < 0 or drop != fu.get(n, 0) or drop != sum(gh.get(n, {}).values()):
            pr.append(f"conservation fails at exponent {n}")
        if target[n] in gh.get(n, {}):
            pr.append(f"a recorded count at exponent {n} equals the target")
        if any(c <= 0 for c in gh.get(n, {}).values()):
            pr.append(f"nonpositive histogram entry at {n}")
    if set(fu) - set(range(1, T + 1)) or set(gh) - set(range(1, T + 1)):
        pr.append("histogram exponents outside 1..T")
    if a[T] != 0:
        pr.append(f"{a[T]} labelled children agree through {T}")
    return pr


def check_survivor(s, parent_gram, target):
    """Problems of one child agreeing through 17 (list of strings)."""
    pr = []
    T = len(target) - 1
    k_hnf, m_hnf = s["K_hnf"], s["M_hnf"]
    if not (S.is_hnf_key(k_hnf) and S.is_hnf_key(m_hnf)):
        return ["stored K or M is not a canonical HNF key"]
    kf = [[Fraction(x) for x in r] for r in k_hnf]
    mf = [[Fraction(x) for x in r] for r in m_hnf]
    if S.hnf(S.columns(mf)) != mf or S.hnf(S.columns(kf)) != kf:
        pr.append("HNF recomputation differs from the stored key")
    kin = L.matmul(L.inverse(kf), mf)
    if any(x.denominator != 1 for r in kin for x in r):
        pr.append("M is not contained in K")
    if S.dyadic_F(mf, parent_gram) != kf:
        pr.append("F(M) != K")
    ident = [[Fraction(int(i == j)) for j in range(N)] for i in range(N)]
    if S.dyadic_F(kf, parent_gram) != ident:
        pr.append("F(K) != P")
    gm = L.gram_change(parent_gram, m_hnf)
    if not L.is_even(gm) or L.det_bareiss(gm) != DET_M:
        pr.append("M is not even of determinant 2^27 3^2")
        return pr
    th = L.theta(gm, T)
    if th != s["theta"]:
        pr.append("theta_M differs from the stored array")
    fu = next((n for n in range(T + 1) if th[n] != target[n]), None)
    if fu != s["first_unequal"] or fu is None or th[fu] != s["got"] or target[fu] != s["want"]:
        pr.append("first unequal exponent or counts differ from the record")
    if fu is not None and fu < T:
        pr.append(f"stored as a survivor through {T - 1} but fails at {fu}")
    return pr


def run(eparents, bank, cert, limit=None):
    """Returns (ok, lines, metrics). `limit`: check only the first `limit` survivors (partial, never PASS)."""
    lines, problems = [], []
    target = target_theta(bank, cert["T"])
    if target != cert["target"]:
        problems.append("target theta differs from Theta(3n) of B000")
    lines.append(f"  target theta(0..{cert['T']}) = Theta(3n) of B000 = {target}")
    plist = eparents["parents"]
    if len(plist) != 194 or [p["index"] for p in plist] != list(range(194)):
        problems.append("endpoint parent list is not P000-P193 in order")
    grams = {f"P{p['index']:03d}": L.from_upper(p["matrix"]["upper"]) for p in plist}
    for k, g in grams.items():
        if L.det_bareiss(g) != 2 ** 7 * 9 or not L.is_positive_definite(g):
            problems.append(f"{k} is not positive definite of determinant 2^7 3^2")
    labelled = FIRST * SECOND
    if cert["labelled_per_parent"] != labelled:
        problems.append("labelled count per parent is not 196,608 x 32,768")
    recs = {r["parent"]: r for r in cert["parents"]}
    if sorted(recs) != sorted(grams):
        problems.append("the scan records do not cover exactly the 194 parents")
    alive17 = {}
    for k in sorted(recs):
        pr = check_histograms(recs[k], target, labelled)
        problems += [f"{k}: {x}" for x in pr]
        alive17[k] = recs[k]["alive_through"][cert["T"] - 1]
    surv = cert["survivors"]
    by_parent = {}
    for s in surv:
        by_parent.setdefault(s["parent"], []).append(s)
    for k in sorted(set(alive17) | set(by_parent)):
        if alive17.get(k, 0) != len(by_parent.get(k, [])):
            problems.append(f"{k}: {alive17.get(k, 0)} alive through {cert['T'] - 1} but {len(by_parent.get(k, []))} survivor records")
    ids = [s["id"] for s in surv]
    if len(set(ids)) != len(ids):
        problems.append("repeated survivor id")
    checked = 0
    for s in surv[: limit if limit is not None else len(surv)]:
        pr = check_survivor(s, grams[s["parent"]], target)
        problems += [f"{s['id']}: {x}" for x in pr]
        checked += 1
    total = sum(recs[k]["alive_through"][0] for k in recs)
    metrics = {"parents": len(recs), "labelled_total": total, "survivors_through_17": len(surv),
               "survivors_checked": checked, "agree_through_18": sum(recs[k]["alive_through"][-1] for k in recs),
               "survivor_parents": sorted(by_parent),
               "got_at_18": sorted(set(s["got"] for s in surv))}
    lines.append(f"  parents={metrics['parents']} labelled children={total} survivors through {cert['T'] - 1}="
                 f"{metrics['survivors_through_17']} (parents {metrics['survivor_parents']}) recomputed="
                 f"{checked} agree through {cert['T']}={metrics['agree_through_18']}")
    lines.append(f"  counts at {cert['T']} of the survivors: {metrics['got_at_18']} against {target[-1]}")
    for p in problems[:20]:
        lines.append("  PROBLEM " + p)
    return not problems and limit is None, lines, metrics
