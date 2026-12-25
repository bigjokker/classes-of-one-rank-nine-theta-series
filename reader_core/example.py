"""Stage `example`: the worked example of the paper, from the matrices alone (a few seconds).
License: MIT (see LICENSES/MIT.txt)."""
from . import linalg as L
from . import prime3 as P

N = 9
CLOSE_FAIL = "G091"


def run(parents, bank, T=23):
    lines, problems = [], []
    hb = [L.from_upper(c["matrix"]["upper"]) for c in bank["classes"]]
    target = L.theta(hb[0], T)
    r1 = P.rank_one_mod3(hb[0])
    lines.append(f"  B000: H[0][0] = {hb[0][0][0]} = {hb[0][0][0] % 3} mod 3, every other entry = 0 mod 3: "
                 f"H = l l^T mod 3 with l = {r1[1]}, so e(x) = 2 x_0^2 mod 3")
    lines.append(f"  Theta(0..{T}) = {target}  (no exponent = 1 mod 3; Theta(11) = {target[11]})")
    if r1 is None or r1[0] != 1 or target[11] != 2:
        problems.append("B000 rank-one form or Theta(11)")
    # positive: G004, its admissible lines, the lift isometric to B005
    g = L.from_upper(parents["parents"][4]["matrix"]["upper"])
    lns = P.radical_lines(g)
    qs = [P.unit_value(g, u) for u in lns]
    lines.append(f"  G004 [{parents['parents'][4]['string']}]: det {L.det_bareiss(g)} = 2^27 3^2, ker(G mod 3) a plane, "
                 f"lines u_l with q = {qs}")
    sv = {k: P.ShortVectors(hb[k], T) for k in (4, 5)}
    hits = []
    for l, u in enumerate(lns):
        i, t, h = P.lift(g, u)
        a = L.theta(h, T)
        fu = P.first_unequal(a, target)
        if fu is None:
            mine = P.ShortVectors(h, T)
            for k in (4, 5):
                z = P.find_isometry(mine, sv[k])
                if z is not None:
                    hits.append((l, k))
                    lines.append(f"  G004.l{l} u={u} q={qs[l]}: Theta agrees through {T}; Z^T H_B{k:03d} Z = H_lift "
                                 f"with det Z = {L.det_bareiss(z)}, so the lift is B{k:03d}")
        else:
            lines.append(f"  G004.l{l} u={u} q={qs[l]}: first unequal exponent {fu} ({a[fu]} vs {target[fu]})")
    if hits != [(2, 4), (3, 5)]:
        problems.append(f"lifts of G004 to B004 and B005 not found as expected: {hits}")
    # the last close failure: G091, two lines agreeing through 22 and failing at 23
    g = L.from_upper(parents["parents"][91]["matrix"]["upper"])
    late = []
    for l, u in enumerate(P.radical_lines(g)):
        _, _, h = P.lift(g, u)
        a = L.theta(h, T)
        fu = P.first_unequal(a, target)
        if fu == T:
            late.append((l, u, a[T]))
    for l, u, c in late:
        lines.append(f"  close failure G091.l{l} u={u}: Theta agrees through {T - 1}, Theta({T}) = {c} vs {target[T]}")
    if sorted(c for _, _, c in late) != [20, 28]:
        problems.append("the close failures of G091 at 23 are not 20 and 28 against 24")
    for p in problems:
        lines.append("  PROBLEM " + p)
    return not problems, lines
