"""Damage tests for the interior stage: each test changes an in-memory copy of the data and must be refused.
No file is written. License: MIT (see LICENSES/MIT.txt)."""
import copy

from . import interior as IN
from . import linalg as L


def _rec(cert, lid):
    return next(r for r in cert["lifts"] if r["id"] == lid)


def tests(parents, bank, cert):
    """Yields (name, refused, detail)."""
    # 1. a changed count at the first unequal exponent of a rejected lift
    c = copy.deepcopy(cert)
    r = _rec(c, "G091.l0")
    r["got"] += 1
    ok, lines, _ = IN.run(parents, bank, c, only=[91])
    yield "changed_count_at_first_unequal", not ok, lines[-1].strip()
    # 2. a changed exponent: claim the close failure at 22 instead of 23
    c = copy.deepcopy(cert)
    _rec(c, "G091.l2")["first_unequal"] = 22
    ok, lines, _ = IN.run(parents, bank, c, only=[91])
    yield "changed_first_unequal_exponent", not ok, lines[-1].strip()
    # 3. a planted pass: a rejected lift declared isometric to a bank row with an identity map
    c = copy.deepcopy(cert)
    r = _rec(c, "G091.l0")
    for k in ("first_unequal", "got", "want"):
        r.pop(k)
    r.update({"verdict": "ISOMETRIC", "bank": "B005", "Z": [[int(i == j) for j in range(9)] for i in range(9)]})
    ok, lines, _ = IN.run(parents, bank, c, only=[91])
    yield "planted_pass_on_close_failure", not ok, lines[-1].strip()
    # 4. a swapped map direction: the inverse map stored instead of Z, on the first lift whose map is neither
    #    symmetric nor an involution (many maps are the identity, for which the test would be vacuous)
    def generic(z):
        zz = L.matmul(z, z)
        return z != [list(x) for x in zip(*z)] and zz != [[int(i == j) for j in range(9)] for i in range(9)]
    lid = next(r["id"] for r in cert["lifts"] if r["verdict"] == "ISOMETRIC" and generic(r["Z"]))
    g = int(lid[1:4])
    c = copy.deepcopy(cert)
    r = _rec(c, lid)
    r["Z"] = [[int(x) for x in row] for row in L.inverse(r["Z"])]
    ok, lines, _ = IN.run(parents, bank, c, only=[g])
    yield f"swapped_map_direction_{lid}", not ok, lines[-1].strip()
    # 5. a transposed map on the same lift
    c = copy.deepcopy(cert)
    r = _rec(c, lid)
    r["Z"] = [list(x) for x in zip(*r["Z"])]
    ok, lines, _ = IN.run(parents, bank, c, only=[g])
    yield f"transposed_map_{lid}", not ok, lines[-1].strip()
    # 6. a map sent to the wrong bank row
    c = copy.deepcopy(cert)
    _rec(c, "G004.l3")["bank"] = "B004"
    ok, lines, _ = IN.run(parents, bank, c, only=[4])
    yield "wrong_bank_row", not ok, lines[-1].strip()
    # 7. a wrong line sign in a repeat record
    c = copy.deepcopy(cert)
    rp = next(x for x in c["repeats"] if x["bank"] == "B028")
    rp["sign"] = -rp["sign"]
    ok, lines, _ = IN.run(parents, bank, c, only=[16])
    yield "wrong_repeat_line_sign", not ok, lines[-1].strip()
    # 8. a changed line representative
    c = copy.deepcopy(cert)
    r = _rec(c, "G004.l2")
    r["u"] = [-x for x in r["u"]]
    ok, lines, _ = IN.run(parents, bank, c, only=[4])
    yield "unnormalized_line", not ok, lines[-1].strip()
    # 9. an omitted parent
    p = copy.deepcopy(parents)
    p["parents"] = p["parents"][:-1]
    ok, lines, _ = IN.run(p, bank, cert, only=[0])
    yield "omitted_parent", not ok, lines[-1].strip()
    # 10. a damaged parent Gram (one entry changed by 2 keeps evenness)
    p = copy.deepcopy(parents)
    p["parents"][4]["matrix"]["upper"][1] += 2
    ok, lines, _ = IN.run(p, bank, cert, only=[4])
    yield "damaged_parent_gram", not ok, lines[-1].strip()
    # 11. a damaged target row: B000 with H[0][0] = 44 (still even, no longer l l^T with c = 1 modulo 3)
    b = copy.deepcopy(bank)
    b["classes"][0]["matrix"]["upper"][0] -= 2
    ok, lines, _ = IN.run(parents, b, cert, only=[4])
    yield "damaged_target_row", not ok, lines[-1].strip()
    # 11b. a damaged map target: one entry of B005 changed by 2
    b = copy.deepcopy(bank)
    b["classes"][5]["matrix"]["upper"][1] += 2
    ok, lines, _ = IN.run(parents, b, cert, only=[4])
    yield "damaged_map_target_row", not ok, lines[-1].strip()
    # 12. a deleted lift record
    c = copy.deepcopy(cert)
    c["lifts"] = [r for r in c["lifts"] if r["id"] != "G004.l1"]
    ok, lines, _ = IN.run(parents, bank, c, only=[4])
    yield "deleted_lift_record", not ok, lines[-1].strip()
