"""Damage tests for the endpoint stage: each test changes an in-memory copy of the certificate and must be refused.
Only a few survivors are recomputed per test, so the tests stay fast. No file is written.
License: MIT (see LICENSES/MIT.txt)."""
import copy

from . import endpoint as EP


def _limited(cert, keep_ids):
    """Restrict the survivor recomputation to the given ids while keeping every record (counts still checked)."""
    c = copy.deepcopy(cert)
    c["survivors"] = [s for s in c["survivors"] if s["id"] in keep_ids] + [s for s in c["survivors"] if s["id"] not in keep_ids]
    return c, len(keep_ids)


def tests(eparents, bank, cert):
    """Yields (name, refused, detail)."""
    first = cert["survivors"][0]["id"]

    def run(c, n=1):
        ok, lines, _ = EP.run(eparents, bank, c, limit=n)
        bad = any(l.strip().startswith("PROBLEM") for l in lines)
        return bad, next((l.strip() for l in lines if l.strip().startswith("PROBLEM")), lines[-1].strip())

    # 1. a conservation break: one first-failure count changed at one parent
    c, n = _limited(cert, {first})
    r = next(x for x in c["parents"] if x["parent"] == "P000")
    k = next(iter(r["first_unequal_counts"]))
    r["first_unequal_counts"][k] += 1
    yield ("broken_conservation_P000",) + run(c, n)
    # 2. a recorded count equal to the target at its exponent (a hidden pass relabelled as a failure)
    c, n = _limited(cert, {first})
    r = next(x for x in c["parents"] if x["parent"] == "P001")
    k = max(r["got_hist"], key=int)
    want = cert["target"][int(k)]
    g = next(iter(r["got_hist"][k]))
    r["got_hist"][k][str(want)] = r["got_hist"][k].pop(g)
    yield ("histogram_hides_a_pass_P001",) + run(c, n)
    # 3. a survivor through 18: the last alive count set to one
    c, n = _limited(cert, {first})
    r = next(x for x in c["parents"] if x["parent"] == "P138")
    r["alive_through"][-1] = 1
    yield ("planted_survivor_through_18",) + run(c, n)
    # 4. a changed count at 18 for one survivor
    c, n = _limited(cert, {first})
    c["survivors"][0]["got"] = 232
    yield ("survivor_count_at_18_set_to_target",) + run(c, n)
    # 5. a changed HNF entry of M for one survivor
    c, n = _limited(cert, {first})
    m = c["survivors"][0]["M_hnf"]
    m[8][8] *= 2  # still a canonical key, but a different lattice
    yield ("altered_child_hnf",) + run(c, n)
    # 6. a missing parent record
    c, n = _limited(cert, {first})
    c["parents"] = [x for x in c["parents"] if x["parent"] != "P193"]
    yield ("missing_parent_record_P193",) + run(c, n)
    # 7. a deleted survivor record
    c = copy.deepcopy(cert)
    c["survivors"] = c["survivors"][1:]
    yield ("deleted_survivor_record",) + run(c, 1)
    # 8. a wrong target array in the certificate
    c, n = _limited(cert, {first})
    c["target"] = list(c["target"])
    c["target"][18] = 234
    yield ("certificate_target_changed_at_18",) + run(c, n)
