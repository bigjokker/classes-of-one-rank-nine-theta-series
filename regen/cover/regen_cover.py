# SPDX-License-Identifier: MIT
# Copyright (c) 2026 bigjokker
"""Regenerate the cover of the two parent lists from scratch and join it to the package data.

Run from the package root:
    python -I -B regen/cover/regen_cover.py OUT_DIR [endpoint|interior|all]

Reads only data/interior_parents.json (146 entries) and data/endpoint_parents.json (194 entries), each a JSON object
with "count" and "parents", every entry {"index", ["string",] "matrix": {"n": 9, "upper": [45 integers]}}; anything
else is refused. Writes only under OUT_DIR (created, must not exist or be empty).
Exit codes: 0 PASS (mode all), 3 PASS of one part only (mode endpoint or interior), 1 FAIL or refused input.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import cover_lib as cl  # noqa: E402
import iso  # noqa: E402
import lat  # noqa: E402


def load_parents(path, count):
    """Strict reader: a JSON object with "count" == count and a list "parents" of exactly count entries in index
    order 0..count-1, each with "matrix": {"n": 9, "upper": 45 integers}. Returns the full Gram matrices."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d, dict) or d.get("count") != count or not isinstance(d.get("parents"), list):
        raise ValueError("%s: expected an object with count %d and a parents list" % (os.path.basename(path), count))
    rows = d["parents"]
    if len(rows) != count:
        raise ValueError("%s: %d entries, expected %d" % (os.path.basename(path), len(rows), count))
    out = []
    for k, r in enumerate(rows):
        m = r["matrix"]
        if r.get("index") != k or m.get("n") != 9:
            raise ValueError("%s: entry %d has index %r or n %r" % (os.path.basename(path), k, r.get("index"), m.get("n")))
        up = m["upper"]
        if len(up) != 45 or not all(type(x) is int for x in up):
            raise ValueError("%s: entry %d: upper must be 45 integers" % (os.path.basename(path), k))
        out.append(lat.upper_to_full(up))
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    out = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "all"
    if mode not in ("endpoint", "interior", "all"):
        print("mode must be endpoint, interior or all")
        return 1
    if os.path.exists(out) and os.listdir(out):
        print("OUT_DIR must be new or empty")
        return 1
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "w", encoding="utf-8", newline="\n")
    t0 = time.time()

    def log(msg):
        line = "[%7.1f s] %s" % (time.time() - t0, msg)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    try:
        G_int = load_parents(os.path.join(ROOT, "data", "interior_parents.json"), 146)
        P_end = load_parents(os.path.join(ROOT, "data", "endpoint_parents.json"), 194)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log("REFUSED input: %s" % exc)
        logf.close()
        return 1
    summary = {"mode": mode, "checks": {}}
    ok = True

    # target series theta(n), n = 0..20, from the first interior parent (exponent x^T G x / 2)
    G0 = G_int[0]
    if any(x % 2 for r in G0 for x in r):
        log("REFUSED input: interior parent 0 is not divisible by 2")
        logf.close()
        return 1
    B0 = [[x // 2 for x in r] for r in G0]
    theta = iso.theta_norm_counts(B0, 20)
    t2, t3 = cl.types(G0)
    local_ok = (lat.det_int(G0) == 9 * 2 ** 27 and t3 == cl.T3_B and
                sorted(v for v in t2 if t2[v][1] == "odd") == [1, 2, 3, 4, 5])
    summary["theta_0_20"] = theta
    summary["checks"]["first_parent_local_data"] = local_ok
    ok &= local_ok
    log("theta through 20 from the first interior parent: %s; local data ok %s" % (theta, local_ok))

    if mode in ("endpoint", "all"):
        R, st_r = cl.roots("endpoint", log)
        M, st_m = cl.endpoint_middles(R, log)
        P, st_p = cl.endpoint_parents(M, log)
        maps, hit = [], {}
        mine = {}
        for k, A in enumerate(P):
            mine.setdefault((lat.det_int(A), tuple(iso.theta_norm_counts(A, 8))), []).append(k)
        unmatched = []
        for i, A in enumerate(P_end):
            found = None
            for k in mine.get((lat.det_int(A), tuple(iso.theta_norm_counts(A, 8))), []):
                Z = iso.find_isometry(A, P[k])
                if Z is not None:
                    found = (k, Z)
                    break
            if found is None:
                unmatched.append(i)
                continue
            k, Z = found
            hit.setdefault(k, []).append(i)
            maps.append({"from": "endpoint parent %d" % i, "to": "rebuilt class %d" % k, "Z": Z,
                         "relation": "Gram_from = Z^T Gram_to Z"})
        bij = (not unmatched and len(hit) == len(P) == len(P_end) and all(len(v) == 1 for v in hit.values()))
        counts_ok = (st_r["classes"], st_m["classes"], st_p["classes"]) == (11, 34, 194)
        und = st_r["undecided"] + st_m["undecided"] + st_p["undecided"]
        summary["endpoint"] = {"roots": st_r, "middles": st_m, "parents": st_p, "join_bijection": bij,
                               "unmatched_listed": unmatched, "counts_11_34_194": counts_ok, "undecided": und}
        with open(os.path.join(out, "endpoint_join.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"maps": maps, "rebuilt_parents_upper": [lat.full_to_upper(A) for A in P]}, f)
        part = bij and counts_ok and und == 0
        summary["checks"]["endpoint"] = part
        ok &= part
        log("endpoint: classes %d / %d / %d, join bijection %s, PASS %s" %
            (st_r["classes"], st_m["classes"], st_p["classes"], bij, part))

    if mode in ("interior", "all"):
        W, st_w = cl.roots("interior", log)
        H, st_h = cl.interior_H(W, log)
        Pd, st_pp = cl.interior_P(H, theta, log)
        hits, st_b, maps = cl.interior_B(Pd, theta, G_int, log)
        all_once = (len(hits) == len(G_int) and all(v == 1 for v in hits.values()))
        part = (all_once and st_b["unmatched"] == 0 and st_b["type_or_F_fail"] == 0 and st_w["classes"] == 4
                and st_w["undecided"] == 0 and st_h["undecided"] == 0
                and all(v["undecided"] == 0 for v in st_pp.values()))
        summary["interior"] = {"W": st_w, "H": st_h, "P_int": st_pp, "B": st_b, "parents_hit": len(hits),
                               "each_once": all_once}
        with open(os.path.join(out, "interior_join.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"maps": maps}, f)
        summary["checks"]["interior"] = part
        ok &= part
        log("interior: W %d, H %s, parents hit %d each once %s, unmatched %d, PASS %s" %
            (st_w["classes"], st_h["classes"], len(hits), all_once, st_b["unmatched"], part))

    summary["seconds"] = round(time.time() - t0, 1)
    summary["result"] = ("PASS" if mode == "all" else "PARTIAL PASS (%s only)" % mode) if ok else "FAIL"
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1, default=str)
        f.write("\n")
    log(summary["result"])
    logf.close()
    if not ok:
        return 1
    return 0 if mode == "all" else 3


if __name__ == "__main__":
    sys.exit(main())
