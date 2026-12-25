"""Offline reader for the inverse problem of one rank-nine theta series (version 1.0.0).

    python -I -B reader.py all [--regen]
    python -I -B reader.py example | interior [--regen] [--only-parents I ...] | endpoint | dual | damage

Exit codes: 0 PASS, 1 FAIL, 2 usage or initial identity failure, 3 INCOMPLETE (partial run).
License: MIT (see LICENSES/MIT.txt).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

if not __debug__:
    sys.stderr.write("Assertions are required; run Python without -O or -OO.\n")
    sys.exit(1)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from reader_core import example as EX  # noqa: E402
from reader_core import interior as IN  # noqa: E402
from reader_core import damage_interior as DI  # noqa: E402
from reader_core import dyadic as DY  # noqa: E402
from reader_core import endpoint as EP  # noqa: E402
from reader_core import damage_endpoint as DE  # noqa: E402


def _has_bool_or_float(v):
    if isinstance(v, (bool, float)):
        return True
    if isinstance(v, list):
        return any(_has_bool_or_float(x) for x in v)
    return False


def load(name):
    def strict(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError(f"duplicate key {k} in {name}")
            if _has_bool_or_float(v):
                raise ValueError(f"boolean or float value at {name}:{k}")
            d[k] = v
        return d
    def no_float(text):
        raise ValueError(f"float {text} in {name}")
    return json.loads((ROOT / "data" / name).read_bytes().decode("utf-8"), object_pairs_hook=strict,
                      parse_float=no_float)


def stage_identity(label):
    r = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "integrity.py")], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    status = "PASS" if r.returncode == 0 else "FAIL"
    return status, f"{status} {label} (file identity only; proves no theorem)", ["  " + l for l in out[-3:]]


def stage_example(parents, bank):
    ok, lines = EX.run(parents, bank)
    status = "PASS" if ok else "FAIL"
    return status, f"{status} example (worked lifts at three)", lines


def stage_interior(parents, bank, regen=False, only=None):
    cert = load("prime3_lifts.json")
    ok, lines, _ = IN.run(parents, bank, cert, regen=regen, only=only)
    status = ("PASS" if ok else "FAIL") if only is None else ("INCOMPLETE" if ok else "FAIL")
    return status, f"{status} interior (146 parents x 4 lines, Theta through {cert['T']})", lines


def stage_endpoint(bank):
    cert = load("endpoint_certificate.json")
    ok, lines, _ = EP.run(load("endpoint_parents.json"), bank, cert)
    status = "PASS" if ok else "FAIL"
    return status, f"{status} endpoint (certificate of the exclusion at degree {cert['T']}, survivors recomputed)", lines


def stage_dual(bank):
    try:
        n = DY.run(load("endpoint_parents.json"), bank, load("endpoint_certificate.json"))
    except ValueError as exc:
        return "FAIL", "FAIL dual", ["  " + str(exc)]
    return "PASS", f"PASS dual (exponent 8: reference 8, count 10 for all {n} survivors)", []


def stage_damage(parents, bank):
    cert = load("prime3_lifts.json")
    lines, n_ok, n = [], 0, 0
    ecert, eparents = load("endpoint_certificate.json"), load("endpoint_parents.json")
    for gen in (DI.tests(parents, bank, cert), DE.tests(eparents, bank, ecert)):
        while True:
            try:
                name, refused, detail = next(gen)
            except StopIteration:
                break
            except Exception as exc:  # a crash is reported as a failure of the damage test itself
                name, refused, detail = "exception", False, f"{type(exc).__name__}: {exc}"
            n += 1
            n_ok += bool(refused)
            lines.append(f"  [{'PASS' if refused else 'FAIL'}] {name}: {'refused' if refused else 'ACCEPTED'} | {detail[:150]}")
    status = "PASS" if n_ok == n and n >= 21 else "FAIL"
    return status, f"{status} damage: {n_ok}/{n} damaged inputs refused", lines


def main(argv=None):
    ap = argparse.ArgumentParser(description="Offline reader: one rank-nine theta series, inverse problem.")
    ap.add_argument("stage", choices=("example", "interior", "endpoint", "dual", "damage", "all"))
    ap.add_argument("--regen", action="store_true", help="interior: find every map again instead of reading it")
    ap.add_argument("--only-parents", type=int, nargs="+", metavar="I", help="interior: partial run (exit 3)")
    args = ap.parse_args(argv)
    if args.only_parents is not None and (args.stage != "interior" or any(not 0 <= i < 146 for i in args.only_parents)):
        ap.error("--only-parents takes indices 0..145 and applies to the interior stage")
    if args.regen and args.stage not in ("interior", "all"):
        ap.error("--regen applies to the interior and all stages")
    if args.stage == "all":
        st, head, lines = stage_identity("identity")
        print(head)
        for l in lines:
            print(l)
        if st != "PASS":
            print("RESULT all: FAIL")
            return 2
    parents, bank = load("interior_parents.json"), load("rank9_bank208.json")
    if args.stage == "all":
        results = [stage_example(parents, bank), stage_interior(parents, bank, regen=args.regen), stage_endpoint(bank),
                   stage_dual(bank), stage_damage(parents, bank), stage_identity("identity_after")]
    else:
        results = [{"example": lambda: stage_example(parents, bank),
                    "interior": lambda: stage_interior(parents, bank, regen=args.regen, only=args.only_parents),
                    "endpoint": lambda: stage_endpoint(bank),
                    "dual": lambda: stage_dual(bank),
                    "damage": lambda: stage_damage(parents, bank)}[args.stage]()]
    for st, head, lines in results:
        print(head)
        for l in lines:
            print(l)
    statuses = [st for st, _, _ in results]
    status = "PASS" if all(x == "PASS" for x in statuses) else ("INCOMPLETE" if "FAIL" not in statuses else "FAIL")
    print(f"RESULT {args.stage}: {status}")
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3}[status]


if __name__ == "__main__":
    sys.exit(main())
