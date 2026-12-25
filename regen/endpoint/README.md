# Endpoint exclusion through theta exponent 18: regeneration

The programs use the MIT license (see LICENSE.md at the package root). Exact integer computation; no floating point enters any decision.

## Command (from the package root)

```text
python -I -B regen/endpoint/regen_endpoint.py OUT_DIR [--parents 0,1,...] [--workers N]
```

- Reads only `data/endpoint_parents.json` (the endpoint Gram matrices, zero-based order), `data/rank9_bank208.json`
  (the target is computed from bank row 0) and `data/endpoint_certificate.json`.
- Writes only under `OUT_DIR`, which must not exist yet. It writes `target.json`, `parents/P###.json` (one record per
  parent: alive_through, first_unequal_counts, got_hist, agreements through 18, survivors with K_hnf, M_hnf and theta,
  timings) and `COMPARE.json`.
- Exit codes:
  - 0: full run, every compared field equal to the certificate.
  - 1: a difference or a failed internal check.
  - 3: a `--parents` subset with every compared field equal.
  - 2: usage or input error.
- `--workers N` runs N worker processes (spawn). Each needs about 350 MB. The default is 1.

## Requirements

Python 3 with numpy and numba. Tested with Python 3.11.9, numpy 2.2.6 and numba 0.61.2 on 64-bit Windows. Nothing else
is needed: no compiler and no network.

## What is computed

1. **Target.** theta(n) = Theta(3n) for n = 0..18, where Theta counts the vectors x of bank row 0 with
   x^T H x / 2 = t, the zero vector once and x, -x separately. The determinant is checked, and the vectors are
   enumerated exactly (Schur-complement recursion in Python integers, every leaf re-evaluated).
2. **Per parent P.** Every vector with x^T P x <= 36 is enumerated exactly. The run builds the binary filtration of
   P/2P and the 196,608 first flags (flags.py), and for each first flag all 32,768 second flags with mod-4 carries in
   the coordinates of K/2K. Every labelled pair (U, U') then gets its child's counts theta_M(n), n = 0..18
   (kernel.py: bit-sliced integer counters or direct sums). The run records the first exponent where they differ
   from the target and the count got there. Built-in checks: total = 196,608 x 32,768, conservation of
   alive_through, and no counter or histogram overflow.
3. **Survivors.** Every pair that agrees through 17 is rebuilt as a lattice (Hermite normal forms of K and M,
   literal.py). Its series is counted by membership of every parent vector and by enumeration of M's own Gram; both
   must equal the kernel.
4. **Comparison.** The target, and per parent alive_through, first_unequal_counts and got_hist, are compared with
   the certificate as canonical JSON. So are the survivor records (id, parent, K_hnf, M_hnf, theta, first_unequal,
   got, want). A full run also requires no pair agreeing through 18 and the same survivor count.

## Measured times (this machine, one worker)

| Run | Kernel | Wall | Peak memory |
|---|---|---|---|
| `--parents 138,144` (12,884,901,888 labelled pairs, 256 survivors rebuilt) | 19.1 s + 17.2 s | 78 s | 352 MB |

Over the full set of 194 parents, the same kernel took 3,130 s in all and at most 30 s for one parent. A full run
with one worker therefore takes about 1 hour here, about 15-20 min with 4 workers. **On an ordinary laptop**
(2-3 times slower per core) expect about 2-3 hours with one worker, or 40-60 min with 4 workers and 2 GB of memory.

## What a PASS proves, and what it does not

A PASS means that this program, starting only from the parent Gram matrices and the bank, reproduces **every** number
of the certificate exactly. That covers the target, the first exponent of disagreement and its count for all
1,249,835,483,136 labelled pairs, grouped per parent, and the explicit list of pairs agreeing through 17 with their
lattices and series. Since no pair agrees through 18, every child of the two inverse steps over the listed parents
differs from the target at some exponent <= 18.

It does not prove the local inverse-step lemma that defines the two flag rows. It does not prove that the parent
list is complete, and it says nothing about isometry classes. Those are separate arguments of the paper.
The flag parametrization was checked separately against a brute force over all subspaces (row 1 on all parents, row 2
on one first flag per parent); those checks are not part of this command.

## Files

`regen_endpoint.py` is the driver. `exactenum.py`, `flags.py`, `vectors.py`, `kernel.py` and `literal.py` are copied
verbatim from the frozen implementation that produced the certificate. Only the license header and module
docstrings changed, plus two comment renames.
