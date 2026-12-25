# Regenerating the cover of the two parent lists

This folder rebuilds, from scratch, the two finite parent lists used for the rank-nine theta series theta(n):
the 194 parents of the ninth dyadic string (through 11 roots and 34 middles) and the 146 interior parents (through
4 lattices W, then H, then P, then the binary images), and joins both rebuilt lists to the package data by explicit
integral isometries.

## Requirements
Python 3.10 or newer and numpy (tested with Python 3.11.9 and numpy 2.2.6). Everything else is the standard library.
No network access, no other package. The run is a single process.

## Command (from the package root)
    python -I -B regen/cover/regen_cover.py OUT_DIR [endpoint|interior|all]

- Reads only `data/interior_parents.json` (146 even Gram matrices, exponent x^T G x / 2) and
  `data/endpoint_parents.json` (194 odd Gram matrices of type 432, exponent x^T P x / 2): JSON objects with `count`
  and `parents`, each entry `{"index", ["string",] "matrix": {"n": 9, "upper": [45 integers]}}` (upper triangle by
  rows). Anything else, including other counts or index orders, is refused with exit code 1.
- Writes only under OUT_DIR, which must be new or empty: `log.txt`, `summary.json`, `endpoint_join.json`,
  `interior_join.json`.
- Exit code 0: PASS (mode `all`); 3: PASS of one part only (mode `endpoint` or `interior`); 1: FAIL or refused input.

## What is checked
1. The target theta(0..20) is counted from the first interior parent; its determinant 9 * 2^27, its 3-adic class and
   its odd dyadic scales 1..5 are checked.
2. Endpoint: every root is the orthogonal complement of a primitive diag(2,3,3) in Z^12, E8+Z^4 or D12+; ordered
   orthogonal norm-3 pairs are reduced to orbits of explicitly checked automorphisms, then every norm-2 vector
   orthogonal to both is taken; 11 classes. All 511 hyperplanes of each root, 34 classes of type 63. The 80
   nondegenerate alternating planes of each middle, 194 classes of type 432 with F(P) = middle checked from the
   definition. PASS needs the counts 11 / 34 / 194, no undecided isometry test, and a bijection with the 194 listed
   parents by explicit maps.
3. Interior: complements of diag(3,3) in Z^11 and E8+Z^3 (4 classes); all totally isotropic subspaces for H (orbits
   of checked automorphisms); all admissible P with the theta bound #{y : y^T P y = m} <= theta(4m); every binary
   image allowed by the necessary conditions, with the coset-sum test through theta(11); every survivor orbit checked
   for type and F(B) = P, counted through theta(20), and matched by an explicit isometry to a listed parent. PASS
   needs every listed parent hit exactly once and no survivor through 20 unmatched.

Every condition is used only as a necessary one; every passing candidate is checked exactly; isometry classes are
separated by complete backtracking over all vectors of the required norms.

## Measured times
On the author's machine (Windows 11, one core of a desktop CPU, Python 3.11.9, numpy 2.2.6):
- `endpoint`: about 265 s (the endpoint part of the `all` run; a separate `endpoint` run of the damaged-data control
  took 308 s while another job ran).
- `interior`: about 751 s (the `all` run minus its endpoint part).
- `all`: 1016 s, peak committed memory 285 MiB.
An ordinary laptop core is likely 1.5 to 2 times slower: about 25 to 35 minutes for `all`.

## Outside input
The odd unimodular positive definite lattices of rank 11 are Z^11 and E8+Z^3, and those of rank 12 are Z^12,
E8+Z^4 and D12+. See Remark 4.3 of the paper and [Elkies, p. 5](https://people.math.harvard.edu/~elkies/M272.19/sep30.pdf#page=5). The program starts from this list. A separate, optional confirmation was run with OSCAR 1.9.0
and Hecke 0.41.4 (genus representatives with exact mass for ranks 11 and 12, and the single genera of the 11 roots
and of the 4 lattices W); it is not part of this folder and is not needed to run it.

## Negative control
Changing one entry of one listed endpoint parent (for example entry (0,1) of parent 138, keeping the matrix symmetric)
makes `endpoint` exit 1: the damaged matrix has no isometry to any rebuilt class and one rebuilt class is not hit.

## License
The code in `regen/cover` carries SPDX MIT headers; the package license file covers it.
