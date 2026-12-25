# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The authors. Licensed under the MIT License (see LICENSE.md at the package root).
"""Regenerate the endpoint exclusion through theta exponent 18 and compare it with the certificate, field by field.

Run from the package root:
    python -I -B regen/endpoint/regen_endpoint.py OUT_DIR [--parents 0,1,...] [--workers N]

Reads only data/endpoint_parents.json, data/rank9_bank208.json and data/endpoint_certificate.json.
Writes only under OUT_DIR (which must not exist yet).
Exit codes: 0 = full run (all parents) and every compared field equal; 1 = some field differs or a check failed;
3 = partial run (--parents) with every compared field equal; 2 = usage or input error.

For each parent P (zero-based index into the endpoint parent list), every labelled pair (U, U') of binary flags of
the two inverse steps (196,608 first flags, 32,768 second flags each) is compared with the target
theta(n) = Theta(3n), n = 0..18, where Theta is the theta series of bank row 0 in the exponent x^T H x / 2
(zero vector once, x and -x separately).  Every pair agreeing through 17 is rebuilt as a lattice (Hermite normal
forms of K and M) and its series is counted twice (membership of every parent vector, and M's own Gram).
"""
import json
import multiprocessing as mp
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.path.join(ROOT, 'data')
NSH = 19


def _no_float(s):
    raise ValueError('floating-point number in an input file: ' + s)


def load_json(name):
    with open(os.path.join(DATA, name), encoding='utf-8') as fh:
        return json.load(fh, parse_float=_no_float)


def upper_to_full(upper):
    G = [[0] * 9 for _ in range(9)]
    k = 0
    for i in range(9):
        for j in range(i, 9):
            G[i][j] = G[j][i] = upper[k]
            k += 1
    assert k == len(upper) == 45
    return G


def target_from_bank(bank):
    import exactenum as ex
    rows = {c['index']: c for c in bank['classes']}
    H = upper_to_full(rows[0]['matrix']['upper'])
    assert all(H[i][i] % 2 == 0 for i in range(9)), 'bank row 0 is not even'
    assert ex.det_int(H) == bank['det_expected'], 'bank row 0 determinant'
    cnt = [0] * 55
    for v, e2 in ex.short_vectors(H, 108):
        assert e2 % 2 == 0
        cnt[e2 // 2] += 1
    assert cnt[0] == 1
    return [cnt[3 * n] for n in range(NSH)], cnt


def parent_record(args):
    """Worker: full scan of one parent; returns its record (pure integers)."""
    pidx, P, theta = args
    import flags as su
    import kernel as kn
    import literal as li
    import vectors as vv
    t0 = time.time()
    par = su.Parent(P, 'P%03d' % pidx)
    Ab = np.array([par.abasis(ia) for ia in range(8)], dtype=np.int64)
    X, E, bounds = vv.short_vectors_nb(P)
    off, vt, thetaP = vv.shell_buckets(X, E)
    dpm = np.int64(su.to_bits([P[i][i] for i in range(9)]))
    xs = np.array(par.xs, dtype=np.int64)
    ys = np.array(par.ys, dtype=np.int64)
    zs = np.array(par.zs, dtype=np.int64)
    odd4 = np.array(par.odd4, dtype=np.int64)
    MASK = kn.make_masks()
    GMAX = int(thetaP.max()) + 1
    cap = 200000
    th = np.array(theta, dtype=np.int64)
    alive = np.zeros(NSH, dtype=np.int64)
    ff = np.zeros(NSH + 1, dtype=np.int64)
    hist = np.zeros((NSH, GMAX), dtype=np.int64)
    grp = np.zeros((kn.NF // 512, NSH + 1), dtype=np.int64)
    sv = np.zeros((cap, 3), dtype=np.int64)
    stats = np.zeros(8, dtype=np.int64)
    t1 = time.time()
    nsv = kn.scan_kernel(pidx, 0, kn.NF, xs, ys, zs, odd4, Ab, dpm, off, vt, th, MASK, GMAX, cap, alive, ff, hist,
                         grp, sv, 0, 0, stats)
    t2 = time.time()
    total = kn.NF * kn.NS
    assert nsv <= cap
    assert int(ff.sum()) == total
    assert int(stats[0]) == 0 and int(stats[2]) == 0 and int(stats[4]) == 0
    prev = total
    for n in range(NSH):
        assert prev - int(alive[n]) == int(ff[n]) == int(hist[n].sum())
        prev = int(alive[n])
    assert prev == int(ff[NSH])
    survivors = []
    for f, s, g18 in sv[:nsv].tolist():
        _, A_K, A_M, ukey, skey = li.label_lattices(par, f, s)
        tm, odd = li.theta_by_membership(X, E, A_M)
        to, oddo, _ = li.theta_own_gram(P, A_M)
        assert tm == to and odd == 0 and oddo == 0, 'two literal counts differ'
        assert tm[18] == g18 and tm[:18] == list(theta[:18]), 'literal count differs from the kernel'
        fu = next((n for n in range(NSH) if tm[n] != theta[n]), None)
        survivors.append({'id': 'P%03d|%s|%s' % (pidx, ','.join(ukey), ','.join(skey)), 'parent': 'P%03d' % pidx,
                          'K_hnf': A_K, 'M_hnf': A_M, 'theta': tm, 'first_unequal': fu,
                          'got': tm[fu] if fu is not None else None,
                          'want': theta[fu] if fu is not None else None})
    rec = {'parent': 'P%03d' % pidx, 'labelled': total, 'alive_through': [int(x) for x in alive],
           'first_unequal_counts': {str(n): int(ff[n]) for n in range(NSH) if ff[n]},
           'got_hist': {str(n): {str(g): int(hist[n, g]) for g in np.nonzero(hist[n])[0]}
                        for n in range(NSH) if ff[n]},
           'agree_through_18': int(ff[NSH]), 'survivors': survivors,
           'ms_prepare': int(1000 * (t1 - t0)), 'ms_kernel': int(1000 * (t2 - t1)),
           'ms_total': int(1000 * (time.time() - t0))}
    return rec


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(',', ':'))


def main():
    argv = sys.argv[1:]
    if not argv or argv[0].startswith('--'):
        print(__doc__)
        return 2
    out = os.path.abspath(argv[0])
    parents_arg = argv[argv.index('--parents') + 1] if '--parents' in argv else None
    workers = int(argv[argv.index('--workers') + 1]) if '--workers' in argv else 1
    if os.path.exists(out):
        print('refusing to overwrite', out)
        return 2
    t0 = time.time()
    plist = load_json('endpoint_parents.json')
    bank = load_json('rank9_bank208.json')
    cert = load_json('endpoint_certificate.json')
    Ps = [upper_to_full(p['matrix']['upper']) for p in sorted(plist['parents'], key=lambda p: p['index'])]
    assert [p['index'] for p in plist['parents']] == list(range(len(Ps)))
    npar = len(Ps)
    idx = list(range(npar)) if parents_arg is None else sorted(set(int(x) for x in parents_arg.split(',')))
    if not idx or not all(0 <= i < npar for i in idx):
        print('bad --parents')
        return 2
    os.makedirs(os.path.join(out, 'parents'))
    theta, Theta = target_from_bank(bank)
    with open(os.path.join(out, 'target.json'), 'w', encoding='utf-8', newline='\n') as fh:
        json.dump({'Theta_through_54': Theta, 'theta_through_18': theta}, fh)
        fh.write('\n')
    jobs = [(i, Ps[i], theta) for i in idx]
    ctx = mp.get_context('spawn')
    if os.name == 'nt':
        exe = os.path.join(os.path.dirname(sys.executable), 'pythonw.exe')
        if os.path.isfile(exe):
            ctx.set_executable(exe)     # no console windows for the workers on Windows
    recs = {}
    with ctx.Pool(processes=max(1, workers)) as pool:
        for rec in pool.imap_unordered(parent_record, jobs):
            recs[rec['parent']] = rec
            with open(os.path.join(out, 'parents', rec['parent'] + '.json'), 'w', encoding='utf-8',
                      newline='\n') as fh:
                json.dump(rec, fh)
                fh.write('\n')
            print(rec['parent'], 'agree17', rec['alive_through'][17], 'agree18', rec['agree_through_18'],
                  'kernel ms', rec['ms_kernel'], flush=True)
    # ---------------- comparison with the certificate
    diffs = []
    if canon(cert['target']) != canon(theta):
        diffs.append('target differs')
    if cert['T'] != 18:
        diffs.append('certificate T is not 18')
    cpar = {p['parent']: p for p in cert['parents']}
    if len(cpar) != npar:
        diffs.append('certificate lists %d parents, parent file %d' % (len(cpar), npar))
    for key, rec in sorted(recs.items()):
        c = cpar.get(key)
        if c is None:
            diffs.append(key + ': not in certificate')
            continue
        if rec['labelled'] != cert['labelled_per_parent']:
            diffs.append(key + ': labelled count differs')
        for field in ('alive_through', 'first_unequal_counts', 'got_hist'):
            if canon(rec[field]) != canon(c[field]):
                diffs.append('%s: %s differs' % (key, field))
    mine_sv = {s['id']: s for r in recs.values() for s in r['survivors']}
    cert_sv = {s['id']: s for s in cert['survivors'] if s['parent'] in recs}
    if sorted(mine_sv) != sorted(cert_sv):
        diffs.append('survivor ids differ (%d mine, %d certificate)' % (len(mine_sv), len(cert_sv)))
    for k in sorted(set(mine_sv) & set(cert_sv)):
        for field in ('parent', 'K_hnf', 'M_hnf', 'theta', 'first_unequal', 'got', 'want'):
            if canon(mine_sv[k][field]) != canon(cert_sv[k][field]):
                diffs.append('survivor %s: %s differs' % (k, field))
    full = len(recs) == npar
    if full:
        if len(cert['survivors']) != len(mine_sv):
            diffs.append('certificate survivor count differs')
        if any(r['agree_through_18'] for r in recs.values()):
            diffs.append('a labelled pair agrees through 18')
    verdict = 'FAIL' if diffs else ('PASS' if full else 'PASS_PARTIAL')
    res = {'verdict': verdict, 'parents_run': sorted(recs), 'full_run': int(full), 'differences': diffs,
           'labelled_pairs_run': sum(r['labelled'] for r in recs.values()),
           'agree_through_17': sum(r['alive_through'][17] for r in recs.values()),
           'agree_through_18': sum(r['agree_through_18'] for r in recs.values()),
           'python': platform.python_version(), 'numpy': np.__version__,
           'numba': __import__('numba').__version__, 'workers': workers,
           'ms_wall': int(1000 * (time.time() - t0)),
           'ms_kernel_sum': sum(r['ms_kernel'] for r in recs.values())}
    with open(os.path.join(out, 'COMPARE.json'), 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(res, fh, indent=1)
        fh.write('\n')
    print(verdict, len(diffs), 'differences;', len(recs), 'parents;', res['ms_wall'], 'ms')
    return 1 if diffs else (0 if full else 3)


if __name__ == '__main__':
    sys.exit(main())
