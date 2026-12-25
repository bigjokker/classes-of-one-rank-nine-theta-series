# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The authors. Licensed under the MIT License (see LICENSE.md at the package root).
"""The exact labelled scan: universal lift masks, flag tables with carries and the bit-sliced
kernel; plus a naive kernel without early exit for cross-checks."""

import numpy as np
from numba import njit

NSH = 19
NF = 196608
NS = 32768


def make_masks():
    """MASK[b, z, word]: lifts L = 256*zeta + 16*z1 + z2 with chi_b(L) = z, b = 1..7
    (bit 0 of b <-> delta' / zeta, bit 1 <-> e1 / z1, bit 2 <-> e2 / z2)."""
    M = np.zeros((8, 16, 64), dtype=np.uint64)
    for b in range(1, 8):
        for L in range(4096):
            zeta, z1, z2 = L >> 8, (L >> 4) & 15, L & 15
            c = (zeta if b & 1 else 0) ^ (z1 if b & 2 else 0) ^ (z2 if b & 4 else 0)
            M[b, c, L >> 6] |= np.uint64(1) << np.uint64(L & 63)
    for b in range(1, 8):
        tot = np.zeros(64, dtype=np.uint64)
        for z in range(16):
            assert not np.any(tot & M[b, z])
            tot |= M[b, z]
        assert np.all(tot == np.uint64(0xFFFFFFFFFFFFFFFF))
    return M


@njit(cache=False)
def popc64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=False)
def bitlen(v):
    n = 0
    while v > 0:
        n += 1
        v >>= 1
    return n


@njit(cache=False)
def rref_small(vals, cnt, nbits, out):
    """RREF over F_2 of vals[0:cnt] (nbits wide, coordinate 0 = top bit); rows sorted descending
    into out; returns rank."""
    M = np.zeros(16, dtype=np.int64)
    m = 0
    for i in range(cnt):
        if vals[i] != 0:
            M[m] = vals[i]
            m += 1
    piv = np.zeros(16, dtype=np.int64)
    npiv = 0
    for c in range(nbits):
        mask = np.int64(1) << (nbits - 1 - c)
        pr = -1
        for k in range(m):
            if M[k] & mask:
                pr = k
                break
        if pr < 0:
            continue
        p = M[pr]
        # remove row pr
        for k in range(pr, m - 1):
            M[k] = M[k + 1]
        m -= 1
        mm = 0
        for k in range(m):
            r = M[k] ^ p if (M[k] & mask) else M[k]
            if r != 0:
                M[mm] = r
                mm += 1
        m = mm
        for k in range(npiv):
            if piv[k] & mask:
                piv[k] ^= p
        piv[npiv] = p
        npiv += 1
    # sort descending
    for i in range(npiv):
        for j in range(i + 1, npiv):
            if piv[j] > piv[i]:
                t = piv[i]
                piv[i] = piv[j]
                piv[j] = t
    for i in range(npiv):
        out[i] = piv[i]
    return npiv


@njit(cache=False)
def build_first(f, xs, ys, zs, odd4, Ab, u, v):
    """Port of flags.Parent.first_flag: fills u[0:5], v[0:4] (9-bit ints)."""
    psi = f % 512
    rest = f // 512
    phi = rest % 16
    rest = rest // 16
    k = rest % 3
    ia = rest // 3
    a = odd4[ia]
    if k == 0:
        i, j = 1, 2
    elif k == 1:
        i, j = 0, 2
    else:
        i, j = 0, 1
    q0 = (psi >> 6) & 7
    q1 = (psi >> 3) & 7
    q2 = psi & 7
    p0 = (phi >> 2) & 3
    p1 = phi & 3
    for t in range(3):
        al = Ab[ia, t]
        w = 0
        for r in range(4):
            if (al >> (3 - r)) & 1:
                w ^= xs[r]
        q = q0 if t == 0 else (q1 if t == 1 else q2)
        if (q >> 2) & 1:
            w ^= ys[k]
        if (q >> 1) & 1:
            w ^= zs[0]
        if q & 1:
            w ^= zs[1]
        u[t] = w
    w = ys[i]
    if p0 & 2:
        w ^= zs[0]
    if p0 & 1:
        w ^= zs[1]
    u[3] = w
    w = ys[j]
    if p1 & 2:
        w ^= zs[0]
    if p1 & 1:
        w ^= zs[1]
    u[4] = w
    w = 0
    for r in range(4):
        if (a >> (3 - r)) & 1:
            w ^= xs[r]
    v[0] = w
    v[1] = ys[k]
    v[2] = zs[0]
    v[3] = zs[1]


@njit(cache=False)
def build_tables(u, v, dpm, dec, Ulist, gamw, ap, fault_xor):
    """dec[w] = 9-bit coefficient vector of w in basis (u1..u5, v1..v4); Ulist[e] = element of U with
    eps = e; gamw[w] = carry bits of sum eps_i lambda(u_i); ap[0:2] = eps of the a'-basis.
    Returns 0 on success, nonzero on a structural failure."""
    for c in range(512):
        dec[c] = -1
    for c in range(512):
        w = 0
        for t in range(9):
            if (c >> (8 - t)) & 1:
                w ^= (u[t] if t < 5 else v[t - 5])
        if dec[w] != -1:
            return 1
        dec[w] = c
    for e in range(32):
        w = 0
        s = np.zeros(9, dtype=np.int64)
        for t in range(5):
            if (e >> (4 - t)) & 1:
                w ^= u[t]
                for i in range(9):
                    s[i] += (u[t] >> (8 - i)) & 1
        Ulist[e] = w
        g = 0
        if fault_xor == 0:
            for i in range(9):
                if (s[i] >> 1) & 1:
                    g |= 1 << (8 - i)
        gamw[w] = g
        if (dec[w] >> 4) != e or (dec[w] & 15) != 0:
            return 2
    # even plane of A in A-coordinates (u1, u2, u3 <-> bits 2, 1, 0)
    ev = np.zeros(3, dtype=np.int64)
    nev = 0
    for al in range(1, 8):
        w = 0
        for t in range(3):
            if (al >> (2 - t)) & 1:
                w ^= u[t]
        par = popc64(np.uint64(w & dpm)) & 1
        if par == 0:
            if nev >= 3:
                return 3
            ev[nev] = al
            nev += 1
    if nev != 3:
        return 4
    out = np.zeros(4, dtype=np.int64)
    r = rref_small(ev, 3, 3, out)
    if r != 2:
        return 5
    ap[0] = out[0] << 2
    ap[1] = out[1] << 2
    return 0


@njit(cache=False)
def shell_hist(n, off, vt, Ulist, dec, gamw, h):
    for c in range(512):
        h[c] = 0
    tot = 0
    for e in range(32):
        w = Ulist[e]
        base = n * 512 + w
        for idx in range(off[base], off[base + 1]):
            t = vt[idx]
            c = (e << 4) | (dec[t ^ gamw[w]] & 15)
            h[c] += 1
            tot += 1
    return tot


@njit(cache=False)
def unit_eps(unit, ap, epsb):
    jd = unit >> 2
    sig = unit & 3
    dp = 2 if jd == 0 else 1
    wo = 1 if jd == 0 else 2
    e1 = ap[0] ^ (wo if (sig >> 1) & 1 else 0)
    e2 = ap[1] ^ (wo if sig & 1 else 0)
    epsb[0] = 0
    for b in range(1, 8):
        x = 0
        if b & 1:
            x ^= dp
        if b & 2:
            x ^= e1
        if b & 4:
            x ^= e2
        epsb[b] = x


@njit(cache=False)
def scan_kernel(pidx, f0, f1, xs, ys, zs, odd4, Ab, dpm, off, vt, theta, MASK, GMAX, cap,
                alive_through, firstfail, hist, grp, sv, fault_xor, fault_dropzero, stats):
    """Main exact scan.  sv: int64[cap, 3] (f, s, count at 18) for every choice agreeing through 17.
    Returns the number of survivors through 17 written (may exceed cap: then only cap stored)."""
    u = np.zeros(5, dtype=np.int64)
    v = np.zeros(4, dtype=np.int64)
    dec = np.zeros(512, dtype=np.int64)
    Ulist = np.zeros(32, dtype=np.int64)
    gamw = np.zeros(512, dtype=np.int64)
    ap = np.zeros(2, dtype=np.int64)
    h = np.zeros(512, dtype=np.int64)
    alive = np.zeros((8, 64), dtype=np.uint64)
    acnt = np.zeros(8, dtype=np.int64)
    epsb = np.zeros(8, dtype=np.int64)
    planes = np.zeros((24, 64), dtype=np.uint64)
    eq = np.zeros(64, dtype=np.uint64)
    F = np.zeros(64, dtype=np.uint64)
    ALL = np.uint64(0xFFFFFFFFFFFFFFFF)
    nsv = 0
    for f in range(f0, f1):
        build_first(f, xs, ys, zs, odd4, Ab, u, v)
        err = build_tables(u, v, dpm, dec, Ulist, gamw, ap, fault_xor)
        if err != 0:
            stats[0] += 1          # structural failure (must stay 0)
            continue
        g = f // 512
        for unit in range(8):
            for i in range(64):
                alive[unit, i] = ALL
            acnt[unit] = 4096
        nalive_units = 8
        for n in range(NSH):
            if nalive_units == 0:
                break
            shell_hist(n, off, vt, Ulist, dec, gamw, h)
            c0 = h[0]
            if fault_dropzero == 1 and n == 0:
                c0 -= 1
            tn = theta[n]
            for unit in range(8):
                if acnt[unit] == 0:
                    continue
                unit_eps(unit, ap, epsb)
                # entries
                maxsum = 0
                pcs = 0
                for b in range(1, 8):
                    mz = 0
                    base = epsb[b] << 4
                    for z in range(16):
                        gv = h[base + z]
                        if gv > mz:
                            mz = gv
                        if gv > 0:
                            pcs += popc64(np.uint64(gv))
                    maxsum += mz
                want = tn - c0
                w = bitlen(maxsum)
                cost_bs = (pcs * 3 + 3 * w + 4) * 64
                cost_dir = acnt[unit] * 12
                sbase = unit * 4096
                if cost_dir <= cost_bs:
                    # ---------------- direct per-lift evaluation
                    stats[1] += 1
                    newcnt = 0
                    for i in range(64):
                        word = alive[unit, i]
                        if word == 0:
                            continue
                        keep = np.uint64(0)
                        while word != 0:
                            low = word & (~word + np.uint64(1))
                            bpos = popc64(low - np.uint64(1))
                            word ^= low
                            L = i * 64 + bpos
                            zeta = L >> 8
                            z1 = (L >> 4) & 15
                            z2 = L & 15
                            tot = c0
                            for b in range(1, 8):
                                chi = 0
                                if b & 1:
                                    chi ^= zeta
                                if b & 2:
                                    chi ^= z1
                                if b & 4:
                                    chi ^= z2
                                tot += h[(epsb[b] << 4) | chi]
                            if n == 18:
                                if nsv < cap:
                                    sv[nsv, 0] = f
                                    sv[nsv, 1] = sbase + L
                                    sv[nsv, 2] = tot
                                nsv += 1
                            if tot == tn:
                                keep |= low
                                newcnt += 1
                            else:
                                firstfail[n] += 1
                                grp[g, n] += 1
                                if tot < GMAX and tot >= 0:
                                    hist[n, tot] += 1
                                else:
                                    stats[2] += 1      # histogram overflow (must stay 0)
                        alive[unit, i] = keep
                    acnt[unit] = newcnt
                else:
                    # ---------------- bit-sliced counters over all 4096 lifts
                    stats[3] += 1
                    for k in range(w):
                        for i in range(64):
                            planes[k, i] = np.uint64(0)
                    for b in range(1, 8):
                        base = epsb[b] << 4
                        for z in range(16):
                            gv = h[base + z]
                            if gv == 0:
                                continue
                            for k0 in range(w):
                                if (gv >> k0) & 1:
                                    for i in range(64):
                                        c = MASK[b, z, i]
                                        k = k0
                                        while c != 0 and k < w:
                                            t = planes[k, i] & c
                                            planes[k, i] ^= c
                                            c = t
                                            k += 1
                                        if c != 0:
                                            stats[4] += 1   # counter overflow (must stay 0)
                    # equality mask
                    ok_want = (want >= 0) and (want <= maxsum)
                    newcnt = 0
                    nF = 0
                    for i in range(64):
                        if ok_want:
                            e_ = alive[unit, i]
                            for k in range(w):
                                if (want >> k) & 1:
                                    e_ &= planes[k, i]
                                else:
                                    e_ &= ~planes[k, i]
                        else:
                            e_ = np.uint64(0)
                        eq[i] = e_
                        F[i] = alive[unit, i] & ~e_
                        nF += popc64(F[i])
                        newcnt += popc64(e_)
                    # survivors through 17 evaluated at 18
                    if n == 18:
                        for i in range(64):
                            word = alive[unit, i]
                            while word != 0:
                                low = word & (~word + np.uint64(1))
                                bpos = popc64(low - np.uint64(1))
                                word ^= low
                                val = 0
                                for k in range(w):
                                    if (planes[k, i] >> np.uint64(bpos)) & np.uint64(1):
                                        val |= 1 << k
                                if nsv < cap:
                                    sv[nsv, 0] = f
                                    sv[nsv, 1] = sbase + i * 64 + bpos
                                    sv[nsv, 2] = c0 + val
                                nsv += 1
                    # got histogram over F
                    if nF > 0:
                        firstfail[n] += nF
                        grp[g, n] += nF
                        if (maxsum + 1) * 64 * (w + 1) < nF * (w + 2):
                            stats[5] += 1
                            for val in range(maxsum + 1):
                                cnt = 0
                                for i in range(64):
                                    e_ = F[i]
                                    for k in range(w):
                                        if (val >> k) & 1:
                                            e_ &= planes[k, i]
                                        else:
                                            e_ &= ~planes[k, i]
                                    cnt += popc64(e_)
                                if cnt > 0:
                                    got = c0 + val
                                    if got < GMAX and got >= 0:
                                        hist[n, got] += cnt
                                    else:
                                        stats[2] += cnt
                        else:
                            stats[6] += 1
                            for i in range(64):
                                word = F[i]
                                while word != 0:
                                    low = word & (~word + np.uint64(1))
                                    bpos = popc64(low - np.uint64(1))
                                    word ^= low
                                    val = 0
                                    for k in range(w):
                                        if (planes[k, i] >> np.uint64(bpos)) & np.uint64(1):
                                            val |= 1 << k
                                    got = c0 + val
                                    if got < GMAX and got >= 0:
                                        hist[n, got] += 1
                                    else:
                                        stats[2] += 1
                    for i in range(64):
                        alive[unit, i] = eq[i]
                    acnt[unit] = newcnt
                alive_through[n] += acnt[unit]
                if acnt[unit] == 0:
                    nalive_units -= 1
            # units that were already dead contribute 0 to alive_through
        # passes through 18
        for unit in range(8):
            if acnt[unit] > 0:
                grp[g, NSH] += acnt[unit]
                firstfail[NSH] += acnt[unit]
    return nsv


@njit(cache=False)
def naive_kernel(f, xs, ys, zs, odd4, Ab, dpm, off, vt, theta, out_ff, out_counts, fault_xor):
    """Naive reference for one first flag: every s, full vector theta_M(0..18) by direct class sums;
    out_counts[s, n] = theta_M(n); out_ff[s] = first unequal n (19 if agreeing through 18)."""
    u = np.zeros(5, dtype=np.int64)
    v = np.zeros(4, dtype=np.int64)
    dec = np.zeros(512, dtype=np.int64)
    Ulist = np.zeros(32, dtype=np.int64)
    gamw = np.zeros(512, dtype=np.int64)
    ap = np.zeros(2, dtype=np.int64)
    H = np.zeros((NSH, 512), dtype=np.int64)
    epsb = np.zeros(8, dtype=np.int64)
    build_first(f, xs, ys, zs, odd4, Ab, u, v)
    err = build_tables(u, v, dpm, dec, Ulist, gamw, ap, fault_xor)
    if err != 0:
        return err
    for n in range(NSH):
        shell_hist(n, off, vt, Ulist, dec, gamw, H[n])
    for s in range(NS):
        unit = s >> 12
        L = s & 4095
        unit_eps(unit, ap, epsb)
        zeta = L >> 8
        z1 = (L >> 4) & 15
        z2 = L & 15
        ff = NSH
        for n in range(NSH):
            tot = H[n, 0]
            for b in range(1, 8):
                chi = 0
                if b & 1:
                    chi ^= zeta
                if b & 2:
                    chi ^= z1
                if b & 4:
                    chi ^= z2
                tot += H[n, (epsb[b] << 4) | chi]
            out_counts[s, n] = tot
            if ff == NSH and tot != theta[n]:
                ff = n
        out_ff[s] = ff
    return 0
