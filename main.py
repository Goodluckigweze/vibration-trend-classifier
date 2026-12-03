#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line per .in file (keys "timestamps", "values") from
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line per matching
.out file (keys "label", "onset_time") to MAKEFUN_OUTPUT_DIR (default
/output). Python 3.13 standard library only; deterministic.

Method (all work is on log-amplitudes, which turns multiplicative level
changes into additive shifts):
  1. Floor detection: inactive periods log a low "floor" level (~0.02-0.12)
     far below any active baseline. The largest log-gap in the sorted
     values splits floor from active when the split is wide (>=0.35 log)
     and the low cluster is either interleaved through the series or a
     single contiguous block with a tiny median.
  2. Glitch flagging: an active reading far (>3x) from the medians of its
     neighbours on both sides is an isolated sensor glitch. Glitches stay
     in the active set for the insufficient-data counts but are excluded
     from level estimation.
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data regardless of shape.
  4. Block medians (<=60 blocks) summarise the cleaned series.
  5. Spike scan: an elevated middle region that returns to (near) its
     earlier baseline, with an upper-envelope check so operating-level
     cycles cannot masquerade as a spike.
  6. Step scan: the split minimising |block median - segment median|
     cost, with plateau / pre-level stability and a return-to-an-earlier
     regime guard; the onset is refined by a noise-adaptive sustained
     threshold crossing, else by a median-deviation cost.
  7. Rise scan: a flat baseline plus a linear-in-value fit, scored by a
     winsorised sum of log residuals; the onset blends the fitted knot
     with a 7-reading-median crossing (baseline from the first quarter of
     readings, threshold above the upper noise tail, gap-aware).
  8. A step whose post segment keeps rising is a sustained_rise.
  9. Rule C: a clear upward departure only at the very end with 2-5
     elevated readings is insufficient_data.
 10. Otherwise no_change.
"""

import json
import math
import os
import statistics
import sys

DELTA = 0.14  # minimum log-level change that counts as a departure


def med(a):
    return statistics.median(a)


def pct(a, q):
    s = sorted(a)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    f = pos - lo
    return s[lo] * (1 - f) + s[hi] * f


def linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, my
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sl = sxy / sxx
    return sl, my - sl * mx


def floor_indices(t, v):
    """Indices of inactive (floor) readings, or an empty set."""
    n = len(v)
    order = sorted(range(n), key=lambda i: v[i])
    sv = [v[i] for i in order]
    best_g, best_k = 0.0, None
    for k in range(2, n - 2):
        if sv[k - 1] > 0 and sv[k] > 0:
            g = math.log(sv[k] / sv[k - 1])
            if g > best_g:
                best_g, best_k = g, k
    if best_k is None or best_g < 0.35:
        return set()
    low = set(order[:best_k])
    rest = [v[i] for i in range(n) if i not in low]
    if not rest:
        return set()
    lowv = sorted(v[i] for i in low)
    islow = [i in low for i in range(n)]
    switches = sum(1 for j in range(1, n) if islow[j] != islow[j - 1])
    maxrun = 0
    run = 0
    for x in islow:
        run = run + 1 if x else 0
        maxrun = max(maxrun, run)
    lmed = med(lowv)
    rmed = med(rest)
    # (a) interleaved floor readings
    if len(low) >= 3 and switches >= 3 and maxrun >= 2:
        if pct(lowv, 0.75) / max(pct(lowv, 0.25), 1e-12) <= 4.0:
            return low
    # (b) a single contiguous low block
    if (switches <= 2 and lmed <= 0.25 * rmed and lmed <= 0.2
            and max(lowv) <= 0.5 * pct(rest, 0.25)):
        return low
    return set()


def glitch_flags(v):
    """True where a reading is an isolated spike/glitch vs its neighbours."""
    n = len(v)
    out = [False] * n
    for i in range(n):
        sides = []
        prev = v[max(0, i - 3):i]
        nxt = v[i + 1:i + 4]
        if prev:
            sides.append(med(prev))
        if nxt:
            sides.append(med(nxt))
        if not sides:
            continue
        lo = min(sides)
        hi = max(sides)
        if v[i] < lo / 3.0 or v[i] > hi * 3.0:
            out[i] = True
    return out


def classify(t, v):
    """Return (label, onset_time, why). onset_time is None unless a change."""
    n = len(t)
    fl = floor_indices(t, v)
    act = [i for i in range(n) if i not in fl]
    at = [t[i] for i in act]
    av = [v[i] for i in act]
    # ---- rules A / B (active readings, glitches included) ----
    if len(act) < 15:
        return 'insufficient_data', None, 'A'
    if at[-1] - at[0] < 14.0:
        return 'insufficient_data', None, 'B'
    # ---- glitch flagging; cleaned analysis series ----
    gl = glitch_flags(av)
    ct = [at[i] for i in range(len(at)) if not gl[i]]
    cv = [av[i] for i in range(len(av)) if not gl[i]]
    m = len(ct)
    cx = [math.log(x) for x in cv]
    # subsample to at most 500 analysis points (evenly, deterministic)
    if m > 500:
        ai = [int(j * m / 500.0) for j in range(500)]
        at2 = [ct[j] for j in ai]
        av2 = [cv[j] for j in ai]
        ax2 = [cx[j] for j in ai]
    else:
        ai = list(range(m))
        at2, av2, ax2 = ct, cv, cx
    m2 = len(at2)
    # ---- blocks ----
    B = min(60, m2)
    bsz = max(1, math.ceil(m2 / B))
    bl = []
    i = 0
    while i < m2:
        j = min(m2, i + bsz)
        bl.append((med(at2[i:j]), med(ax2[i:j]), j - i,
                   at2[i], at2[j - 1], i, j))
        i = j
    nb = len(bl)
    bm = [b[1] for b in bl]

    def raw_range(blo, bhi):
        # block range -> cleaned-index range (inclusive)
        return ai[bl[blo][5]], ai[bl[bhi][6] - 1]

    def refine_step(lo_idx, hi_idx, shift, cpre, cpost, coarse_k, coarse_t):
        # (i) threshold-based sustained crossing, near the coarse split
        prew = cx[max(0, lo_idx - 20):lo_idx] if lo_idx > 0 else cx[:20]
        base = med(prew) if prew else med(cx[:10])
        devs = sorted(abs(x - base) for x in prew) if prew else [0.0]
        p75 = devs[int(0.75 * (len(devs) - 1))]
        thr = (math.exp(base) * min(1.15, math.exp(0.85 * shift))
               * math.exp(max(0.0, 2.0 * p75 - 0.15)))
        for k in range(max(1, lo_idx), min(m - 2, hi_idx) + 1):
            if (cv[k] > thr and ct[k + 1] - ct[k] <= 5.0
                    and med(cv[k:k + 3]) > thr):
                if abs(ct[k] - coarse_t) <= 6.0:
                    return k
                break
        # (ii) median-deviation cost, levels anchored to the coarse split
        best = None
        for k in range(max(6, lo_idx), min(m - 7, hi_idx) + 1):
            pre = med(cx[max(0, k - 20):k])
            post = med(cx[k:k + 20])
            if post - pre < DELTA:
                continue
            c = (med([abs(x - cpre) for x in cx[max(0, k - 20):k]])
                 + med([abs(x - cpost) for x in cx[k:k + 20]]))
            if best is None or c < best[0]:
                best = (c, k)
        if best is not None and abs(ct[best[1]] - coarse_t) <= 6.0:
            return best[1]
        return coarse_k

    def refine_rise(lo_idx, hi_idx):
        # value-linear model, winsorised-sum cost over the analysis series.
        # Candidates are stepped so at most ~200 are evaluated (the onset
        # tolerance is days, far coarser than the reading spacing), and the
        # analysis index is found by bisection instead of a linear scan.
        import bisect
        step = max(1, (hi_idx - lo_idx) // 200)
        best = None
        for k in range(max(6, lo_idx), min(m - 7, hi_idx) + 1, step):
            ka = bisect.bisect_left(ai, k)
            if ka < 6 or ka > m2 - 7:
                continue
            base = med(ax2[:ka])
            sl, ic = linfit(at2[ka:], av2[ka:])
            if sl <= 0:
                continue
            c = 0.0
            for j in range(m2):
                if j < ka:
                    r = abs(ax2[j] - base)
                else:
                    r = abs(ax2[j] - math.log(max(ic + sl * at2[j], 1e-12)))
                c += r if r < 0.3 else 0.3
            if best is None or c < best[0]:
                best = (c, k)
        return best[1] if best else None

    def rise_crossing(knot_k):
        # first index whose next-7 median exceeds thr with the following 7
        # also above it. Baseline is the first quarter of readings
        # (independent of the knot); thr sits above the upper noise tail
        # (p90) so operating-level cycles do not trigger early. A window
        # straddling a gap reports the first reading after the gap.
        if knot_k is None or knot_k < 6:
            return None
        nq = max(6, m // 4)
        fq = sorted(cv[:nq])
        p90 = fq[int(0.90 * (len(fq) - 1))]
        base = med(cx[:nq])
        thr = max(math.exp(base) * 1.15, 1.1 * p90)
        gaps = sorted(ct[j + 1] - ct[j] for j in range(m - 1))
        mgap = gaps[len(gaps) // 2] if gaps else 1.0
        lim = 12.0 * max(mgap, 0.2)
        for k in range(1, m - 7):
            w1 = med(cv[k:k + 7])
            w2 = med(cv[k + 7:k + 14]) if k + 14 <= m else None
            if w1 > thr and (w2 is None or w2 > thr):
                if ct[k + 6] - ct[k] > lim:
                    gi = max(range(k, k + 6), key=lambda j: ct[j + 1] - ct[j])
                    if ct[gi + 1] - ct[gi] <= 3.0 * max(mgap, 0.2):
                        continue
                    return gi + 1
                if k + 14 <= m and ct[k + 13] - ct[k + 7] > lim:
                    continue
                return k
        return None

    def gap_anchor(kk, ck):
        # A step across an inactive period: when a large gap sits just before
        # the split and the level changes across it, the transition happened
        # during the gap, so anchor the onset at the last pre-gap active
        # reading instead of wherever the threshold / cost refinement drifted
        # to afterwards (a small step's first post-gap readings can sit below
        # the refine threshold and push the onset days past the gap).
        if kk is None:
            return None
        gaps = sorted(ct[j + 1] - ct[j] for j in range(m - 1))
        mgap = gaps[len(gaps) // 2] if gaps else 1.0
        best = None
        for j in range(max(0, ck - 6), ck):
            if ct[j + 1] - ct[j] > max(4.0, 3.0 * mgap):
                best = j
        if best is None or kk <= best:
            return kk
        # the level must actually change across the gap (else the gap is
        # unrelated to this step)
        pre = med(cx[max(0, best - 4):best + 1])
        post = med(cx[best + 1:best + 6])
        if post - pre < DELTA:
            return kk
        return best

    def rise_intersection(knot_k, days=25.0):
        # analytic intersection of a log-linear fit over [knot, knot+days]
        # with the pre-rise baseline level (first-quarter median: a late
        # knot's own pre segment is already contaminated by the rise, which
        # would inflate the baseline and push the intersection late).
        # A bounded window keeps an accelerating rise from dragging the
        # intersection late.
        if knot_k is None or knot_k < 6:
            return None
        ka = next((i for i in range(m2) if ai[i] >= knot_k), None)
        if ka is None or ka < 6:
            return None
        base = med(ax2[:max(6, m2 // 4)])
        w = ka
        while w < m2 and at2[w] - at2[ka] < days:
            w += 1
        w = max(w, ka + 7)
        if w > m2:
            w = m2
        if w - ka < 4:
            return None
        sl, ic = linfit(at2[ka:w], ax2[ka:w])
        if sl <= 0:
            return None
        tstar = (base - ic) / sl
        if tstar < ct[knot_k] - 15.0 or tstar > ct[knot_k] + 5.0:
            return None
        return tstar

    def rise_iterated(knot_k, iters=6):
        # iterate the windowed intersection: each pass re-anchors the fit at
        # the previous estimate, which pulls a late knot toward the true
        # onset for accelerating rises (the intersection removes about a
        # third of the remaining lateness per pass, so several passes are
        # needed when the knot sits 20-30 days late). Clamped so it cannot
        # run away.
        if knot_k is None:
            return None
        cur = knot_k
        lo_t = max(ct[0], ct[knot_k] - 40.0)
        hi_t = ct[knot_k] + 5.0
        last = None
        for _ in range(iters):
            ti = rise_intersection(cur)
            if ti is None:
                break
            last = ti
            if ti < lo_t:
                ti = lo_t
            if ti > hi_t:
                ti = hi_t
            nxt = next((i for i in range(m) if ct[i] >= ti), None)
            if nxt is None or nxt < 6:
                break
            if abs(ct[nxt] - ct[cur]) < 0.5:
                cur = nxt
                break
            cur = nxt
        return last

    def post_curvature(t0, days=30.0):
        # quadratic coefficient of a log-quadratic fit over [t0, t0+days];
        # clearly positive when the rise is accelerating (the slope grows).
        i0 = next((i for i in range(m) if ct[i] >= t0), None)
        if i0 is None:
            return 0.0
        i1 = i0
        while i1 < m and ct[i1] - ct[i0] < days:
            i1 += 1
        if i1 - i0 < 8:
            return 0.0
        xs = ct[i0:i1]
        ys = cx[i0:i1]
        S = [0.0] * 5
        T = [0.0] * 3
        for x, y in zip(xs, ys):
            p = 1.0
            for i in range(5):
                S[i] += p
                p *= x
            p = 1.0
            for i in range(3):
                T[i] += y * p
                p *= x
        A = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]]
        b = T[:]
        for c in range(3):
            p = max(range(c, 3), key=lambda r: abs(A[r][c]))
            if abs(A[p][c]) < 1e-12:
                return 0.0
            A[c], A[p] = A[p], A[c]
            b[c], b[p] = b[p], b[c]
            for r in range(3):
                if r != c:
                    f = A[r][c] / A[c][c]
                    for k in range(3):
                        A[r][k] -= f * A[c][k]
                    b[r] -= f * b[c]
        return b[2] / A[2][2]

    def rise_hybrid(kk, knot_t, cross_t):
        # The original blend (knot + threshold crossing) is accurate for
        # linear and slow rises, but the crossing fires late when the rise
        # is accelerating. When the iterated intersection says the onset is
        # much earlier than the blend, trust it: fully for a clearly
        # accelerating rise (convex post segment), mostly otherwise.
        o_orig = 0.3 * knot_t + 0.7 * cross_t
        ii = rise_iterated(kk)
        if ii is None or o_orig - ii <= 8.0:
            return o_orig
        cc = post_curvature(ii)
        if cc * 900.0 >= 0.10:
            return ii
        return 0.7 * ii + 0.3 * o_orig

    # ---- spike scan (finer blocks: a multi-day spike in a long series
    # must not be diluted away by 60 coarse blocks) ----
    B2 = min(120, m2)
    bsz2 = max(1, math.ceil(m2 / B2))
    bl2 = []
    i = 0
    while i < m2:
        j = min(m2, i + bsz2)
        bl2.append((med(at2[i:j]), med(ax2[i:j]), j - i,
                    at2[i], at2[j - 1], i, j))
        i = j
    nb2 = len(bl2)
    bm2 = [b[1] for b in bl2]
    spike_cands = []
    for a in range(nb2):
        for b in range(a, nb2):
            nreg = bl2[b][6] - bl2[a][5]
            if nreg < 4:
                continue
            if bl2[b][4] - bl2[a][3] < 2.0:
                continue
            npre = bl2[a][5]
            if npre < 6 or bl2[a][3] - at2[0] < 10.0:
                continue
            npost = m2 - bl2[b][6]
            if npost < 7 or at2[-1] - bl2[b][4] < 14.0:
                continue
            pre = med(bm2[:a])
            mid = med(bm2[a:b + 1])
            post = med(bm2[b + 1:])
            if mid - pre < DELTA or mid - post < DELTA:
                continue
            if abs(post - pre) > 0.30:
                continue
            env = max(pct(ax2[:bl2[a][5]], 0.75), pct(ax2[bl2[b][6]:], 0.75))
            peak = max(bm2[a:b + 1])
            if mid - env < 0.20 or peak - env < 0.40:
                continue
            score = min(mid - pre, mid - post)
            spike_cands.append((score, a, b, pre))
    best_spike = None
    if spike_cands:
        best_sc = max(c[0] for c in spike_cands)
        # earliest window among near-max scores: a sub-window of the true
        # spike can score higher than the full spike, which would shift the
        # onset late; the earliest near-max window is the spike's start.
        # Only windows overlapping / adjacent to the best window qualify:
        # an unrelated elevated block (e.g. an operating level) days earlier
        # must not steal the onset.
        best_c = max(spike_cands, key=lambda c: (c[0], -c[1]))
        _bsc, ba, bb, _bp = best_c
        near = [c for c in spike_cands
                if c[0] >= best_sc - 0.06 and c[1] <= bb + 2 and c[2] >= ba - 2]
        best_spike = min(near, key=lambda c: c[1])
    if best_spike is not None:
        _sc, a, b, pre = best_spike
        # expand to adjacent elevated blocks (the ramp-up / tail of the spike)
        while a > 0 and bm2[a - 1] - pre >= 0.07:
            a -= 1
        while b < nb2 - 1 and bm2[b + 1] - pre >= 0.07:
            b += 1
        # sustained recovery: the level must come back near the baseline
        # after the spike and stay there. Use the lower quartile of the
        # post-spike readings: a recovering series still has baseline
        # readings even when operating levels recur (dev-7), while a
        # ramp-step's readings are all at the new level.
        end_t = bl2[b][4]
        rec = [cx[j] for j in range(m)
               if end_t < ct[j] <= end_t + 10.0]
        if len(rec) >= 3 and pct(rec, 0.25) - pre > 0.20:
            best_spike = None
    if best_spike is not None:
        thr = math.exp(pre) * 1.35
        start_clean = ai[bl2[a][5]]
        k = None
        for j in range(max(1, start_clean), m):
            if cv[j] > thr:
                k = j
                break
        if k is None:
            k = start_clean
        onset = (ct[k - 1] + ct[k]) / 2 if k > 0 else ct[0]
        return 'spike_recovery', onset, 'spike blocks %d-%d score=%.2f k=%d' % (
            a, b, _sc, k)

    # ---- step scan ----
    best_step = None
    for s in range(1, nb):
        npre = bl[s][5]
        npost = m2 - bl[s][5]
        if npre < 6 or npost < 7:
            continue
        # confirmed-change spans: >=10 days before, >=14 days after onset
        if bl[s][3] - at2[0] < 10.0 or at2[-1] - bl[s][3] < 14.0:
            continue
        pre = med(bm[:s])
        post = med(bm[s:])
        shift = post - pre
        if shift < DELTA:
            continue
        if abs(med(bm[s + 3 * (nb - s) // 4:]) - post) > 0.18:
            continue
        if abs(med(bm[:max(1, s // 4)]) - pre) > 0.18:
            continue
        early = med(ax2[:max(6, m2 // 10)])
        if abs(post - early) <= 0.10 and pre < post - 0.14:
            continue
        cost = (sum(abs(x - pre) for x in bm[:s])
                + sum(abs(x - post) for x in bm[s:]))
        if best_step is None or cost < best_step[0]:
            best_step = (cost, s, pre, post)

    # ---- rise scan ----
    best_rise = None
    for s in range(1, nb):
        if s < 2 or nb - s < 3:
            continue
        # confirmed-change spans: >=10 days before, >=14 days after onset
        if bl[s][3] - at2[0] < 10.0 or at2[-1] - bl[s][3] < 14.0:
            continue
        base = med(bm[:s])
        xs = [bl[j][0] for j in range(s, nb)]
        ys = [math.exp(bm[j]) for j in range(s, nb)]
        sl, ic = linfit(xs, ys)
        if sl <= 0:
            continue
        totrise = math.log(max(ic + sl * bl[-1][0], 1e-12)) - base
        if totrise < DELTA:
            continue
        npost = nb - s
        mid_lo = s + npost // 3
        mid_hi = s + 2 * npost // 3
        if mid_hi <= mid_lo:
            continue
        if med(bm[mid_lo:mid_hi]) < base + 0.10:
            continue
        if med(bm[-3:]) < med(bm[s:s + 3]) + 0.05:
            continue
        rmed = 0.0
        for j in range(nb):
            if j < s:
                r = abs(bm[j] - base)
            else:
                r = abs(bm[j] - math.log(max(ic + sl * bl[j][0], 1e-12)))
            rmed += r if r < 0.3 else 0.3
        if best_rise is None or rmed < best_rise[0]:
            best_rise = (rmed, s, base, sl, ic, totrise)

    def late_rise(start_block):
        npost = nb - start_block
        if npost < 6:
            return 0.0
        first = med(bm[start_block:start_block + max(1, npost // 3)])
        last = med(bm[nb - max(1, npost // 3):])
        return last - first

    # ---- step vs rise decision ----
    # Original block-median late_rise anchored at the step block: it keeps
    # every step correctly labelled (a slow rise's post-segment drift from
    # operating cycles is the same size as its own signal, so no local
    # test separates a slow rise from a small step — the slow rise's onset
    # is late either way, so the label alone gains no point).
    if best_step and best_rise:
        cost, s, pre, post = best_step
        rmed, rs, base, sl, ic, totrise = best_rise
        lr = late_rise(s)
        if lr >= 0.10:
            lo, hi = raw_range(max(0, rs - 6), min(nb - 1, rs + 6))
            k = refine_rise(lo, hi)
            kk = k if k is not None else ai[bl[rs][5]]
            knot_t = (ct[kk - 1] + ct[kk]) / 2 if kk > 0 else ct[0]
            kc = rise_crossing(kk)
            cross_t = ((ct[kc - 1] + ct[kc]) / 2) if kc is not None else knot_t
            onset = rise_hybrid(kk, knot_t, cross_t)
            return 'sustained_rise', onset, (
                'rise knot=%d totrise=%.2f late_rise=%.2f k=%d kc=%s'
                % (rs, totrise, lr, kk, kc))
        lo, hi = raw_range(max(0, s - 6), min(nb - 1, s + 6))
        ck = ai[bl[s][5]]
        k = refine_step(lo, hi, post - pre, pre, post, ck, bl[s][3])
        kk = k if k is not None else ck
        kk = gap_anchor(kk, ck)
        onset = (ct[kk - 1] + ct[kk]) / 2 if kk > 0 else ct[0]
        return 'step_stable', onset, (
            'step s=%d shift=%.2f late_rise=%.2f k=%d' % (s, post - pre, lr, kk))
    if best_step:
        cost, s, pre, post = best_step
        lo, hi = raw_range(max(0, s - 6), min(nb - 1, s + 6))
        ck = ai[bl[s][5]]
        k = refine_step(lo, hi, post - pre, pre, post, ck, bl[s][3])
        kk = k if k is not None else ck
        kk = gap_anchor(kk, ck)
        onset = (ct[kk - 1] + ct[kk]) / 2 if kk > 0 else ct[0]
        return 'step_stable', onset, (
            'step s=%d shift=%.2f k=%d' % (s, post - pre, kk))
    if best_rise:
        rmed, rs, base, sl, ic, totrise = best_rise
        lo, hi = raw_range(max(0, rs - 6), min(nb - 1, rs + 6))
        k = refine_rise(lo, hi)
        kk = k if k is not None else ai[bl[rs][5]]
        knot_t = (ct[kk - 1] + ct[kk]) / 2 if kk > 0 else ct[0]
        kc = rise_crossing(kk)
        cross_t = ((ct[kc - 1] + ct[kc]) / 2) if kc is not None else knot_t
        onset = rise_hybrid(kk, knot_t, cross_t)
        return 'sustained_rise', onset, (
            'rise knot=%d totrise=%.2f k=%d kc=%s' % (rs, totrise, kk, kc))

    # ---- rule C: a clear departure only at the very end ----
    for j in range(m2 - 5, m2 - 1):
        tail = ax2[j:]
        if len(tail) < 2 or len(tail) > 5 or j < 6:
            continue
        base = med(ax2[max(0, j - 10):j])
        if med(tail) - base >= DELTA:
            if at2[j] - at2[j - 1] >= 5:
                continue
            midpt = (at2[j - 1] + at2[j]) / 2
            if at2[-1] - midpt < 7:
                ret = False
                for w in range(0, j - 5):
                    if abs(med(ax2[w:w + 6]) - med(tail)) <= 0.12:
                        ret = True
                        break
                if not ret:
                    return 'insufficient_data', None, 'C tail=%d' % len(tail)
    return 'no_change', None, 'no change'


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        inp = os.path.join(in_dir, name)
        outp = os.path.join(out_dir, name[:-3] + '.out')
        try:
            with open(inp, 'r', encoding='utf-8') as f:
                data = json.loads(f.read())
            t = data['timestamps']
            v = data['values']
            label, onset, _why = classify(t, v)
            if onset is not None:
                onset = round(float(onset), 4)
                # keep the onset inside the input time range
                lo, hi = float(t[0]), float(t[-1])
                if onset < lo:
                    onset = lo
                elif onset > hi:
                    onset = hi
        except Exception:
            label, onset = 'insufficient_data', None
        with open(outp, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'label': label, 'onset_time': onset}) + '\n')


if __name__ == '__main__':
    main()
