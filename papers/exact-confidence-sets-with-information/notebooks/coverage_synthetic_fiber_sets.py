"""Exact sets of the fixed-tilt fiber on the binomial proportion, with every edge located by bisection.

For a count k of n draws the fiber's set is C(k) = {theta in (0, 1) : k in A(theta)}, where A(theta) holds
the counts the test of theta accepts: those whose statistic is below log(1/alpha) (the Markov threshold), or
at most the statistic's (1 - alpha)-quantile under theta (the calibrated threshold). The statistic is convex
in k, so A(theta) is a run of counts [lo(theta), hi(theta)], and every C(k) changes only where lo or hi
does. A grid on (0, 1/2], log-spaced below 1e-3, finds the cells in which (lo, hi) changes; bisection
narrows each such cell to a few units in the last place; the exact symmetry theta -> 1 - theta,
k -> n - k gives (1/2, 1). Each edge is then known to a few units in the last place. Placing an edge by
interpolating between grid points instead loses part of a cell wherever the calibrated threshold jumps at
the edge.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

import coverage_synthetic_binomial as cb

# A gap in C(k) shorter than this share of its distance from 0 or 1 is filled, as rounding at an edge where
# the statistic and the threshold agree to the last few bits.
MERGE_REL = 1e-12


def acceptance_runs(thetas: np.ndarray, n: int, alpha: float, chunk: int = 4096) -> np.ndarray:
    """(lo, hi) of A(theta) at each theta: columns 0-1 the calibrated threshold, 2-3 the Markov threshold."""
    thetas = np.asarray(thetas, dtype=np.float64).ravel()
    k = np.arange(n + 1)
    budget = np.log(1.0 / alpha)
    out = np.empty((thetas.size, 4), dtype=np.int64)
    for s in range(0, thetas.size, chunk):
        th = thetas[s:s + chunk]
        stat = cb.bernoulli_sym_log_e(th[:, None], cb.one_shot_tilt(th, n, alpha)[:, None], k[None, :], n)
        c = cb.calibrated_threshold(stat, cb.binomial_pmf(n, th), 1 - alpha)
        for col, acc in ((0, cb.accept(stat, c[:, None])), (2, ~(stat >= budget))):
            assert acc.any(axis=1).all(), "an empty acceptance region"
            lo = np.argmax(acc, axis=1)
            hi = n - np.argmax(acc[:, ::-1], axis=1)
            assert (acc.sum(axis=1) == hi - lo + 1).all(), "an acceptance region that is not a run of counts"
            out[s:s + chunk, col], out[s:s + chunk, col + 1] = lo, hi
    return out


def left_grid(per_decade: int, step: float) -> np.ndarray:
    """Points of (0, 1/2]: ``per_decade`` per decade from 1e-16 to 1e-3, then a uniform ``step`` to 1/2."""
    geo = np.logspace(-16.0, -3.0, 13 * per_decade + 1)
    m = int(round(0.5 / step))
    uni = np.arange(1, m + 1, dtype=np.float64) / (2.0 * m)
    t = np.unique(np.concatenate([geo, uni[uni > 1e-3]]))
    assert t[-1] == 0.5
    return t


def refine(t: np.ndarray, states: np.ndarray, n: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Bisect every cell of ``t`` whose two ends differ in state until it is a few units in the last place."""
    flag = np.any(states[:-1] != states[1:], axis=1)
    a, b, sa, sb = t[:-1][flag], t[1:][flag], states[:-1][flag], states[1:][flag]
    pts, sts = [t], [states]
    while a.size:
        open_ = (b - a) > 4.0 * np.spacing(b)
        a, b, sa, sb = a[open_], b[open_], sa[open_], sb[open_]
        if not a.size:
            break
        m = 0.5 * (a + b)
        sm = acceptance_runs(m, n, alpha)
        pts.append(m)
        sts.append(sm)
        left = np.any(sa != sm, axis=1)
        right = np.any(sm != sb, axis=1)
        a, b = np.concatenate([a[left], m[right]]), np.concatenate([m[left], b[right]])
        sa, sb = np.concatenate([sa[left], sm[right]]), np.concatenate([sm[left], sb[right]])
    t_all, s_all = np.concatenate(pts), np.concatenate(sts)
    order = np.argsort(t_all, kind="stable")
    t_all, s_all = t_all[order], s_all[order]
    keep = np.concatenate([[True], np.diff(t_all) > 0])
    return t_all[keep], s_all[keep]


def _pieces(t: np.ndarray, lohi: np.ndarray, n: int) -> tuple[np.ndarray, ...]:
    """The stretches of (0, 1) on which (lo, hi) is constant, an edge at the middle of each bisected cell:
    start, length, lo, hi and the distance from the nearer of 0 and 1, the right half by symmetry."""
    change = np.flatnonzero(np.any(lohi[1:] != lohi[:-1], axis=1))
    bounds = np.concatenate([[0.0], 0.5 * (t[change] + t[change + 1]), [0.5]])
    lo, hi = lohi[np.concatenate([[0], change + 1])].T
    start, length = bounds[:-1], np.diff(bounds)
    return (np.concatenate([start, 1.0 - (start + length)[::-1]]), np.concatenate([length, length[::-1]]),
            np.concatenate([lo, n - hi[::-1]]), np.concatenate([hi, n - lo[::-1]]),
            np.concatenate([start, start[::-1]]))


def _set_measures(start, length, lo, hi, near, n: int) -> tuple[np.ndarray, np.ndarray]:
    """For each k, the Lebesgue measure of C(k) and of its component containing k/n."""
    total, comp = np.empty(n + 1), np.empty(n + 1)
    cum = np.concatenate([[0.0], np.cumsum(length)])
    ends = start + length
    for k in range(n + 1):
        mem = (lo <= k) & (k <= hi)
        d = np.diff(mem.astype(np.int8))
        g0, g1 = np.flatnonzero(d == -1) + 1, np.flatnonzero(d == 1)
        if not mem[0]:
            g1 = g1[1:]
        if not mem[-1]:
            g0 = g0[:-1]
        for i, j in zip(g0, g1, strict=True):
            if cum[j + 1] - cum[i] <= MERGE_REL * near[i]:
                mem[i:j + 1] = True
        total[k] = length[mem].sum()
        j = 0 if k == 0 else len(mem) - 1 if k == n else int(np.searchsorted(ends, k / n))
        assert mem[j], f"the point estimate {k}/{n} lies outside its set"
        out = np.flatnonzero(~mem)
        i0 = out[out < j].max() + 1 if (out < j).any() else 0
        i1 = out[out > j].min() if (out > j).any() else len(mem)
        comp[k] = cum[i1] - cum[i0]
    return total, comp


def fiber_set_widths(n: int, p: float, alpha: float, per_decade: int = 500, step: float = 1e-5) -> dict:
    """Mean half-widths under Binomial(n, p) of the fiber's sets at both thresholds: the Lebesgue measure
    and the component containing the point estimate, and the shortfall 1 - component / Lebesgue."""
    t = left_grid(per_decade, step)
    t, states = refine(t, acceptance_runs(t, n, alpha), n, alpha)
    pmf = stats.binom.pmf(np.arange(n + 1), n, p)
    out = {}
    for rule, col in (("calibrated", 0), ("markov", 2)):
        total, comp = _set_measures(*_pieces(t, states[:, col:col + 2], n), n)
        w_leb, w_comp = float(pmf @ total) / 2, float(pmf @ comp) / 2
        out[rule] = {"w_lebesgue": w_leb, "w_component": w_comp, "shortfall": 1.0 - w_comp / w_leb}
    return out
