"""The pooling arm's radii: the runs' grid tilt rule, and the reach of the split construction (numpy only).

The pooling measurement compares two sets about one centre. The shared set is one fiber whose normalizers
pool every source. The split set is the intersection of the k source fibers, each at level alpha / k. Each
fiber's tilt is the point of a fixed grid that minimizes its worst-direction radius (the runs' rule).

Write a fiber as ``(s, h, log C)``, with ``s = eta n``, ``h = (log Z_n(eta) - log Z_n(-eta)) / 2`` and
``C = exp(t + (log Z_n(eta) + log Z_n(-eta)) / 2)``. It is ``{sum_j cosh(s delta_j - h) < C}`` over the
eigenvalues ``delta_j`` of the displacement from the centre (see ``operator_reach``). Each member of the
intersection is a strict sublevel set of a symmetric convex function of those eigenvalues. Averaging the other ``d - 1``
eigenvalues therefore keeps a point inside, so the intersection's reach is attained with them all at one
level ``delta_0``. Fix the extreme eigenvalue at ``tau`` along one sign. Member ``j`` then admits
``delta_0`` in ``[(h_j - a_j) / s_j, (h_j + a_j) / s_j]``, where
``cosh(a_j) = (C_j - cosh(s_j tau - h_j)) / (d - 1)``. So ``tau`` is attainable exactly when those
intervals meet. The attainable levels form an interval that contains zero, and bisection finds its end.

The radii here follow conf_fiber's conventions on a grid: 0.0 where the centre lies outside the fiber, nan past
the radius ``1e8``, and only finite positive radii compete.
"""

from __future__ import annotations

import math

import numpy as np
from operator_reach import acosh_from_log, log_cosh, log_sub

S_MAX = 1e8


def member(eta: float, n: int, thr: float, lzp: float, lzn: float) -> tuple[float, float, float]:
    """One fiber as ``(s, h, log C)``."""
    return eta * n, 0.5 * (lzp - lzn), thr + 0.5 * (lzp + lzn)


def _inside(d: int, h: float, log_c: float) -> bool:
    return math.log(d) + log_cosh(h) < log_c


def rank_one_radius(d: int, n: int, eta: float, thr: float, lzp: float, lzn: float) -> float:
    """The radius along a rank-one projector, as conf_fiber's ``worst_direction_radius`` returns it."""
    s, h, log_c = member(eta, n, thr, lzp, lzn)
    if not _inside(d, h, log_c):
        return 0.0
    r = (h + acosh_from_log(log_sub(log_c, math.log(d - 1) + log_cosh(h)))) / s
    return r if r <= S_MAX else float("nan")


def operator_reach(d: int, n: int, eta: float, thr: float, lzp: float, lzn: float) -> float:
    """The reach in operator norm, under the same conventions."""
    s, h, log_c = member(eta, n, thr, lzp, lzn)
    if not _inside(d, h, log_c):
        return 0.0
    r = (abs(h) + acosh_from_log(log_sub(log_c, math.log(d - 1)))) / s
    return r if r <= S_MAX else float("nan")


def select_on_grid(radii, grid) -> dict:
    """The runs' tilt rule: the grid point of smallest finite positive radius."""
    radii, grid = np.asarray(radii, dtype=float), np.asarray(grid, dtype=float)
    finite = np.isfinite(radii) & (radii > 0)
    assert finite.any(), "no finite worst-direction radius on the tilt grid"
    i = int(np.argmin(np.where(finite, radii, np.inf)))
    return {"index": i, "eta": float(grid[i]), "radius": float(radii[i])}


def _attainable(d: int, members, sign: float, tau: float) -> bool:
    lo, hi = -math.inf, math.inf
    for s, h, log_c in members:
        lc = log_cosh(s * sign * tau - h)
        if lc >= log_c:
            return False
        b = log_sub(log_c, lc) - math.log(d - 1)
        if b < 0.0:
            return False
        a = acosh_from_log(b)
        lo, hi = max(lo, (h - a) / s), min(hi, (h + a) / s)
    return lo <= hi


def _reach_one_sign(d: int, members, sign: float) -> float:
    if not _attainable(d, members, sign, 0.0):
        return 0.0
    hi = min((sign * h + acosh_from_log(log_sub(log_c, math.log(d - 1)))) / s for s, h, log_c in members)
    if _attainable(d, members, sign, hi):
        return hi
    lo = 0.0
    for _ in range(200):
        tau = 0.5 * (lo + hi)
        if tau <= lo or tau >= hi:
            break
        if _attainable(d, members, sign, tau):
            lo = tau
        else:
            hi = tau
    return lo


def intersection_reach(d: int, members) -> float:
    """The reach in operator norm of the intersection of co-centred fibers."""
    if any(math.log(d) + log_cosh(h) >= log_c for _, h, log_c in members):
        return 0.0
    return max(_reach_one_sign(d, members, 1.0), _reach_one_sign(d, members, -1.0))


def intersection_rank_one(d: int, members) -> float:
    """The intersection's radius along a rank-one projector: its members' smallest radius there."""
    out = math.inf
    for s, h, log_c in members:
        if not _inside(d, h, log_c):
            return 0.0
        out = min(out, (h + acosh_from_log(log_sub(log_c, math.log(d - 1) + log_cosh(h)))) / s)
    return out
