"""Fixed-n intervals for a bounded mean: published implementations and audited ports.

Every construction here is stated for observations in ``[0, 1]``. A registered
method reads the support ``[a, b]`` from ``Context.bounds``, rescales the data to
``[0, 1]``, computes the interval there and maps it back, so each one is
translation equivariant on any support.

Published implementations, called as shipped:

* ``confseq`` 0.0.11 (Waudby-Smith and Ramdas's package): ``betting.betting_ci``
  (hedged capital), ``predmix.predmix_empbern_ci`` (PrPl-EB) and
  ``predmix.predmix_hoeffding_ci`` (PrPl-Hoeffding), each at its published
  defaults, and the first two again at the tuning the paper recommends.
* SciPy's ``stats.bootstrap``: the percentile, basic and BCa intervals, which are
  asymptotic and shown beside the valid sets, never ranked against them.

Ports of audited transcriptions, where no published implementation exists or as
a check on one: PrPl-EB and hedged capital with exact endpoints; Maurer-Pontil;
Anderson's DKW interval; Bentkus's bound; Bernstein's bound at the true variance;
GE-betting (deterministic and randomized); STaR-Bets; the fixed-horizon product
bet; aGRAPA and LBOW; the Shekhar-Ramdas bet; Orabona and Jun's regret bound; and
Ryu and Bhatt's universal-portfolio mixture.

Inversion. Closed forms are vectorized over replicates. A wealth whose rejection
region is a prefix in the candidate mean is inverted by bisection run in lockstep
over replicates (:func:`betting_interval`). A statistic whose acceptance region
need not be an interval is inverted to its convex hull: a grid locates the
accepted candidates and bisection refines both ends (:func:`hull_interval`).
Every numerical endpoint is reported on the rejected side of its final bracket,
so rounding widens the set. An empty set is reported as a degenerate interval,
which the metrics score as a miss of width zero.

The functions below take ``x`` of shape ``(reps, n)`` with entries in ``[0, 1]``.
"""

from __future__ import annotations

import importlib
import inspect
import math
import warnings
from collections.abc import Callable
from functools import lru_cache

import numpy as np
from scipy import special, stats
from scipy.optimize import brentq
from scipy.stats import binom

from ..registry import Context, register

__all__ = [
    "agrapa_statistic",
    "anderson_interval",
    "bentkus_w_star",
    "bernstein_interval",
    "betting_interval",
    "ge_wealth",
    "hedged_capital_statistic",
    "hull_interval",
    "lbow_statistic",
    "maurer_pontil_interval",
    "orabona_jun_statistic",
    "predictable_v",
    "prpl_eb_interval",
    "product_wealth",
    "shekhar_ramdas_statistic",
    "star_wealth",
    "universal_portfolio_statistic",
]

_WSR = "Waudby-Smith and Ramdas (2024), J. R. Stat. Soc. Ser. B 86:1-27, arXiv:2010.09686"
_GE = (
    "Martinez-Taboada and Ramdas (2026), Gaussian-efficient testing by betting on the mean of bounded data, "
    "arXiv:2608.21694"
)
_STAR = (
    "Voracek and Orabona (2025), STaR-Bets: sequential target-recalculating bets for tighter confidence "
    "intervals, NeurIPS, arXiv:2505.22422"
)
_SR = "Shekhar and Ramdas (2023), On the near-optimality of betting confidence sets for bounded means, arXiv:2310.01547"
_OJ = (
    "Orabona and Jun (2024), Tight concentrations and confidence sequences from the regret of universal "
    "portfolio, IEEE Trans. Inf. Theory 70:436-455, arXiv:2110.14099"
)
_RB = (
    "Ryu and Bhatt (2024), On confidence sequences for bounded random processes via universal gambling "
    "strategies, IEEE Trans. Inf. Theory 70:7143-7161, arXiv:2207.12382"
)
_CONFSEQ = "confseq==0.0.11"
_AUDITED = "ported from an audited transcription that was checked against the source by independent routes"

_BLOCK = 2_000_000  # a batch is evaluated in row blocks of about this many entries
_EPS = 1e-9  # the candidate range of the lockstep bisection, as in the audited driver
_RTOL = 1.0 - 1e-9  # a wealth within this factor of its threshold counts as reaching it
_TOL = 1e-10  # endpoint tolerance on the [0, 1] scale
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


# ── shared pieces ───────────────────────────────────────────────────────────
def _to_unit(x: np.ndarray, bounds: tuple[float, float]) -> tuple[np.ndarray, float, float]:
    a, b = (float(v) for v in bounds)
    span = b - a
    if not span > 0.0:
        msg = f"the support {bounds} must satisfy a < b."
        raise ValueError(msg)
    u = (np.atleast_2d(np.asarray(x, dtype=np.float64)) - a) / span
    return np.clip(u, 0.0, 1.0), a, span


def _bounded(fn01: Callable[[np.ndarray, float, Context], tuple[np.ndarray, np.ndarray]]):
    def fn(x, alpha, ctx):
        u, a, span = _to_unit(x, ctx.bounds)
        lo, hi = fn01(u, alpha, ctx)
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.maximum(np.asarray(hi, dtype=np.float64), lo)
        return a + span * lo, a + span * hi

    fn.__name__ = fn01.__name__
    fn.__doc__ = fn01.__doc__
    return fn


def _lag(arr: np.ndarray, first: float) -> np.ndarray:
    return np.concatenate([np.full((arr.shape[0], 1), first), arr[:, :-1]], axis=1)


def _wsr_estimators(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # WSR eq (15): mu_t = (1/2 + sum_{i<=t} X_i)/(t + 1), sigma2_t = (1/4 + sum_{i<=t} (X_i - mu_i)^2)/(t + 1)
    t = np.arange(1.0, x.shape[1] + 1.0)
    mu = (0.5 + np.cumsum(x, axis=1)) / (t + 1.0)
    sig = (0.25 + np.cumsum((x - mu) ** 2, axis=1)) / (t + 1.0)
    return mu, sig


def _in_blocks(stat, x: np.ndarray, m: np.ndarray, width: int) -> np.ndarray:
    rows = max(1, _BLOCK // max(1, x.shape[1] * m.shape[1] * width))
    if x.shape[0] <= rows:
        return stat(x, m)
    return np.concatenate([stat(x[i : i + rows], m[i : i + rows]) for i in range(0, x.shape[0], rows)])


def _rng(ctx: Context) -> np.random.Generator:
    return ctx.rng if ctx.rng is not None else np.random.default_rng(0)


# ── inversion ───────────────────────────────────────────────────────────────
def _grid_size(n: int) -> int:
    return int(min(2049, max(257, 8 * math.isqrt(n) + 1)))


def _bisect_edge(stat, x, rej, acc, threshold, width):
    # rej is rejected, acc accepted; halve until they meet, keep the rejected side
    for _ in range(80):
        if np.max(np.abs(acc - rej)) <= _TOL:
            break
        mid = 0.5 * (rej + acc)
        ok = _in_blocks(stat, x, mid[:, None], width)[:, 0] < threshold
        acc = np.where(ok, mid, acc)
        rej = np.where(ok, rej, mid)
    return rej


def hull_interval(
    stat: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x: np.ndarray,
    threshold: float,
    *,
    grid: int | None = None,
    width: int = 1,
    zooms: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Convex hull of ``{m in [0, 1] : stat(x, m) < threshold}``, row by row.

    A grid on ``[0, 1]`` (support ends included) finds the accepted candidates.
    Each end of the hull is refined by bisection between the outermost accepted
    grid point and its rejected neighbor, to ``1e-10``, and reported on the
    rejected side. A row with no accepted grid point is searched again on a finer
    grid around its smallest statistic, ``zooms`` times; if still nothing is
    accepted, the set is empty and is reported as the degenerate interval at that
    point. An accepted island narrower than the grid spacing can be missed, as in
    any grid inversion.

    Parameters
    ----------
    stat : callable
        ``stat(x, m) -> s``, with ``x`` of shape ``(r, n)``, ``m`` of shape ``(r, k)``
        (one row of candidates per sample) and ``s`` of shape ``(r, k)``.
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    threshold : float
        A candidate is accepted when its statistic is strictly below this value.
    grid : int, optional
        Grid size; default ``clip(8 sqrt(n) + 1, 257, 2049)``.
    width : int
        Extra entries per (sample, observation, candidate) that ``stat`` allocates,
        used only to size row blocks.
    zooms : int
        Finer searches for rows with no accepted grid point.

    Returns
    -------
    lower, upper : ndarray, shape (reps,)
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    reps = x.shape[0]
    g = int(grid) if grid else _grid_size(x.shape[1])
    unit = np.linspace(0.0, 1.0, g)
    lower = np.full(reps, np.nan)
    upper = np.full(reps, np.nan)
    best = np.zeros(reps)
    rows = np.arange(reps)
    grid_m = np.broadcast_to(unit, (reps, g))
    for _ in range(zooms + 1):
        s = _in_blocks(stat, x[rows], np.ascontiguousarray(grid_m), width)
        acc = s < threshold
        hit = acc.any(axis=1)
        if hit.any():
            r, a, gm = rows[hit], acc[hit], grid_m[hit]
            k = np.arange(r.size)
            i0 = a.argmax(axis=1)
            i1 = g - 1 - a[:, ::-1].argmax(axis=1)
            lo = gm[k, i0].copy()
            inner = i0 > 0
            if inner.any():
                kk = k[inner]
                lo[inner] = _bisect_edge(stat, x[r[inner]], gm[kk, i0[inner] - 1], gm[kk, i0[inner]],
                                         threshold, width)
            hi = gm[k, i1].copy()
            inner = i1 < g - 1
            if inner.any():
                kk = k[inner]
                hi[inner] = _bisect_edge(stat, x[r[inner]], gm[kk, i1[inner] + 1], gm[kk, i1[inner]],
                                         threshold, width)
            lower[r], upper[r] = lo, hi
        if hit.all():
            break
        miss = ~hit
        rows, sm, gm = rows[miss], s[miss], grid_m[miss]
        k = np.arange(rows.size)
        j = np.where(np.isnan(sm), np.inf, sm).argmin(axis=1)
        best[rows] = gm[k, j]
        left, right = gm[k, np.maximum(j - 1, 0)], gm[k, np.minimum(j + 1, g - 1)]
        grid_m = left[:, None] + (right - left)[:, None] * unit[None, :]
    empty = np.isnan(lower)
    lower[empty] = best[empty]
    upper[empty] = best[empty]
    return lower, upper


def _smallest_accepted(reject: Callable[[np.ndarray], np.ndarray], reps: int) -> np.ndarray:
    # The rejection region is a prefix of [EPS, 1 - EPS]; bisect every row in lockstep.
    lo = np.full(reps, _EPS)
    hi = np.full(reps, 1.0 - _EPS)
    open_lo = ~reject(lo)
    dead = reject(hi)
    for _ in range(80):
        if np.all(hi - lo <= _TOL):
            break
        mid = 0.5 * (lo + hi)
        r = reject(mid)
        lo = np.where(r, mid, lo)
        hi = np.where(r, hi, mid)
    out = lo.copy()  # the rejected side of each bracket: rounded outward
    out[open_lo] = 0.0
    out[dead] = 1.0 - _EPS
    return out


def betting_interval(
    x: np.ndarray,
    alpha: float,
    wealth: Callable[..., np.ndarray],
    *,
    c: float = 1.0,
    u: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert two one-sided terminal wealths by bisection, in lockstep over replicates.

    The lower end is the smallest ``m`` the upper-tail wealth does not reject; the
    upper end is found the same way on the reflected candidate ``1 - m``. A side
    rejects when its wealth reaches ``(2 U / alpha)(1 - 1e-9)``, with ``U = 1``
    (Markov) or a uniform draw (uniformly randomized Markov). This is the driver
    of the audited GE-betting comparison, with endpoints rounded outward.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    alpha : float
        Total error level; each side spends ``alpha / 2``.
    wealth : callable
        ``wealth(x, v, m, alpha, c, upper) -> K_n`` of shape ``(reps,)``, for
        :func:`ge_wealth`, :func:`product_wealth` or :func:`star_wealth`.
    c : float
        Truncation constant passed to ``wealth``.
    u : ndarray, shape (reps, 2), optional
        Uniform thresholds for the upper-tail and lower-tail tests; ``None`` for 1.

    Returns
    -------
    lower, upper : ndarray, shape (reps,)
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    reps = x.shape[0]
    v = predictable_v(x)
    big_t = 2.0 / alpha
    up = np.ones(reps) if u is None else np.asarray(u, dtype=np.float64)[:, 0]
    dn = np.ones(reps) if u is None else np.asarray(u, dtype=np.float64)[:, 1]
    lo = _smallest_accepted(lambda m: wealth(x, v, m, alpha, c, True) >= big_t * up * _RTOL, reps)
    z = _smallest_accepted(lambda z: wealth(x, v, 1.0 - z, alpha, c, False) >= big_t * dn * _RTOL, reps)
    return lo, np.maximum(1.0 - z, lo)


# ── PrPl-EB and hedged capital (Waudby-Smith and Ramdas 2024) ───────────────
def _prpl_eb_lower(x, delta, c, center, intersect):
    n = x.shape[1]
    t = np.arange(1.0, n + 1.0)
    mu, sig = _wsr_estimators(x)
    big_l = math.log(1.0 / delta)
    lam = np.minimum(np.sqrt(2.0 * big_l / (n * _lag(sig, 0.25))), c)
    if center == "regularized":
        prev = _lag(mu, 0.5)
    else:  # the plain running mean, started at zero
        prev = _lag(np.cumsum(x, axis=1) / t, 0.0)
    psi = -np.log1p(-lam) - lam
    den = np.cumsum(lam, axis=1)
    lower = (np.cumsum(lam * x, axis=1) - big_l - np.cumsum((x - prev) ** 2 * psi, axis=1)) / den
    lower = np.maximum(lower, 0.0)
    if intersect:
        lower = np.maximum.accumulate(lower, axis=1)
    return lower[:, -1]


def prpl_eb_interval(
    x: np.ndarray, alpha: float, *, c: float = 0.5, center: str = "regularized", intersect: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """The fixed-n predictable plug-in empirical-Bernstein interval (WSR Theorem 2, Remark 1).

    Each side spends ``alpha / 2``. With ``L = log(2 / alpha)`` the bets are
    ``lambda_t = min(sqrt(2 L / (n sigma2_{t-1})), c)`` (eq. 16), the estimators those
    of eq. (15), and the lower bound at time ``t`` is
    ``(sum lambda_i X_i - L - sum (X_i - mu_{i-1})^2 (-log(1 - lambda_i) - lambda_i)) / sum lambda_i``
    (Theorem 2 with ``v_i psi_E(lambda_i)`` written out). The upper bound is one minus
    the lower bound of ``1 - x``.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    alpha : float
        Total error level.
    c : float
        Truncation of the bets; the source recommends 1/2 or 3/4.
    center : {"regularized", "plain"}
        The predictable center in the variance term: the regularized mean
        ``(1/2 + sum X)/(t + 1)`` of eq. (15), as the source writes it, or the plain
        running mean started at zero, as ``confseq`` 0.0.11 computes it.
    intersect : bool
        Report the running intersection over ``t <= n`` (Remark 1) rather than the
        set at ``n`` alone.

    Returns
    -------
    lower, upper : ndarray, shape (reps,)
    """
    if center not in ("regularized", "plain"):
        msg = f"center must be 'regularized' or 'plain'; got {center!r}."
        raise ValueError(msg)
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    lo = _prpl_eb_lower(x, alpha / 2.0, c, center, intersect)
    hi = 1.0 - _prpl_eb_lower(1.0 - x, alpha / 2.0, c, center, intersect)
    return lo, hi


def hedged_capital_statistic(
    x: np.ndarray,
    m: np.ndarray,
    alpha: float,
    *,
    c: float = 0.5,
    theta: float = 0.5,
    mixture: bool = True,
    running: bool = True,
) -> np.ndarray:
    """Log hedged capital of WSR Theorem 3 with the fixed-n bet of Remark 3.

    ``K^+_t(m) = prod_{i<=t} (1 + lambda^+_i(m)(X_i - m))`` and
    ``K^-_t(m) = prod_{i<=t} (1 - lambda^-_i(m)(X_i - m))``, with
    ``lambda^+_i = min(lambda_i, c/m)``, ``lambda^-_i = min(lambda_i, c/(1 - m))`` (eq. 25)
    and ``lambda_i = sqrt(2 log(2/alpha) / (n sigma2_{i-1}))`` (eq. 27, sigma2 of eq. 15).
    The statistic is ``log(theta K^+ + (1 - theta) K^-)`` (Remark 2) or
    ``log max(theta K^+, (1 - theta) K^-)`` (eq. 24).

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    m : ndarray, shape (reps, k)
        Candidate means in ``[0, 1]``, one row per sample.
    alpha : float
        Total error level.
    c : float
        Truncation constant.
    theta : float
        Weight of the upper-tail capital.
    mixture : bool
        The mixture form when true, the maximum form otherwise.
    running : bool
        The running maximum over ``t <= n`` (the running intersection of Remark 3)
        when true, the terminal value otherwise.

    Returns
    -------
    ndarray, shape (reps, k)
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    m = np.asarray(m, dtype=np.float64)
    _, sig = _wsr_estimators(x)
    lam = np.sqrt(2.0 * math.log(2.0 / alpha) / (x.shape[1] * _lag(sig, 0.25)))[:, :, None]
    mm = m[:, None, :]
    with np.errstate(divide="ignore"):
        lp = np.minimum(lam, c / mm)
        lm = np.minimum(lam, c / (1.0 - mm))
    d = x[:, :, None] - mm
    up = np.cumsum(np.log1p(lp * d), axis=1) + math.log(theta)
    dn = np.cumsum(np.log1p(-lm * d), axis=1) + math.log1p(-theta)
    stat = np.logaddexp(up, dn) if mixture else np.maximum(up, dn)
    return stat.max(axis=1) if running else stat[:, -1, :]


# ── closed forms ────────────────────────────────────────────────────────────
def maurer_pontil_interval(x: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Maurer and Pontil's empirical Bernstein interval (COLT 2009, Theorem 4), two-sided.

    ``mean +/- (sqrt(2 s^2 L / n) + 7 L / (3 (n - 1)))`` with ``L = log(4 / alpha)`` and
    ``s^2`` the sample variance (divisor ``n - 1``), clipped to ``[0, 1]``. Below
    ``n = 2`` the interval is ``[0, 1]``.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    alpha : float
        Total error level.

    Returns
    -------
    lower, upper : ndarray, shape (reps,)
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n = x.shape[1]
    if n < 2:
        return np.zeros(x.shape[0]), np.ones(x.shape[0])
    big_l = math.log(4.0 / alpha)
    r = np.sqrt(2.0 * x.var(axis=1, ddof=1) * big_l / n) + 7.0 * big_l / (3.0 * (n - 1))
    mean = x.mean(axis=1)
    return np.maximum(mean - r, 0.0), np.minimum(mean + r, 1.0)


def anderson_interval(x: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Anderson's interval: the means of the two extreme CDFs of the DKW band.

    With ``eps = sqrt(log(2/alpha) / (2n))`` (Massart's constant at ``alpha / 2`` per
    side), ``lower = int_0^1 max(0, 1 - F_n(t) - eps) dt`` and
    ``upper = int_0^1 (1 - max(0, F_n(t) - eps)) dt``; in order statistics, with
    ``X_(0) = 0`` and ``X_(n+1) = 1``, ``lower = sum_i (X_(i+1) - X_(i)) max(0, 1 - i/n - eps)``.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    alpha : float
        Total error level.

    Returns
    -------
    lower, upper : ndarray, shape (reps,)
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    reps, n = x.shape
    xs = np.concatenate([np.zeros((reps, 1)), np.sort(x, axis=1), np.ones((reps, 1))], axis=1)
    gaps = np.diff(xs, axis=1)
    eps = math.sqrt(math.log(2.0 / alpha) / (2.0 * n))
    i = np.arange(n + 1) / n
    lo = np.sum(gaps * np.maximum(0.0, 1.0 - i - eps), axis=1)
    hi = np.sum(gaps * (1.0 - np.maximum(0.0, i - eps)), axis=1)
    return np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)


def _bentkus_ratio(w: float, s: np.ndarray, p: np.ndarray) -> float:
    # inf_{y < w} E[(T - y)_+^2] / (w - y)^2 for T with atoms s (ascending) and masses p. For y between atoms
    # s_{j-1} and s_j the numerator is A_j - 2 B_j y + C_j y^2 (sums over atoms j and above), and the ratio
    # has one critical point y* = (B_j w - A_j)/(C_j w - B_j); its minimum on the segment is there or at the
    # left end. The right end of a segment is the left end of the next, or w, where the ratio grows.
    c_ = np.cumsum(p[::-1])[::-1]
    b_ = np.cumsum((p * s)[::-1])[::-1]
    a_ = np.cumsum((p * s * s)[::-1])[::-1]
    left = np.concatenate(([-np.inf], s[:-1]))
    keep = left < w
    a_, b_, c_, left, right = a_[keep], b_[keep], c_[keep], left[keep], np.minimum(s[keep], w)

    def ratio(y):
        return (a_ - 2.0 * b_ * y + c_ * y * y) / (w - y) ** 2

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ys = (b_ * w - a_) / (c_ * w - b_)
        vals = np.where((ys >= left) & (ys <= right) & (ys < w), ratio(ys), np.inf)
        vals = np.minimum(vals, np.where(np.isfinite(left), ratio(left), np.inf))
    return float(np.min(vals))


@lru_cache(maxsize=512)
def bentkus_w_star(n: int, level: float) -> float:
    """Bentkus's critical value ``W*`` for ``n`` observations in ``[0, 1]`` at one-sided ``level``.

    ``W*`` solves ``inf_{y < W} E[(T_n - y)_+^2] / (W - y)^2 = level``, with ``T_n`` a sum of
    ``n`` independent copies of ``G``, ``P(G = 1) = 1/5``, ``P(G = -1/4) = 4/5`` (the
    extremal law of variance ``1/4``). The infimum is exact, segment by segment
    between the atoms of ``T_n``; ``W`` is found by Brent's method.

    Parameters
    ----------
    n : int
        Number of observations, at least one.
    level : float
        One-sided error level in ``(0, 1)``.

    Returns
    -------
    float
        ``W*``, or ``inf`` when no ``W <= n`` reaches ``level`` (the interval is then the support).
    """
    if n < 1 or not 0.0 < level < 1.0:
        msg = f"need n >= 1 and 0 < level < 1; got n={n}, level={level}."
        raise ValueError(msg)
    k = np.arange(n + 1)
    s = 1.25 * k - 0.25 * n
    p = binom.pmf(k, n, 0.2)

    def gap(w):
        return _bentkus_ratio(w, s, p) - level

    if gap(float(n)) > 0.0:
        return math.inf
    return float(brentq(gap, 1e-9, float(n), xtol=1e-13, rtol=1e-15))


def _bentkus01(x, alpha):
    n = x.shape[1]
    w = bentkus_w_star(n, alpha / 2.0)
    if not math.isfinite(w):
        return np.zeros(x.shape[0]), np.ones(x.shape[0])
    mean = x.mean(axis=1)
    return np.maximum(mean - w / n, 0.0), np.minimum(mean + w / n, 1.0)


def bernstein_interval(x: np.ndarray, alpha: float, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Bernstein's interval at a known standard deviation, inverted at each candidate mean.

    By Boucheron, Lugosi and Massart (2013), Theorem 2.10 with Corollary 2.11, a
    variable ``X - m <= b - m`` of variance ``sigma^2`` gives
    ``P(mean - m >= sqrt(2 sigma^2 L / n) + (b - m) L / (3n)) <= exp(-L)``. With
    ``L = log(2 / alpha)`` per side and ``[a, b] = [0, 1]``, the candidates not
    rejected by either tail form ``[(mean - r - L/(3n)) / k, (mean + r) / k]``,
    ``r = sqrt(2 sigma^2 L / n)``, ``k = 1 - L/(3n)``; for ``k <= 0`` the interval
    is ``[0, 1]``.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    alpha : float
        Total error level.
    sigma : float
        The true standard deviation, on the ``[0, 1]`` scale.

    Returns
    -------
    lower, upper : ndarray, shape (reps,)
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n = x.shape[1]
    big_l = math.log(2.0 / alpha)
    k = 1.0 - big_l / (3.0 * n)
    if k <= 0.0:
        return np.zeros(x.shape[0]), np.ones(x.shape[0])
    r = math.sqrt(2.0 * sigma * sigma * big_l / n)
    mean = x.mean(axis=1)
    return np.maximum((mean - r - big_l / (3.0 * n)) / k, 0.0), np.minimum((mean + r) / k, 1.0)


# ── GE-betting, the fixed-horizon product bet and STaR-Bets ─────────────────
def predictable_v(x: np.ndarray) -> np.ndarray:
    """Predictable variance estimates of arXiv:2608.21694, eq. (1.3).

    ``mu_t = (1/2 + sum_{j<=t} X_j)/(t + 1)`` and
    ``v_t = (1/4 + sum_{j<=t} (X_j - mu_{j-1})^2)/(t + 1)``, with ``mu_0 = 1/2``.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.

    Returns
    -------
    ndarray, shape (reps, n)
        Column ``i - 1`` holds ``v_{i-1}``, the estimate available before ``X_i``; ``v_0 = 1/4``.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    t = np.arange(1.0, x.shape[1] + 1.0)
    mu_prev = _lag((0.5 + np.cumsum(x, axis=1)) / (t + 1.0), 0.5)
    return _lag((0.25 + np.cumsum((x - mu_prev) ** 2, axis=1)) / (t + 1.0), 0.25)


def _psi(p):
    # phi(Phi^{-1}(p)) / p in log space; zero at p = 1
    q = special.ndtri(p)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return np.where(p >= 1.0, 0.0, np.exp(-0.5 * q * q - _LOG_SQRT_2PI - np.log(p)))


def _candidates(m, reps: int) -> np.ndarray:
    return np.clip(np.broadcast_to(np.asarray(m, dtype=np.float64), (reps,)), _EPS, 1.0 - _EPS).copy()


def ge_wealth(
    x: np.ndarray, v: np.ndarray, m, alpha: float, c: float = 1.0, upper: bool = True
) -> np.ndarray:
    """Terminal GE-betting wealth of one side (arXiv:2608.21694, eqs. 1.3-1.5).

    ``l_i = min(psi((alpha/2) K_{i-1}) / sqrt((n - i + 1) v_{i-1}), c/m)`` with
    ``psi(p) = phi(Phi^{-1}(p)) / p`` (``c/(1 - m)`` for the lower tail), and
    ``K_i = min(2/alpha, K_{i-1} (1 + l_i (X_i - m)))`` (``m - X_i`` for the lower tail),
    frozen once it reaches 0 or ``2/alpha``.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    v : ndarray, shape (reps, n)
        :func:`predictable_v` of ``x``.
    m : float or ndarray, shape (reps,)
        Candidate mean for each row.
    alpha : float
        Total error level; the target is ``2 / alpha``.
    c : float
        Truncation constant.
    upper : bool
        The upper-tail test (it bounds the mean from below) when true.

    Returns
    -------
    ndarray, shape (reps,)
    """
    reps, n = x.shape
    m = _candidates(m, reps)
    big_t = 2.0 / alpha
    k = np.ones(reps)
    inc = (x - m[:, None]) if upper else (m[:, None] - x)
    cap = c / m if upper else c / (1.0 - m)
    for i in range(n):
        live = (k > 0.0) & (k < big_t)
        if not live.any():
            break
        p = np.minimum(0.5 * alpha * k[live], 1.0)
        ell = np.minimum(_psi(p) / np.sqrt((n - i) * v[live, i]), cap[live])
        k[live] = np.clip(k[live] * (1.0 + ell * inc[live, i]), 0.0, big_t)
    return k


def product_wealth(
    x: np.ndarray, v: np.ndarray, m, alpha: float, c: float = 1.0, upper: bool = True
) -> np.ndarray:
    """Terminal wealth of the fixed-horizon product bet, as displayed in arXiv:2608.21694, eq. (3.5).

    ``lambda_i = min(sqrt(2 log(2/alpha) / (n v_{i-1})), c/m)`` (``c/(1 - m)`` for the
    lower tail) and ``K_n = min(2/alpha, prod_i (1 + lambda_i (X_i - m)))``.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    v : ndarray, shape (reps, n)
        :func:`predictable_v` of ``x``.
    m : float or ndarray, shape (reps,)
        Candidate mean for each row.
    alpha : float
        Total error level.
    c : float
        Truncation constant.
    upper : bool
        The upper-tail test when true.

    Returns
    -------
    ndarray, shape (reps,)
    """
    reps, n = x.shape
    m = _candidates(m, reps)
    cap = c / m if upper else c / (1.0 - m)
    lam = np.minimum(np.sqrt(2.0 * math.log(2.0 / alpha) / (n * v)), cap[:, None])
    inc = (x - m[:, None]) if upper else (m[:, None] - x)
    with np.errstate(divide="ignore", over="ignore"):
        log_k = np.sum(np.log1p(np.maximum(lam * inc, -1.0)), axis=1)
        return np.minimum(np.exp(log_k), 2.0 / alpha)


_STAR_C = 1.0  # the constant of the Appendix D.3 term


def star_wealth(
    x: np.ndarray,
    v: np.ndarray,
    m,
    alpha: float,
    c: float = 1.0,
    upper: bool = True,
    *,
    lower_d3: str = "reflected",
) -> np.ndarray:
    """Terminal STaR-Bets wealth of one side (arXiv:2505.22422, Algorithm 4, Appendix D).

    With target ``L = log(2/alpha)`` (``alpha/2`` per side), second moment ``V`` of the
    increments about the candidate, ``v = m(1 - m)`` at ``t = 1`` and otherwise
    ``v = min(V/(t - 1) + m n / (t - 1)^2, m(1 - m))`` (D.1 clip, D.3 term),
    ``l = min(sqrt(2 (L - log W) / ((n - t + 1) v)), 1)``; betting stops once
    ``log W >= L``.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    v : ndarray
        Unused; present so that one inversion driver serves every wealth.
    m : float or ndarray, shape (reps,)
        Candidate mean for each row.
    alpha : float
        Total error level.
    c : float
        Unused; the bet is capped at 1 as in Algorithm 4.
    upper : bool
        The upper-tail test when true.
    lower_d3 : {"reflected", "candidate"}
        The mean in the D.3 term of the lower-tail test: ``1 - m``, the algorithm run
        on ``1 - X`` at candidate ``1 - m``, or ``m`` itself.

    Returns
    -------
    ndarray, shape (reps,)
    """
    del v, c
    if lower_d3 not in ("reflected", "candidate"):
        msg = f"lower_d3 must be 'reflected' or 'candidate'; got {lower_d3!r}."
        raise ValueError(msg)
    reps, n = x.shape
    m = _candidates(m, reps)
    big_l = math.log(2.0 / alpha)
    inc = (x - m[:, None]) if upper else (m[:, None] - x)
    clip = m * (1.0 - m)
    d3 = m if (upper or lower_d3 == "candidate") else 1.0 - m
    log_w = np.zeros(reps)
    sq = np.zeros(reps)
    for t in range(1, n + 1):
        live = log_w < big_l
        if not live.any():
            break
        if t == 1:
            var = clip[live]
        else:
            var = np.minimum(sq[live] / (t - 1) + _STAR_C * d3[live] * n / (t - 1) ** 2, clip[live])
        ell = np.minimum(np.sqrt(2.0 * (big_l - log_w[live]) / ((n - t + 1) * np.maximum(var, 1e-300))), 1.0)
        step = inc[live, t - 1]
        log_w[live] += np.log1p(np.maximum(ell * step, -1.0 + 1e-12))
        sq[live] += step * step
    big_t = 2.0 / alpha
    return np.where(log_w >= big_l, big_t, np.minimum(np.exp(np.minimum(log_w, big_l)), big_t))


# ── statistics inverted to their convex hull ────────────────────────────────
def _single_capital(x, m, c, kind):
    mu, sig = _wsr_estimators(x)
    mm = m[:, None, :]
    d = _lag(mu, 0.5)[:, :, None] - mm
    s2 = _lag(sig, 0.25)[:, :, None]
    if kind == "agrapa":
        raw = d / (s2 + d * d)
    else:
        raw = d / (np.where(d >= 0.0, mm, 1.0 - mm) * np.abs(d) + s2 + d * d)
    with np.errstate(divide="ignore"):
        lam = np.clip(raw, -c / (1.0 - mm), c / mm)
    lw = np.cumsum(np.log(np.maximum(1.0 + lam * (x[:, :, None] - mm), 1e-300)), axis=1)
    return lw.max(axis=1)


def agrapa_statistic(x: np.ndarray, m: np.ndarray, *, c: float = 0.5) -> np.ndarray:
    """``max_{t<=n} log K_t(m)`` for the aGRAPA bet of WSR Appendix B.3.

    ``K_t(m) = prod_{i<=t} (1 + lambda_i(m)(X_i - m))`` with
    ``lambda_i(m) = (mu_{i-1} - m) / (sigma2_{i-1} + (mu_{i-1} - m)^2)`` clipped to
    ``[-c/(1 - m), c/m]``, and the estimators of eq. (15).

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    m : ndarray, shape (reps, k)
        Candidate means, one row per sample.
    c : float
        Truncation level, at most 1.

    Returns
    -------
    ndarray, shape (reps, k)
    """
    return _single_capital(np.atleast_2d(np.asarray(x, dtype=np.float64)), np.asarray(m, dtype=np.float64), c,
                           "agrapa")


def lbow_statistic(x: np.ndarray, m: np.ndarray, *, c: float = 0.5) -> np.ndarray:
    """``max_{t<=n} log K_t(m)`` for the LBOW bet of WSR Appendix B.4, eq. (47).

    As :func:`agrapa_statistic`, with denominator
    ``omega |mu_{i-1} - m| + sigma2_{i-1} + (mu_{i-1} - m)^2``, ``omega = m`` when
    ``mu_{i-1} >= m`` and ``1 - m`` otherwise.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    m : ndarray, shape (reps, k)
        Candidate means, one row per sample.
    c : float
        Truncation level, at most 1.

    Returns
    -------
    ndarray, shape (reps, k)
    """
    return _single_capital(np.atleast_2d(np.asarray(x, dtype=np.float64)), np.asarray(m, dtype=np.float64), c,
                           "lbow")


def shekhar_ramdas_statistic(x: np.ndarray, m: np.ndarray, alpha: float, *, c: float = 0.5) -> np.ndarray:
    """Terminal log wealth ``log((W^+_n + W^-_n) / 2)`` of the Shekhar-Ramdas bet (eqs. 2 and 5).

    ``W^{+-}_n(m) = prod_t (1 +- lambda_t (X_t - m))`` with
    ``lambda_t = sqrt(2 log(2/alpha) / (n V_{t-1}))``, ``t V_t = 1/4 + sum_{i<=t} (X_i - mu_{i-1})^2``,
    ``mu_t`` the plain running mean, ``mu_0 = 0`` and ``V_0 = 1/4``. Each side's bet is
    truncated at ``c/m`` and ``c/(1 - m)``, the truncation of WSR eq. (25).

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    m : ndarray, shape (reps, k)
        Candidate means, one row per sample.
    alpha : float
        Total error level.
    c : float
        Truncation constant.

    Returns
    -------
    ndarray, shape (reps, k)
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    mm = np.asarray(m, dtype=np.float64)[:, None, :]
    n = x.shape[1]
    t = np.arange(1.0, n + 1.0)
    mu_prev = _lag(np.cumsum(x, axis=1) / t, 0.0)
    v_prev = _lag((0.25 + np.cumsum((x - mu_prev) ** 2, axis=1)) / t, 0.25)
    lam = np.sqrt(2.0 * math.log(2.0 / alpha) / (n * v_prev))[:, :, None]
    with np.errstate(divide="ignore"):
        lp = np.minimum(lam, c / mm)
        lm = np.minimum(lam, c / (1.0 - mm))
    d = x[:, :, None] - mm
    return np.logaddexp(np.sum(np.log1p(lp * d), axis=1), np.sum(np.log1p(-lm * d), axis=1)) - math.log(2.0)


@lru_cache(maxsize=64)
def _nodes(q: int) -> np.ndarray:
    # Chebyshev-Gauss nodes of the arcsine law: equal weights 1/q integrate polynomials of degree <= 2q - 1
    # in b exactly against Beta(1/2, 1/2).
    return np.sin((np.arange(q) + 0.5) * (0.5 * math.pi / q)) ** 2


def _kt_log_wealth(x, m):
    # log of the Beta(1/2, 1/2) mixture of constant bets on binary rows, in closed form: (r, n, k)
    t = np.arange(1.0, x.shape[1] + 1.0)[None, :, None]
    s = np.cumsum(x, axis=1)[:, :, None]
    log_kt = special.gammaln(s + 0.5) + special.gammaln(t - s + 0.5) - special.gammaln(t + 1.0) - math.log(math.pi)
    mm = m[:, None, :]
    return log_kt - special.xlogy(s, mm) - special.xlogy(t - s, 1.0 - mm)


def _mixture_scan(x, m, q, reduce):
    # cum[r, t, k, j] = sum_{i<=t} log(B_j X_i/m_k + (1 - B_j)(1 - X_i)/(1 - m_k)), built over blocks of t;
    # reduce(cum, t) -> (r, tb, k), maximized over t
    reps, n = x.shape
    b = _nodes(q)
    mm = np.clip(m, 1e-12, 1.0 - 1e-12)[:, None, :, None]
    tb = max(1, _BLOCK // max(1, reps * m.shape[1] * q))
    carry = np.zeros((reps, 1, m.shape[1], q))
    best = np.full(m.shape, -np.inf)
    for s0 in range(0, n, tb):
        xx = x[:, s0 : s0 + tb, None, None]
        val = b * (xx / mm) + (1.0 - b) * ((1.0 - xx) / (1.0 - mm))
        np.maximum(val, 1e-300, out=val)
        np.log(val, out=val)
        np.cumsum(val, axis=1, out=val)
        val += carry
        carry = val[:, -1:].copy()
        t = np.arange(s0 + 1.0, s0 + val.shape[1] + 1.0)[None, :, None]
        best = np.maximum(best, reduce(val, t).max(axis=1))
    return best


def _binary_rows(x):
    return np.all((x == 0.0) | (x == 1.0), axis=1)


def universal_portfolio_statistic(x: np.ndarray, m: np.ndarray, *, nodes: int | None = None) -> np.ndarray:
    """``max_{t<=n} log W_t(m)`` for the Beta(1/2, 1/2) mixture of constant bets.

    ``W_t(m) = int prod_{i<=t} (b X_i/m + (1 - b)(1 - X_i)/(1 - m)) dBeta(1/2, 1/2)(b)``, the
    universal portfolio on the two assets ``X/m`` and ``(1 - X)/(1 - m)``. On binary rows
    it is the Krichevsky-Trofimov mixture, computed in closed form; Ryu and Bhatt's KT
    strategy attains it exactly. On other rows the mixture is integrated by
    Chebyshev-Gauss quadrature on ``nodes`` points, exact for ``t <= 2 nodes - 1``; the
    default ``ceil((n + 1)/2)``, capped at 256, is exact up to ``n = 511`` and is a valid
    discrete mixture beyond.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    m : ndarray, shape (reps, k)
        Candidate means, one row per sample.
    nodes : int, optional
        Quadrature points for non-binary rows.

    Returns
    -------
    ndarray, shape (reps, k)
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    m = np.asarray(m, dtype=np.float64)
    out = np.empty(m.shape)
    binary = _binary_rows(x)
    if binary.any():
        out[binary] = _kt_log_wealth(x[binary], m[binary]).max(axis=1)
    if not binary.all():
        q = int(nodes) if nodes else min(256, max(8, (x.shape[1] + 2) // 2))
        out[~binary] = _mixture_scan(x[~binary], m[~binary], q,
                                     lambda cum, t: special.logsumexp(cum, axis=3) - math.log(q))
    return out


def orabona_jun_statistic(x: np.ndarray, m: np.ndarray, *, nodes: int = 256) -> np.ndarray:
    """``max_{t<=n} [G_t(m) - R_t(m)]`` of Orabona and Jun's Theorem 1.

    ``G_t(m) = max_b sum_{i<=t} log(b X_i/m + (1 - b)(1 - X_i)/(1 - m))`` (the best constant
    bet in hindsight), ``b*`` its maximizer and
    ``R_t = log(pi b*^k (1 - b*)^(t - k) Gamma(t + 1) / (Gamma(k + 1/2) Gamma(t - k + 1/2)))``,
    ``k = round(t b*)``. On binary rows ``b* = S_t/t`` exactly, and the statistic equals the
    universal-portfolio log wealth. On other rows ``b*`` is the best of ``nodes``
    Chebyshev nodes of the arcsine law, which can only lower ``G_t``.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    m : ndarray, shape (reps, k)
        Candidate means, one row per sample.
    nodes : int
        Grid of bets for non-binary rows.

    Returns
    -------
    ndarray, shape (reps, k)
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    m = np.asarray(m, dtype=np.float64)
    out = np.empty(m.shape)
    binary = _binary_rows(x)
    if binary.any():
        out[binary] = _kt_log_wealth(x[binary], m[binary]).max(axis=1)
    if not binary.all():
        b = _nodes(nodes)

        def reduce(cum, t):
            bs = b[cum.argmax(axis=3)]
            k = np.clip(np.floor(t * bs + 0.5), 0.0, t)
            bb = np.clip(bs, 1e-12, 1.0 - 1e-12)
            regret = (math.log(math.pi) + k * np.log(bb) + (t - k) * np.log1p(-bb) + special.gammaln(t + 1.0)
                      - special.gammaln(k + 0.5) - special.gammaln(t - k + 0.5))
            return cum.max(axis=3) - regret

        out[~binary] = _mixture_scan(x[~binary], m[~binary], nodes, reduce)
    return out


# ── published implementations ───────────────────────────────────────────────
def _confseq_call(fn_name: str, module: str, read_last: bool = False, **kwargs):
    def fn(x, alpha, ctx):
        published = getattr(importlib.import_module(f"confseq.{module}"), fn_name)  # confseq is optional
        u, a, span = _to_unit(x, ctx.bounds)
        call = dict(kwargs, fixed_n=u.shape[1]) if read_last else kwargs
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # confseq warns on its own deprecated aliases
            lo, hi = published(u[0], alpha=alpha, **call)
        if read_last:
            lo, hi = lo[-1], hi[-1]
        lo = float(lo)
        hi = max(float(hi), lo)
        return a + span * lo, a + span * hi

    return fn


_BOOT_RNG = "rng" if "rng" in inspect.signature(stats.bootstrap).parameters else "random_state"  # SciPy >= 1.15


def _scipy_bootstrap(method: str):
    def fn(x, alpha, ctx):
        degenerate = getattr(stats, "DegenerateDataWarning", RuntimeWarning)
        with warnings.catch_warnings():  # a constant sample: SciPy warns and returns NaN for BCa
            warnings.simplefilter("ignore", degenerate)
            warnings.simplefilter("ignore", RuntimeWarning)
            res = stats.bootstrap((np.asarray(x, dtype=np.float64),), np.mean, n_resamples=9999, method=method,
                                  confidence_level=1.0 - alpha, **{_BOOT_RNG: _rng(ctx)})
        ci = res.confidence_interval
        return float(ci.low), float(ci.high)

    return fn


_SMOKE = {"smoke_n": 30, "smoke_reps": 40}  # a contract smoke that respects cost tiers should use this size
_HULL = "convex hull of the accepted candidates: a grid on [0, 1], then bisection to 1e-10, rounded outward"

register(
    "wsr-hedged-ci",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 3 and Remark 3",
    implementation=f"published: confseq.betting.betting_ci ({_CONFSEQ}), published defaults",
    label="hedged capital (confseq defaults)",
    requires=("confseq",),
    dependence="martingale",
    guarantee_ref=f"{_WSR}, Theorem 3",
    nested_in_alpha=False,
    translation_equivariant=True,
    cost_tier="T2a",
    notes=(
        "confseq's defaults: the maximum form max(K+/2, K-/2) (convex_comb=False), bets truncated to [-1, 1] "
        "(trunc_scale=1, m_trunc=False), the fixed-n bet sqrt(2 log(2/alpha)/(n sigma2_{t-1})), the running "
        "intersection, and a 1001-point grid on [0, 1] with each end widened by 1/1000 (a time with no accepted "
        "grid point contributes [0, 1]). These differ from the paper's recommended tuning; see "
        "wsr-hedged-ci-tuned. The bets depend on alpha, so sets at two levels need not nest. About 60 ms per "
        "sample (a Python loop over the grid)."
    ),
    extra={"grid_resolution": 1e-3, **_SMOKE},
)(_confseq_call("betting_ci", "betting"))

register(
    "wsr-hedged-ci-tuned",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 3 and Remarks 2-3",
    implementation=(
        f"published: confseq.betting.betting_ci ({_CONFSEQ}) with convex_comb=True, trunc_scale=0.5, "
        "m_trunc=True"
    ),
    label="hedged capital (confseq, paper tuning)",
    requires=("confseq",),
    dependence="martingale",
    guarantee_ref=f"{_WSR}, Theorem 3",
    variant_of="wsr-hedged-ci",
    variant="paper-tuned",
    nested_in_alpha=False,
    translation_equivariant=True,
    cost_tier="T2a",
    notes=(
        "The tuning the paper recommends: the mixture (K+ + K-)/2 of Remark 2 and bets truncated at c/m and "
        "c/(1 - m) with c = 1/2 (eq. 25), with the fixed-n bet of Remark 3 and the running intersection. "
        "Grid and widening as wsr-hedged-ci. About 65 ms per sample."
    ),
    extra={"grid_resolution": 1e-3, **_SMOKE},
)(_confseq_call("betting_ci", "betting", convex_comb=True, trunc_scale=0.5, m_trunc=True))

register(
    "wsr-prpl-eb-ci",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 2 and Remark 1",
    implementation=f"published: confseq.predmix.predmix_empbern_ci ({_CONFSEQ}), published defaults",
    label="PrPl-EB (confseq defaults)",
    requires=("confseq",),
    dependence="martingale",
    guarantee_ref=f"{_WSR}, Theorem 2",
    nested_in_alpha=False,
    translation_equivariant=True,
    notes=(
        "Bets min(sqrt(2 log(2/alpha)/(n sigma2_{t-1})), 1/2), alpha/2 per side, the set read at n. In "
        "confseq 0.0.11 predmix_empbern_ci accepts running_intersection but does not pass it on, so no running "
        "intersection is taken; see wsr-prpl-eb-ci-tuned. The variance term is centered at the plain running "
        "mean started at zero, where the paper writes the regularized mean of eq. (15); both are valid."
    ),
)(_confseq_call("predmix_empbern_ci", "predmix"))

register(
    "wsr-prpl-eb-ci-tuned",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 2 and Remark 1",
    implementation=(
        f"published: confseq.predmix.predmix_empbern_twosided_cs ({_CONFSEQ}) with truncation=0.5, "
        "running_intersection=True, fixed_n=n, read at n"
    ),
    label="PrPl-EB (confseq, running intersection)",
    requires=("confseq",),
    dependence="martingale",
    guarantee_ref=f"{_WSR}, Theorem 2",
    variant_of="wsr-prpl-eb-ci",
    variant="paper-tuned",
    nested_in_alpha=False,
    translation_equivariant=True,
    notes=(
        "Remark 1 recommends the running intersection over t <= n, which predmix_empbern_ci drops; this calls "
        "the two-sided sequence with it and the fixed-n bet and reads it at n. Variance centering as in "
        "wsr-prpl-eb-ci."
    ),
)(_confseq_call("predmix_empbern_twosided_cs", "predmix", read_last=True, truncation=0.5, running_intersection=True))

register(
    "wsr-prpl-hoeffding-ci",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Proposition 1 and Remark 1",
    implementation=f"published: confseq.predmix.predmix_hoeffding_ci ({_CONFSEQ}), published defaults",
    label="PrPl-Hoeffding (confseq)",
    requires=("confseq",),
    dependence="martingale",
    guarantee_ref=f"{_WSR}, Proposition 1",
    translation_equivariant=True,
    notes=(
        "The constant fixed-n bet sqrt(8 log(2/alpha)/n), alpha/2 per side, and the running intersection over "
        "t <= n, which confseq applies here. At t = n the set is Hoeffding's interval; the intersection can only "
        "narrow it."
    ),
)(_confseq_call("predmix_hoeffding_ci", "predmix"))

_BOOT = {
    "percentile": ("bootstrap-percentile", "bootstrap, percentile", "Efron (1979), Ann. Statist. 7:1-26", "percentile"),
    "basic": ("bootstrap-basic", "bootstrap, basic", "Efron and Tibshirani (1993), An Introduction to the Bootstrap, "
              "Chapman and Hall; the basic (reverse-percentile) interval", "basic"),
    "BCa": ("bootstrap-bca", "bootstrap, BCa", "Efron (1987), J. Amer. Statist. Assoc. 82:171-185", "BCa"),
}
for _method, (_name, _label, _ref, _sp) in _BOOT.items():
    register(
        _name,
        kind="interval",
        guarantee="asymptotic",
        assumes=("finite-variance",),
        reference=_ref,
        implementation=f"published: scipy.stats.bootstrap(statistic=numpy.mean, method={_sp!r}, n_resamples=9999)",
        label=_label,
        randomized=True,
        dependence="iid",
        guarantee_ref=_ref,
        translation_equivariant=True,
        cost_tier="T1b",
        notes=(
            "SciPy's defaults: 9999 resamples, drawn from ctx.rng (a fixed seed when none is given). No "
            "finite-sample guarantee over the finite-variance class (Bahadur and Savage 1956); shown with its "
            "coverage, never ranked against valid sets. SciPy returns NaN for the BCa interval of a constant "
            "sample, and the metrics count it. Sets nest across levels given the same resamples."
        ),
    )(_scipy_bootstrap(_method))


# ── ports ───────────────────────────────────────────────────────────────────
@register(
    "wsr-prpl-eb-ci-port",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 2 and Remark 1",
    implementation=f"transcribed: {_WSR}, Theorem 2, eqs. (13)-(16), Remark 1; {_AUDITED}",
    label="PrPl-EB (port)",
    vectorized=True,
    dependence="martingale",
    guarantee_ref=f"{_WSR}, Theorem 2",
    variant_of="wsr-prpl-eb-ci-tuned",
    variant="replication",
    nested_in_alpha=False,
    translation_equivariant=True,
    notes=(
        "As the paper writes it: bets min(sqrt(2 log(2/alpha)/(n sigma2_{t-1})), 1/2), the variance term "
        "4 (X_t - mu_{t-1})^2 psi_E(lambda_t) centered at the regularized mean of eq. (15), alpha/2 per side, "
        "the running intersection over t <= n. With center='plain' prpl_eb_interval reproduces "
        "wsr-prpl-eb-ci-tuned exactly (and wsr-prpl-eb-ci with intersect=False); the tests check both."
    ),
)
@_bounded
def wsr_prpl_eb_ci_port(x, alpha, ctx):
    """PrPl-EB at fixed n; see :func:`prpl_eb_interval`."""
    return prpl_eb_interval(x, alpha)


@register(
    "wsr-hedged-ci-port",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 3 and Remarks 2-3",
    implementation=f"transcribed: {_WSR}, Theorem 3, eqs. (24)-(27), Remarks 2-3; {_AUDITED}; {_HULL}",
    label="hedged capital (port)",
    vectorized=True,
    dependence="martingale",
    guarantee_ref=f"{_WSR}, Theorem 3",
    variant_of="wsr-hedged-ci-tuned",
    variant="replication",
    nested_in_alpha=False,
    translation_equivariant=True,
    cost_tier="T1a",
    notes=(
        "The tuning of wsr-hedged-ci-tuned, with endpoints to 1e-10 where confseq stops at its 1/1000 grid: the "
        "mixture (K+ + K-)/2, truncation c/m and c/(1 - m) with c = 1/2, the fixed-n bet, and the running "
        "maximum of the statistic over t <= n (the running intersection). The reported set is the hull of the "
        "candidates accepted over the whole path; confseq intersects per-time hulls, so this set lies inside "
        "confseq's, and the two agree within confseq's grid where every per-time set is an interval."
    ),
    extra={"endpoint_tol": _TOL},
)
@_bounded
def wsr_hedged_ci_port(x, alpha, ctx):
    """Hedged capital at fixed n; see :func:`hedged_capital_statistic` and :func:`hull_interval`."""
    return hull_interval(lambda xx, mm: hedged_capital_statistic(xx, mm, alpha), x, math.log(1.0 / alpha))


@register(
    "maurer-pontil",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference="Maurer and Pontil (2009), Empirical Bernstein bounds and sample variance penalization, COLT, "
    "arXiv:0907.3740, Theorem 4",
    implementation=(
        "transcribed: Maurer and Pontil (2009), Theorem 4, two-sided at log(4/alpha), as recalled in "
        f"{_WSR}, Appendix D.2; {_AUDITED}"
    ),
    label="Maurer-Pontil empirical Bernstein",
    vectorized=True,
    dependence="iid",
    guarantee_ref="Maurer and Pontil (2009), Theorem 4",
    translation_equivariant=True,
    notes="Sample variance with divisor n - 1 (the U-statistic of the source); clipped to the support; the "
    "support itself below n = 2.",
)
@_bounded
def maurer_pontil(x, alpha, ctx):
    """Maurer-Pontil interval; see :func:`maurer_pontil_interval`."""
    return maurer_pontil_interval(x, alpha)


@register(
    "anderson",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=(
        "Anderson (1969), Bull. Int. Statist. Inst. 43:249-251; Dvoretzky, Kiefer and Wolfowitz (1956), "
        "Ann. Math. Statist. 27:642-669, with Massart's (1990) constant, Ann. Probab. 18:1269-1283"
    ),
    implementation=(
        "transcribed: Anderson (1969), the means of the extreme CDFs of the DKW band at alpha/2 per side; "
        f"{_AUDITED}"
    ),
    label="Anderson (DKW band)",
    vectorized=True,
    dependence="iid",
    guarantee_ref="Massart (1990), Theorem 1 (the DKW inequality with constant 2)",
    translation_equivariant=True,
    notes=(
        "Computed from the definition. The order-statistic display in WSR's Appendix D.2 indexes the lower "
        "end's order statistics one place lower than the definition, which only widens it; the definition is "
        "used. Never wider than Hoeffding "
        "(Learned-Miller and Thomas 2019, arXiv:1905.06208, Theorem 2), which the tests check."
    ),
)
@_bounded
def anderson(x, alpha, ctx):
    """Anderson's interval; see :func:`anderson_interval`."""
    return anderson_interval(x, alpha)


@register(
    "bentkus",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"Bentkus (2004), On Hoeffding's inequalities, Ann. Probab. 32:1650-1673; as recalled in {_WSR}, "
    "Appendix D.2",
    implementation=(
        "transcribed: Bentkus (2004), the bound inf_{y < W} E[(T_n - y)_+^2]/(W - y)^2 with T_n a sum of the "
        "variance-1/4 extremal law, as recalled in WSR (2024), Appendix D.2, at alpha/2 per side; "
        f"{_AUDITED}; the infimum in y exact and W by Brent's method"
    ),
    label="Bentkus",
    vectorized=True,
    dependence="independent",
    guarantee_ref="Bentkus (2004)",
    translation_equivariant=True,
    notes=(
        "mean +/- W*/n with W*(n, alpha/2) solving the bound at alpha/2: WSR's display sets each side at alpha, "
        "which holds only at level 1 - 2 alpha. The variance bound is 1/4, the largest on [0, 1]. W* is cached "
        "per (n, alpha) and matches an independent scan-and-Brent solve to 1e-14."
    ),
)
@_bounded
def bentkus(x, alpha, ctx):
    """Bentkus's interval; see :func:`bentkus_w_star`."""
    return _bentkus01(x, alpha)


@register(
    "bernstein-known-variance",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds", "sigma"),
    reference="Boucheron, Lugosi and Massart (2013), Concentration Inequalities, Oxford University Press, "
    "Theorem 2.10 and Corollary 2.11",
    implementation=(
        "transcribed: Boucheron, Lugosi and Massart (2013), Theorem 2.10 with c = (b - m)/3 from "
        "Corollary 2.11, alpha/2 per side, inverted at each candidate mean"
    ),
    label="Bernstein, true variance (oracle)",
    vectorized=True,
    dependence="independent",
    guarantee_ref="Boucheron, Lugosi and Massart (2013), Theorem 2.10",
    translation_equivariant=True,
    notes=(
        "Reads the true standard deviation: an oracle, reported as one. The range term uses the candidate's own "
        "one-sided range b - m (upper tail) and m - a (lower tail), which the test of each candidate knows, "
        "rather than b - a: the reading in the comparator's favor. Sub-gamma form sqrt(2 v L) + c L, which "
        "is never wider than the quadratic-exponent form."
    ),
)
@_bounded
def bernstein_known_variance(x, alpha, ctx):
    """Bernstein's interval at the true variance; see :func:`bernstein_interval`."""
    a, b = ctx.bounds
    return bernstein_interval(x, alpha, ctx.sigma / (b - a))


_GE_NOTES = (
    "Bets l_i = min(psi((alpha/2) K_{i-1})/sqrt((n - i + 1) v_{i-1}), c/m), c = 1, with v from eq. (1.3); "
    "wealth capped at 2/alpha. One predictable variance serves every candidate, as in the source. Endpoints "
    "by bisection in lockstep over replicates to 1e-10, rounded outward; a side rejects when its wealth "
    "reaches the threshold to within a factor 1 - 1e-9. Each bisection step runs a Python loop over the "
    "observations, shared by the replicates of a batch."
)


@register(
    "ge-betting",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=_GE,
    implementation=f"transcribed: {_GE}, eqs. (1.3)-(1.6); {_AUDITED}",
    label="GE-betting",
    vectorized=True,
    dependence="martingale",
    guarantee_ref=f"{_GE}, Markov's inequality at the threshold 2/alpha per side",
    nested_in_alpha=False,
    translation_equivariant=True,
    cost_tier="T3",
    notes="Deterministic calibration: each side rejects at 2/alpha. " + _GE_NOTES,
)
@_bounded
def ge_betting(x, alpha, ctx):
    """GE-betting at fixed n; see :func:`ge_wealth` and :func:`betting_interval`."""
    return betting_interval(x, alpha, ge_wealth)


@register(
    "ge-betting-randomized",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=_GE,
    implementation=f"transcribed: {_GE}, eqs. (1.3)-(1.6), uniformly randomized calibration; {_AUDITED}",
    label="GE-betting, randomized",
    vectorized=True,
    randomized=True,
    dependence="martingale",
    guarantee_ref=f"{_GE}, the uniformly randomized Markov inequality",
    variant_of="ge-betting",
    nested_in_alpha=False,
    translation_equivariant=True,
    cost_tier="T3",
    notes="Each side rejects at 2U/alpha with its own uniform U drawn from ctx.rng (columns: upper-tail test, "
    "lower-tail test). Valid on average over U. " + _GE_NOTES,
)
@_bounded
def ge_betting_randomized(x, alpha, ctx):
    """GE-betting with uniform thresholds; see :func:`betting_interval`."""
    return betting_interval(x, alpha, ge_wealth, u=_rng(ctx).random((x.shape[0], 2)))


@register(
    "wsr-product-bet-ci",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, the fixed-horizon bet; as displayed in {_GE}, eq. (3.5)",
    implementation=f"transcribed: {_GE}, eq. (3.5), with v from eq. (1.3); {_AUDITED}",
    label="WSR fixed-horizon product bet",
    vectorized=True,
    dependence="martingale",
    guarantee_ref="Markov's inequality on each one-sided test martingale at 2/alpha",
    nested_in_alpha=False,
    translation_equivariant=True,
    cost_tier="T1a",
    notes=(
        "Each side is a single product prod (1 + lambda_i (X_i - m)), lambda_i = min(sqrt(2 log(2/alpha)/"
        "(n v_{i-1})), 1/m), tested at its terminal value against 2/alpha: no mixture and no running "
        "intersection, the comparator as the GE-betting paper runs it. Inverted as ge-betting."
    ),
)
@_bounded
def wsr_product_bet_ci(x, alpha, ctx):
    """The fixed-horizon product bet; see :func:`product_wealth`."""
    return betting_interval(x, alpha, product_wealth)


_STAR_NOTES = (
    "Algorithm 4 with the Appendix D details the authors run: the second moment about the candidate, clipped "
    "at m(1 - m) (D.1), plus m n/(t - 1)^2 (D.3), target log(2/alpha) per side, bets capped at 1. The lower "
    "tail is the algorithm on 1 - X at candidate 1 - m, so its D.3 term uses 1 - m; the audited transcription "
    "used m on both sides (star_wealth(lower_d3='candidate') reproduces it). Inverted as ge-betting."
)


@register(
    "star-bets",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=_STAR,
    implementation=f"transcribed: {_STAR}, Algorithm 4, Appendix D.1 and D.3; {_AUDITED}",
    label="STaR-Bets",
    vectorized=True,
    dependence="martingale",
    guarantee_ref="Markov's inequality on each one-sided test martingale at 2/alpha",
    nested_in_alpha=False,
    translation_equivariant=True,
    cost_tier="T3",
    notes="Deterministic calibration. " + _STAR_NOTES,
)
@_bounded
def star_bets(x, alpha, ctx):
    """STaR-Bets at fixed n; see :func:`star_wealth`."""
    return betting_interval(x, alpha, star_wealth)


@register(
    "star-bets-randomized",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=_STAR,
    implementation=f"transcribed: {_STAR}, Algorithm 4, Appendix D.1-D.3 (last-round randomization); {_AUDITED}",
    label="STaR-Bets, randomized",
    vectorized=True,
    randomized=True,
    dependence="martingale",
    guarantee_ref="the uniformly randomized Markov inequality",
    variant_of="star-bets",
    nested_in_alpha=False,
    translation_equivariant=True,
    cost_tier="T3",
    notes="D.2's last-round randomization: each side rejects when its wealth reaches 2U/alpha, U uniform from "
    "ctx.rng. " + _STAR_NOTES,
)
@_bounded
def star_bets_randomized(x, alpha, ctx):
    """STaR-Bets with uniform thresholds; see :func:`star_wealth`."""
    return betting_interval(x, alpha, star_wealth, u=_rng(ctx).random((x.shape[0], 2)))


def _single_capital_method(kind: str, c: float):
    stat = agrapa_statistic if kind == "agrapa" else lbow_statistic

    def fn(x, alpha, ctx):
        return hull_interval(lambda xx, mm: stat(xx, mm, c=c), x, math.log(1.0 / alpha))

    return _bounded(fn)


_SINGLE = {
    "agrapa": (
        "aGRAPA", "Appendix B.3", "(mu_{t-1} - m)/(sigma2_{t-1} + (mu_{t-1} - m)^2)",
        " confseq's betting_cs with betting_strategies.lambda_aKelly (theta = 1, trunc_scale = c, m_trunc = True) "
        "runs the same bet as a sequence; this set lies inside its reading at n and within its 1/1000 grid, "
        "which the tests check.",
    ),
    "lbow": (
        "LBOW", "Appendix B.4, eq. (47)",
        "(mu_{t-1} - m)/(omega |mu_{t-1} - m| + sigma2_{t-1} + (mu_{t-1} - m)^2)",
        " confseq's betting_strategies.lambda_LBOW centers its variance estimate at the candidate m, not at the "
        "running mean of eq. (15), so it is a different bet; it is not registered here.",
    ),
}
for _kind, (_lab, _where, _bet, _published) in _SINGLE.items():
    for _c in (0.5, 0.75):
        _nm = f"wsr-{_kind}-ci" + ("" if _c == 0.5 else f"-c{_c:g}")
        register(
            _nm,
            kind="interval",
            guarantee="conservative",
            assumes=("bounded",),
            needs=("bounds",),
            reference=f"{_WSR}, {_where}",
            implementation=f"transcribed: {_WSR}, {_where}, estimators of eq. (15); {_AUDITED}; {_HULL}",
            label=f"{_lab} (c = {_c:g})",
            vectorized=True,
            dependence="martingale",
            guarantee_ref=f"{_WSR}, Ville's inequality on the capital process",
            variant_of=None if _c == 0.5 else f"wsr-{_kind}-ci",
            stopping_times=True,
            translation_equivariant=True,
            cost_tier="T1a",
            notes=(
                f"The single capital prod (1 + lambda_t(m)(X_t - m)) with lambda_t(m) = {_bet} clipped to "
                f"[-c/(1 - m), c/m], c = {_c:g} (the source names 1/2 and 3/4), read at its running maximum "
                "over t <= n against log(1/alpha): the confidence sequence read at n. The bet does not "
                "depend on n or on alpha, so the set stays valid at a stopping time and sets nest across levels. "
                "Its sublevel sets need not be intervals (the source's Appendix E.4); the convex hull is reported."
                + _published
            ),
        )(_single_capital_method(_kind, _c))


@register(
    "shekhar-ramdas-ci",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=_SR,
    implementation=f"transcribed: {_SR}, eqs. (2) and (5), with the truncation of {_WSR}, eq. (25); "
    f"{_AUDITED}; {_HULL}",
    label="Shekhar-Ramdas bet (truncated)",
    vectorized=True,
    dependence="martingale",
    guarantee_ref=f"Markov's inequality on the truncated mixture, as in {_WSR}, Theorem 3",
    variant="favorable",
    nested_in_alpha=False,
    translation_equivariant=True,
    cost_tier="T1a",
    notes=(
        "As printed, the bet lambda_t = sqrt(2 log(2/alpha)/(n V_{t-1})) carries no truncation, so a factor "
        "1 +- lambda (X - m) can be negative and the wealth is then undefined; the source's guarantee is "
        "asymptotic, and at small n the printed construction under-covers. Each side's bet is truncated at "
        "c/m and c/(1 - m) with c = 1/2, which makes (W+ + W-)/2 a test martingale and the interval valid at "
        "each fixed n; that is the reading in the comparator's favor. Tested at its terminal value."
    ),
)
@_bounded
def shekhar_ramdas_ci(x, alpha, ctx):
    """The truncated Shekhar-Ramdas bet; see :func:`shekhar_ramdas_statistic`."""
    return hull_interval(lambda xx, mm: shekhar_ramdas_statistic(xx, mm, alpha), x, math.log(1.0 / alpha))


@register(
    "ryu-bhatt-ci",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_RB}, Theorem 9; Cover (1991), Math. Finance 1:1-29",
    implementation=f"transcribed: {_RB}, Theorem 9, the KT mixture wealth; {_AUDITED}; {_HULL} (33 points)",
    label="Ryu-Bhatt universal gambling",
    vectorized=True,
    dependence="martingale",
    guarantee_ref=f"{_RB}, Theorem 9 (Ville's inequality)",
    stopping_times=True,
    translation_equivariant=True,
    cost_tier="T3",
    notes=(
        "The Beta(1/2, 1/2) mixture of constant bets on X/m and (1 - X)/(1 - m), read at its running maximum over "
        "t <= n against log(1/alpha): the confidence sequence read at n. Closed form on binary data; "
        "Chebyshev-Gauss quadrature, exact for n <= 511, otherwise. The statistic is log-convex in m, so the set "
        "is an interval. Fast on binary data, about n^2/2 log evaluations per candidate otherwise."
    ),
)
@_bounded
def ryu_bhatt_ci(x, alpha, ctx):
    """Ryu and Bhatt's interval; see :func:`universal_portfolio_statistic`."""
    q = min(256, max(8, (x.shape[1] + 2) // 2))
    return hull_interval(universal_portfolio_statistic, x, math.log(1.0 / alpha), grid=33, width=q)


@register(
    "orabona-jun-ci",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_OJ}, Theorem 1",
    implementation=f"transcribed: {_OJ}, Theorem 1 and eq. (5); {_AUDITED}; {_HULL} (33 points)",
    label="Orabona-Jun regret bound",
    vectorized=True,
    dependence="martingale",
    guarantee_ref=f"{_OJ}, Theorem 1",
    stopping_times=True,
    translation_equivariant=True,
    cost_tier="T3",
    notes=(
        "max_t [G_t - R_t] against log(1/alpha), read at n. The statistic lower-bounds the universal-portfolio "
        "log wealth, so the set contains ryu-bhatt-ci; on binary data, with the exact maximizer b* = S_t/t, the "
        "two coincide. On other data b* is the best of 256 Chebyshev nodes (as in the audited transcription), "
        "which lowers G_t and widens the set; the tests check that the statistic stays below the mixture."
    ),
)
@_bounded
def orabona_jun_ci(x, alpha, ctx):
    """Orabona and Jun's interval; see :func:`orabona_jun_statistic`."""
    return hull_interval(orabona_jun_statistic, x, math.log(1.0 / alpha), grid=33, width=256)
