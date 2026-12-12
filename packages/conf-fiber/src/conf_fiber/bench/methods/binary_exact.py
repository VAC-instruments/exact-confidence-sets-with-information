"""Exact intervals for a proportion, and the exact coverage of any interval that reads only the count.

On binary data many intervals depend on the sample only through its count of
ones. Their coverage and expected width are then sums over the ``n + 1``
binomial outcomes, so they can be computed exactly at any proportion rather
than estimated by simulation. Coverage of a binary interval oscillates in the
proportion, so a few Monte Carlo points can rank such methods by luck; the
exact computation on a fine grid cannot. :func:`count_intervals` reads a
registered method's interval at every count, :func:`exact_coverage` sums over the
binomial outcomes at given proportions, and :func:`exact_binary_measurements`
reports the minimum coverage, the average coverage and the expected width over a
grid of proportions.

Registered methods:

* ``blaker``: Blaker's (2000) interval, the inversion of the test whose p-value
  is his acceptability function. Its coverage is at least ``1 - alpha`` at every
  ``n`` and ``p``, and it lies inside Clopper-Pearson's interval.
* ``sterne``: Sterne's (1954) interval, the inversion of the two-sided test that
  orders counts by their probability. A variant of ``binom-test-inversion``,
  statsmodels' implementation of the same test inversion.
* ``chernoff-kl``: the relative-entropy Chernoff interval
  ``{m : n kl(mean, m) <= log(2/alpha)}`` of Hoeffding's (1963) Theorem 1, on any
  bounded data, rescaled to the support.
* ``clopper-pearson-scipy``, ``wilson-scipy``: SciPy's implementations, variants
  of the statsmodels methods of the same construction.
* ``wilson-astropy``, ``jeffreys-astropy``, ``wald-binomial-astropy``: astropy's
  implementations, variants likewise.
* ``bayes-uniform``: the equal-tailed posterior interval under a uniform prior,
  through astropy. A control with no coverage guarantee.

Blaker's and Sterne's sets are computed without a grid. For an observed count
``k`` and a candidate proportion ``p`` below ``k / n``, each test's p-value is
``P(X <= a) + P(X >= k)``, where the boundary ``a`` of the opposite tail is a
nondecreasing step function of ``p``. Between two steps the p-value is a sum of
two binomial tails, which is monotone in ``p`` or decreases and then increases.
Each endpoint is therefore a step of ``a`` or a single crossing found by
bisection, and the steps are known in closed form for Sterne's ordering and as
unique roots for Blaker's. Where an acceptance set is not an interval, the hull
is reported: it contains the set, so coverage stays at least ``1 - alpha``.
:func:`nonconvex_counts` names those counts. Every endpoint found numerically
is rounded outward by ``1e-10`` on the logit scale.

The two exact orderings are ported from a transcription that inverted the same
acceptance rules on a 4,001-point grid with 45 bisection steps per endpoint, and
that checked itself against Blaker (2000), Theorem 1 (the interval lies inside
Clopper-Pearson's) and against the Clopper-Pearson closed form. The exact
computation here reproduces its tables to within the outward rounding.

statsmodels' ``binom_test`` inversion finds one root-finder crossing per side.
Where Sterne's acceptance set is not an interval it can therefore return a
sub-interval of the hull. At ``n = 50`` and ``alpha = 0.05``, count 0, it returns
``[0, 0.0671]`` against the hull ``[0, 0.0750]``, and its exact coverage falls to
0.948 near ``p = 0.075``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.special import expit, gammaln, logit
from scipy.stats import beta as beta_dist
from scipy.stats import binom, binomtest

from ..laws import bernoulli_law
from ..registry import Context, Method, get_method, register

__all__ = [
    "EDGE",
    "GRID_POINTS",
    "blaker_intervals",
    "count_intervals",
    "exact_binary_measurements",
    "exact_coverage",
    "exact_pvalue",
    "kl_ball",
    "nonconvex_counts",
    "sterne_intervals",
]

#: Default number of points of the proportion grid, endpoints included; the
#: grid used is ``linspace(0, 1, GRID_POINTS)`` without its two endpoints.
GRID_POINTS = 2001

#: Coverage minima are taken over ``[EDGE, 1 - EDGE]``.
EDGE = 1e-9

_ROUND = 1e-10  # outward rounding of numerical endpoints, on the logit scale
_STEPS = 64  # bisection steps
_XMIN, _XMAX = -800.0, 800.0  # logit range; expit underflows to 0 and rounds to 1 beyond it
_TIE = 1e-12  # relative tolerance for ties in the enumeration of exact_pvalue
_ORDERINGS = ("sterne", "blaker")
_COUNT_NEEDS = frozenset({"bounds", "proxy", "horizon"})
_CHUNK = 2_000_000  # entries per block when a computation builds a (points, n + 1) array


# ── shared pieces ───────────────────────────────────────────────────────────
def _check_n_alpha(n: int, alpha: float) -> tuple[int, float]:
    if int(n) != n or n < 1:
        msg = f"n must be a positive integer; got {n!r}."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    return int(n), float(alpha)


def _check_ordering(ordering: str) -> str:
    if ordering not in _ORDERINGS:
        msg = f"ordering must be one of {_ORDERINGS}; got {ordering!r}."
        raise ValueError(msg)
    return ordering


def _counts(x: np.ndarray) -> tuple[np.ndarray, int]:
    if not np.all((x == 0.0) | (x == 1.0)):
        msg = "this interval takes binary data: every observation must be 0 or 1."
        raise ValueError(msg)
    return np.rint(x.sum(axis=1)).astype(np.int64), x.shape[1]


def _lchoose(n: int, k) -> np.ndarray:
    k = np.asarray(k, dtype=np.float64)
    return gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)


def _two_tails(a, k, n: int, x) -> np.ndarray:
    # P(X <= a) + P(X >= k) at p = expit(x); a = -1 means an empty lower tail
    p = expit(x)
    a = np.asarray(a)
    low = np.where(a >= 0, binom.cdf(np.maximum(a, 0), n, p), 0.0)
    return low + binom.sf(np.asarray(k) - 1, n, p)


def _bisect_decreasing(g: Callable[[np.ndarray], np.ndarray], xl, xr) -> tuple[np.ndarray, np.ndarray]:
    # g decreasing with g(xl) > 0 >= g(xr); the root stays inside [xl, xr]
    xl = np.array(xl, dtype=np.float64)
    xr = np.array(xr, dtype=np.float64)
    for _ in range(_STEPS):
        mid = 0.5 * (xl + xr)
        right = g(mid) > 0.0
        xl = np.where(right, mid, xl)
        xr = np.where(right, xr, mid)
    return xl, xr


def _ragged(lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # for groups of the given lengths: the group of each flat entry and its position in the group
    group = np.repeat(np.arange(lengths.size), lengths)
    start = np.repeat(np.cumsum(lengths) - lengths, lengths)
    return group, np.arange(group.size) - start


def _max_low_tail(k: np.ndarray, n: int, x: np.ndarray) -> np.ndarray:
    # max{a <= k - 1 : P(X <= a) <= P(X >= k)} at p = expit(x), or -1; a binary search over a, since
    # P(X <= a) increases in a
    p = expit(x)
    q = binom.sf(k - 1, n, p)
    lo = np.full(k.shape, -1, dtype=np.int64)  # qualifies: the empty tail
    hi = np.asarray(k, dtype=np.int64).copy()  # excluded
    while np.any(hi - lo > 1):
        open_ = hi - lo > 1
        mid = (lo + hi) // 2
        ok = binom.cdf(np.maximum(mid, 0), n, p) <= q
        lo = np.where(open_ & ok, mid, lo)
        hi = np.where(open_ & ~ok, mid, hi)
    return lo


# ── the exact orderings ─────────────────────────────────────────────────────
def _regions(n: int, alpha: float, ordering: str):
    # Pieces of (0, k/n) on which the opposite-tail boundary a is constant, for every count k >= 1.
    # Returns, per piece: the count k, the boundary a, its left end (to evaluate at, inside the piece),
    # its left end (to report, outer side), and its right end; all ends on the logit scale.
    k_all = np.arange(1, n + 1)
    x_mode = np.where(k_all == n, _XMAX, np.log(k_all / np.maximum(n - k_all, 1)))
    if ordering == "sterne":
        # P(X = a) <= P(X = k) iff logit(p) >= (log C(n, a) - log C(n, k)) / (k - a), a < k
        group, a = _ragged(k_all + 1)
        a = a - 1
        k = k_all[group]
        safe_a = np.maximum(a, 0)
        left = np.where(a >= 0, (_lchoose(n, safe_a) - _lchoose(n, k)) / np.maximum(k - a, 1), _XMIN)
        left = np.maximum(left, _XMIN)
        right = np.empty_like(left)
        right[:-1] = left[1:]
        right[np.cumsum(k_all + 1) - 1] = x_mode
        return k, a, left, left, right
    # Blaker: P(X <= a) <= P(X >= k) defines a; the set lies inside Clopper-Pearson's interval, and the
    # piece structure holds while P(X >= k) <= P(X <= k), so the scan runs from Clopper-Pearson's lower
    # endpoint to that switch point (or to k/n, whichever comes first).
    x0 = np.maximum(logit(beta_dist.ppf(alpha / 2.0, k_all, n - k_all + 1)), _XMIN)

    def switch(x):
        p = expit(x)
        return binom.cdf(k_all, n, p) - binom.sf(k_all - 1, n, p)

    x_switch, _ = _bisect_decreasing(switch, np.full(n, _XMIN), np.full(n, _XMAX))
    x1 = np.maximum(np.minimum(x_switch, x_mode), x0)
    a0 = _max_low_tail(k_all, n, x0)
    a1 = _max_low_tail(k_all, n, x1)
    steps = a1 - a0
    group, j = _ragged(steps)
    step_k = k_all[group]
    step_a = a0[group] + 1 + j

    def crossing(x):
        p = expit(x)
        return binom.cdf(step_a, n, p) - binom.sf(step_k - 1, n, p)

    bl, br = _bisect_decreasing(crossing, x0[group], x1[group])
    # pieces per count: a0 on [x0, b_(a0+1)), a on [b_a, b_(a+1)), a1 on [b_a1, x1]
    pieces = steps + 1
    group, j = _ragged(pieces)
    k = k_all[group]
    a = a0[group] + j
    first = np.repeat(np.cumsum(steps) - steps, pieces)
    if step_a.size:
        prev = np.clip(first + j - 1, 0, step_a.size - 1)
        nxt = np.clip(first + j, 0, step_a.size - 1)
        left_eval = np.where(j == 0, x0[group], br[prev])
        left_report = np.where(j == 0, x0[group], bl[prev])
        right = np.where(j == pieces[group] - 1, x1[group], bl[nxt])
    else:
        left_eval = left_report = x0[group]
        right = x1[group]
    return k, a, left_eval, left_report, right


def _lower_scan(n: int, alpha: float, ordering: str) -> tuple[np.ndarray, np.ndarray]:
    k, a, left, left_report, right = _regions(n, alpha, ordering)
    v_left = _two_tails(a, k, n, left)
    v_right = _two_tails(a, k, n, right)
    accepted = (v_left > alpha) | (v_right > alpha)
    first = np.full(n, -1, dtype=np.int64)
    hits = np.flatnonzero(accepted)
    counts, pos = np.unique(k[hits] - 1, return_index=True)
    first[counts] = hits[pos]
    if np.any(first < 0):  # a piece ending at k/n always accepts when alpha < 1/2
        msg = (
            f"no accepted proportion below k/n for counts {(np.flatnonzero(first < 0) + 1).tolist()} at "
            f"n={n}, alpha={alpha}; the exact {ordering} interval is computed for alpha < 1/2."
        )
        raise ValueError(msg)
    at_left = v_left[first] > alpha
    x_lower = left_report[first].copy()
    need = ~at_left
    if np.any(need):
        idx = first[need]
        aa, kk = a[idx], k[idx]
        xl, xr = left[idx].copy(), right[idx].copy()
        for _ in range(_STEPS):  # one up-crossing on the increasing part of the piece
            mid = 0.5 * (xl + xr)
            acc = _two_tails(aa, kk, n, mid) > alpha
            xr = np.where(acc, mid, xr)
            xl = np.where(acc, xl, mid)
        x_lower[need] = xl  # the rejecting side of the final bracket
    lower = np.zeros(n + 1)
    lower[1:] = expit(x_lower - _ROUND)
    # A gap: a rejected proportion between the lower endpoint and k/n. A piece's p-value decreases
    # and then increases, so its minimum is at an end or at the stationary point, where
    # P_{n-1}(X = k - 1) = P_{n-1}(X = a).
    interior = (a >= 0) & (a < k - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_stat = (_lchoose(n - 1, np.maximum(a, 0)) - _lchoose(n - 1, np.maximum(k - 1, 0))) / np.maximum(
            k - 1 - a, 1
        )
    inside = interior & (x_stat > left) & (x_stat < right)
    v_stat = np.where(inside, _two_tails(a, k, n, np.where(inside, x_stat, 0.0)), np.inf)
    v_min = np.minimum(np.minimum(v_left, v_right), v_stat)
    piece = np.arange(k.size)
    own = first[k - 1]
    dips = ((piece > own) | ((piece == own) & at_left[k - 1])) & (v_min <= alpha)
    gap = np.zeros(n + 1, dtype=bool)
    gap[1:] = np.bincount(k[dips] - 1, minlength=n) > 0
    return lower, gap


@lru_cache(maxsize=256)
def _hull_table(n: int, alpha: float, ordering: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lower, gap = _lower_scan(n, alpha, ordering)
    upper = 1.0 - lower[::-1]  # both orderings are symmetric under (k, p) -> (n - k, 1 - p)
    nonconvex = gap | gap[::-1]
    for arr in (lower, upper, nonconvex):
        arr.flags.writeable = False
    return lower, upper, nonconvex


def blaker_intervals(n: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Blaker's interval at every count ``k = 0, ..., n``.

    ``p`` is accepted at count ``k`` when Blaker's acceptability function
    ``P_p(min(F(X), G(X)) <= min(F(k), G(k)))`` exceeds ``alpha``, where ``F`` and
    ``G`` are the lower and upper binomial tails ``P(X <= .)`` and ``P(X >= .)``.
    The interval is the hull of the accepted proportions, computed exactly.

    Parameters
    ----------
    n : int
        Number of observations, ``n >= 1``.
    alpha : float
        Level, ``0 < alpha < 1/2``.

    Returns
    -------
    lower, upper : ndarray, shape (n + 1,)
        Read-only; entry ``k`` is the interval at count ``k``.

    Examples
    --------
    >>> lo, hi = blaker_intervals(10, 0.05)
    >>> round(float(lo[3]), 4), round(float(hi[3]), 4)
    (0.0873, 0.6194)
    """
    n, alpha = _check_n_alpha(n, alpha)
    lower, upper, _ = _hull_table(n, alpha, "blaker")
    return lower, upper


def sterne_intervals(n: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Sterne's interval at every count ``k = 0, ..., n``.

    ``p`` is accepted at count ``k`` when the total probability of the counts no
    more probable than ``k`` under ``Binomial(n, p)`` exceeds ``alpha``: the
    two-sided minimum-likelihood test. The interval is the hull of the accepted
    proportions, computed exactly.

    Parameters
    ----------
    n : int
        Number of observations, ``n >= 1``.
    alpha : float
        Level, ``0 < alpha < 1``.

    Returns
    -------
    lower, upper : ndarray, shape (n + 1,)
        Read-only; entry ``k`` is the interval at count ``k``.

    Examples
    --------
    >>> lo, hi = sterne_intervals(50, 0.05)
    >>> round(float(hi[0]), 4)          # the hull; the set is [0, 0.0671] and [0.0729, 0.0750]
    0.075
    """
    n, alpha = _check_n_alpha(n, alpha)
    lower, upper, _ = _hull_table(n, alpha, "sterne")
    return lower, upper


def nonconvex_counts(n: int, alpha: float, ordering: str = "sterne") -> np.ndarray:
    """The counts whose acceptance set is not an interval, for which the hull is reported.

    Parameters
    ----------
    n : int
        Number of observations, ``n >= 1``.
    alpha : float
        Level.
    ordering : {"sterne", "blaker"}

    Returns
    -------
    ndarray of int
        The counts, in increasing order.

    Examples
    --------
    >>> nonconvex_counts(100, 0.05, "sterne").tolist()
    [2, 8, 92, 98]
    """
    n, alpha = _check_n_alpha(n, alpha)
    return np.flatnonzero(_hull_table(n, alpha, _check_ordering(ordering))[2])


def exact_pvalue(count, n: int, p, ordering: str = "sterne") -> np.ndarray:
    """The p-value of an observed count under ``Binomial(n, p)``, by enumeration of every count.

    For ``"sterne"`` it is the probability of the counts no more probable than
    the observed one (the two-sided p-value of SciPy's ``binomtest``). For
    ``"blaker"`` it is Blaker's acceptability function. Counts tied with the
    observed one, to a relative ``1e-12`` on the log scale, are included. Blaker's
    and Sterne's sets are the proportions at which this exceeds ``alpha``, and the
    intervals of this module are their hulls; this function checks that rule
    directly.

    Parameters
    ----------
    count : array_like of int
        Observed counts in ``0, ..., n``, broadcast against ``p``.
    n : int
        Number of observations.
    p : array_like
        Candidate proportions in ``[0, 1]``.
    ordering : {"sterne", "blaker"}

    Returns
    -------
    ndarray
        The p-values, in the broadcast shape of ``count`` and ``p``.

    Examples
    --------
    >>> round(float(exact_pvalue(0, 50, 0.074, "sterne")), 6)
    0.050894
    """
    n = _check_n_alpha(n, 0.5)[0]
    _check_ordering(ordering)
    count, p = np.broadcast_arrays(np.asarray(count), np.asarray(p, dtype=np.float64))
    c = count.ravel().astype(np.int64)
    q = p.ravel()
    if np.any((c < 0) | (c > n)):
        msg = f"counts must lie in 0..{n}."
        raise ValueError(msg)
    s = np.arange(n + 1)
    out = np.empty(c.size)
    step = max(1, _CHUNK // (n + 1))
    for i in range(0, c.size, step):
        qi = q[i : i + step, None]
        log_pmf = binom.logpmf(s, n, qi)
        if ordering == "sterne":
            score = log_pmf
        else:
            score = np.minimum(binom.logcdf(s, n, qi), binom.logsf(s - 1, n, qi))
        own = np.take_along_axis(score, c[i : i + step, None], axis=1)
        tol = _TIE * np.maximum(1.0, np.abs(np.where(np.isfinite(own), own, 0.0)))
        out[i : i + step] = np.minimum(1.0, np.sum(np.exp(log_pmf) * (score <= own + tol), axis=1))
    return out.reshape(count.shape)


# ── the relative-entropy Chernoff interval ──────────────────────────────────
def _kl(p, q) -> np.ndarray:
    # log1p of the ratios keeps the precision near q = p, where the two terms nearly cancel
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0.0, p * np.log1p((p - q) / q), 0.0)
        b = np.where(p < 1.0, (1.0 - p) * np.log1p((q - p) / (1.0 - q)), 0.0)
    return a + b


def kl_ball(mean, radius) -> tuple[np.ndarray, np.ndarray]:
    """Endpoints of ``{m in [0, 1] : kl(mean, m) <= radius}``, the binary relative-entropy ball.

    ``kl(u, m) = u log(u/m) + (1 - u) log((1 - u)/(1 - m))``, in nats. Each
    endpoint is found by bisection and reported on its excluded side, rounded
    outward by ``1e-10`` on the logit scale.

    Parameters
    ----------
    mean : array_like
        Centers in ``[0, 1]`` (values outside are clipped).
    radius : float or array_like
        Nonnegative radius, broadcast against ``mean``.

    Returns
    -------
    lower, upper : ndarray
        In the broadcast shape of ``mean`` and ``radius``.

    Examples
    --------
    >>> lo, hi = kl_ball(0.0, 0.1)
    >>> float(lo), round(float(hi), 6)          # 1 - exp(-0.1)
    (0.0, 0.095163)
    """
    u, r = np.broadcast_arrays(
        np.clip(np.asarray(mean, dtype=np.float64), 0.0, 1.0), np.asarray(radius, dtype=np.float64)
    )
    if np.any(r < 0.0) or np.any(np.isnan(r)):
        msg = "radius must be nonnegative."
        raise ValueError(msg)
    shape = u.shape
    u, r = u.ravel(), r.ravel()

    def side(out, inn):
        # bisection between an excluded end and the center, which is included; returns the excluded side
        for _ in range(_STEPS):
            mid = 0.5 * (out + inn)
            ok = _kl(u, mid) <= r
            inn = np.where(ok, mid, inn)
            out = np.where(ok, out, mid)
        return out

    zero, one = np.zeros_like(u), np.ones_like(u)
    lower = np.where(_kl(u, zero) > r, side(zero, u), 0.0)  # m = 0 is in the ball only when u = 0
    upper = np.where(_kl(u, one) > r, side(one, u), 1.0)
    with np.errstate(divide="ignore"):
        lower = np.where(lower > 0.0, expit(logit(lower) - _ROUND), 0.0)
        upper = np.where(upper < 1.0, expit(logit(upper) + _ROUND), 1.0)
    return lower.reshape(shape), upper.reshape(shape)


# ── exact coverage of a count-based interval ────────────────────────────────
def _as_method(method: str | Method) -> Method:
    return get_method(method) if isinstance(method, str) else method


def count_intervals(
    method: str | Method, n: int, alpha: float, ctx: Context | None = None, *, check_order: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """The interval a registered method reports at every count ``k = 0, ..., n`` of binary data.

    The method is called on ``n + 1`` samples, one per count. With
    ``check_order`` it is called again with the ones in two other orders, and a
    method whose answer changes with the order is refused: it does not depend on
    the count alone. Two orders are a check, not a proof.

    Parameters
    ----------
    method : str or Method
        A fixed-n interval that runs on binary data, is not randomized, and reads
        no side information that depends on the true proportion (only
        ``bounds``, ``proxy`` or ``horizon``).
    n : int
        Number of observations.
    alpha : float
        Level.
    ctx : Context, optional
        Default: ``Context(bounds=(0, 1), proxy=0.5)``, what the support certifies.
    check_order : bool
        Call the method on two more orders of the same counts (default True).
        Skip it only for a method that reads nothing but the count.

    Returns
    -------
    lower, upper : ndarray, shape (n + 1,)

    Raises
    ------
    ValueError
        When the method cannot be enumerated over counts, or returns NaN.
    """
    m = _as_method(method)
    n, alpha = _check_n_alpha(n, alpha)
    problems = []
    if m.kind != "interval":
        problems.append(f"it is a {m.kind}, not a fixed-n interval")
    if m.randomized:
        problems.append("it is randomized, so a count does not determine one interval")
    unmet = [a for a in m.assumes if a not in bernoulli_law(0.5).satisfies]
    if unmet:
        problems.append(f"binary data do not satisfy {unmet}")
    reads = [f for f in m.needs if f not in _COUNT_NEEDS]
    if reads:
        problems.append(f"it reads {reads}, which depend on the true proportion")
    if problems:
        msg = f"cannot enumerate {m.name!r} over counts: " + "; ".join(problems) + "."
        raise ValueError(msg)
    ctx = ctx if ctx is not None else Context(bounds=(0.0, 1.0), proxy=0.5)
    x = (np.arange(n)[None, :] < np.arange(n + 1)[:, None]).astype(np.float64)  # the ones first
    lower, upper = m.interval(x, alpha, ctx)
    order = np.random.default_rng(n).permutation(n)
    for other in (x[:, ::-1], x[:, order]) if check_order else ():
        lo2, hi2 = m.interval(other, alpha, ctx)
        if not (
            np.allclose(lo2, lower, rtol=0.0, atol=1e-12, equal_nan=True)
            and np.allclose(hi2, upper, rtol=0.0, atol=1e-12, equal_nan=True)
        ):
            msg = f"{m.name!r} depends on the order of the observations, not on their count alone."
            raise ValueError(msg)
    if np.isnan(lower).any() or np.isnan(upper).any():
        bad = np.flatnonzero(np.isnan(lower) | np.isnan(upper)).tolist()
        msg = f"{m.name!r} returns NaN at counts {bad}."
        raise ValueError(msg)
    return lower, upper


def exact_coverage(lower, upper, p) -> tuple[np.ndarray, np.ndarray]:
    """Exact coverage and expected width of intervals indexed by the count, at each proportion.

    ``coverage(p) = sum_k P(X = k) 1{lower[k] <= p <= upper[k]}`` and
    ``expected_width(p) = sum_k P(X = k) (upper[k] - lower[k])`` under
    ``X ~ Binomial(n, p)``, with ``n = len(lower) - 1``. An empty interval
    (``upper < lower``) covers nothing and has width zero, as in the Monte Carlo
    measurements.

    Parameters
    ----------
    lower, upper : array_like, shape (n + 1,)
        The interval at each count, for example from :func:`count_intervals`.
    p : array_like
        Proportions in ``[0, 1]``.

    Returns
    -------
    coverage, expected_width : ndarray
        One value per proportion, in the shape of ``p``.

    Examples
    --------
    >>> import numpy as np
    >>> cov, width = exact_coverage([0.0, 0.5], [0.5, 1.0], [0.25, 0.5])
    >>> np.round(cov, 12).tolist(), np.round(width, 12).tolist()
    ([0.75, 1.0], [0.5, 0.5])
    """
    lower = np.asarray(lower, dtype=np.float64).ravel()
    upper = np.asarray(upper, dtype=np.float64).ravel()
    if lower.shape != upper.shape or lower.size < 2:
        msg = "lower and upper must have the same length n + 1, with n >= 1."
        raise ValueError(msg)
    n = lower.size - 1
    p = np.asarray(p, dtype=np.float64)
    q = p.ravel()
    width = np.where(upper >= lower, upper - lower, 0.0)
    s = np.arange(n + 1)
    coverage = np.empty(q.size)
    expected = np.empty(q.size)
    step = max(1, _CHUNK // (n + 1))
    for i in range(0, q.size, step):
        qi = q[i : i + step, None]
        pmf = binom.pmf(s, n, qi)
        coverage[i : i + step] = np.sum(pmf * ((lower <= qi) & (qi <= upper)), axis=1)
        expected[i : i + step] = np.sum(pmf * width, axis=1)  # not matmul, which can warn spuriously
    return coverage.reshape(p.shape), expected.reshape(p.shape)


def exact_binary_measurements(
    method: str | Method,
    n: int,
    alpha: float,
    *,
    points: int = GRID_POINTS,
    p=None,
    ctx: Context | None = None,
    curves: bool = False,
    check_order: bool = True,
) -> dict[str, Any]:
    """Exact coverage and expected width of a count-based interval over a proportion grid.

    Coverage jumps where the proportion crosses an endpoint. The minimum is
    taken over the grid, over the one-sided limits at every endpoint, and at
    ``EDGE`` and ``1 - EDGE`` (``EDGE = 1e-9``), so an endpoint that misses 0 or 1
    by a rounding error does not register as a failure. When both endpoint
    sequences are nondecreasing in the count, the covered counts form a
    contiguous run, so between two jumps coverage is a difference of two binomial
    distribution functions, which rises and then falls in ``p``. The minimum over
    these points is then the exact infimum over ``[EDGE, 1 - EDGE]``, and
    ``min_coverage_exact`` is True.

    Parameters
    ----------
    method : str or Method
        See :func:`count_intervals`.
    n : int
        Number of observations.
    alpha : float
        Level.
    points : int
        Size of the default grid, ``linspace(0, 1, points)`` without its two
        endpoints (default 2001, so 1999 interior proportions).
    p : array_like, optional
        Proportions to use instead of the default grid.
    ctx : Context, optional
        See :func:`count_intervals`.
    curves : bool
        Also return the grid, the coverage and expected-width curves, and the
        interval at each count.
    check_order : bool
        See :func:`count_intervals`.

    Returns
    -------
    dict
        ``method``, ``n``, ``alpha``, ``points`` (grid size), ``min_coverage``,
        ``argmin_p``, ``min_coverage_exact``, ``mean_coverage`` (the average over
        the grid), ``frac_below_nominal`` (the fraction of grid proportions where
        coverage is below ``1 - alpha``), ``mean_expected_width``,
        ``max_expected_width``; with ``curves``, also ``p``, ``coverage``,
        ``expected_width``, ``lower`` and ``upper``.
    """
    m = _as_method(method)
    lower, upper = count_intervals(m, n, alpha, ctx, check_order=check_order)
    grid = np.linspace(0.0, 1.0, int(points))[1:-1] if p is None else np.asarray(p, dtype=np.float64).ravel()
    if grid.size == 0 or np.any((grid < 0.0) | (grid > 1.0)):
        msg = "the proportion grid must be nonempty and inside [0, 1]."
        raise ValueError(msg)
    coverage, expected = exact_coverage(lower, upper, grid)
    limits = np.concatenate((np.nextafter(lower, -np.inf), np.nextafter(upper, np.inf), [EDGE, 1.0 - EDGE]))
    limits = limits[(limits >= EDGE) & (limits <= 1.0 - EDGE)]
    cov_limits, _ = exact_coverage(lower, upper, limits)
    candidates = np.concatenate((coverage, cov_limits))
    where = np.concatenate((grid, limits))
    i = int(np.argmin(candidates))
    out: dict[str, Any] = {
        "method": m.name,
        "n": int(n),
        "alpha": float(alpha),
        "points": int(grid.size),
        "min_coverage": float(candidates[i]),
        "argmin_p": float(where[i]),
        "min_coverage_exact": bool(np.all(np.diff(lower) >= 0.0) and np.all(np.diff(upper) >= 0.0)),
        "mean_coverage": float(coverage.mean()),
        "frac_below_nominal": float(np.mean(coverage < 1.0 - alpha - 1e-12)),
        "mean_expected_width": float(expected.mean()),
        "max_expected_width": float(expected.max()),
    }
    if curves:
        out.update(p=grid, coverage=coverage, expected_width=expected, lower=lower, upper=upper)
    return out


# ── registrations ───────────────────────────────────────────────────────────
_COUNT_BASED = {"depends_on_count": True}
_HULL_NOTES = (
    " Computed exactly, without a grid: below k/n the p-value is P(X <= a) + P(X >= k) with a "
    "nondecreasing step function a of p, so each endpoint is a step of a or one bisected crossing. Where "
    "the acceptance set is not an interval the hull is reported (nonconvex_counts names those counts), "
    "which keeps coverage at least 1 - alpha. Endpoints are rounded outward by 1e-10 on the logit scale. "
    "One table per (n, alpha), cached. Ported from a transcription that inverted the same rule on a "
    "4,001-point grid with 45 bisection steps; the exact tables reproduce its expected widths to 5e-11."
)


@register(
    "blaker",
    kind="interval",
    guarantee="conservative",
    assumes=("binary",),
    reference="Blaker (2000), Can. J. Statist. 28:783-798",
    implementation=(
        "transcribed: Blaker (2000), the acceptability function; the hull of the set where it exceeds alpha"
    ),
    label="Blaker",
    vectorized=True,
    guarantee_ref="Blaker (2000): inversion of a level-alpha test; Theorem 1, the interval lies inside "
    "Clopper-Pearson's",
    notes=(
        "p is accepted at count k when P_p(min(F(X), G(X)) <= min(F(k), G(k))) > alpha, with F and G the "
        "lower and upper binomial tails; a count tied with k counts toward the p-value."
        + _HULL_NOTES
        + " The set is rarely not an interval (n = 40, alpha = 0.01: counts 1 and 39)."
    ),
    extra=_COUNT_BASED,
)
def blaker(x, alpha, ctx):
    """Blaker's interval; see :func:`blaker_intervals`."""
    k, n = _counts(x)
    lower, upper = blaker_intervals(n, alpha)
    return lower[k], upper[k]


@register(
    "sterne",
    kind="interval",
    guarantee="conservative",
    assumes=("binary",),
    reference="Sterne (1954), Biometrika 41:275-278",
    implementation=(
        "transcribed: Sterne (1954), the acceptance region of the most probable counts (the two-sided "
        "minimum-likelihood test); the hull of the accepted proportions"
    ),
    label="Sterne (exact hull)",
    vectorized=True,
    guarantee_ref="Sterne (1954): inversion of a level-alpha test; the hull contains the set",
    variant_of="binom-test-inversion",
    variant="replication",
    notes=(
        "p is accepted at count k when the probability of the counts no more probable than k exceeds alpha "
        "(SciPy's binomtest two-sided p-value). The steps of the opposite tail are in closed form: "
        "P(X = a) <= P(X = k) iff logit(p) >= (log C(n, a) - log C(n, k))/(k - a)."
        + _HULL_NOTES
        + " The set is often not an interval (n = 20, alpha = 0.1: counts 0, 1, 19 and 20; n = 100, "
        "alpha = 0.05: counts 2, 8, 92 and 98). statsmodels' binom_test inversion, registered as "
        "binom-test-inversion, finds one root-finder crossing per side, so at such counts it can return a "
        "sub-interval of the hull: at n = 50, alpha = 0.05, count 0, it gives [0, 0.0671] against the hull "
        "[0, 0.0750], and its exact coverage falls to 0.948 near p = 0.075. Elsewhere the two agree to 1e-6."
    ),
    extra=_COUNT_BASED,
)
def sterne(x, alpha, ctx):
    """Sterne's interval; see :func:`sterne_intervals`."""
    k, n = _counts(x)
    lower, upper = sterne_intervals(n, alpha)
    return lower[k], upper[k]


@register(
    "chernoff-kl",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=(
        "Chernoff (1952), Ann. Math. Statist. 23:493-507; Hoeffding (1963), J. Amer. Statist. Assoc. "
        "58:13-30, Theorem 1"
    ),
    implementation=(
        "transcribed: Hoeffding (1963), Theorem 1 (the relative-entropy bound), each side at alpha/2: "
        "{m : n kl(mean, m) <= log(2/alpha)} on the data rescaled to [0, 1]; endpoints by bisection"
    ),
    label="Chernoff, relative entropy",
    vectorized=True,
    guarantee_ref="Hoeffding (1963), Theorem 1, for independent observations in [0, 1], applied to each "
    "side at alpha/2",
    dependence="independent",
    translation_equivariant=True,
    notes=(
        "The data are rescaled to [0, 1] by the known support [a, b]; the interval is mapped back. On "
        "binary data it is the relative-entropy Chernoff bound for a Bernoulli mean. alpha/2 per side, as "
        "written in the transcription it is ported from. That transcription took the first and last accepted "
        "points of a 4,001-point grid, so its interval could be up to one grid step (2.5e-4) narrower on "
        "each side; here each endpoint is bisected to its excluded side and rounded outward by 1e-10 on the "
        "logit scale. Contained in Hoeffding's interval, since kl(u, m) >= 2 (u - m)^2."
    ),
    extra=_COUNT_BASED,
)
def chernoff_kl(x, alpha, ctx):
    """The relative-entropy Chernoff interval; see :func:`kl_ball`."""
    a, b = ctx.bounds
    if not b > a:
        msg = f"chernoff-kl needs a support [a, b] with b > a; got {ctx.bounds}."
        raise ValueError(msg)
    n = x.shape[1]
    centre, inv = np.unique(np.clip((x.mean(axis=1) - a) / (b - a), 0.0, 1.0), return_inverse=True)
    lo, hi = kl_ball(centre, math.log(2.0 / alpha) / n)
    return a + (b - a) * lo[inv.ravel()], a + (b - a) * hi[inv.ravel()]


def _scipy_binomtest(method: str):
    def fn(x, alpha, ctx):
        k, n = _counts(x)
        uniq, inv = np.unique(k, return_inverse=True)
        level = 1.0 - alpha
        cis = [binomtest(int(c), n).proportion_ci(confidence_level=level, method=method) for c in uniq]
        lo = np.array([c.low for c in cis], dtype=np.float64)
        hi = np.array([c.high for c in cis], dtype=np.float64)
        return lo[inv.ravel()], hi[inv.ravel()]

    fn.__name__ = f"scipy_{method}"
    fn.__doc__ = f"SciPy's binomtest(k, n).proportion_ci(method={method!r})."
    return fn


def _astropy(interval: str):
    def fn(x, alpha, ctx):
        from astropy.stats import binom_conf_interval

        k, n = _counts(x)
        uniq, inv = np.unique(k, return_inverse=True)
        lo, hi = binom_conf_interval(uniq, n, confidence_level=1.0 - alpha, interval=interval)
        lo = np.clip(np.asarray(lo, dtype=np.float64), 0.0, 1.0)
        hi = np.clip(np.asarray(hi, dtype=np.float64), 0.0, 1.0)
        return lo[inv.ravel()], hi[inv.ravel()]

    fn.__name__ = f"astropy_{interval}"
    fn.__doc__ = f"astropy's binom_conf_interval(interval={interval!r}), clipped to [0, 1]."
    return fn


_BCD = "Brown, Cai and DasGupta (2001), Statist. Sci. 16:101-133"
_WILSON = "Wilson (1927), J. Amer. Statist. Assoc. 22:209-212"

# Each published variant: (backend, option, guarantee, reference, label, variant_of, notes).
_PUBLISHED = {
    "clopper-pearson-scipy": (
        "scipy",
        "exact",
        "conservative",
        "Clopper and Pearson (1934), Biometrika 26:404-413",
        "Clopper-Pearson (SciPy)",
        "clopper-pearson",
        "SciPy finds each endpoint by root-finding on the binomial tail; statsmodels takes beta quantiles. "
        "The two agree to the root-finder's tolerance (about 1e-12).",
    ),
    "wilson-scipy": (
        "scipy",
        "wilson",
        "asymptotic",
        _WILSON,
        "Wilson score (SciPy)",
        "wilson",
        "Newcombe's (1998) formulas; the lower endpoint is 0 at count 0 and the upper is 1 at count n, where "
        "the Wilson formula gives the same values.",
    ),
    "wilson-astropy": (
        "astropy",
        "wilson",
        "asymptotic",
        _WILSON,
        "Wilson score (astropy)",
        "wilson",
        "Clipped to [0, 1].",
    ),
    "jeffreys-astropy": (
        "astropy",
        "jeffreys",
        "asymptotic",
        _BCD,
        "Jeffreys (astropy)",
        "jeffreys",
        "The equal-tailed Beta(k + 1/2, n - k + 1/2) interval with the lower endpoint set to 0 at count 0 "
        "and the upper to 1 at count n, the modification Brown, Cai and DasGupta (2001) recommend. "
        "statsmodels' 'jeffreys' (registered as jeffreys) omits it, so the two differ at those two counts.",
    ),
    "wald-binomial-astropy": (
        "astropy",
        "wald",
        "asymptotic",
        f"Laplace (1812); see {_BCD}",
        "Wald (binomial, astropy)",
        "wald-binomial",
        "Clipped to [0, 1].",
    ),
    "bayes-uniform": (
        "astropy",
        "flat",
        "none",
        "Bayes (1763) and Laplace (1774): the Beta(k + 1, n - k + 1) posterior under a uniform prior",
        "Bayes, uniform prior (control)",
        None,
        "The equal-tailed posterior interval, with the lower endpoint set to 0 at count 0 and the upper to 1 "
        "at count n, as astropy computes it. A credible interval with no frequentist coverage guarantee: "
        "shown as a control, never ranked.",
    ),
}

for _name, (_backend, _opt, _g, _ref, _label, _of, _notes) in _PUBLISHED.items():
    if _backend == "scipy":
        _impl = f"published: scipy.stats.binomtest(k, n).proportion_ci(method={_opt!r})"
        _fn, _req = _scipy_binomtest(_opt), ()
    else:
        _impl = f"published: astropy.stats.binom_conf_interval(interval={_opt!r})"
        _fn, _req = _astropy(_opt), ("astropy",)
    register(
        _name,
        kind="interval",
        guarantee=_g,
        assumes=("binary",),
        reference=_ref,
        implementation=_impl,
        label=_label,
        vectorized=True,
        requires=_req,
        variant_of=_of,
        notes=_notes,
        extra=_COUNT_BASED,
    )(_fn)
