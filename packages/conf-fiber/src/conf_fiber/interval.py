"""Intervals found without a grid.

:func:`conf_fiber.invert_eprocess` is the general operation and works for any
family. This module is the shortcut for two cases. The Gaussian interval is
in closed form. Each end of a bounded-mean interval is a closed-form
breakpoint, an end of ``[0, 1]``, or the crossing of a monotone function,
placed by bisection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.stats import norm

from .threshold import budget_nats, z_star

__all__ = [
    "interval",
    "bounded_mean_interval",
    "sequential_surcharge",
    "Interval",
]


@dataclass(frozen=True)
class Interval:
    """An interval and the nats that produced it.

    Attributes
    ----------
    lower, upper : float
    center : float
    half_width : float
    alpha : float
    budget_nats : float
        The budget granted at this level, including any surcharge. It is a
        granted threshold. The log-wealth realized by a particular sample is a
        different quantity.
    rule : str
        Which threshold rule produced it.
    guarantee : str
        One line naming what the interval actually promises.
    """

    lower: float
    upper: float
    center: float
    half_width: float
    alpha: float
    budget_nats: float
    rule: str
    guarantee: str

    def __contains__(self, theta: float) -> bool:
        return bool(self.lower <= float(theta) <= self.upper)

    def as_tuple(self) -> tuple[float, float]:
        """``(lower, upper)``, for handing to code that expects a plain pair."""
        return self.lower, self.upper

    def __repr__(self) -> str:  # pragma: no cover - presentation only
        return (
            f"Interval([{self.lower:.6g}, {self.upper:.6g}], alpha={self.alpha:g}, "
            f"rule={self.rule!r}, budget={self.budget_nats:.4f} nats)"
        )


def interval(
    x: np.ndarray,
    alpha: float = 0.05,
    *,
    sigma: float,
    threshold: str = "markov",
) -> Interval:
    r"""The Gaussian interval, in closed form, at either threshold.

    ``threshold='markov'``
        half-width ``sigma * z_* / sqrt(n)``: coverage at least ``1 - alpha``
        at this level and this ``n``, by Markov's inequality. The tilt is
        re-tuned to ``n`` and to ``alpha``, so the intervals at different ``n``
        are sublevel sets of different e-processes, and reading the interval at
        every ``n`` does not keep the level.

    ``threshold='exhausted'``
        half-width ``sigma * z_{alpha/2} / sqrt(n)`` — the Wald interval, with
        coverage **exactly** ``1 - alpha`` at this level and this ``n`` only.

    The ratio between them is :func:`conf_fiber.price_of_anytime_validity`. At a
    design ``n`` it is the width premium of the confidence sequence that fixes
    this tilt in advance, and no better tilt removes the excess over Wald.

    Parameters
    ----------
    x : ndarray, shape (n,)
    alpha : float, optional
    sigma : float
        Known standard deviation. Keyword-only and required: substituting an
        estimate forfeits the guarantee, so the library will not quietly do it
        for you.
    threshold : {'markov', 'exhausted'}, optional

    Returns
    -------
    Interval

    Examples
    --------
    >>> import numpy as np
    >>> x = np.zeros(100)
    >>> a = interval(x, 0.05, sigma=1.0, threshold='markov')
    >>> b = interval(x, 0.05, sigma=1.0, threshold='exhausted')
    >>> round(a.half_width / b.half_width, 6)      # Markov over Wald, at this n
    1.393354
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        msg = "x must contain at least one observation."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    if not sigma > 0.0:
        msg = f"sigma must be positive; got {sigma!r}."
        raise ValueError(msg)

    n = x.size
    center = float(x.mean())
    if threshold == "markov":
        z = z_star(alpha)
        guarantee = (
            "coverage >= 1 - alpha at this level and this n (Markov); the tilt is "
            "re-tuned to n and alpha, so it is not valid under optional stopping"
        )
    elif threshold == "exhausted":
        z = float(norm.isf(alpha / 2.0))
        guarantee = (
            f"coverage exactly 1 - alpha at alpha={alpha:g} and n={n} only; "
            "not valid under optional stopping"
        )
    else:
        msg = (
            f"threshold must be 'markov' or 'exhausted'; got {threshold!r}. "
            "The choice decides what the interval guarantees."
        )
        raise ValueError(msg)

    hw = float(sigma * z / math.sqrt(n))
    return Interval(
        lower=center - hw,
        upper=center + hw,
        center=center,
        half_width=hw,
        alpha=float(alpha),
        budget_nats=budget_nats(alpha),
        rule=threshold,
        guarantee=guarantee,
    )


def sequential_surcharge(v_n: float, v_0: float) -> float:
    r"""``0.5 * log(1 + V_n / V_0)``: the cost of anytime-validity over time.

    The Gaussian-conjugate mixture's exact finite-``n`` overhead, additive on
    the boundary scale in nats. This is the only cost of replacing a one-shot
    tilt optimization by an anytime-valid mixture, and it grows as
    ``O(log n)``.

    It is the same object as the self-normalized linear-bandit radius
    ``0.5 * log(det V_t / det(lambda I))`` at ``d = 1``, ``V_0 = lambda``.

    Parameters
    ----------
    v_n : float
        Accumulated intrinsic time ``sum_t sigma_t^2``. Non-negative.
    v_0 : float
        Gaussian-conjugate prior variance. Positive.

    Returns
    -------
    float
        Nats.

    Examples
    --------
    >>> round(sequential_surcharge(100.0, 1.0), 6)
    2.30756
    """
    if v_n < 0.0:
        msg = f"v_n must be non-negative; got {v_n!r}."
        raise ValueError(msg)
    if not v_0 > 0.0:
        msg = f"v_0 must be positive; got {v_0!r}."
        raise ValueError(msg)
    return 0.5 * math.log1p(v_n / v_0)


def _kl_bernoulli(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Binary relative entropy ``kl(p || q)`` in nats, elementwise, safe at 0/1."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-300, 1.0 - 1e-16)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0.0, p * np.log(p / q), 0.0)
        b = np.where(p < 1.0, (1.0 - p) * np.log((1.0 - p) / (1.0 - q)), 0.0)
    return a + b


def _bisect_monotone(f, lo: float, hi: float, *, decreasing: bool, iters: int = 200) -> float:
    """Find where a monotone ``f`` crosses zero on ``[lo, hi]``, by bisection.

    Returns the endpoint itself when ``f`` does not change sign on the bracket,
    which is the correct kl-ball endpoint when the budget admits the whole side.
    """
    f_lo, f_hi = f(lo), f(hi)
    if f_lo <= 0.0 and f_hi <= 0.0:
        return lo if decreasing else hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if (f(mid) > 0.0) == decreasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# The exact member's hull.
#
# Write theta = logit(m) and c(k) = lgamma(k + 1/2) + lgamma(n - k + 1/2). The lattice log-wealth of count k is
# c(k) - k theta plus terms shared by every count, so its difference from the observed count's is affine in
# theta. lattice.exact_threshold_binary groups values within TIE_TOL, so the observed count s is accepted exactly
# when the counts whose log-wealth is at least lk(s) - TIE_TOL carry probability above alpha under Bin(n, m). A
# probability equal to alpha means rejection. A chain of two such ties would need three lattice values within
# 2 TIE_TOL at one mean. The second difference of c is at least 1 / k + 1 / (n - k) >= 4 / n, so at one mean the
# log-wealths of three counts span at least 2 / n, which exceeds 2 TIE_TOL for n < 10^9; the hull accepts n up to
# _MAX_N = 10^8. A count k < s is one of the counts when theta >= tau(k), and a count k > s when theta <= tau(k),
# with
#
#     tau(k) = (c(k) - c(s) + TIE_TOL) / (k - s).
#
# tau increases with k on each side of s. The central piece holds every count, so its probability is 1. Left of
# it the pieces are [tau(a), tau(a + 1)) with the tails {k <= a} and {k >= s}, for a = -1 .. s - 2 and
# tau(-1) = -inf. On a piece the probability of two tails first falls and then rises in m. The accepted part of a
# piece is therefore the piece less one interval, and the lowest accepted mean is a breakpoint or the one crossing
# of alpha on a rising branch. The upper end follows from the mirror m -> 1 - m, s -> n - s.
#
# Each comparison with alpha is made first in floating point, against a bound on its error. Tier 1 reads each binomial
# tail from scipy and allows it an error of _SCREEN = 1e-6 of its value plus half the floor (n + 2) 1e-300, times
# _SAFETY. The allowance rests on measurement. Near the center, within half a standard deviation, Cephes' bdtr and
# bdtrc (scipy.special) err by up to 2.3e-5 of the tail at n = 3 10^6, 3.9e-3 at 10^7 and 0.24 at 10^8, and they
# exceed the allowance only for tails above 0.34. Boost's cdf and sf (scipy.stats.binom) exceed it only for tails
# below 1e-242, some of which they return as 0 (4.0e-243 at n = 3000). A tail is therefore read from Cephes where
# Cephes places it below _SWITCH = 1e-200, and from Boost elsewhere. The error of the tail so read was measured in two
# sweeps, each on scipy 1.11.0 (numpy 1.24.0, Python 3.10) and on 1.17.1. The first took 3.2e5 tails, the center among
# them, with n from 1 to 10^8, means from 1e-300 to 1 - 2**-53 and values from 1 down to 1e-300. It compared them with
# tier 2, itself checked at 314 points against a 30-digit sum. The second compared 7.5e6 tails with a 160-bit sum. The
# error is at most 0.0076 of the allowance where Boost is read and 0.57 where Cephes is read (far tails at n = 10^8),
# before _SAFETY. Tier 2 sums the probabilities in the saddle-point form of Loader (2000) over the counts that carry
# the sum, and it bounds the rest by a geometric series. Its bound is relative to the terms themselves: a few units of
# _EPS times the deviance and times log(n), about 1e-14 to 3e-14 of the probability near alpha = 0.05 and 5e-13 to
# 1.5e-12 near alpha = 1e-100 (n from 100 to 10^7). It assumes that one call of log, log1p or exp errs by at most _ULP
# units of _EPS, or by _ULP units of 2**-1074 below the normal range, and that math.fsum errs by at most one unit in
# the last place.
#
# At a breakpoint both tiers add a bound on the change of the probability P over the error err of the float
# breakpoint m. The derivative of P is n pmf_{n-1}(s - 1) - n pmf_{n-1}(lo), a difference of two nonnegative terms,
# so the change is at most n err. The two terms equal (s / m) pmf_n(s) and ((n - lo) / (1 - m)) pmf_n(lo), and each
# pmf_n is at most P, so log P moves by at most err max(s / (m - err), (n - lo) / (1 - m - err)). Each term also grows
# by at most a factor exp(n err / (min(m, 1 - m) - err)) over the error, and its value at m is bounded from
# logarithms on the assumption that one call of gammaln, log or log1p errs by at most _ULP units of _EPS. The least
# of the three bounds is added, and every bound is multiplied by _SAFETY.
#
# A comparison inside its bound is made again by the exact tier, _ExactLower, with rigorous bounds at a precision
# that rises by level (_GUARDS). At a rational mean a / (a + b) the binomial probabilities, divided by the one at the
# mode and scaled by 2**bits, follow the ratio (n - k) a / ((k + 1) b) outward from the mode. Integer floor and
# ceiling give lower and upper bounds, and each walk stops where a geometric bound on the rest of its tail falls to
# n + 1 units. A walk takes about 2 sqrt(1.4 bits) sigma steps, sigma = sqrt(n m (1 - m)), on integers of a few
# hundred bits at the first level. A breakpoint is computed afresh in decimal arithmetic. c(k) - c(s) is a sum of
# integer multiples of logarithms of integers, each correctly rounded, and a rational from Stirling's series, whose
# remainder for real x > 0 is less than the first omitted term. The bound n on the derivative of the probability in
# m carries the probability from the rounded mean to the breakpoint. A comparison still open after the last level
# is settled as above alpha, and each caller then moves an end outward. The breakpoint is transcendental, so the
# probability there never equals alpha, and a comparison stays open there only within about 2**-1500 alpha of
# alpha. At a dyadic mean a tie is possible. When e * n is at most _EXACT_BITS the tie is decided in exact integers
# and counts as rejection; above that size it is settled as above alpha, like any comparison still open.
#
# A crossing placed by float bisection is certified by the same tiers on a bracket of half-width 1e-12, 1e-11,
# _CROSS_H or _CROSS_WIDE. Once both ends are certified the crossing lies inside the bracket, so its lower end is
# less than 1e-9 below the crossing. Otherwise the crossing is placed by bisection over the piece until the bracket
# is at most 2 _CROSS_WIDE wide, each point compared in floating point where its bound allows and by the exact tier
# otherwise. At m = 0 every count is 0 and at m = 1 every count is n, so a comparison at either mean is exact.

_EPS = 2.0**-53
_ULP = 16.0
_SAFETY = 4.0
_SCREEN = 1e-6
_CROSS_H = 2.0e-10
_CROSS_WIDE = 4.9e-10
_MAX_N = 10**8
_SWITCH = 1e-200


def _dyadic(x: float) -> tuple[int, int]:
    # (a, e) with x = a / 2**e exactly, for a double 0 <= x <= 1.
    num, den = float(x).as_integer_ratio()
    return num, den.bit_length() - 1


def _side(value: float, bound: float, alpha: float) -> bool | None:
    if value - bound > alpha:
        return True
    if value + bound < alpha:
        return False
    return None


def _left_breakpoints(n: int, s: int) -> tuple[np.ndarray, np.ndarray]:
    # tau(k) for k = 0 .. s - 1, and a bound on the float error of each.
    from .lattice import TIE_TOL

    i = np.arange(s, dtype=np.float64)
    la, lb = np.log(2.0 * i + 1.0), np.log(2.0 * n - 2.0 * i - 1.0)
    step = la - lb                                                      # c(i + 1) - c(i)
    err = _ULP * _EPS * (np.abs(la) + np.abs(lb)) + _EPS * np.abs(step)
    cnt = s - i                                                         # s - k
    g = np.cumsum(step[::-1])[::-1]                                     # c(s) - c(k)
    g_err = np.cumsum(err[::-1])[::-1] + _EPS * cnt * np.cumsum(np.abs(step[::-1]))[::-1]
    tau = (g - TIE_TOL) / cnt
    tau_err = (g_err + _EPS * np.abs(g - TIE_TOL)) / cnt + _EPS * np.abs(tau)
    return tau, tau_err


def _tail(cephes, boost, k, n: int, m) -> np.ndarray:
    # One binomial tail: Cephes' value where it lies below _SWITCH, Boost's everywhere else (nan included).
    k, m = np.broadcast_arrays(np.asarray(k), np.asarray(m, dtype=np.float64))
    shape = k.shape
    k, m = k.ravel(), m.ravel()
    value = np.asarray(cephes(k, n, m), dtype=np.float64)
    far = ~(value < _SWITCH)
    if far.any():
        value[far] = boost(k[far], n, m[far])
    return value.reshape(shape)


def _tails_scipy(n: int, lo, s: int, m):
    # P(K <= lo) + P(K >= s) under Bin(n, m) from scipy, each tail through _tail: Cephes' bdtr and bdtrc
    # (scipy.special) in the far tails, Boost's cdf and sf (scipy.stats.binom) elsewhere; lo = -1 leaves out the
    # lower tail.
    from scipy.special import bdtr, bdtrc
    from scipy.stats import binom

    lo = np.asarray(lo)
    below = np.where(lo >= 0, _tail(bdtr, binom.cdf, np.maximum(lo, 0), n, m), 0.0)
    return below + _tail(bdtrc, binom.sf, s - 1, n, m)


# Tier 2 of the exact member's hull: the binomial probabilities in the saddle-point form of Loader (2000),
#
#     log P(K = k) = stirlerr(n) - stirlerr(k) - stirlerr(n - k) - bd0(k, n m) - bd0(n - k, n (1 - m))
#                    + log(n / (2 pi k (n - k))) / 2,                                    0 < k < n,
#
# with stirlerr(k) = log(k!) - (k + 1/2) log(k) + k - log(2 pi) / 2 and the deviance
# bd0(x, mu) = x log(x / mu) + mu - x. The error of each log-probability is then relative to the terms
# themselves: a few units of _EPS times the deviance, at most about 700 for a probability above 1e-300, and
# _ULP units of _EPS times |log(n / (k (n - k)))|. The table holds stirlerr(k) for k = 1 .. 15, each the
# double nearest its value at 50 digits; _LN_SQRT_2PI is log(2 pi) / 2 likewise. A tail of at most _FULL
# counts is summed whole. bd0 is summed as a series where |v| <= _SERIES_V. _OFFSETS are the distances from
# a tail's largest term at which the terms are probed to choose the counts summed.
_STIRLERR = np.array(
    [
        0.0,
        0.08106146679532726,
        0.0413406959554093,
        0.02767792568499834,
        0.020790672103765093,
        0.016644691189821193,
        0.013876128823070748,
        0.01189670994589177,
        0.010411265261972096,
        0.009255462182712733,
        0.00833056343336287,
        0.007573675487951841,
        0.00694284010720953,
        0.006408994188004207,
        0.0059513701127588475,
        0.005554733551962801,
    ]
)
_LN_SQRT_2PI = 0.9189385332046728
_FULL = 512
_SERIES_V = 0.5
_OFFSETS = np.unique(np.r_[np.arange(1, 9), np.floor(8.0 * 1.25 ** np.arange(1, 160))]).astype(np.int64)


def _stirlerr(k: np.ndarray) -> np.ndarray:
    # stirlerr(k) for counts k >= 1: the table below 16, and above it Stirling's series through k**-9. For a
    # real argument the series' remainder lies below its first omitted term, 691 / (360360 k**11) <= 1.1e-16.
    x = np.maximum(k, 16).astype(np.float64)
    z = 1.0 / (x * x)
    series = (1.0 / 12 - z * (1.0 / 360 - z * (1.0 / 1260 - z * (1.0 / 1680 - z / 1188)))) / x
    return np.where(k < 16, _STIRLERR[np.minimum(k, 15)], series)


def _bd0(x: np.ndarray, d: np.ndarray, mean: float, n: int, log_m: float) -> tuple[np.ndarray, np.ndarray]:
    # bd0(x, mean) for counts x >= 1, given d = x - mean with a relative error of at most 2.01 u (u = _EPS),
    # and a bound on the error of each value. With v = d / (x + mean), bd0 = d v G, where
    # G = 1 + (1 + v) v S(v^2) and S(w) = sum_{j >= 1} w^(j - 1) / (2j + 1). For |v| <= 1/2, G lies in
    # [0.9, 1.3] and |G - 1| <= 0.23 G, so the relative errors of v (5.01 u), of S (5.5 u: Horner on positive
    # terms with w <= 1/4) and of the six products and sums give at most 14 u. The bound is 16 u, and S is
    # cut where its remainder, at most w^J / ((2J + 3)(1 - w)), is below u / 8 of S. For |v| > 1/2,
    # bd0 = x log(x / mean) - d, and its bound is x times the error of the logarithm plus u times each part.
    u = _EPS
    v = d / (x + mean)
    ser = np.abs(v) <= _SERIES_V
    out = np.empty_like(x)
    err = np.empty_like(x)
    if ser.any():
        vs, ds = v[ser], d[ser]
        w = vs * vs
        wmax = float(w.max())
        j = 1
        while 3.0 * wmax**j > u / 8 * (2 * j + 3) * (1.0 - wmax):
            j += 1
        acc = np.full_like(w, 1.0 / (2 * j + 1))
        for i in range(j - 1, 0, -1):
            acc = 1.0 / (2 * i + 1) + w * acc
        b = ds * vs * (1.0 + (1.0 + vs) * vs * acc)
        out[ser] = b
        err[ser] = 16.0 * u * b
    far = ~ser
    if far.any():
        xf, df = x[far], d[far]
        if mean > 1e-280:
            ell = np.log(xf / mean)
            ell_err = 1.0001 * _ULP * u * np.abs(ell) + 2.0003 * u
        else:
            # x / mean could overflow: log(x / n) - log(mean / n), whose two parts have one sign
            a = np.log(xf / n)
            ell = a - log_m
            ell_err = 1.0001 * _ULP * u * (np.abs(a) + abs(log_m)) + 1.0001 * u + u * np.abs(ell)
        p = xf * ell
        b = p - df
        out[far] = b
        err[far] = 1.01 * (xf * ell_err + u * np.abs(p) + 2.01 * u * np.abs(df) + u * np.abs(b))
    return out, err


def _logpmf(n: int, k: np.ndarray, m: float, mu_hi: float, mu_lo: float, nu_hi: float):
    # log P(K = k) under Bin(n, m) for an int64 array of counts, and a bound on the error of each value.
    # mu_hi + mu_lo is n m exactly: for m = num / den the error of mu_hi is j / den with an integer |j| <= n, and a
    # double holds such a value exactly. So d = k - n m carries a relative error of at most 2.01 u, and
    # (n - k) - n (1 - m) = -d exactly; nu_hi is n (1 - m) rounded. k = 0 and k = n take n log(1 - m) and
    # n log(m).
    u = _EPS
    x = k.astype(np.float64)
    inner = (k > 0) & (k < n)
    xs = np.where(inner, x, 1.0)
    ys = np.where(inner, n - x, 1.0)
    d = (xs - mu_hi) - mu_lo
    log_m, log_q = math.log(m), math.log1p(-m)
    b1, e1 = _bd0(xs, d, mu_hi, n, log_m)
    b2, e2 = _bd0(ys, -d, nu_hi, n, log_q)
    lq = np.log(n / (xs * ys))
    h = 0.5 * lq - _LN_SQRT_2PI
    a = _stirlerr(np.array([n])) - _stirlerr(np.where(inner, k, 1)) - _stirlerr(np.where(inner, n - k, 1))
    ell = (a - (b1 + b2)) + h
    # 1e-15 covers the three stirlerr values and their difference; then the error of h and three roundings
    err = 1.01 * (
        1e-15
        + e1
        + e2
        + 0.5 * (1.0001 * _ULP * u * np.abs(lq) + 3.02 * u)
        + 0.46 * u
        + 1.0001 * u * np.abs(h)
        + 3.01 * u * (0.17 + b1 + b2 + np.abs(h))
    )
    end0, end1 = n * log_q, n * log_m
    c = 1.01 * (_ULP + 1.0) * u
    ell = np.where(k == 0, end0, np.where(k == n, end1, ell))
    err = np.where(k == 0, c * abs(end0), np.where(k == n, c * abs(end1), err))
    return ell, err


def _tails_logsum(n: int, lo: int, s: int, m: float) -> tuple[float, float]:
    # P(K <= lo) + P(K >= s) under Bin(n, m), and a bound on its relative error, from the log-probabilities
    # above. A term exp(ell) with |ell - log P(K = k)| <= delta errs by at most expm1(delta + _ULP u) of
    # itself, or by _ULP units of 2**-1074 below the normal range (an assumption on exp as generous as the
    # others). A tail of more than _FULL counts is summed only over the counts within exp(46) (n + 1) of the
    # larger of the two tails' largest terms, found by probing the terms at _OFFSETS. The terms decrease away
    # from the mode, and beyond the last count summed their ratio is below 1, so the rest is at most a
    # geometric series in that ratio. That bound, far below u of the sum, is added to the error. A long tail
    # containing the mode holds more than a quarter of the mass, so it is computed as 1 less the other counts:
    # one side of the mode is summed instead of both. Sums are made with math.fsum, which errs by at most one
    # unit in the last place.
    u = _EPS
    if not 0.0 < m < 1.0:
        at = 0 if m <= 0.0 else n
        return float(lo >= at) + float(s <= at), 0.0
    num, den = float(m).as_integer_ratio()
    mu_hi = n * num / den
    mu_lo = float(Fraction(n * num, den) - Fraction(mu_hi))
    nu_hi = n * (den - num) / den
    mode = (n + 1) * num // den
    tails = ([(0, min(lo, n))] if lo >= 0 else []) + ([(max(s, 0), n)] if s <= n else [])
    whole = 0.0
    parts = []                                                          # (first, last, complement?)
    for first, last in tails:
        if first == 0 and last == n:
            whole += 1.0
        elif first <= mode <= last and last - first >= _FULL:
            parts.append((last + 1, n, True) if first == 0 else (0, first - 1, True))
        else:
            parts.append((first, last, False))
    if not parts:
        return whole, 0.0
    spans = [(first, last) for first, last, _ in parts]
    long_ = [i for i, (first, last) in enumerate(spans) if last - first >= _FULL]
    if long_:
        peaks = [min(max(mode, first), last) for first, last in tails]
        probes, sides = list(peaks), []
        for i in long_:
            first, last = spans[i]
            p = min(max(mode, first), last)
            right, left = _OFFSETS[_OFFSETS <= last - p], _OFFSETS[_OFFSETS <= p - first]
            sides.append((i, p, right, left, len(probes)))
            probes.extend((p + right).tolist() + (p - left).tolist())
        ell, _ = _logpmf(n, np.array(probes, dtype=np.int64), m, mu_hi, mu_lo, nu_hi)
        cut = float(np.max(ell[: len(peaks)])) - 46.0 - math.log(n + 1.0)
        for i, p, right, left, at in sides:
            first, last = spans[i]
            hit_r = np.flatnonzero(ell[at : at + right.size] <= cut)
            hit_l = np.flatnonzero(ell[at + right.size : at + right.size + left.size] <= cut)
            k0 = p - int(left[hit_l[0]]) if hit_l.size else first
            spans[i] = (k0, p + int(right[hit_r[0]]) if hit_r.size else last)
    k = np.concatenate([np.arange(first, last + 1, dtype=np.int64) for first, last in spans])
    ell, delta = _logpmf(n, k, m, mu_hi, mu_lo, nu_hi)
    with np.errstate(under="ignore"):
        terms = np.exp(ell)
    eps = 1.01 * np.expm1(delta + _ULP * u)
    rel = np.where(eps < 0.5, eps / (1.0 - eps), np.inf)
    mass, bound, at = whole, 0.0, 0
    for (first, last, comp), (k0, k1) in zip(parts, spans):
        size = k1 - k0 + 1
        t, r = terms[at : at + size], rel[at : at + size]
        at += size
        total = math.fsum(t.tolist())
        err = float(np.sum(t * r)) * (1.0 + 2.0 * (size + 1) * u) + 2.0 * u * total + (size + 1) * 2.0**-1069
        if k1 < last:
            ratio = (n - k1) * m / ((k1 + 1) * (1.0 - m)) * (1.0 + 6.0 * u)
            top = (t[-1] + 2.0**-1069) * (1.0 + r[-1]) * (1.0 + u)
            err += top * ratio / (1.0 - ratio) * (1.0 + 4.0 * u) if ratio < 1.0 else math.inf
        if k0 > first:
            ratio = k0 * (1.0 - m) / ((n - k0 + 1) * m) * (1.0 + 6.0 * u)
            top = (t[0] + 2.0**-1069) * (1.0 + r[0]) * (1.0 + u)
            err += top * ratio / (1.0 - ratio) * (1.0 + 4.0 * u) if ratio < 1.0 else math.inf
        if comp:
            total = 1.0 - total
            err += u * total
        mass += total
        bound += err
    if mass > 0.0:
        return mass, 1.01 * (bound / mass + 2.0 * u)
    return mass, 0.0 if bound <= 1e-300 else math.inf


# The exact tier's working precision, by level: guard bits added to those of 1 / alpha and twice those of n. A level
# costs two to fifteen times as much as the one before from n = 10^3 on. A comparison still open after the last
# level is settled as above alpha.
_GUARDS = (96, 384, 1536)
# At a dyadic mean a / 2**e, a comparison still open is made in exact integers when e * n is at most this many bits.
_EXACT_BITS = 1 << 20
_BERNOULLI: list[Fraction] = [Fraction(1)]


def _bernoulli(m: int) -> Fraction:
    # The Bernoulli number B_m (B_1 = -1/2), from the recurrence sum over j <= m of C(m + 1, j) B_j = 0; cached.
    while len(_BERNOULLI) <= m:
        t = len(_BERNOULLI)
        _BERNOULLI.append(-sum(math.comb(t + 1, j) * _BERNOULLI[j] for j in range(t)) / (t + 1))
    return _BERNOULLI[m]


def _g_terms(i: int, x0: int, tol: Fraction) -> tuple[dict[int, int], Fraction, Fraction]:
    # g(i) = lgamma(i + 1/2) + i + 1/2 - ln(2 pi) / 2 as the sum of c ln z over {z: c} plus q, within r. An argument
    # below x0 is shifted up by M, lgamma(x) = lgamma(x + M) - ln(x (x + 1) ... (x + M - 1)). Stirling's series at
    # x = j + 1/2 >= x0 stops before its first term within tol; for real x > 0 the first omitted term bounds the
    # remainder (DLMF 5.11(ii)).
    shift = max(0, x0 - i)
    j = i + shift
    logs = {2 * j + 1: j, 2: -i}
    if shift:
        p = math.prod(range(2 * i + 1, 2 * j, 2))
        logs[p] = logs.get(p, 0) - 1
    q, inv, t = Fraction(-shift), Fraction(2, 2 * j + 1), 1
    power = inv
    term = _bernoulli(2) * power / 2
    while abs(term) > tol and t < x0:
        q += term
        t += 1
        power *= inv * inv
        term = _bernoulli(2 * t) * power / (2 * t * (2 * t - 1))
    return logs, q, abs(term)


def _half_ulp(v, digits: int) -> Fraction:
    # Half a unit in the last place of the decimal v at `digits` digits: the error of a correctly rounded result.
    return Fraction(10) ** (v.adjusted() - digits + 1) / 2


def _binomial_split(n: int, lo: int, s: int, a: int, b: int, bits: int) -> tuple[int, int, int, int]:
    # Bounds (xl, xh, yl, yh) on X, the weight of the counts k <= lo or k >= s, and Y, that of lo < k < s, where
    # count k weighs 2**bits pmf(k) / pmf(j) under Bin(n, a / (a + b)) and j is the mode. A step multiplies by the
    # ratio pmf(k +- 1) / pmf(k), rounded down for the lower bounds and up for the upper. The ratio falls away from
    # the mode, so a walk stops where the geometric bound on the rest of its tail is at most n + 1 units; that bound
    # is added to each class with a count in the rest.
    j = min(n, (n + 1) * a // (a + b))
    one, cap = 1 << bits, n + 1
    xl = xh = yl = yh = 0
    if j <= lo or j >= s:
        xl = xh = one
    else:
        yl = yh = one
    ql = qh = one
    k = j
    while k < n:                                                        # pmf(k + 1) / pmf(k) = (n - k) a / ((k + 1) b)
        num, den = (n - k) * a, (k + 1) * b
        if num < den and qh * num <= cap * (den - num):
            rest = -(-qh * num // (den - num))
            xh += rest
            if max(k + 1, lo + 1) < s:
                yh += rest
            break
        ql, qh, k = ql * num // den, -(-qh * num // den), k + 1
        if k <= lo or k >= s:
            xl, xh = xl + ql, xh + qh
        else:
            yl, yh = yl + ql, yh + qh
    ql = qh = one
    k = j
    while k > 0:                                                        # pmf(k - 1) / pmf(k) = k b / ((n - k + 1) a)
        num, den = k * b, (n - k + 1) * a
        if num < den and qh * num <= cap * (den - num):
            rest = -(-qh * num // (den - num))
            if lo >= 0 or k > s:
                xh += rest
            if lo + 1 < min(k, s):
                yh += rest
            break
        ql, qh, k = ql * num // den, -(-qh * num // den), k - 1
        if k <= lo or k >= s:
            xl, xh = xl + ql, xh + qh
        else:
            yl, yh = yl + ql, yh + qh
    return xl, xh, yl, yh


def _versus(xl: int, xh: int, yl: int, yh: int, an: int, ad: int) -> bool | None:
    # Whether X / (X + Y) > an / ad for every X in [xl, xh] and Y in [yl, yh] (True), for none of them (False),
    # or for only some (None). The ratio rises with X and falls with Y, so two corners decide.
    if xl * ad > an * (xl + yh):
        return True
    if xh * ad <= an * (xh + yl):
        return False
    return None


class _ExactLower:
    # Rigorous comparisons with alpha for the lower end of the set accepted with s ones in n. A probability is
    # bracketed in integer arithmetic and a breakpoint in decimal arithmetic, at a precision that rises by level. A
    # comparison still open after the last level is settled as above alpha, which moves an end of the hull outward.

    def __init__(self, n: int, s: int, alpha: float) -> None:
        self.n, self.s = n, s
        self.an, self.ad = float(alpha).as_integer_ratio()
        self.means: dict[tuple[int, int], tuple[Fraction, Fraction]] = {}

    def _precision(self, guard: int) -> tuple[int, int]:
        # Bits of the weights and decimal digits of a breakpoint at one level: the guard plus the bits of 1 / alpha
        # and twice those of n, so that the rounding and the two rests, about (n + 1)**2 units, stay below
        # 2**-guard of alpha.
        bits = guard + max(0, self.ad.bit_length() - self.an.bit_length() + 1) + 2 * (self.n + 1).bit_length()
        return bits, 3 * bits // 10 + 12

    def mass(self, lo: int, a: int, e: int) -> int:
        # The integer N with P(K <= lo) + P(K >= s) = N / 2**(e n) under Bin(n, a / 2**e).
        n, s = self.n, self.s
        b = (1 << e) - a
        total = 0
        if lo >= 0 and b > 0:
            t = b**n
            total += t
            for k in range(lo):
                t = t * (n - k) * a // ((k + 1) * b)
                total += t
        if a > 0:
            t = a**n
            total += t
            for k in range(n, s, -1):
                t = t * k * b // ((n - k + 1) * a)
                total += t
        return total

    def above(self, lo: int, x: float) -> bool:
        # Whether P(K <= lo) + P(K >= s) > alpha under Bin(n, x), x a double. A tie with alpha is possible at a
        # dyadic mean: it is decided in exact integers when e * n is small and is otherwise settled as above.
        n, s = self.n, self.s
        if not 0.0 < x < 1.0:
            k = 0 if x <= 0.0 else n                                    # the whole mass sits on one count
            return (k <= lo or k >= s) and self.ad > self.an
        a, e = _dyadic(x)
        b = (1 << e) - a
        for guard in _GUARDS:
            side = _versus(*_binomial_split(n, lo, s, a, b, self._precision(guard)[0]), self.an, self.ad)
            if side is not None:
                return side
        if e * n <= _EXACT_BITS:
            return self.mass(lo, a, e) * self.ad > self.an << (e * n)
        return True

    def _mean_at(self, k: int, digits: int) -> tuple[Fraction, Fraction]:
        # A rational m and a bound rel with |m* - m| <= rel m, where logit(m*) = tau(k). The constant and linear
        # terms of lgamma cancel in c(k) - c(s) = g(k) + g(n - k) - g(s) - g(n - s), and so do the ln 2 terms;
        # each logarithm errs by half a unit in its last digit, and exp, the sum and the quotient by 3 more in m.
        key = (k, digits)
        if key not in self.means:
            from decimal import Context, Decimal

            from .lattice import TIE_TOL

            n, s = self.n, self.s
            ctx = Context(prec=digits)
            tol = Fraction(1, 10 ** (digits + 5))
            logs: dict[int, int] = {}
            d = err = Fraction(0)
            for i, sign in ((k, 1), (n - k, 1), (s, -1), (n - s, -1)):
                terms, q, r = _g_terms(i, 2 * digits + 20, tol)
                for z, c in terms.items():
                    logs[z] = logs.get(z, 0) + sign * c
                d, err = d + sign * q, err + r
            for z, c in logs.items():
                if c and z > 1:
                    v = ctx.ln(Decimal(z))
                    d, err = d + c * Fraction(v), err + abs(c) * _half_ulp(v, digits)
            tau = (d + Fraction(TIE_TOL)) / (k - s)
            t = ctx.divide(Decimal(tau.numerator), Decimal(tau.denominator))
            err = err / (s - k) + _half_ulp(t, digits)
            m = ctx.divide(1, ctx.add(1, ctx.exp(ctx.minus(t))))
            # m* / expit(t) lies within exp(+-err), and m within 3.01 units of expit(t) relative
            rel = 3 * err + 5 * _half_ulp(Decimal(1), digits) if err < Fraction(1, 100) else Fraction(1)
            self.means[key] = (Fraction(m), rel)
        return self.means[key]

    def above_at(self, k: int, lo: int) -> bool:
        # Whether the tails {k' <= lo} and {k' >= s} carry probability above alpha at the mean m* where theta = tau(k).
        # tau(k) is computed afresh at each level, and the probability at the rational m is carried to m* by
        # |dP/dm| <= n. m* is transcendental, so the probability there never equals alpha.
        n, s = self.n, self.s
        alpha = Fraction(self.an, self.ad)
        for guard in _GUARDS:
            bits, digits = self._precision(guard)
            m, rel = self._mean_at(k, digits)
            xl, xh, yl, yh = _binomial_split(n, lo, s, m.numerator, m.denominator - m.numerator, bits)
            slack = n * m * rel
            if Fraction(xl, xl + yh) - slack > alpha:
                return True
            if Fraction(xh, xh + yl) + slack <= alpha:
                return False
        return True


def _log_drift(n: int, s: int, lo, m, err):
    # A bound on |log P(t) - log P(m)| over |t - m| <= err, where P is the probability of the tails {k <= lo} and
    # {k >= s} under Bin(n, .). The derivative of P is n pmf_{n-1}(s - 1) - n pmf_{n-1}(lo). The identities
    # n pmf_{n-1}(s - 1; m) = (s / m) pmf_n(s; m) and n pmf_{n-1}(lo; m) = ((n - lo) / (1 - m)) pmf_n(lo; m) hold,
    # and each pmf_n is at most P, so |d log P / dm| <= max(s / m, (n - lo) / (1 - m)). The bound is infinite
    # unless err < m, and for lo >= 0 also err < 1 - m.
    lo, m, err = (np.asarray(v, dtype=np.float64) for v in (lo, m, err))
    a, b = m - err, 1.0 - m - err
    up = np.where(a > 0.0, s / np.where(a > 0.0, a, 1.0), np.inf)
    down = np.where(lo < 0.0, 0.0, np.where(b > 0.0, (n - lo) / np.where(b > 0.0, b, 1.0), np.inf))
    return np.maximum(up, down) * err


def _pmf_up(trials: int, j: int, m: float) -> float:
    # An upper bound on the Bin(trials, m) probability of the count j, for 0 < m < 1, summed from logarithms on the
    # assumption that one call of log, log1p or gammaln errs by at most _ULP units of _EPS. The factor 2 covers the
    # last exp.
    from scipy.special import gammaln

    if not 0 <= j <= trials:
        return 0.0
    gn, gj, gk = float(gammaln(trials + 1.0)), float(gammaln(j + 1.0)), float(gammaln(trials - j + 1.0))
    logc = gn - gj - gk
    a = j * math.log(m)
    b = (trials - j) * math.log1p(-m)
    err = (
        (_ULP + 2.0) * _EPS * (abs(gn) + abs(gj) + abs(gk) + 3.0)
        + (_ULP + 1.0) * _EPS * (abs(a) + abs(b))
        + 2.0 * _EPS * (abs(logc) + abs(a) + abs(b))
    )
    return min(1.0, 2.0 * math.exp(min(logc + a + b + err, 0.0)))


def _pmf_drift(n: int, s: int, lo: int, m: float, err: float) -> float:
    # A bound on |P(t) - P(m)| over |t - m| <= err, for P as in _log_drift. The derivative of P is a difference of
    # the two nonnegative terms n pmf_{n-1}(s - 1) and n pmf_{n-1}(lo), and |d log pmf_{n-1}(j; m) / dm| <=
    # n / min(m, 1 - m), so each term grows by at most a factor exp(n err / (min(m, 1 - m) - err)) over the interval.
    # The bound is infinite unless err < min(m, 1 - m) and that factor is at most exp(700).
    room = min(m, 1.0 - m) - err
    if not room > 0.0 or n * err > 700.0 * room:
        return math.inf
    top = max(_pmf_up(n - 1, s - 1, m), _pmf_up(n - 1, lo, m))
    return n * err * top * math.exp(n * err / room)


def _hull_lower(n: int, s: int, alpha: float) -> float:
    # A double never above the infimum of the means accepted with s ones in n, and at most 1e-9 below it unless a
    # comparison still open at the last level is settled as above alpha.
    if s == 0:
        return 0.0
    from scipy.special import expit

    tau, tau_err = _left_breakpoints(n, s)
    mb = expit(tau)
    mb_err = 0.2501 * tau_err + _ULP * _EPS * mb + 1e-300
    left = _tails_scipy(n, np.arange(s - 1), s, mb[: s - 1])            # piece a at tau(a), a = 0 .. s - 2
    right = _tails_scipy(n, np.arange(-1, s - 1), s, mb)                 # piece k - 1 at tau(k), k = 0 .. s - 1
    floor = (n + 2) * 1e-300
    exact: list[_ExactLower] = []

    def get_exact() -> _ExactLower:
        if not exact:
            exact.append(_ExactLower(n, s, alpha))
        return exact[0]

    def drift(p_up: float, k: int, lo: int) -> float:
        # A bound on the change of the probability between the float breakpoint mb[k] and the true one, given an
        # upper bound p_up on the probability at mb[k]: the least of n mb_err[k], the bound of _log_drift and the
        # bound of _pmf_drift.
        m, err = float(mb[k]), float(mb_err[k])
        rel = min(float(_log_drift(n, s, lo, m, err)), 700.0)
        return min(n * err, p_up * math.expm1(rel), _pmf_drift(n, s, lo, m, err))

    def decide(value: float, k: int, lo: int) -> bool:
        extra = drift((1.0 + _SCREEN) * value + floor, k, lo)
        side = _side(value, _SAFETY * (_SCREEN * value + floor + extra), alpha)
        if side is None:
            mass, rel = _tails_logsum(n, lo, s, float(mb[k]))
            tol = 1.01 * (rel + _EPS) * mass + floor
            side = _side(mass, _SAFETY * (tol + drift(mass + tol, k, lo)), alpha)
        if side is None:
            side = get_exact().above_at(k, lo)
        return side

    def float_side(lo: int, x: float) -> bool | None:
        # At m = 0 every count is 0 and at m = 1 every count is n, so there the probability is 1 or 0 exactly.
        if x == 0.0:
            return lo >= 0
        if x == 1.0:
            return True
        if not 0.0 < x < 1.0:
            return None
        value = float(_tails_scipy(n, lo, s, x))
        side = _side(value, _SAFETY * (_SCREEN * value + floor), alpha)
        if side is None:
            mass, rel = _tails_logsum(n, lo, s, x)
            side = _side(mass, _SAFETY * (1.01 * (rel + _EPS) * mass + floor), alpha)
        return side

    def side_at(lo: int, x: float) -> bool:
        side = float_side(lo, x)
        return get_exact().above(lo, x) if side is None else side

    def below(k: int) -> float:
        return max(0.0, float(mb[k] - 2.0 * mb_err[k]))

    def crossing(a: int) -> float:
        # Piece a is at most alpha at tau(a) and above alpha just left of tau(a + 1): a double at most 1e-9 below
        # the crossing of alpha on its rising branch. The crossing lies between tau(a) and tau(a + 1), so when
        # x_lo >= x_hi it lies within about 4 mb_err[a] + 3 mb_err[a + 1] of below(a), or 3 mb_err[0] of 0 for a = -1.
        x_lo = float(mb[a] + 2.0 * mb_err[a]) if a >= 0 else 0.0
        x_hi = float(mb[a + 1] - 2.0 * mb_err[a + 1])
        if not x_lo < x_hi:
            return below(a) if a >= 0 else 0.0
        u, v = x_lo, x_hi
        while True:
            mid = 0.5 * (u + v)
            if not u < mid < v:
                break
            if float(_tails_scipy(n, a, s, mid)) > alpha:
                v = mid
            else:
                u = mid
        r = 0.5 * (u + v)
        for h in (1e-12, 1e-11, _CROSS_H, _CROSS_WIDE):
            y0, y1 = max(x_lo, r - h), min(x_hi, r + h)
            if float_side(a, y0) is False and float_side(a, y1) is True:
                return y0
        # Bisection from the piece's ends, each point settled in floating point where its bound allows and exactly
        # otherwise, until the bracket is at most 2 _CROSS_WIDE wide.
        if a >= 0 and side_at(a, x_lo):
            return below(a)
        if not side_at(a, x_hi):
            return x_hi
        u, v = x_lo, x_hi
        while v - u > 2.0 * _CROSS_WIDE:
            mid = 0.5 * (u + v)
            if not u < mid < v:
                break
            if side_at(a, mid):
                v = mid
            else:
                u = mid
        return u

    # The ends in scan order: the right end of piece -1 at tau(0), then for a = 0 .. s - 2 the left end of piece a
    # at tau(a) and its right end at tau(a + 1). Ends found clearly below alpha by tier 1 are skipped at once; the
    # change over the error of the float breakpoint is bounded there by n mb_err or the bound of _log_drift.
    k = np.arange(s)
    with np.errstate(over="ignore"):
        grow_r = np.expm1(np.minimum(_log_drift(n, s, k - 1, mb, mb_err), 700.0))
        grow_l = np.expm1(np.minimum(_log_drift(n, s, k[: s - 1], mb[: s - 1], mb_err[: s - 1]), 700.0))
        ext_r = np.minimum(n * mb_err, ((1.0 + _SCREEN) * right + floor) * grow_r)
        ext_l = np.minimum(n * mb_err[: s - 1], ((1.0 + _SCREEN) * left + floor) * grow_l)
    sure = np.empty(2 * s - 1, dtype=bool)
    sure[0::2] = right + _SAFETY * (_SCREEN * right + floor + ext_r) < alpha
    sure[1::2] = left + _SAFETY * (_SCREEN * left + floor + ext_l) < alpha
    open_ = np.flatnonzero(~sure)
    if open_.size == 0:
        return below(s - 1)
    first = int(open_[0])
    for a in range(first // 2 - 1 if first % 2 == 0 else first // 2, s - 1):
        if a >= 0 and decide(float(left[a]), a, a):
            return below(a)
        if decide(float(right[a + 1]), a + 1, a):
            return crossing(a)
    return below(s - 1)


def _one_minus_up(x: float) -> float:
    # 1 - x rounded up to a double.
    r = 1.0 - x
    if Fraction(r) < 1 - Fraction(x):
        r = math.nextafter(r, 2.0)
    return r


def _bounded_mean_exact(x: np.ndarray, alpha: float, *, grid: int = 257) -> Interval:
    """The exhausted-budget member on ``{0, 1}`` data: the hull of every accepted mean.

    The threshold moves with the candidate mean, so the set of accepted means
    need not be an interval and can carry an island. The returned interval is
    the hull of that whole set, found without a grid. In ``logit(m)`` the counts
    at least as extreme as the observed one change only at closed-form
    breakpoints. Between two breakpoints those counts form a lower and an upper
    tail, whose probability first falls and then rises in ``m``. Each end of the
    hull is therefore a breakpoint, the one crossing of a monotone function, or
    an end of ``[0, 1]``, and no island is missed, whatever its width.

    Each comparison with ``alpha`` is made in floating point against a bound on
    its error. A comparison inside that bound is made again with rigorous
    bounds, at a precision raised level by level. A crossing is placed by
    bisection to within ``1e-9``. Each end lies within ``1e-9`` of the infimum
    or supremum of the accepted set and is rounded outward. A comparison still
    open at the highest level is settled as acceptance, which can only widen
    the interval. The widening passes ``1e-9`` only at a breakpoint whose
    probability lies within about ``2**-1500 alpha`` of ``alpha``. The accepted set
    contains ``m = 0`` only when every observation is 0, and ``m = 1`` only
    when every observation is 1. An end can still round outward to ``0`` or
    ``1`` when the infimum or supremum lies within ``1e-9`` of that bound. The
    set always contains ``muhat``. ``grid`` is ignored. At most ``10**8``
    observations are accepted: the error of the floating-point tails was
    measured up to that size.
    """
    from .lattice import is_binary

    n = x.size
    if n > _MAX_N:
        msg = (
            f"threshold='exact' accepts at most {_MAX_N} observations; got {n}. The error of its "
            "floating-point binomial tails was measured up to that size only. Use "
            "bounded_mean_interval(x, alpha, threshold='markov'), which has no such limit."
        )
        raise ValueError(msg)
    if not is_binary(x):
        msg = (
            "threshold='exact' needs the null law of the e-process, which on "
            "bounded data is a lattice enumeration available on {0, 1} "
            "observations only; this sample takes values strictly inside (0, 1). "
            "There is no sound generic substitute: substituting the Bernoulli-"
            "lattice threshold for general [0, 1] data was measured to exclude "
            "the truth with probability 0.56 against a nominal 0.05. Use "
            "threshold='markov', which is valid here, or "
            "conf_fiber.confidence_interval, which routes such data read once to the "
            "extremal two-point bet."
        )
        raise ValueError(msg)

    s = int(round(float(x.sum())))
    mu = float(x.mean())
    lo = _hull_lower(n, s, alpha)
    hi = _one_minus_up(_hull_lower(n, n - s, alpha))

    return Interval(
        lower=lo,
        upper=hi,
        center=mu,
        half_width=0.5 * (hi - lo),
        alpha=alpha,
        budget_nats=budget_nats(alpha),
        rule="exact",
        guarantee=(
            "covers >= 1 - alpha at THIS level and THIS sample size: the interval is the hull "
            "of every mean accepted by the exact lattice threshold, islands included; "
            "not valid under optional stopping and not simultaneous across levels"
        ),
    )


def _kt_regret(n: int, s: float) -> float:
    # log P_ML - log P_KT at the count s = sum(x), which is real on [0, 1] data. On such data the
    # Krichevsky-Trofimov mixture over the two-horse bet has log-wealth at least n kl(s / n, m) minus this
    # regret against every mean m, with equality on {0, 1} data, so the kl-ball charged with it holds the
    # mixture's Ville set. The maximum-likelihood term is s log s + (n - s) log(n - s) - n log n, so that a
    # count too small for s / n to be represented still gives a finite value.
    from scipy.special import gammaln, xlogy

    log_ml = xlogy(s, s) + xlogy(n - s, n - s) - xlogy(n, n)
    log_kt = gammaln(s + 0.5) + gammaln(n - s + 0.5) - gammaln(n + 1.0) - math.log(math.pi)
    return float(log_ml - log_kt)


def bounded_mean_interval(
    x: np.ndarray,
    alpha: float = 0.05,
    *,
    threshold: str = "markov",
    regret_nats: float | None = None,
    grid: int = 257,
) -> Interval:
    r"""The bounded-mean interval for ``x`` in ``[0, 1]``, as a kl-ball.

    On ``{0, 1}`` data the empirical Kelly growth is exactly ``n * kl(muhat, m)``,
    so the interval is the closed form

        { m : n * kl(muhat_n, m) < log(1 / alpha) + R_n }

    — a kl-ball whose radius is the budget plus the price of not knowing the bet
    in advance. Because ``kl(muhat, .)`` is monotone on each side of ``muhat``,
    each endpoint is a single bisection: ``O(log(1/eps))`` work, **independent
    of n and with no grid over m**, where a betting confidence interval inverts
    a test on a grid at ``O(n_grid * n)``.

    Attribution
    -----------
    The two-horse reading of the bounded-mean confidence sequence and the
    universal-portfolio mixture over the bet are **Ryu & Bhatt** (IEEE Trans.
    Inform. Theory 70(10):7143-7161, 2024; arXiv:2207.12382). What is this
    library's is the exact threshold at which the resulting e-process is
    inverted, not the construction.

    Comparisons
    -----------
    Time-uniformly, read through the running intersection, this construction
    is 1.15-1.57x narrower than the predictable plug-in empirical-Bernstein
    sequence on ``{0, 1}`` data and narrower than hedged capital in 7 of 9
    binary cells. On general ``[0, 1]`` data the kl-ball ignores the variance,
    and hedged capital is narrower in 16 of 20 measured cells and the
    empirical-Bernstein sequence in 12 of 20.

    At fixed ``n``, **which threshold you ask for decides the comparison**, and
    the difference is large:

    - ``threshold="exact"`` on **binary** data ties the best exact binomial
      interval: ``0.98``-``1.02`` of Blaker's expected width over 15
      configurations, ``n in {25, 50, 100, 200, 500}`` by true mean ``0.1``,
      ``0.3`` or ``0.5``. Over those 15 configurations its coverage is
      ``0.9502`` at worst (``n = 100``, mean ``0.3``) at nominal ``0.95``, so
      where it runs under Blaker it is a different exact ordering and not a
      shortfall. The interval is the hull of every mean accepted by the
      threshold, islands included, so its coverage is at least ``1 - alpha``
      at every true mean.
    - ``threshold="markov"`` on the same data runs **1.45-1.79x wider than
      Blaker** in expected width over the same 15 configurations, because
      it spends none of the 1.7-4.3 nats recovered there by the exact
      threshold. Only the exact member ties Blaker; the ranges above are
      measured directly against Blaker.

    On general ``[0, 1]`` data no exact threshold exists, ``"exact"`` raises,
    and the Markov member here runs wide: against the per-configuration best
    among members carrying a distribution-free guarantee, its worst case over
    40 configurations is ``11.4`` at a median of ``3.19``, because the kl-ball
    ignores the variance. **Prefer
    :func:`conf_fiber.extremal_two_point_interval` there**, which spends the budget
    through the bet instead of the threshold and is measured 1.5 to 7.1x
    narrower than this member over 8 cells (four laws, two horizons);
    :func:`conf_fiber.confidence_interval` routes to it automatically.

    Parameters
    ----------
    x : ndarray, shape (n,)
        Observations in ``[0, 1]``.
    alpha : float, optional
    threshold : {"markov", "exact"}, optional
        ``"markov"`` grants the budget and is valid at every level and every
        sample size. ``"exact"`` sets the threshold by enumerating the null
        lattice, so the set it defines covers at least ``1 - alpha``; available
        on ``{0, 1}`` data only and for ``n`` up to ``10**8``, and valid at this
        ``alpha`` and this ``n``.
        That set can carry an island, and the interval returned is its hull.
        Neither dominates. The default is ``"markov"``; name the threshold anyway.
    regret_nats : float, optional
        ``R_n``, the adaptivity price at the Markov threshold. Defaults to the
        regret realized by the Krichevsky-Trofimov mixture on this sample:
        ``log P_ML - log P_KT`` at the count ``s = sum(x)``, with ``P_ML`` the
        largest Bernoulli likelihood of a sample with that count and ``P_KT``
        the mixture's likelihood of the same sample. At an integer count this
        is ``kt_regret_binary(n)[s]``; on ``[0, 1]`` data the same formula is
        evaluated at the real ``s``. With that charge the set is the mixture's
        Ville set on ``{0, 1}`` data and contains that set on ``[0, 1]`` data,
        so it covers at every sample size at once and may be read after each
        observation. A smaller value voids that guarantee, and ``nan`` raises.
        Ignored by ``"exact"``, whose statistic subtracts the same per-count
        regret.
    grid : int, optional
        Ignored. The ``"exact"`` inversion needs no grid: the interval returned
        is the hull of every accepted mean, with each end within ``1e-9`` of the
        accepted set's infimum or supremum and rounded outward.

    Returns
    -------
    Interval

    Examples
    --------
    >>> import numpy as np
    >>> x = np.concatenate([np.ones(30), np.zeros(70)])
    >>> iv = bounded_mean_interval(x, 0.05)
    >>> bool(iv.lower < 0.3 < iv.upper)
    True
    >>> ex = bounded_mean_interval(x, 0.05, threshold="exact")
    >>> bool(ex.half_width < iv.half_width)     # the exact threshold spends more
    True
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        msg = "x must contain at least one observation."
        raise ValueError(msg)
    if not np.all(np.isfinite(x)):
        msg = "x contains non-finite values; remove or impute them before asking for an interval."
        raise ValueError(msg)
    if np.any(x < 0.0) or np.any(x > 1.0):
        msg = "bounded_mean_interval needs observations in [0, 1]; got a value outside."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    if threshold not in ("markov", "exact"):
        msg = (
            f"threshold must be 'markov' or 'exact'; got {threshold!r}. "
            "The choice decides what the interval guarantees and has no default "
            "that dominates: 'markov' holds at every level and every n, 'exact' "
            "holds at this level and this n only."
        )
        raise ValueError(msg)

    n = x.size
    mu = float(x.mean())

    if threshold == "exact":
        return _bounded_mean_exact(x, float(alpha), grid=grid)

    r_kt = _kt_regret(n, float(x.sum()))
    r_n = r_kt if regret_nats is None else float(regret_nats)
    if math.isnan(r_n):
        msg = "regret_nats must be a number; got nan."
        raise ValueError(msg)
    # kt_regret_binary gives r_kt up to the rounding of its n log n terms, and Recommendation.unspent_nats up
    # to the rounding of (budget_nats(alpha) + r_kt) - budget_nats(alpha). Both keep Ville's label (measured
    # from n = 100 to 5 * 10^7).
    covers = r_n >= r_kt or abs(r_n - r_kt) <= 16.0 * 2.0**-52 * n * (math.log(n) + 1.0)
    budget = budget_nats(alpha) + r_n

    # n*kl(muhat, m) is strictly decreasing in m below muhat and strictly
    # increasing above it, so each endpoint is one bisection on a monotone
    # function: O(log(1/eps)) work, independent of n, and with no grid over m.
    def _excess(m: float) -> float:
        return float(n * _kl_bernoulli(np.array(mu), np.array(m))) - budget

    lo = _bisect_monotone(_excess, 0.0, mu, decreasing=True)
    hi = _bisect_monotone(_excess, mu, 1.0, decreasing=False)
    return Interval(
        lower=lo,
        upper=hi,
        center=mu,
        half_width=0.5 * (hi - lo),
        alpha=float(alpha),
        budget_nats=budget,
        rule="markov",
        guarantee=_markov_guarantee(regret_nats is None, covers),
    )


def _markov_guarantee(default: bool, covers_ville: bool) -> str:
    if default:
        return (
            "coverage >= 1 - alpha at every level and every sample size (Ville); "
            "on {0, 1} data the Kelly growth is exactly n * kl(muhat, m)"
        )
    if covers_ville:
        return (
            "regret_nats is at least the regret realized by the Krichevsky-Trofimov mixture on this "
            "sample, up to rounding, so the set contains the mixture's Ville set at this n; the "
            "Ville guarantee (every level, every sample size) holds when the same is true at each "
            "sample size read"
        )
    return (
        "no coverage guarantee: regret_nats is below the regret realized by the Krichevsky-Trofimov "
        "mixture on this sample, so the set can be narrower than the mixture's Ville set"
    )
