"""Intervals and sequences for a mean under a known bound on a central moment.

These comparators need no bounded support and no sub-Gaussian proxy. Each is
told a bound ``v`` on a central absolute moment of order ``p``,
``E |X - mu|**p <= v``, and nothing else about the law. Catoni's interval takes
``p = 2``, a variance bound. The others take an order ``1 < p <= 2`` (Chen et
al.'s theorem, ``1 < p < 2``), so they also apply where the variance is
infinite. No package publishes these constructions, so each is transcribed from
its source, with the source's statement numbers cited in its registration.

Registered methods:

* ``catoni-ci``: Catoni's M-estimator interval (Catoni 2012, Proposition 2.4).
* ``p-catoni-ci-p2``, ``p-catoni-ci-p1.5``: the fixed-n p-Catoni interval, the
  set of Wang and Ramdas's Theorem 14 at ``t = n`` with the constant bet that
  their tuning (eq. 50) gives at ``t = n``.
* ``p-catoni-cs-p2``, ``p-catoni-cs-p1.5``: the p-Catoni-style confidence
  sequence (Wang and Ramdas 2023, Theorem 14 with the tuning of eq. 50).
* ``p-catoni-cs-p2-ri``, ``p-catoni-cs-p1.5-ri``: its running intersection
  (Wang and Ramdas 2023, eq. 57), a favorable variant that is never wider.
* ``chen-catoni-ci-p1.5``: the generalized Catoni interval of Chen, Jin, Li and
  Xu (2021), Theorem 2.6, stated for ``1 < p < 2``.
* ``median-of-means-ci-p2``, ``median-of-means-ci-p1.5``: median of means
  (Bubeck, Cesa-Bianchi and Lugosi 2013, Lemma 2), two-sided.

The bound ``v`` is read from ``Context.moments``: the law's exact central
absolute moment of order ``p`` when it supplies that order (the tightest valid
bound), else the Lyapunov bound ``M_q**(p/q)`` from the smallest supplied order
``q > p`` (:func:`moment_bound`). The ``p = 1.5`` members therefore run on every
law with a finite variance; on such a law their assumption is weaker than the
variance bound supplied by the law.

Two sources state a condition on ``n`` without which their theorem certifies no
finite set: Chen et al.'s hypothesis (2.14) and the block count of the
median-of-means lemma. Where the condition fails, the method returns the whole
real line, and the metrics count it as an infinite set. Catoni's interval needs
``n > 2 log(2/alpha)`` and returns the whole line otherwise.

Endpoints found by root-finding are reported on the outer side of the root. A
safeguarded Newton iteration stops when its step falls below ``1e-12`` of the
starting bracket, and the endpoint is moved outward by twice that tolerance.

The SciPy bootstrap intervals (``bootstrap-percentile``, ``bootstrap-basic``,
``bootstrap-bca``) are registered in ``bounded_fixed``. They assume only a
finite variance, so they run on these laws too.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np

from ..registry import Context, register

__all__ = [
    "catoni_interval",
    "chen_catoni_condition",
    "chen_catoni_interval",
    "median_of_means_blocks",
    "median_of_means_interval",
    "moment_bound",
    "p_catoni_influence",
    "p_catoni_interval",
    "p_catoni_sequence",
]

_CATONI = (
    "Catoni (2012), Challenging the empirical mean and empirical variance: a deviation study, "
    "Ann. Inst. Henri Poincare Probab. Stat. 48:1148-1185, arXiv:1009.2048"
)
_WR = (
    "Wang and Ramdas (2023), Catoni-style confidence sequences for heavy-tailed mean estimation, "
    "Stochastic Process. Appl., arXiv:2202.01250"
)
_CHEN = (
    "Chen, Jin, Li and Xu (2021), A generalized Catoni's M-estimator under finite alpha-th moment "
    "assumption with alpha in (1, 2), Electron. J. Stat., arXiv:2010.05008"
)
_BCL = (
    "Bubeck, Cesa-Bianchi and Lugosi (2013), Bandits with heavy tail, IEEE Trans. Inf. Theory "
    "59:7711-7717, arXiv:1209.1727"
)
_PORTED = "ported from an audited transcription and checked against the source statement"

_RTOL = 1e-12  # a Newton step below this fraction of the bracket ends the search
_MAXIT = 200  # iteration cap; a search that hits it reports its certified bracket end
_BLOCK = 1_000_000  # replicates are processed in chunks of about this many (observation, replicate) entries
_WHOLE_LINE = "the whole real line, which the metrics count as an infinite set"


# ── the influence function and the moment bound ─────────────────────────────
def _check_p(p: float, *, closed: bool = True) -> None:
    ok = 1.0 < p <= 2.0 if closed else 1.0 < p < 2.0
    if not ok:
        rng = "1 < p <= 2" if closed else "1 < p < 2"
        msg = f"the moment order must satisfy {rng}; got p={p}."
        raise ValueError(msg)


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie in (0, 1); got {alpha}."
        raise ValueError(msg)


def _check_v(v: float) -> None:
    if not (math.isfinite(v) and v >= 0.0):
        msg = f"the moment bound v must be finite and nonnegative; got {v}."
        raise ValueError(msg)


def _pow_pm1(a: np.ndarray, p: float) -> np.ndarray:
    # |z|**(p - 1), with the two orders registered here computed without a general power
    if p == 2.0:
        return a
    if p == 1.5:
        return np.sqrt(a)
    return a ** (p - 1.0)


def p_catoni_influence(z, p: float) -> np.ndarray:
    """The widest p-Catoni influence function ``phi_p``.

    ``phi_p(z) = log(1 + z + z**p / p)`` for ``z >= 0`` and
    ``-log(1 - z + (-z)**p / p)`` for ``z < 0``: Wang and Ramdas (2023), eq. (46),
    the widest choice of Chen et al. (2021). At ``p = 2`` it is Catoni's widest
    influence function, Catoni (2012), eq. (2.2). It is odd, continuous and
    strictly increasing.

    Parameters
    ----------
    z : array_like
        Arguments.
    p : float
        Moment order, ``1 < p <= 2``.

    Returns
    -------
    ndarray
        ``phi_p(z)``, the shape of ``z``.

    Examples
    --------
    >>> import numpy as np
    >>> v = p_catoni_influence([-1.0, 0.0, 1.0], 2.0)
    >>> np.allclose(v, [-np.log(2.5), 0.0, np.log(2.5)])
    True
    """
    _check_p(p)
    z = np.asarray(z, dtype=np.float64)
    a = np.abs(z)
    return np.copysign(np.log1p(a + a * _pow_pm1(a, p) / p), z)


def _phi_dphi(z: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.abs(z)
    s = _pow_pm1(a, p)
    den = 1.0 + a + a * s / p
    return np.copysign(np.log(den), z), (1.0 + s) / den


def moment_bound(moments: Mapping[float, float], p: float) -> float:
    """A bound ``v >= E |X - mu|**p`` from known central absolute moments.

    The moment of order ``p`` itself when it is supplied, the tightest valid
    bound. Otherwise ``M_q**(p/q)`` for the smallest supplied order ``q > p``,
    which bounds it by Lyapunov's inequality ``(E|Y|**p)**(1/p) <= (E|Y|**q)**(1/q)``;
    the smallest such ``q`` gives the smallest of these bounds.

    Parameters
    ----------
    moments : mapping
        ``{order: E |X - mu|**order}``, as in ``Context.moments``.
    p : float
        The order needed, ``p > 0``.

    Returns
    -------
    float
        The bound ``v``.

    Raises
    ------
    ValueError
        When no supplied order is at least ``p``.

    Examples
    --------
    >>> moment_bound({2.0: 4.0, 4.0: 48.0}, 2.0)
    4.0
    >>> moment_bound({2.0: 4.0, 4.0: 48.0}, 1.5)
    2.8284271247461903
    """
    have = sorted((float(q), float(m)) for q, m in (moments or {}).items())
    for q, m in have:
        if q == p:
            return m
    higher = [(q, m) for q, m in have if q > p]
    if not higher:
        msg = (
            f"a bound on the central absolute moment of order {p:g} needs that order or a higher one; "
            f"the context supplies orders {[q for q, _ in have]}."
        )
        raise ValueError(msg)
    q, m = higher[0]
    return m ** (p / q)


def _context_bound(ctx: Context, p: float) -> float:
    if not ctx.moments:
        msg = "this method reads central absolute moments from Context.moments, which supplies none."
        raise ValueError(msg)
    return moment_bound(ctx.moments, p)


# ── root-finding ────────────────────────────────────────────────────────────
def _f_fprime(block: np.ndarray, lam: np.ndarray, m: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    # f(m) = sum_i phi_p(block[i] - lam[i] m) and its derivative, one value per column of block
    z = block - lam[:, None] * m[None, :]
    f, d = _phi_dphi(z, p)
    d *= lam[:, None]
    return f.sum(axis=0), -d.sum(axis=0)


def _roots(block, lam, p, level, lo, hi, m, f_m=None, fp_m=None):
    # Roots of f(m) = level for the strictly decreasing f above, one per column, with [lo, hi] bracketing
    # each root. Newton steps, replaced by bisection when a step leaves the bracket; the search ends when a
    # Newton step is below _RTOL of the starting bracket. Returns the Newton root, the outward padding, the
    # converged mask, the final bracket, and the last evaluated point with f and f' there (a warm start).
    m = np.clip(m, lo, hi)
    tol = _RTOL * (hi - lo + np.abs(m))
    if f_m is None:
        f_m, fp_m = _f_fprime(block, lam, m, p)
    for it in range(_MAXIT + 1):
        g = f_m - level
        below = g > 0.0
        lo = np.where(below, m, lo)
        hi = np.where(below, hi, m)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = m - g / fp_m
            conv = np.abs(newton - m) <= tol
        if it == _MAXIT or conv.all():
            break
        bad = ~conv & ~((newton > lo) & (newton < hi))
        m = np.where(bad, 0.5 * (lo + hi), newton)
        f_m, fp_m = _f_fprime(block, lam, m, p)
    return newton, 2.0 * tol, conv, lo, hi, m, f_m, fp_m


def _phi_inverse(y: np.ndarray, p: float) -> np.ndarray:
    # the smallest u >= 0 found with phi_p(u) >= y, i.e. u + u^p/p >= e^y - 1, by bisection on [0, e^y - 1]
    c = np.expm1(np.maximum(np.asarray(y, dtype=np.float64), 0.0))
    lo = np.zeros_like(c)
    hi = c.copy()
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        ok = mid + mid * _pow_pm1(mid, p) / p >= c
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    return hi


def _level_set(x: np.ndarray, lam: float, p: float, level: float) -> tuple[np.ndarray, np.ndarray]:
    # Rows of x: [a, b] = {m : -level <= sum_i phi_p(lam (x_i - m)) <= level}, endpoints rounded outward.
    reps, n = x.shape
    lam_v = np.full(n, lam)
    # f >= n phi(lam D) at m = min x - D, so this radius brackets both roots
    radius = float(_phi_inverse(np.array([level / n]), p)[0]) / lam
    lo_out = np.empty(reps)
    hi_out = np.empty(reps)
    step = max(1, _BLOCK // (2 * n))
    for r0 in range(0, reps, step):
        xb = x[r0 : r0 + step]
        k = xb.shape[0]
        x2 = np.concatenate([xb, xb], axis=0)
        sign = np.repeat([1.0, -1.0], k)
        block = np.ascontiguousarray(lam * x2.T)
        lo = x2.min(axis=1) - radius
        hi = x2.max(axis=1) + radius
        root, pad, conv, lo, hi, *_ = _roots(block, lam_v, p, sign * level, lo, hi, x2.mean(axis=1))
        lower = np.where(conv[:k], root[:k] - pad[:k], lo[:k])
        upper = np.where(conv[k:], root[k:] + pad[k:], hi[k:])
        lo_out[r0 : r0 + k] = lower
        hi_out[r0 : r0 + k] = np.maximum(upper, lower)
    return lo_out, hi_out


def _m_estimate(x: np.ndarray, lam: float, p: float) -> tuple[np.ndarray, np.ndarray]:
    # Rows of x: a bracket [t_lo, t_hi] around the root of sum_i phi_p(lam (x_i - t)) = 0, rounded outward.
    reps, n = x.shape
    lam_v = np.full(n, lam)
    t_lo = np.empty(reps)
    t_hi = np.empty(reps)
    step = max(1, _BLOCK // n)
    for r0 in range(0, reps, step):
        xb = x[r0 : r0 + step]
        block = np.ascontiguousarray(lam * xb.T)
        lo, hi = xb.min(axis=1), xb.max(axis=1)  # f(min x) >= 0 >= f(max x)
        root, pad, conv, lo, hi, *_ = _roots(block, lam_v, p, np.zeros(xb.shape[0]), lo, hi, xb.mean(axis=1))
        t_lo[r0 : r0 + xb.shape[0]] = np.where(conv, root - pad, lo)
        t_hi[r0 : r0 + xb.shape[0]] = np.where(conv, root + pad, hi)
    return t_lo, t_hi


def _whole_line(reps: int) -> tuple[np.ndarray, np.ndarray]:
    return np.full(reps, -np.inf), np.full(reps, np.inf)


def _prepare(x) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if x.shape[1] < 1:
        msg = "a sample needs at least one observation."
        raise ValueError(msg)
    return x


# ── Catoni (2012), Proposition 2.4 ──────────────────────────────────────────
def catoni_interval(x, alpha: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Catoni's M-estimator interval under a variance bound (Catoni 2012, Proposition 2.4).

    With ``L = log(2/alpha)`` (so ``epsilon = alpha/2`` per side) and ``n > 2L``,
    the half-width is ``eta = sqrt(2 v L / (n - 2L))`` and the scale is
    ``a = sqrt(2 L / (n (v + eta**2)))``. The center is the root ``theta`` of
    ``sum_i psi(a (X_i - theta)) = 0``, with Catoni's widest influence function
    ``psi`` (eq. 2.2; :func:`p_catoni_influence` at ``p = 2``). Then
    ``|theta - mu| <= eta`` with probability at least ``1 - alpha``.

    Parameters
    ----------
    x : array_like, shape (reps, n) or (n,)
        One sample per row, i.i.d. with variance at most ``v``.
    alpha : float
        Error level in ``(0, 1)``.
    v : float
        Bound on the variance.

    Returns
    -------
    lower, upper : ndarray, shape (reps,)
        ``theta -/+ eta``, rounded outward. The whole real line when
        ``n <= 2 log(2/alpha)``, where the proposition gives no finite set; the
        singleton ``{X_1}`` when ``v = 0``.

    Examples
    --------
    >>> import numpy as np
    >>> x = 0.5 + 0.1 * np.arange(-6.0, 7.0)          # symmetric about 0.5, so theta = 0.5
    >>> lo, hi = catoni_interval(x, 0.1, 1.0)
    >>> L = np.log(20.0)
    >>> bool(np.isclose(hi[0] - 0.5, np.sqrt(2 * L / (13 - 2 * L)), rtol=1e-9))
    True
    """
    _check_alpha(alpha)
    _check_v(v)
    x = _prepare(x)
    reps, n = x.shape
    if v == 0.0:  # every observation equals the mean
        return x[:, 0].copy(), x[:, 0].copy()
    big_l = math.log(2.0 / alpha)
    if n <= 2.0 * big_l:
        return _whole_line(reps)
    eta = math.sqrt(2.0 * v * big_l / (n - 2.0 * big_l))
    scale = math.sqrt(2.0 * big_l / (n * (v + eta * eta)))
    t_lo, t_hi = _m_estimate(x, scale, 2.0)
    return t_lo - eta, t_hi + eta


# ── Wang and Ramdas (2023), Theorem 14 ──────────────────────────────────────
def _wr_bets(t: np.ndarray, alpha: float, p: float, v: float) -> np.ndarray:
    # eq. (50): lambda_t = (1/2) (2 p log(2/alpha) / (t v))^(1/p)
    return 0.5 * (2.0 * p * math.log(2.0 / alpha) / (t * v)) ** (1.0 / p)


def p_catoni_interval(x, alpha: float, p: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """The fixed-n p-Catoni interval: Theorem 14 of Wang and Ramdas (2023) with a constant bet.

    With the constant bet ``lambda = (1/2) (2 p L / (n v))**(1/p)``,
    ``L = log(2/alpha)`` (their tuning, eq. 50, at ``t = n``; the ``beta`` of Chen
    et al. 2021), the set is

        ``{m : |sum_i phi_p(lambda (X_i - m))| <= n v lambda**p / p + L}``

    (eq. 49 at ``t = n``). A constant bet is predictable, so Lemma 13's two
    processes are nonnegative supermartingales and the set covers ``mu`` with
    probability at least ``1 - alpha``. The function of ``m`` inside is
    continuous and strictly decreasing, so the set is an interval.

    Parameters
    ----------
    x : array_like, shape (reps, n) or (n,)
        One sample per row.
    alpha : float
        Error level in ``(0, 1)``.
    p : float
        Moment order, ``1 < p <= 2``.
    v : float
        Bound on ``E |X - mu|**p`` (Assumption 3, eq. 45).

    Returns
    -------
    lower, upper : ndarray, shape (reps,)
        The endpoints, rounded outward; the singleton ``{X_1}`` when ``v = 0``.
    """
    _check_alpha(alpha)
    _check_p(p)
    _check_v(v)
    x = _prepare(x)
    reps, n = x.shape
    if v == 0.0:
        return x[:, 0].copy(), x[:, 0].copy()
    lam = float(_wr_bets(np.array([float(n)]), alpha, p, v)[0])
    level = n * v * lam**p / p + math.log(2.0 / alpha)
    return _level_set(x, lam, p, level)


def _sequence_block(x: np.ndarray, alpha: float, p: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    reps, horizon = x.shape
    t = np.arange(1, horizon + 1, dtype=np.float64)
    lam = _wr_bets(t, alpha, p, v)
    level_t = v * np.cumsum(lam**p) / p + math.log(2.0 / alpha)
    # sum_{i<=t} phi(lam_i D) >= t phi(lam_t D), since lam_i >= lam_t, so this radius brackets both roots at t
    radius = _phi_inverse(level_t / t, p) / lam
    x2 = np.concatenate([x, x], axis=0)  # the first reps rows solve for the lower ends, the rest the upper
    sign = np.repeat([1.0, -1.0], reps)
    block = np.ascontiguousarray(lam[:, None] * x2.T)  # (horizon, 2 reps); row i - 1 holds lam_i X_i
    cmin = np.minimum.accumulate(x2, axis=1)
    cmax = np.maximum.accumulate(x2, axis=1)
    out = np.empty((2 * reps, horizon))
    m = x2[:, 0].copy()
    f_m = np.zeros(2 * reps)  # f_{t-1} and its derivative at m: empty sums before the first observation
    fp_m = np.zeros(2 * reps)
    for j in range(horizon):
        level = sign * level_t[j]
        lo = cmin[:, j] - radius[j]
        hi = cmax[:, j] + radius[j]
        rows = block[: j + 1]
        if np.any((m < lo) | (m > hi)):
            m = np.clip(m, lo, hi)
            f_m, fp_m = _f_fprime(rows, lam[: j + 1], m, p)
        else:  # f_t = f_{t-1} + phi(lam_t (X_t - m)): the new term alone updates f and f' at m
            new, d = _phi_dphi(block[j] - lam[j] * m, p)
            f_m = f_m + new
            fp_m = fp_m - lam[j] * d
        root, pad, conv, lo, hi, m, f_m, fp_m = _roots(rows, lam[: j + 1], p, level, lo, hi, m, f_m, fp_m)
        out[:, j] = np.where(conv, root - sign * pad, np.where(sign > 0.0, lo, hi))
    lower, upper = out[:reps], out[reps:]
    return lower, np.maximum(upper, lower)


def p_catoni_sequence(
    x, alpha: float, p: float, v: float, *, running_intersection: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The p-Catoni-style confidence sequence of Wang and Ramdas (2023), Theorem 14.

    With the bets of eq. (50), ``lambda_t = (1/2) (2 p L / (t v))**(1/p)``,
    ``L = log(2/alpha)``, the set after ``t`` observations is (eq. 49)

        ``{m : |sum_{i<=t} phi_p(lambda_i (X_i - m))| <= (v/p) sum_{i<=t} lambda_i**p + L}``,

    and the sets hold the mean at every ``t`` at once with probability at least
    ``1 - alpha``, under a constant conditional mean (Assumption 1, eq. 9) and
    ``E[|X_t - mu|**p | past] <= v`` (Assumption 3, eq. 45).

    Parameters
    ----------
    x : array_like, shape (reps, T) or (T,)
        One path per row.
    alpha : float
        Error level in ``(0, 1)``.
    p : float
        Moment order, ``1 < p <= 2``.
    v : float
        Bound on the conditional central ``p``-th moment.
    running_intersection : bool
        Report the running intersection of the sets (eq. 57), which keeps the
        time-uniform guarantee and is never wider. It may be empty on a path
        whose sets already lost the mean.

    Returns
    -------
    lower, upper : ndarray, shape (reps, T)
        Entry ``t - 1`` is the set after ``t`` observations, rounded outward.
        Each column is computed from scratch, which costs ``O(T**2)`` per path.
    """
    _check_alpha(alpha)
    _check_p(p)
    _check_v(v)
    x = _prepare(x)
    reps, horizon = x.shape
    if v == 0.0:
        first = np.repeat(x[:, :1], horizon, axis=1)
        return first, first.copy()
    step = max(1, _BLOCK // (2 * horizon))
    parts = [_sequence_block(x[r0 : r0 + step], alpha, p, v) for r0 in range(0, reps, step)]
    lower = np.concatenate([a for a, _ in parts])
    upper = np.concatenate([b for _, b in parts])
    if running_intersection:
        lower = np.maximum.accumulate(lower, axis=1)
        upper = np.minimum.accumulate(upper, axis=1)
    return lower, upper


# ── Chen, Jin, Li and Xu (2021), Theorem 2.6 ────────────────────────────────
def chen_catoni_condition(n: int, alpha: float, p: float, v: float) -> bool:
    """Whether hypothesis (2.14) of Chen et al. (2021), Theorem 2.6, holds at ``epsilon = alpha/2``.

    ``n >= ((2v + 1)/p)**(p/(p - 1)) * 2 p log(1/epsilon) / v``. The condition is not
    scale free: it keeps the roots of the proof within one unit of the mean.

    Parameters
    ----------
    n : int
        Sample size.
    alpha : float
        Error level in ``(0, 1)``.
    p : float
        Moment order, ``1 < p < 2``.
    v : float
        Bound on ``E |X - mu|**p``, positive.

    Returns
    -------
    bool
    """
    _check_alpha(alpha)
    _check_p(p, closed=False)
    if not v > 0.0:
        msg = f"the condition needs v > 0; got {v}."
        raise ValueError(msg)
    big_l = math.log(2.0 / alpha)
    return bool(n >= ((2.0 * v + 1.0) / p) ** (p / (p - 1.0)) * 2.0 * p * big_l / v)


def chen_catoni_interval(x, alpha: float, p: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """The generalized Catoni interval of Chen, Jin, Li and Xu (2021), Theorem 2.6.

    With ``epsilon = alpha/2``, ``L = log(1/epsilon)``, the scale of the proof
    ``beta = (1/2) (2 p L / (n v))**(1/p)``, and ``theta`` the root of
    ``sum_i phi_p(beta (X_i - theta)) = 0``, the theorem gives
    ``|theta - mu| < r`` with probability at least ``1 - alpha``, where

        ``r = 2 (2 p L / n)**((p - 1)/p) v**(1/p) / (p - (2 p L / (n v))**((p - 1)/p))``,

    provided hypothesis (2.14) holds (:func:`chen_catoni_condition`).

    Parameters
    ----------
    x : array_like, shape (reps, n) or (n,)
        One i.i.d. sample per row.
    alpha : float
        Error level in ``(0, 1)``.
    p : float
        Moment order, ``1 < p < 2`` (the theorem's range).
    v : float
        Bound on ``E |X - mu|**p``. The source states the theorem with ``v``
        equal to that moment; its proof uses ``v`` only as an upper bound, so
        any bound serves, with ``beta``, (2.14) and ``r`` evaluated at it.

    Returns
    -------
    lower, upper : ndarray, shape (reps,)
        ``theta -/+ r``, rounded outward; the whole real line where (2.14)
        fails; the singleton ``{X_1}`` when ``v = 0``.
    """
    _check_alpha(alpha)
    _check_p(p, closed=False)
    _check_v(v)
    x = _prepare(x)
    reps, n = x.shape
    if v == 0.0:
        return x[:, 0].copy(), x[:, 0].copy()
    if not chen_catoni_condition(n, alpha, p, v):
        return _whole_line(reps)
    big_l = math.log(2.0 / alpha)
    beta = 0.5 * (2.0 * p * big_l / (n * v)) ** (1.0 / p)
    s = (2.0 * p * big_l / (n * v)) ** ((p - 1.0) / p)
    r = 2.0 * (2.0 * p * big_l / n) ** ((p - 1.0) / p) * v ** (1.0 / p) / (p - s)
    t_lo, t_hi = _m_estimate(x, beta, p)
    return t_lo - r, t_hi + r


# ── Bubeck, Cesa-Bianchi and Lugosi (2013), Lemma 2 ─────────────────────────
def median_of_means_blocks(n: int, alpha: float) -> int:
    """The block count of the median-of-means lemma at ``delta = alpha/2``, or 0 where it gives no guarantee.

    ``k = floor(min(8 log(e**(1/8)/delta), n/2))`` (Bubeck et al. 2013, Lemma 2). The
    lemma's proof bounds each tail by ``exp(-k/8)``, which is at most ``delta``
    only when ``k >= 8 log(1/delta)``; that fails when the cap ``n/2`` binds
    below it, and 0 is returned.

    Parameters
    ----------
    n : int
        Sample size.
    alpha : float
        Error level in ``(0, 1)``; each tail gets ``alpha/2``.

    Returns
    -------
    int
        ``k``, or 0.

    Examples
    --------
    >>> median_of_means_blocks(64, 0.1), median_of_means_blocks(40, 0.1)
    (24, 0)
    """
    _check_alpha(alpha)
    delta = alpha / 2.0
    k = math.floor(min(1.0 + 8.0 * math.log(1.0 / delta), n / 2.0))  # 8 log(e^(1/8)/delta) = 1 + 8 log(1/delta)
    return k if k >= 8.0 * math.log(1.0 / delta) else 0


def median_of_means_interval(x, alpha: float, p: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Median of means, two-sided (Bubeck, Cesa-Bianchi and Lugosi 2013, Lemma 2).

    The first ``k N`` observations, ``k`` from :func:`median_of_means_blocks` and
    ``N = floor(n/k)``, form ``k`` consecutive blocks; the center is the median of
    the block means and the radius is

        ``(12 v)**(1/p) * (16 log(e**(1/8)/delta) / n)**((p - 1)/p)``,

    at ``delta = alpha/2`` per side, with ``1 + epsilon = p`` in the source's
    notation.

    Parameters
    ----------
    x : array_like, shape (reps, n) or (n,)
        One i.i.d. sample per row.
    alpha : float
        Error level in ``(0, 1)``.
    p : float
        Moment order, ``1 < p <= 2``.
    v : float
        Bound on ``E |X - mu|**p``.

    Returns
    -------
    lower, upper : ndarray, shape (reps,)
        The whole real line when ``n`` is too small for the lemma.

    Examples
    --------
    >>> import numpy as np
    >>> lo, hi = median_of_means_interval(np.arange(64.0) / 64.0, 0.1, 2.0, 1.0)
    >>> r = np.sqrt(12.0) * np.sqrt(16.0 * (0.125 + np.log(20.0)) / 64.0)
    >>> bool(np.allclose([lo[0], hi[0]], [0.3671875 - r, 0.3671875 + r], rtol=1e-12))
    True
    """
    _check_alpha(alpha)
    _check_p(p)
    _check_v(v)
    x = _prepare(x)
    reps, n = x.shape
    k = median_of_means_blocks(n, alpha)
    if k == 0:
        return _whole_line(reps)
    size = n // k
    centre = np.median(x[:, : k * size].reshape(reps, k, size).mean(axis=2), axis=1)
    big_l = 0.125 + math.log(2.0 / alpha)
    r = (12.0 * v) ** (1.0 / p) * (16.0 * big_l / n) ** ((p - 1.0) / p)
    return centre - r, centre + r


# ── registrations ───────────────────────────────────────────────────────────
_V_NOTE = (
    "v is read from Context.moments: the law's exact central absolute moment of order {p} when supplied (the "
    "tightest valid bound), else the Lyapunov bound M_q^({p}/q) from the smallest supplied order q > {p}. "
)
_FAMILY = {
    "assumes": ("finite-variance",),
    "needs": ("moments",),
    "vectorized": True,
    "nested_in_alpha": False,
    "translation_equivariant": True,
    "symmetric": True,
}


def _catoni_example() -> dict:
    x = [0.5 + 0.1 * k for k in range(-6, 7)]
    big_l = math.log(20.0)
    eta = math.sqrt(2.0 * big_l / (13.0 - 2.0 * big_l))
    return {"x": x, "alpha": 0.1, "ctx": {"moments": {2.0: 1.0}}, "lower": 0.5 - eta, "upper": 0.5 + eta,
            "tol": 1e-9}


def _mom_example() -> dict:
    r = math.sqrt(12.0) * math.sqrt(16.0 * (0.125 + math.log(20.0)) / 64.0)
    return {"x": [k / 64.0 for k in range(64)], "alpha": 0.1, "ctx": {"moments": {2.0: 1.0}},
            "lower": 0.3671875 - r, "upper": 0.3671875 + r, "tol": 1e-12}


@register(
    "catoni-ci",
    kind="interval",
    guarantee="conservative",
    reference=_CATONI,
    implementation=f"transcribed: {_CATONI}, Proposition 2.4 (its first scale choice) and eq. (2.2); {_PORTED}",
    label="Catoni, known variance",
    dependence="iid",
    guarantee_ref="Catoni (2012), Proposition 2.4",
    min_moment_order=2.0,
    scale_equivariant=True,
    cost_tier="T1a",
    endpoint_tol=1e-9,
    examples=(_catoni_example(),),
    notes=(
        "v is Context.moments[2], the law's exact variance, the tightest valid bound. epsilon = alpha/2 per side; "
        "eta = sqrt(2 v L/(n - 2L)) and the scale sqrt(2 L/(n (v + eta^2))), L = log(2/alpha): the proposition's "
        "first choice, which gives the smaller radius. Its epsilon-free second choice, the scale sqrt(2/(n v)), is "
        "not registered. The center is the M-estimator with the widest influence function log(1 + x + x^2/2), "
        "found by safeguarded Newton and bracketed outward. The center depends on alpha, so sets at two levels "
        "need not nest; the half-width grows as alpha falls. At n <= 2 log(2/alpha) the proposition gives no "
        f"finite set and the method returns {_WHOLE_LINE}."
    ),
    **_FAMILY,
)
def catoni_ci(x, alpha, ctx):
    """Catoni's interval at the law's variance; see :func:`catoni_interval`."""
    return catoni_interval(x, alpha, _context_bound(ctx, 2.0))


def _p_catoni_ci(p: float) -> Callable[[np.ndarray, float, Context], tuple[np.ndarray, np.ndarray]]:
    def fn(x, alpha, ctx):
        return p_catoni_interval(x, alpha, p, _context_bound(ctx, p))

    fn.__name__ = f"p_catoni_ci_p{p:g}".replace(".", "_")
    fn.__doc__ = f"The fixed-n p-Catoni interval at p = {p:g}; see :func:`p_catoni_interval`."
    return fn


def _p_catoni_cs(p: float, ri: bool) -> Callable[[np.ndarray, float, Context], tuple[np.ndarray, np.ndarray]]:
    def fn(x, alpha, ctx):
        return p_catoni_sequence(x, alpha, p, _context_bound(ctx, p), running_intersection=ri)

    fn.__name__ = f"p_catoni_cs_p{p:g}{'_ri' if ri else ''}".replace(".", "_")
    fn.__doc__ = (
        f"The p-Catoni-style confidence sequence at p = {p:g}"
        + (", running intersection" if ri else "")
        + "; see :func:`p_catoni_sequence`."
    )
    return fn


def _median_of_means(p: float) -> Callable[[np.ndarray, float, Context], tuple[np.ndarray, np.ndarray]]:
    def fn(x, alpha, ctx):
        return median_of_means_interval(x, alpha, p, _context_bound(ctx, p))

    fn.__name__ = f"median_of_means_ci_p{p:g}".replace(".", "_")
    fn.__doc__ = f"Median of means at p = {p:g}; see :func:`median_of_means_interval`."
    return fn


_ORDER_NOTE = {
    2.0: (
        "p = 2 needs a variance bound. On a law with a finite variance it uses the tightest bound supplied by the "
        "law, and its "
        "width shrinks like n^(-1/2). "
    ),
    1.5: (
        "p = 1.5 suits laws with tail index 2 (Student t with 2 degrees of freedom, Pareto with shape 2), whose "
        "variance is infinite. On a law with a finite variance its assumption is weaker than the bound supplied "
        "by the law, and its "
        "width shrinks like n^(-1/3). It is declared to assume a finite variance only because no registered "
        "assumption names a finite moment of order below 2. "
    ),
}

for _p in (2.0, 1.5):
    register(
        f"p-catoni-ci-p{_p:g}",
        kind="interval",
        guarantee="conservative",
        reference=f"{_WR}; the bet is the beta of {_CHEN}",
        implementation=(
            f"transcribed: {_WR}, Lemma 13, Theorem 14, eqs. (45), (46), (49), with the bet of eq. (50) held at "
            f"t = n; {_PORTED}"
        ),
        label=f"p-Catoni CI (Wang-Ramdas), p={_p:g}",
        dependence="martingale",
        guarantee_ref=f"{_WR}, Theorem 14 with the constant bet sequence lambda_t = lambda",
        min_moment_order=_p,
        scale_equivariant=True,
        cost_tier="T1a",
        endpoint_tol=1e-9,
        notes=(
            _V_NOTE.format(p=f"{_p:g}")
            + _ORDER_NOTE[_p]
            + "The constant bet lambda = (1/2)(2 p log(2/alpha)/(n v))^(1/p) and the threshold "
            "n v lambda^p/p + log(2/alpha), alpha/2 per side; a constant bet is predictable, so Lemma 13's "
            "processes are nonnegative supermartingales and Theorem 14's set at t = n covers at level 1 - alpha. "
            "The influence function is the widest, eq. (46). Valid under a constant conditional mean when v bounds "
            "the conditional moment (Assumptions 1 and 3). The bet and the threshold depend on alpha, so sets at "
            "two levels need not nest. Endpoints by safeguarded Newton, vectorized over samples and rounded "
            "outward: about 8e-5 s per sample at n = 1000 on one laptop core."
        ),
        **_FAMILY,
    )(_p_catoni_ci(_p))
    register(
        f"p-catoni-cs-p{_p:g}",
        kind="sequence",
        guarantee="time-uniform",
        reference=_WR,
        implementation=f"transcribed: {_WR}, Lemma 13, Theorem 14, eqs. (45), (46), (49), (50); {_PORTED}",
        label=f"p-Catoni CS (Wang-Ramdas), p={_p:g}",
        dependence="martingale",
        guarantee_ref=f"{_WR}, Theorem 14",
        min_moment_order=_p,
        scale_equivariant=True,
        cost_tier="T3",
        endpoint_tol=1e-9,
        notes=(
            _V_NOTE.format(p=f"{_p:g}")
            + _ORDER_NOTE[_p]
            + "The set at t is Theorem 14's CI_t with the bets of eq. (50), not intersected over time. Valid under "
            "a constant conditional mean when v bounds the conditional moment (Assumptions 1 and 3). Each time's "
            "set is solved afresh by safeguarded Newton from the previous time's endpoints, so a path of length T "
            "costs O(T^2). Measured on one laptop core: 0.26 to 0.33 s for 400 paths at T = 200, 0.014 s per path "
            "at T = 1000, so about 1.4 s per path at T = 10^4. The bets depend on alpha, so sets at two levels "
            "need not nest."
        ),
        **_FAMILY,
    )(_p_catoni_cs(_p, False))
    register(
        f"p-catoni-cs-p{_p:g}-ri",
        kind="sequence",
        guarantee="time-uniform",
        reference=_WR,
        implementation=(
            f"transcribed: {_WR}, Theorem 14, eqs. (49), (50), and the running intersection of eq. (57); "
            f"{_PORTED}"
        ),
        label=f"p-Catoni CS (Wang-Ramdas), p={_p:g}, running intersection",
        dependence="martingale",
        guarantee_ref=f"{_WR}, Theorem 14 and Section 10.3, eq. (57)",
        min_moment_order=_p,
        variant_of=f"p-catoni-cs-p{_p:g}",
        variant="favorable",
        scale_equivariant=True,
        running_intersection=True,
        cost_tier="T3",
        endpoint_tol=1e-9,
        notes=(
            _V_NOTE.format(p=f"{_p:g}")
            + f"The running intersection of the sets of p-catoni-cs-p{_p:g}: the largest lower end and the "
            "smallest upper end so far. Scored from the first observation on, it misses the mean on exactly the "
            "paths where the plain sequence does, and it is never wider. The source notes it may be empty; that "
            "happens only on a path that has already missed, and the metrics count an empty set as a miss of "
            "width zero."
        ),
        **_FAMILY,
    )(_p_catoni_cs(_p, True))
    register(
        f"median-of-means-ci-p{_p:g}",
        kind="interval",
        guarantee="conservative",
        reference=_BCL,
        implementation=f"transcribed: {_BCL}, Lemma 2, two-sided at delta = alpha/2 per side; {_PORTED}",
        label=f"median of means (Bubeck et al.), p={_p:g}",
        dependence="iid",
        guarantee_ref=f"{_BCL}, Lemma 2",
        min_moment_order=_p,
        scale_equivariant=True,
        cost_tier="T0",
        examples=(_mom_example(),) if _p == 2.0 else (),
        notes=(
            _V_NOTE.format(p=f"{_p:g}")
            + _ORDER_NOTE[_p]
            + "k = floor(min(8 log(e^(1/8)/delta), n/2)) consecutive blocks of N = floor(n/k) observations (the "
            "last n - kN unused), the median of the block means (the mean of the two middle ones when k is even), "
            "and the radius (12 v)^(1/p) (16 log(e^(1/8)/delta)/n)^((p - 1)/p), delta = alpha/2. The lemma's proof "
            "needs k >= 8 log(1/delta); where the cap n/2 binds below that, the method returns "
            f"{_WHOLE_LINE} (at alpha = 0.1 that is n < 48). The block count depends on alpha, so sets at two "
            "levels need not nest."
        ),
        **_FAMILY,
    )(_median_of_means(_p))


@register(
    "chen-catoni-ci-p1.5",
    kind="interval",
    guarantee="conservative",
    reference=_CHEN,
    implementation=(
        f"transcribed: {_CHEN}, Theorem 2.6 with hypothesis (2.14) and the beta of its proof; {_PORTED}"
    ),
    label="generalized Catoni (Chen et al.), p=1.5",
    dependence="iid",
    guarantee_ref=f"{_CHEN}, Theorem 2.6",
    min_moment_order=1.5,
    scale_equivariant=False,
    cost_tier="T1a",
    endpoint_tol=1e-9,
    notes=(
        _V_NOTE.format(p="1.5")
        + _ORDER_NOTE[1.5]
        + "The theorem is stated for 1 < p < 2, so no p = 2 member is registered (catoni-ci covers p = 2). "
        "epsilon = alpha/2; beta = (1/2)(2 p log(1/epsilon)/(n v))^(1/p), the choice in the proof; the center is "
        "the root of sum phi(beta (X_i - theta)) = 0 with the widest influence function; the radius is the "
        "theorem's. The source states the theorem with v equal to the central moment; its proof uses v only "
        "through E|X - theta|^p <= 2^(p - 1)(v + |m - theta|^p), so a bound serves, with beta, (2.14) and the "
        "radius evaluated at it. Where hypothesis (2.14) fails the method returns "
        f"{_WHOLE_LINE}. (2.14) is not scale free, and neither is the interval."
    ),
    **_FAMILY,
)
def chen_catoni_ci_p15(x, alpha, ctx):
    """The generalized Catoni interval at p = 1.5; see :func:`chen_catoni_interval`."""
    return chen_catoni_interval(x, alpha, 1.5, _context_bound(ctx, 1.5))
