"""The extremal two-point bet: spending the budget without inverting the null law.

On general ``[0, 1]`` observations the exhausted-budget threshold is unavailable,
because the null law of the statistic is withheld. :mod:`conf_fiber.lattice` recovers
it on ``{0, 1}`` data by enumeration and there is no sound generic substitute.

This module takes the other route. Rather than finding a threshold that spends
the budget, it designs a **bet** whose wealth arrives at the granted budget
exactly on the event the most powerful terminal test would reject. The threshold
stays at Markov, and validity is then by construction: every factor is affine in
the observation with a mean-``m`` increment and a nonnegative predictable
fraction, so the wealth is mean one under *every* law with the candidate mean. No
certificate is needed and no level is split.

The design object is the two-point family, which is what makes it exact rather
than asymptotic. Matching the candidate mean and the predictable variance pins a
two-point law -- the extreme point of the moment class at that ``(m, v)`` -- under
which the terminal statistic depends on the sample through its up-atom count
alone. The conditional rejection probability is then a binomial tail with a
randomized boundary, and the betting fraction is its exact finite difference.

Where it stands
---------------
Measured for this implementation, at ``alpha = 0.05``:

- **1.5 to 7.1x narrower** than the granted-budget member of
  :func:`conf_fiber.bounded_mean_interval`, over 8 cells spanning ``n * var`` from
  0.11 to 25 (four laws, two horizons).
- **Within one percent** of the randomized Gaussian-efficient interval in mean
  width on five Beta laws (Beta(1, 1), (2, 5), (0.5, 0.5), (10, 30) and
  (0.5, 5)) at ``n`` = 100, 400 and 1000. On the strongly skewed Beta(0.5, 50)
  the two differ by a few percent at ``n`` = 100, 300 and 400, in either
  direction: the Gaussian-efficient interval is about 5 percent wider at
  ``n = 100``, and this member 3 to 4 percent wider at ``n`` = 300 and 400.
  At ``n = 1000`` they agree to within one percent.
- **Coverage 0.9497** against nominal 0.95 on the tightest cell measured
  (Bernoulli(1/2), ``n = 100``), over 3,000 replicates, ``z = -0.08``. The
  deterministic inversion reads 0.9633 on the same cell (``z = +3.35``), which is
  why ``randomized=True`` is the default: the deterministic rule leaves a residue
  the randomized one spends.

Reported by the source paper: against the randomized Gaussian-efficient interval
on matched paths, both under the randomized inversion, the member is narrower on
both lattice laws, Bernoulli(1/2) and Bernoulli(1/10), at every horizon measured
and agrees with it to within seven parts in a thousand on both continuous laws,
Beta(1, 1) and Beta(10, 30); a third rung matching the skewness returns the same
interval to within 0.33 percent on eight real columns at two horizons. The
continuous-law agreement is reproduced here to within one percent at ``n`` =
100, 400 and 1000. The lattice-law result and the third rung are **not
independently reproduced here**.

Attribution
-----------
The Gaussian design calculation this is the exact finite-sample counterpart of
is Martinez-Taboada & Ramdas. The two-horse construction underneath is Ryu &
Bhatt (IEEE Trans. Inform. Theory 70(10):7143-7161, 2024). The two-point
extremal instantiation and its inversion are this library's.
"""

from __future__ import annotations

import numpy as np
from scipy.special import bdtrc, bdtrik, gammaln, xlog1py, xlogy

from .interval import Interval
from .threshold import budget_nats

__all__ = [
    "predictable_variance",
    "two_point_atoms",
    "extremal_two_point_interval",
]

_EPS = 1e-9
_TINY = 1e-300


def predictable_variance(x: np.ndarray) -> np.ndarray:
    """The predictable variance sequence ``v_0, ..., v_{n-1}``.

    Each ``v_{t}`` uses observations strictly before ``t``, which is what keeps
    the betting fraction predictable and the wealth a martingale. Anchored at the
    uninformative ``(1/2, 1/4)`` so the first bet is defined.

    Examples
    --------
    >>> import numpy as np
    >>> v = predictable_variance(np.array([0.2, 0.4, 0.6]))
    >>> v.shape
    (3,)
    >>> float(v[0])
    0.25
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    t = np.arange(1, n + 1, dtype=np.float64)
    mu_post = (0.5 + np.cumsum(x)) / (t + 1.0)
    mu_prev = np.concatenate([[0.5], mu_post[:-1]])
    v_post = (0.25 + np.cumsum((x - mu_prev) ** 2)) / (t + 1.0)
    return np.concatenate([[0.25], v_post[:-1]])


def two_point_atoms(m: float, v: float) -> tuple[float, float, float]:
    """The two-point law with mean ``m`` and variance ``v``, clipped into ``[0, 1]``.

    Returns ``(a, b, w)``: the down-atom, the up-atom, and the probability of the
    up-atom. Symmetric where it fits; where a symmetric pair would leave the unit
    interval, one atom moves to the boundary and the other moves to keep both
    moments exact.

    Examples
    --------
    >>> a, b, w = two_point_atoms(0.5, 0.04)
    >>> round(a, 3), round(b, 3), round(w, 3)
    (0.3, 0.7, 0.5)
    >>> a, b, w = two_point_atoms(0.1, 0.05)      # symmetric pair would go negative
    >>> round(a, 6)
    0.0
    """
    v = float(np.clip(v, 1e-12, m * (1.0 - m) - 1e-12))
    h = float(np.sqrt(v))
    a, b = m - h, m + h
    if a < 0.0:
        a, b = 0.0, m + v / m
    if b > 1.0:
        b, a = 1.0, m - v / (1.0 - m)
    a = float(np.clip(a, 0.0, m))
    b = float(np.clip(b, m, 1.0))
    w = (m - a) / max(b - a, _TINY)
    return a, b, float(w)


# The hot path runs ~3 binomial evaluations per observation per bisection step,
# so it uses the raw Cephes routines rather than the frozen-distribution
# machinery: `bdtrc` is ~19x faster than `binom.sf` and `bdtrik` ~6x than
# `binom.isf`, with no disagreement over 500 random arguments. At n = 1000 that
# is the difference between a 13-second call and a usable one.


def _sf(k: float, n: int, w: float) -> float:
    """``P(X > k)`` for ``X ~ Bin(n, w)``, defined at ``k < 0`` and ``k >= n``."""
    if k < 0.0:
        return 1.0
    if k >= n:
        return 0.0
    return float(bdtrc(k, n, w))


def _pmf(k: float, n: int, w: float) -> float:
    """``P(X = k)`` for ``X ~ Bin(n, w)``, zero outside the support."""
    if k < 0.0 or k > n:
        return 0.0
    k = float(k)
    log_p = (
        gammaln(n + 1.0)
        - gammaln(k + 1.0)
        - gammaln(n - k + 1.0)
        + xlogy(k, w)
        + xlog1py(n - k, -w)
    )
    return float(np.exp(log_p))


def _randomized_lattice_inverse(p: float, n_left: int, w: float) -> tuple[int, float]:
    """``(j, gamma)`` with ``P(S > j) + gamma * P(S = j) = p`` for ``S ~ Bin(n_left, w)``.

    The randomized boundary of the most powerful terminal test at size ``p``.
    """
    j = int(np.clip(np.ceil(bdtrik(1.0 - p, n_left, w)), 0, n_left))
    pk = _pmf(j, n_left, w)
    above = _sf(j, n_left, w)
    gam = float(np.clip((p - above) / pk, 0.0, 1.0)) if pk > 0.0 else 0.0
    return j, gam


def _extremal_wealth(
    x: np.ndarray, v_prev: np.ndarray, m: float, alpha: float, *, upper: bool
) -> float:
    """Terminal wealth of the variance-adaptive two-point exhausted-budget bet."""
    n = x.size
    m = float(np.clip(m, _EPS, 1.0 - _EPS))
    side_alpha = alpha / 2.0
    y = x if upper else 1.0 - x
    mm = m if upper else 1.0 - m
    cap = 1.0 / side_alpha

    wealth = 1.0
    for t in range(n):
        n_left = n - t
        p = float(np.clip(side_alpha * wealth, _TINY, 1.0))
        if not 0.0 < p < 1.0:
            break
        a, b, w = two_point_atoms(mm, float(v_prev[t]))
        spread = b - a
        j, gam = _randomized_lattice_inverse(p, n_left, w)
        if n_left > 1:
            up = _sf(j - 1, n_left - 1, w) + gam * _pmf(j - 1, n_left - 1, w)
            dn = _sf(j, n_left - 1, w) + gam * _pmf(j, n_left - 1, w)
        else:
            up = (1.0 if j - 1 < 0 else 0.0) + gam * (1.0 if j - 1 == 0 else 0.0)
            dn = (1.0 if j < 0 else 0.0) + gam * (1.0 if j == 0 else 0.0)
        frac = (up - dn) / (p * max(spread, _TINY))
        frac = float(np.clip(frac, 0.0, 1.0 / mm))
        wealth = max(wealth * (1.0 + frac * (float(y[t]) - mm)), 0.0)
    return float(min(wealth, cap * 1e6))


def _smallest_accepted(reject, tol: float = 1e-9, iters: int = 48) -> float:
    """Smallest ``m`` the one-sided test does not reject, by bisection."""
    lo, hi = _EPS, 1.0 - _EPS
    if not reject(lo):
        return _EPS
    if reject(hi):
        return 1.0 - _EPS
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if reject(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return hi


def extremal_two_point_interval(
    x: np.ndarray,
    alpha: float = 0.05,
    *,
    randomized: bool = True,
    rng: np.random.Generator | None = None,
) -> Interval:
    """The extremal two-point bet's interval for a mean on ``[0, 1]``.

    Valid on **general** bounded observations, where no exact threshold exists:
    the bet is designed so the budget is spent without inverting the null law,
    and validity comes from the martingale property instead of a certificate.

    Parameters
    ----------
    x : ndarray, shape (n,)
        Observations in ``[0, 1]``.
    alpha : float, optional
    randomized : bool, optional
        Whether to use the uniformly randomized Markov calibration, which spends
        the residue the deterministic rule leaves and is licensed at a fixed
        horizon. Default True; the deterministic rule over-covers on continuous
        laws at small samples.
    rng : numpy.random.Generator, optional
        Source for the two calibration draws. Supply one for reproducibility;
        the interval is a random set when ``randomized`` is True, which is the
        point of it.

    Returns
    -------
    Interval

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> x = rng.beta(2.0, 5.0, 200)
    >>> iv = extremal_two_point_interval(x, 0.05, rng=np.random.default_rng(1))
    >>> bool(iv.lower < x.mean() < iv.upper)
    True
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        msg = "x must contain at least one observation."
        raise ValueError(msg)
    if np.any(x < 0.0) or np.any(x > 1.0):
        msg = "extremal_two_point_interval needs observations in [0, 1]; got a value outside."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)

    v_prev = predictable_variance(x)
    if randomized:
        gen = np.random.default_rng() if rng is None else rng
        u_plus, u_minus = float(gen.random()), float(gen.random())
    else:
        u_plus = u_minus = 1.0
    thr_plus = 2.0 * u_plus / alpha
    thr_minus = 2.0 * u_minus / alpha
    rtol = 1.0 - 1e-9

    lo = _smallest_accepted(
        lambda m: _extremal_wealth(x, v_prev, m, alpha, upper=True) >= thr_plus * rtol
    )
    hi = 1.0 - _smallest_accepted(
        lambda z: _extremal_wealth(x, v_prev, 1.0 - z, alpha, upper=False) >= thr_minus * rtol
    )
    hi = max(hi, lo)
    mu = float(x.mean())
    return Interval(
        lower=lo,
        upper=hi,
        center=mu,
        half_width=0.5 * (hi - lo),
        alpha=float(alpha),
        budget_nats=budget_nats(alpha),
        rule="extremal-2pt-randomized" if randomized else "extremal-2pt",
        guarantee=(
            "coverage >= 1 - alpha on ANY law with support in [0, 1]: the wealth is "
            "mean one under every law with the candidate mean, by construction, so "
            "no threshold certificate is required. Fixed horizon only"
            + ("; the set is randomized." if randomized else ".")
        ),
    )
