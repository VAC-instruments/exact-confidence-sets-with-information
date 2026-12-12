"""Resampling intervals: the BCa bootstrap.

A 1-D sample array, a statistic callable and a random generator go in, and
``(theta, lo, hi)`` comes out: the point estimate on the full sample, then the
interval. Nothing here uses e-processes: the interval is a plain frequentist
one for any scalar statistic.

scipy.stats.bootstrap(method='BCa') is the standard implementation. By default
it holds every bootstrap resample at once, an ``(n_resamples x n)`` array, and
every jackknife sample at once, an ``(n x (n - 1))`` array. This implementation
draws the bootstrap resamples and the jackknife samples one at a time, so its
memory grows linearly in ``n``. The jackknife still evaluates the statistic
``n`` times on ``n - 1`` values, so for the mean its time grows as ``n**2``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import norm as _norm

__all__ = ["bca_bootstrap_ci"]


def bca_bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    *,
    n_boot: int = 2000,
    level: float = 0.95,
) -> tuple[float, float, float]:
    r"""Bias-corrected and accelerated (BCa) bootstrap interval (Efron, JASA 1987).

    With ``theta = statistic(values)`` and bootstrap replicates
    ``theta*_1, ..., theta*_B`` from resampling ``values`` with replacement,
    the bias correction is read off the bootstrap distribution,

        z0 = Phi^{-1}( #{b : theta*_b < theta} / B ),

    and the acceleration off the jackknife values
    ``theta_(i) = statistic(values with entry i deleted)``, with mean ``jbar``:

        a = sum_i (jbar - theta_(i))^3 / ( 6 [ sum_i (jbar - theta_(i))^2 ]^{3/2} ).

    The interval endpoints are the bootstrap quantiles at the adjusted positions

        q(z) = Phi( z0 + (z0 + z) / (1 - a (z0 + z)) )

    evaluated at ``z = Phi^{-1}((1 - level)/2)`` and ``z = Phi^{-1}((1 + level)/2)``;
    both reduce to the percentile interval when ``z0 = a = 0``. When the
    bias-correction proportion is degenerate (0 or 1 — e.g. a constant sample),
    the function falls back to the percentile interval rather than returning
    ``nan``.

    Parameters
    ----------
    values : ndarray, shape (m,)
        The 1-D sample to resample; ``m >= 2``.
    statistic : callable
        Maps a 1-D sample array to a scalar.
    rng : numpy.random.Generator
        Explicit generator driving the bootstrap resamples; the jackknife is
        deterministic.
    n_boot : int, optional
        Number of bootstrap resamples ``B``.
    level : float, optional
        Two-sided coverage level of the interval.

    Returns
    -------
    tuple of float
        ``(theta, lo, hi)``: the point estimate on the full sample, then the
        interval.

    Raises
    ------
    ValueError
        If ``values`` has fewer than 2 entries.
    """
    v = np.asarray(values, dtype=float)
    m = v.size
    if m < 2:
        raise ValueError(f"need at least 2 values, got {m}")
    theta = float(statistic(v))
    boot = np.array([float(statistic(v[rng.integers(0, m, size=m)])) for _ in range(n_boot)])

    prop = float(np.mean(boot < theta))
    if prop <= 0.0 or prop >= 1.0:
        lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
        return theta, float(lo), float(hi)
    z0 = _norm.ppf(prop)
    jack = np.array([float(statistic(np.delete(v, i))) for i in range(m)])
    jbar = jack.mean()
    denom = 6.0 * (np.sum((jbar - jack) ** 2) ** 1.5)
    a = 0.0 if denom == 0 else float(np.sum((jbar - jack) ** 3) / denom)
    zl, zu = _norm.ppf((1 - level) / 2), _norm.isf((1 - level) / 2)
    q = [
        _norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in (zl, zu)
    ]
    lo, hi = np.quantile(boot, np.clip(q, 0.0, 1.0))
    return theta, float(lo), float(hi)
