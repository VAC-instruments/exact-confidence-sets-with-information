"""Composition: one budget spent across coordinates, across sources, or both.

The composition laws are what the fiber view buys over treating each
construction separately. In every case the rule is the same — take a weighted
geometric mean of the component e-processes and divide by its own partition
function — and only the index set changes.

Across ``d`` coordinates that gives an ellipsoid instead of a Bonferroni
hyperrectangle. Across ``k`` independent sources it recovers the full pooled
efficiency at a single allowance, and exposes a **coincidence bonus**: a Jensen
gap that is zero when the sources agree and grows as they diverge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln
from scipy.stats import chi2, norm

__all__ = [
    "mixed_eprocess",
    "bonferroni_vs_ellipsoid_volume_ratio",
    "ellipsoid_radius",
    "coincidence_bonus",
    "PoolLedger",
    "pool_sources",
]


def mixed_eprocess(
    log_component_evalues: np.ndarray,
    weights: np.ndarray,
    log_partition: float,
) -> np.ndarray:
    r"""``log E^a = sum_i a_i log E^(i) - log Z(a)``: the mixed e-process.

    The weighted geometric mean of component e-processes, renormalized by its
    own partition function so the result is again a unit-mean e-value.

    Admissibility: ``sum_i a_i <= 1`` in general. Under independence of the
    components the partition function factorizes and any non-negative ``a`` is
    admissible.

    Parameters
    ----------
    log_component_evalues : ndarray, shape (..., d)
        ``log E^(i)`` per component, in nats.
    weights : ndarray, shape (d,)
        Non-negative mixing weights ``a``.
    log_partition : float
        ``log Z(a)``, the normalizer.

    Returns
    -------
    ndarray, shape (...)
    """
    logs = np.asarray(log_component_evalues, dtype=np.float64)
    a = np.asarray(weights, dtype=np.float64).ravel()
    if logs.shape[-1] != a.size:
        msg = f"weights has {a.size} entries but the last axis of the input is {logs.shape[-1]}."
        raise ValueError(msg)
    if np.any(a < 0.0):
        msg = "mixing weights must be non-negative."
        raise ValueError(msg)
    return logs @ a - float(log_partition)


def ellipsoid_radius(d: int, alpha: float, *, calibrated: bool = True) -> float:
    r"""Radius of the ``d``-dimensional confidence set, in Mahalanobis units.

    ``calibrated=True`` returns ``sqrt(chi2_d(1 - alpha))``, the threshold
    pinned by inverting the coverage identity — coverage exactly ``1 - alpha``.
    ``calibrated=False`` returns the dimension-free radius
    ``sqrt(2 log(1 / alpha))``. On Gaussian data with known covariance its
    coverage is ``P(chi2_d <= 2 log(1 / alpha))``, which at every level is above
    ``1 - alpha`` at ``d = 1``, exactly ``1 - alpha`` at ``d = 2`` and below
    ``1 - alpha`` at every ``d >= 3`` (0.888 at ``d = 3`` and ``alpha = 0.05``).

    Examples
    --------
    >>> round(ellipsoid_radius(10, 0.05), 6)
    4.278672
    >>> round(ellipsoid_radius(10, 0.05, calibrated=False), 6)
    2.447747
    """
    if d < 1:
        msg = f"d must be a positive integer; got {d!r}."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    if calibrated:
        return float(math.sqrt(chi2.isf(alpha, d)))
    return float(math.sqrt(2.0 * -math.log(alpha)))


def bonferroni_vs_ellipsoid_volume_ratio(d: int, alpha: float) -> float:
    r"""Volume of the calibrated ellipsoid over the Bonferroni hyperrectangle.

        (V_d / 2^d) * ( sqrt(chi2_d(1-alpha)) / z_{alpha/(2d)} )^d,
        V_d = pi^{d/2} / Gamma(d/2 + 1)

    The super-exponentially decaying ball-to-box factor dominates the growing
    per-coordinate width factor, so the ratio decays super-exponentially in
    ``d``.

    For ``d >= 2`` and ``alpha <= 0.5``, the ellipsoid reaches **further along
    each coordinate axis** than the box, and still occupies a
    super-exponentially smaller volume, because it excludes the box's
    high-dimensional corners.

    Returns
    -------
    float
        The volume ratio, computed in log space.

    Examples
    --------
    >>> f"{bonferroni_vs_ellipsoid_volume_ratio(10, 0.05):.4e}"
    '1.6861e-01'
    >>> f"{bonferroni_vs_ellipsoid_volume_ratio(50, 0.05):.4e}"
    '1.1395e-08'
    """
    if d < 1:
        msg = f"d must be a positive integer; got {d!r}."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    log_v_d = (d / 2.0) * math.log(math.pi) - float(gammaln(d / 2.0 + 1.0))
    log_ball_box = log_v_d - d * math.log(2.0)
    r_ell = math.sqrt(float(chi2.isf(alpha, d)))
    z_bonf = float(norm.isf(alpha / (2.0 * d)))
    log_width = d * math.log(r_ell / z_bonf)
    return float(math.exp(log_ball_box + log_width))


def coincidence_bonus(log_source_densities: np.ndarray, weights: np.ndarray) -> float:
    r"""The Jensen gap ``B_coinc(a) >= 0`` that pooling agreement earns.

        B = sum_j a_j D(p* || P_j) - D(p* || sum_j a_j P_j)

    for the convex functional ``P -> D(p*||P)``. Zero exactly when the sources
    agree, and growing as they diverge — so it measures disagreement in the same
    nat units as the budget.

    Distinct from the coincidence *divergence* of the coinfo package, which is
    the geometric-pool log-partition value -log Z; this is the arithmetic-pool
    Jensen gap.

    A **large** bonus is a warning, not a prize: it says the fixed-effect
    geometric pool is no longer an appropriate summary and the practitioner
    should switch to a random-effects model. Under maximal disagreement it
    diverges.

    Parameters
    ----------
    log_source_densities : ndarray, shape (k, m)
        Log-densities of ``k`` sources over a shared ``m``-atom support.
    weights : ndarray, shape (k,)
        On the simplex.

    Returns
    -------
    float
        The bonus, in nats.

    Examples
    --------
    Identical sources agree perfectly, so the bonus vanishes:

    >>> import numpy as np
    >>> lp = np.log(np.array([[0.2, 0.3, 0.5]] * 3))
    >>> abs(coincidence_bonus(lp, np.full(3, 1 / 3))) < 1e-12
    True
    """
    logp = np.asarray(log_source_densities, dtype=np.float64)
    a = np.asarray(weights, dtype=np.float64).ravel()
    if logp.ndim != 2 or logp.shape[0] != a.size:
        msg = f"expected log densities of shape (k, m) matching {a.size} weights; got {logp.shape}."
        raise ValueError(msg)
    if np.any(a < 0.0) or abs(float(a.sum()) - 1.0) > 1e-9:
        msg = (
            f"the coincidence bonus needs weights on the simplex for the Jensen "
            f"argument to sign it; got sum={float(a.sum())!r}."
        )
        raise ValueError(msg)

    tilted = a @ logp
    log_pstar = tilted - float(np.logaddexp.reduce(tilted))
    pstar = np.exp(log_pstar)
    support = pstar > 0.0

    def _kl_to(log_other: np.ndarray) -> float:
        return float(np.sum(pstar[support] * (log_pstar[support] - log_other[support])))

    weighted = float(np.sum([a[j] * _kl_to(logp[j]) for j in range(a.size)]))
    arithmetic = np.log(np.clip(a @ np.exp(logp), 1e-300, None))
    return float(weighted - _kl_to(arithmetic))


@dataclass(frozen=True)
class PoolLedger:
    """Pooling ``k`` independent Gaussian sources onto one budget.

    Attributes
    ----------
    center : float
        Inverse-variance pooled estimate.
    variance : float
        Pooled variance ``1 / sum_j (1 / v_j)``.
    lower, upper : float
    half_width : float
    split_penalty_nats : float
        ``log(k)`` — what splitting the budget across sources would have cost
        instead of sharing it.
    """

    center: float
    variance: float
    lower: float
    upper: float
    half_width: float
    split_penalty_nats: float


def pool_sources(
    means: np.ndarray,
    variances: np.ndarray,
    alpha: float = 0.05,
) -> PoolLedger:
    """Share one budget across ``k`` independent Gaussian sources.

    The geometric pool applied to the pooled sufficient statistic, which is the
    one-dimensional construction applied verbatim to
    ``xbar_pool ~ N(theta, v_pool)``. This recovers the full pooled efficiency
    at the single allowance ``log(1 / alpha)``; splitting the budget across
    sources instead would shift the threshold by exactly ``log(k)``.

    Parameters
    ----------
    means : ndarray, shape (k,)
    variances : ndarray, shape (k,)
        Positive.
    alpha : float, optional

    Returns
    -------
    PoolLedger

    Examples
    --------
    >>> import numpy as np
    >>> led = pool_sources(np.array([1.0, 1.2]), np.array([0.25, 0.25]))
    >>> round(led.center, 6), round(led.variance, 6)
    (1.1, 0.125)
    """
    from .threshold import z_star

    mu = np.asarray(means, dtype=np.float64).ravel()
    v = np.asarray(variances, dtype=np.float64).ravel()
    if mu.shape != v.shape:
        msg = f"means and variances must have the same shape; got {mu.shape} vs {v.shape}."
        raise ValueError(msg)
    if mu.size == 0:
        msg = "need at least one source."
        raise ValueError(msg)
    if np.any(v <= 0.0):
        msg = "all variances must be positive."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)

    precision = 1.0 / v
    v_pool = float(1.0 / precision.sum())
    center = float(np.dot(precision, mu) * v_pool)
    hw = float(z_star(alpha) * math.sqrt(v_pool))
    return PoolLedger(
        center=center,
        variance=v_pool,
        lower=center - hw,
        upper=center + hw,
        half_width=hw,
        split_penalty_nats=math.log(mu.size),
    )
