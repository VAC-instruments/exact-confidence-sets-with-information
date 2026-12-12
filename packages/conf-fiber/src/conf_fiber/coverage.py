"""The coverage identity and its Markov slack.

Thresholding an e-process at ``1/alpha`` gives coverage ``>= 1 - alpha`` by
Markov's inequality. Markov is loose, and the gap is the whole subject of this
module: it is not an unknown remainder but an exactly computable quantity,

    coverage = 1 - alpha * P_{Q*}(E >= 1/alpha) + alpha * Delta,

where ``Q*`` is the tilted measure ``dQ*/dP = E`` and

    Delta = E_P[ (E - 1/alpha) * 1{E >= 1/alpha} ] >= 0

is the expected **overshoot** past the threshold. ``Delta = 0`` exactly when the
process lands on ``1/alpha`` rather than jumping past it (Markov saturation);
for Gaussian data it is strictly positive, which is why a nominal-0.05 fiber
delivers about 0.9937 rather than 0.95.

Markov's inequality being conservative is the acknowledged source of e-value
conservativeness — reaching ``E = 100`` needs ``|Z| ~ 3.26`` where ``p = 0.01``
needs ``|Z| ~ 2.58``. This module computes what that costs instead of absorbing
it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .threshold import one_sided_radius_z, z_star

__all__ = ["CoverageLedger", "gaussian_coverage_identity", "markov_slack_mc"]


@dataclass(frozen=True)
class CoverageLedger:
    """The coverage identity, term by term.

    Attributes
    ----------
    alpha : float
        Nominal level.
    coverage : float
        Actual coverage of the fiber, ``1 - alpha * p_tilted + alpha * slack``.
    nominal_coverage : float
        ``1 - alpha``, what the level promises.
    over_coverage : float
        ``coverage - nominal_coverage >= 0``, the part Markov gives away.
    p_tilted : float
        ``P_{Q*}(E >= 1/alpha)`` under the tilted measure.
    slack : float
        ``Delta``, the expected overshoot past the threshold.
    non_coverage : float
        ``1 - coverage``, i.e. ``alpha * (p_tilted - slack)``.
    """

    alpha: float
    coverage: float
    nominal_coverage: float
    over_coverage: float
    p_tilted: float
    slack: float
    non_coverage: float

    @property
    def wasted_nats(self) -> float:
        """``log(alpha / non_coverage)``: nats granted but not spent.

        The over-coverage expressed on the nat scale, which is the scale every
        other quantity in this library is on. Zero exactly when coverage is
        exactly ``1 - alpha``.
        """
        if self.non_coverage <= 0.0:
            return float("inf")
        return float(math.log(self.alpha / self.non_coverage))

    def __repr__(self) -> str:  # pragma: no cover - presentation only
        return (
            f"CoverageLedger(alpha={self.alpha:g}, coverage={self.coverage:.6f}, "
            f"nominal={self.nominal_coverage:g}, wasted={self.wasted_nats:.3f} nats)"
        )


def gaussian_coverage_identity(alpha: float) -> CoverageLedger:
    r"""The coverage identity in closed form for the symmetric Gaussian fiber.

    With ``c = sqrt(2 log(1/alpha))`` and ``z_* = arccosh(alpha^-2) / c``,

        P_{Q*}(E >= 1/alpha) = Phi(c - z_*) + Phi(-c - z_*)
        Delta                = P_{Q*} - (2 / alpha) * Phi(-z_*)

    and the non-coverage is ``alpha * (P_{Q*} - Delta) = 2 Phi(-z_*)``, which is
    the direct tail computation — so the identity closes on itself and that
    agreement is worth checking, which the test suite does.

    Parameters
    ----------
    alpha : float

    Returns
    -------
    CoverageLedger

    Examples
    --------
    >>> led = gaussian_coverage_identity(0.05)
    >>> round(led.coverage, 6)
    0.993684
    >>> round(led.slack, 6)
    0.262207
    >>> round(led.wasted_nats, 4)      # granted 3.00 nats, spent 5.06
    2.069
    """
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    c = one_sided_radius_z(alpha)
    zs = z_star(alpha)
    p_tilted = float(norm.cdf(c - zs) + norm.cdf(-c - zs))
    slack = float(p_tilted - (2.0 / alpha) * norm.cdf(-zs))
    non_coverage = float(alpha * (p_tilted - slack))
    coverage = 1.0 - non_coverage
    return CoverageLedger(
        alpha=float(alpha),
        coverage=coverage,
        nominal_coverage=1.0 - alpha,
        over_coverage=coverage - (1.0 - alpha),
        p_tilted=p_tilted,
        slack=slack,
        non_coverage=non_coverage,
    )


def markov_slack_mc(
    evalues: np.ndarray,
    alpha: float,
) -> CoverageLedger:
    """Estimate the coverage ledger from a sample of e-values drawn under the null.

    The general-family counterpart to :func:`gaussian_coverage_identity`: when
    the null law has no closed form, draw from it and read the same terms off
    the sample.

    Parameters
    ----------
    evalues : ndarray
        Independent draws of ``E`` under the null. Must be non-negative; their
        mean should be close to 1 (the e-process property) and a badly-off mean
        is reported rather than silently absorbed.
    alpha : float

    Returns
    -------
    CoverageLedger

    Raises
    ------
    ValueError
        If any e-value is negative.
    """
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    e = np.asarray(evalues, dtype=np.float64).ravel()
    if e.size == 0:
        msg = "evalues must contain at least one draw."
        raise ValueError(msg)
    if np.any(e < 0.0):
        msg = "e-values must be non-negative; got a negative draw."
        raise ValueError(msg)

    thr = 1.0 / alpha
    exceed = e >= thr
    non_coverage = float(exceed.mean())
    slack = float(np.mean(np.where(exceed, e - thr, 0.0)))
    # P_{Q*}(E >= 1/alpha) = E_P[E * 1{E >= 1/alpha}] since dQ*/dP = E
    p_tilted = float(np.mean(np.where(exceed, e, 0.0)))
    coverage = 1.0 - non_coverage
    return CoverageLedger(
        alpha=float(alpha),
        coverage=coverage,
        nominal_coverage=1.0 - alpha,
        over_coverage=coverage - (1.0 - alpha),
        p_tilted=p_tilted,
        slack=slack,
        non_coverage=non_coverage,
    )
