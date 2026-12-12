"""Put **any** confidence set on the nat scale — including ones this library
did not build.

Every set with coverage at least ``1 - alpha`` induces an e-value,

    E(theta) = alpha^-1 * 1{theta not in C},

whose fiber at threshold ``1/alpha`` it is. The nats it leaves unspent are
exactly its over-coverage:

    nats demanded  = log(1 / q)          q = actual non-coverage
    nats granted   = log(1 / alpha)
    unspent        = log(alpha / q) >= 0,   zero iff coverage is exactly 1 - alpha.

That places every construction — exact, asymptotic, bounded, adaptive, yours or
someone else's — on one scale, and the number that separates them is how much
of the granted budget each actually demands.

The input is a coverage number and a level, not a rewrite. The output says
whether the interval already in use is wider than required at its level.

The representation itself is a Markov step applied to an indicator, and is not
this library's discovery — the universality of thresholding an e-variable at
``1/alpha`` is textbook (Ramdas & Wang, Ch. 2 and Def. 13.1). What is here is
the accounting it licenses.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["BudgetLedger", "audit", "audit_by_simulation"]


@dataclass(frozen=True)
class BudgetLedger:
    """What a confidence set spends, in nats.

    Attributes
    ----------
    alpha : float
        The level the set was built for.
    granted_nats : float
        ``log(1 / alpha)``, the budget the level allows.
    demanded_nats : float
        ``log(1 / q)`` where ``q`` is the measured non-coverage: what the set's
        boundary actually asks for.
    unspent_nats : float
        ``demanded - granted >= 0``. The over-coverage, in nats.
    coverage : float
        Measured coverage.
    non_coverage : float
        ``1 - coverage``.
    over_coverage_factor : float
        ``alpha / q``, the ratio of the level to the realized error
        probability. ``exp(unspent_nats)``.
    verdict : str
        A one-line human reading.
    """

    alpha: float
    granted_nats: float
    demanded_nats: float
    unspent_nats: float
    coverage: float
    non_coverage: float
    over_coverage_factor: float
    verdict: str

    def __repr__(self) -> str:  # pragma: no cover - presentation only
        return (
            f"BudgetLedger(granted={self.granted_nats:.3f} nats, "
            f"demanded={self.demanded_nats:.3f} nats, "
            f"unspent={self.unspent_nats:.3f} nats, "
            f"over_coverage={self.over_coverage_factor:.1f}x)"
        )


def audit(coverage: float, alpha: float) -> BudgetLedger:
    """Place a confidence set on the nat scale from its coverage and its level.

    Parameters
    ----------
    coverage : float
        The set's actual coverage, in ``[0, 1]``. Measure it by simulation, read
        it from a coverage study, or compute it in closed form — this function
        does not care where it came from.
    alpha : float
        The level the set was built for.

    Returns
    -------
    BudgetLedger

    Raises
    ------
    ValueError
        If ``coverage`` is outside ``[0, 1]`` or ``alpha`` outside ``(0, 1)``.

    Examples
    --------
    The Markov-threshold Gaussian fiber at nominal 0.05, read at a fixed n,
    covers about 0.9937:

    >>> led = audit(coverage=0.993684, alpha=0.05)
    >>> round(led.granted_nats, 3), round(led.demanded_nats, 3)
    (2.996, 5.065)
    >>> round(led.unspent_nats, 3)
    2.069

    A set whose coverage is exactly its nominal level spends precisely its
    budget and nothing more:

    >>> abs(audit(coverage=0.95, alpha=0.05).unspent_nats) < 1e-12
    True

    Under-coverage shows up as a negative balance, which is the arithmetic form
    of demanding fewer nats than the ``log(1/alpha)`` granted at the level:

    >>> round(audit(coverage=0.90, alpha=0.05).unspent_nats, 4)
    -0.6931
    """
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    if not 0.0 <= coverage <= 1.0:
        msg = f"coverage must lie in [0, 1]; got {coverage!r}."
        raise ValueError(msg)

    granted = -math.log(alpha)
    q = 1.0 - coverage
    if q <= 0.0:
        demanded = float("inf")
        unspent = float("inf")
        factor = float("inf")
        verdict = (
            "coverage is 1 to measurement precision: the set never missed, so its "
            "demand is unbounded on this evidence. Increase the number of replicates "
            "to resolve it, or read this as 'very heavily over-covering'."
        )
    else:
        demanded = -math.log(q)
        unspent = demanded - granted
        factor = alpha / q
        if unspent > 0.05:
            verdict = (
                f"spends {unspent:.2f} nats beyond its grant: the realized error "
                f"probability is {factor:.1f}x below alpha={alpha:g}, so the set "
                "is wider than required at this level."
            )
        elif unspent < -0.05:
            verdict = (
                f"demands {-unspent:.2f} nats FEWER than granted: coverage {coverage:.4f} "
                f"is below the nominal {1 - alpha:g}. This set under-covers."
            )
        else:
            verdict = "spends its budget to within 0.05 nats: coverage is essentially exact."

    return BudgetLedger(
        alpha=float(alpha),
        granted_nats=granted,
        demanded_nats=demanded,
        unspent_nats=unspent,
        coverage=float(coverage),
        non_coverage=float(q),
        over_coverage_factor=factor,
        verdict=verdict,
    )


def audit_by_simulation(
    make_interval: Callable[[np.random.Generator], Sequence[float]],
    theta_true: float,
    alpha: float,
    *,
    n_replicates: int = 10000,
    rng: np.random.Generator | None = None,
) -> BudgetLedger:
    """Measure a set's coverage by simulation, then audit it.

    The zero-switching-cost entry point: ``make_interval`` can call *any*
    library — ``scipy.stats.bootstrap``, ``statsmodels``, ``confseq``, your own
    code — and return a ``(lower, upper)`` pair.

    Parameters
    ----------
    make_interval : callable
        ``rng -> (lower, upper)``. Should draw fresh data from the null at
        ``theta_true`` and return the method's interval on that draw.
    theta_true : float
        The true parameter, for deciding coverage.
    alpha : float
        The level ``make_interval`` was asked for.
    n_replicates : int, optional
    rng : numpy.random.Generator, optional

    Returns
    -------
    BudgetLedger

    Notes
    -----
    The Monte-Carlo error on ``coverage`` propagates into ``unspent_nats``
    roughly as ``d(unspent) = d(coverage) / q``, so resolving a heavily
    over-covering set (small ``q``) needs many replicates. If the audit reports
    an infinite demand, that is the sample size talking, not the method.
    """
    rng = np.random.default_rng() if rng is None else rng
    hits = 0
    for _ in range(n_replicates):
        lo, hi = make_interval(rng)
        if float(lo) <= theta_true <= float(hi):
            hits += 1
    return audit(coverage=hits / n_replicates, alpha=alpha)
