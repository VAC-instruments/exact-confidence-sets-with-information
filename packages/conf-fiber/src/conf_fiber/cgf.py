"""Cumulant generating functions and the convex-conjugate map between a
half-width and a budget in nats.

A *cumulant generating function* here is always the **centered, per-observation**
CGF of the increment ``X - theta``:

    Lambda(eta) = log E[ exp(eta * (X - theta)) ].

It is a plain Python callable ``Lambda(eta) -> float``, which is what lets the
same inversion machinery serve a closed-form Gaussian family, an empirical
plug-in, and a hand-written surrogate without special-casing any of them.

Two maps connect a half-width to a budget, and they are inverses:

    budget(w)  = sup_eta [ eta * n * w - n * Lambda(eta) ]     (nats spent)
    radius(b)  = the w at which budget(w) = b                  (nats -> width)

``budget`` is the Legendre transform (the Cramer rate at ``w``, scaled by ``n``);
``radius`` inverts it by monotonicity. Everything else in the library reads a
width off ``radius`` at ``b = log(1/alpha)``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq, minimize_scalar

if TYPE_CHECKING:  # pragma: no cover
    from numpy.typing import NDArray

__all__ = [
    "gaussian_cgf",
    "bernoulli_cgf",
    "poisson_cgf",
    "bounded_hoeffding_cgf",
    "legendre_dual_budget",
    "convex_conjugate_radius",
    "is_cgf_majorant",
]

CGF = Callable[[float], float]


def gaussian_cgf(sigma: float = 1.0) -> CGF:
    """The centered Gaussian CGF ``Lambda(eta) = sigma**2 * eta**2 / 2``.

    Parameters
    ----------
    sigma : float
        Standard deviation of a single observation. Must be positive.

    Returns
    -------
    callable
        ``Lambda(eta) -> float``.

    Examples
    --------
    >>> gaussian_cgf(2.0)(1.0)
    2.0
    """
    if not sigma > 0.0:
        msg = f"sigma must be positive; got {sigma!r}."
        raise ValueError(msg)

    def _lambda(eta: float) -> float:
        return 0.5 * sigma * sigma * eta * eta

    return _lambda


def bernoulli_cgf(p: float) -> CGF:
    """The centered Bernoulli(``p``) CGF, ``log(1 - p + p e^eta) - eta * p``.

    Parameters
    ----------
    p : float
        Success probability, strictly inside ``(0, 1)``.

    Returns
    -------
    callable
        ``Lambda(eta) -> float``.
    """
    if not 0.0 < p < 1.0:
        msg = f"p must lie strictly inside (0, 1); got {p!r}."
        raise ValueError(msg)

    def _lambda(eta: float) -> float:
        return float(np.logaddexp(np.log1p(-p), np.log(p) + eta) - eta * p)

    return _lambda


def poisson_cgf(rate: float) -> CGF:
    """The centered Poisson(``rate``) CGF, ``rate * (e^eta - 1 - eta)``."""
    if not rate > 0.0:
        msg = f"rate must be positive; got {rate!r}."
        raise ValueError(msg)

    def _lambda(eta: float) -> float:
        return float(rate * (np.expm1(eta) - eta))

    return _lambda


def bounded_hoeffding_cgf(width: float) -> CGF:
    """Hoeffding's sub-Gaussian surrogate ``Lambda(eta) = eta**2 * b**2 / 8``
    for an observation supported on an interval of length ``width``.

    This is a **majorant**, not an exact CGF: it dominates the true CGF of any
    law on an interval of that length. Inverting it therefore gives a radius no
    smaller than the exact one, by the ordering in :func:`is_cgf_majorant`.

    Parameters
    ----------
    width : float
        Length ``b - a`` of the support interval. Must be positive.
    """
    if not width > 0.0:
        msg = f"width must be positive; got {width!r}."
        raise ValueError(msg)

    def _lambda(eta: float) -> float:
        return 0.125 * eta * eta * width * width

    return _lambda


def legendre_dual_budget(
    half_width: float,
    n: int,
    cgf: CGF,
    *,
    eta_hi: float = 500.0,
) -> float:
    """Nats spent by a half-width: ``sup_eta [eta * n * w - n * Lambda(eta)]``.

    The convex conjugate of the summed CGF, evaluated at the total deviation
    ``n * w``. This is the *forward* map: give it a width, it tells you what
    that width costs in nats.

    Parameters
    ----------
    half_width : float
        The half-width ``w``, non-negative.
    n : int
        Number of observations, positive.
    cgf : callable
        Centered per-observation CGF ``Lambda(eta) -> float``.
    eta_hi : float, optional
        Upper end of the tilt search bracket. Raise it only if a very heavy
        budget is being inverted for a very light-tailed family.

    Returns
    -------
    float
        The budget in nats. ``0.0`` at ``half_width == 0``.

    Examples
    --------
    Gaussian: the conjugate of ``sigma^2 eta^2 / 2`` at ``n w`` is
    ``n w^2 / (2 sigma^2)``.

    >>> round(legendre_dual_budget(0.5, 10, gaussian_cgf(1.0)), 10)
    1.25
    """
    if half_width < 0.0:
        msg = f"half_width must be non-negative; got {half_width!r}."
        raise ValueError(msg)
    if n < 1:
        msg = f"n must be a positive integer; got {n!r}."
        raise ValueError(msg)
    if half_width == 0.0:
        return 0.0

    def _neg(eta: float) -> float:
        return -(eta * n * half_width - n * cgf(eta))

    res = minimize_scalar(_neg, bounds=(0.0, eta_hi), method="bounded",
                          options={"xatol": 1e-12})
    return float(-res.fun)


def convex_conjugate_radius(
    budget: float,
    n: int,
    cgf: CGF,
    *,
    w_hi: float | None = None,
    eta_hi: float = 500.0,
) -> float:
    """Half-width bought by a budget: invert :func:`legendre_dual_budget`.

    The *inverse* map, and the one the library actually reads a confidence
    radius off. ``budget`` is in nats; pass ``log(1 / alpha)`` for a level-alpha
    set.

    Parameters
    ----------
    budget : float
        Nats to spend, non-negative.
    n : int
        Number of observations, positive.
    cgf : callable
        Centered per-observation CGF.
    w_hi : float, optional
        Upper bracket for the width search. Grown automatically when omitted.
    eta_hi : float, optional
        Passed through to :func:`legendre_dual_budget`.

    Returns
    -------
    float
        The half-width at which exactly ``budget`` nats are spent.

    Examples
    --------
    Gaussian round trip: ``n w^2 / (2 sigma^2) = b`` gives
    ``w = sigma sqrt(2 b / n)``.

    >>> import math
    >>> w = convex_conjugate_radius(math.log(20), 100, gaussian_cgf(1.0))
    >>> round(w, 10) == round(math.sqrt(2 * math.log(20) / 100), 10)
    True
    """
    if budget < 0.0:
        msg = f"budget must be non-negative; got {budget!r} nats."
        raise ValueError(msg)
    if budget == 0.0:
        return 0.0

    def _gap(w: float) -> float:
        return legendre_dual_budget(w, n, cgf, eta_hi=eta_hi) - budget

    if w_hi is None:
        w_hi = 1.0
        for _ in range(60):
            if _gap(w_hi) > 0.0:
                break
            w_hi *= 2.0
        else:  # pragma: no cover - only for a CGF with no finite conjugate
            msg = (
                f"could not bracket a half-width spending {budget!r} nats at n={n}; "
                "the conjugate appears not to reach that budget. Check that the CGF "
                "is finite on a neighborhood of 0 and grows superlinearly."
            )
            raise ValueError(msg)

    return float(brentq(_gap, 0.0, w_hi, xtol=1e-14, rtol=1e-15, maxiter=500))


def is_cgf_majorant(
    candidate: CGF,
    truth: CGF,
    *,
    eta_grid: NDArray[np.float64] | None = None,
    tol: float = 1e-12,
) -> tuple[bool, float]:
    """Check pointwise domination ``candidate(eta) >= truth(eta)`` on a grid.

    A variance proxy is **not** automatically a CGF majorant, and using one that
    is not gives a narrower and *invalid* interval. The hypothesis is pointwise
    over the whole tilt range, so it has to be checked over a range rather than
    at a single tilt or in the small-eta limit.

    Parameters
    ----------
    candidate : callable
        The surrogate CGF whose majorant status is in question.
    truth : callable
        The exact CGF.
    eta_grid : ndarray, optional
        Tilts at which to compare. Defaults to a symmetric log-spaced grid
        spanning ``1e-3`` to ``1e2``.
    tol : float, optional
        Slack allowed before a point counts as a violation.

    Returns
    -------
    (bool, float)
        Whether domination held everywhere on the grid, and the worst
        (most negative) value of ``candidate - truth`` seen.

    Examples
    --------
    >>> ok, _ = is_cgf_majorant(bounded_hoeffding_cgf(1.0), bernoulli_cgf(0.5))
    >>> ok
    True
    >>> ok, gap = is_cgf_majorant(gaussian_cgf(0.02 ** 0.5), bernoulli_cgf(0.02))
    >>> ok, bool(gap < 0)
    (False, True)
    """
    if eta_grid is None:
        pos = np.logspace(-3.0, 2.0, 240)
        eta_grid = np.concatenate([-pos[::-1], pos])
    gaps = np.array([candidate(float(e)) - truth(float(e)) for e in eta_grid])
    worst = float(gaps.min())
    return bool(worst >= -tol), worst
