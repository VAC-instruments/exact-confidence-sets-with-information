"""The two threshold rules, and the exact constants they produce.

A fiber is a sublevel set ``{theta : E(theta) < T}``. **Which ``T``** decides
what guarantee you get, and the two answers are not interchangeable:

``markov``
    ``T = 1 / alpha``. Valid at coverage ``>= 1 - alpha`` for **every** level
    and **every** sample size simultaneously (Ville), for an e-process fixed in
    advance. With a tilt re-tuned to ``n`` and ``alpha``, the guarantee holds at
    that ``n`` and that level only (Markov). Over-covers by a slack this library
    computes rather than leaves unknown.

``exhausted``
    Solve the coverage identity for ``T`` instead of bounding it. Coverage is
    then exactly ``1 - alpha`` on a continuous null law — on Gaussian data this
    *is* the Wald interval — and at least ``1 - alpha`` on the binary lattice.
    The guarantee holds at that one level and sample size only, and computing
    ``T`` needs the null law of the e-process, which is closed-form on Gaussian
    data, a lattice enumeration on binary data, and in general neither.

For an e-process fixed in advance, neither dominates. The functions that take a
``threshold`` default to ``'markov'``; pass the threshold explicitly.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

__all__ = [
    "z_star",
    "one_sided_radius_z",
    "markov_threshold",
    "exhausted_threshold_gaussian",
    "price_of_anytime_validity",
    "budget_nats",
]


def budget_nats(alpha: float) -> float:
    """The information budget ``log(1 / alpha)`` of a level-alpha set, in nats.

    Examples
    --------
    >>> round(budget_nats(0.05), 6)
    2.995732
    """
    _check_alpha(alpha)
    return -math.log(alpha)


def z_star(alpha: float) -> float:
    r"""The exact symmetric-fiber radius constant,

        z_* = arccosh(alpha^-2) / sqrt(2 log(1 / alpha)).

    The symmetric (two-sided) e-process at the tilt
    ``sqrt(2 log(1 / alpha)) / (sigma sqrt(n))``, which is optimal for the
    one-sided e-process, crosses ``1/alpha`` at
    ``|theta - xbar| = sigma * z_* / sqrt(n)``. This is exact at every ``n``,
    not an asymptotic constant. The tilt is re-tuned to ``n`` and to ``alpha``,
    so the interval is valid at this level and this ``n`` (Markov), and reading
    it at every ``n`` does not keep the level.

    As ``alpha -> 0``, ``z_* = sqrt(2 log(1/alpha)) + log 2 / sqrt(2 log(1/alpha)) + o(1)``,
    recovering the one-sided constant plus the ``log 2`` of symmetrization.

    Examples
    --------
    >>> round(z_star(0.05), 6)
    2.730924
    """
    _check_alpha(alpha)
    return float(np.arccosh(alpha ** -2.0) / math.sqrt(2.0 * -math.log(alpha)))


def one_sided_radius_z(alpha: float) -> float:
    """The one-sided radius constant ``sqrt(2 log(1 / alpha))``.

    Examples
    --------
    >>> round(one_sided_radius_z(0.05), 6)
    2.447747
    """
    _check_alpha(alpha)
    return math.sqrt(2.0 * -math.log(alpha))


def markov_threshold(alpha: float) -> float:
    """``1 / alpha`` — valid at every level and every n for an e-process fixed in advance.

    Examples
    --------
    >>> markov_threshold(0.05)
    20.0
    """
    _check_alpha(alpha)
    return 1.0 / alpha


def exhausted_threshold_gaussian(alpha: float) -> float:
    r"""The exhausted-budget threshold on Gaussian data,
    ``T* = alpha * cosh(sqrt(2 log(1/alpha)) * z_{alpha/2})``.

    Solving the coverage identity for ``T`` rather than bounding it by Markov.
    The resulting fiber has coverage **exactly** ``1 - alpha`` and half-width
    ``sigma * z_{alpha/2} / sqrt(n)`` — the Wald interval — at the cost of both
    simultaneities.

    Only the Gaussian case is closed-form. For a general family the null law of
    the e-process is not available and there is no sound substitute, so
    :func:`conf_fiber.invert_eprocess` raises on ``threshold='exhausted'``.

    Examples
    --------
    >>> round(exhausted_threshold_gaussian(0.05), 6)   # vs Markov's 20
    3.030369
    """
    _check_alpha(alpha)
    c = one_sided_radius_z(alpha)
    z_half = float(norm.isf(alpha / 2.0))
    return float(alpha * math.cosh(c * z_half))


def price_of_anytime_validity(alpha: float) -> float:
    """``z_* / z_{alpha/2}``: the Markov-threshold half-width over the Wald half-width.

    The exact, closed-form ratio of the Markov-threshold half-width
    ``sigma * z_* / sqrt(n)`` to the Wald half-width, at the same level and the
    same ``n``. It is also the width premium of a confidence sequence at its
    design sample size ``n0``. With the tilt fixed in advance at
    ``sqrt(2 log(1 / alpha)) / (sigma sqrt(n0))``, the symmetric e-process is a
    nonnegative martingale under the true mean, so its sets cover the mean at
    every ``n`` simultaneously with probability at least ``1 - alpha`` (Ville).
    At ``n0`` their half-width is ``sigma * z_* / sqrt(n0)``.

    No tilt brings the ratio down to 1. Markov's inequality is strict for a
    positive e-value, so at any tilt the set covers with probability above
    ``1 - alpha`` and is wider than the Wald interval. At ``alpha = 0.05`` the
    best tilt lowers the ratio only from 1.393 to 1.386.

    The price *falls* as alpha tightens, which is worth knowing if you work at
    ``alpha <= 0.01``.

    Squaring it gives the sample-size premium, since width scales as
    ``1 / sqrt(n)``.

    Examples
    --------
    >>> [round(price_of_anytime_validity(a), 4) for a in (0.10, 0.05, 0.01, 0.001)]
    [1.501, 1.3934, 1.2669, 1.1863]
    >>> round(price_of_anytime_validity(0.05) ** 2, 4)   # sample-size premium
    1.9414
    """
    _check_alpha(alpha)
    return z_star(alpha) / float(norm.isf(alpha / 2.0))


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
