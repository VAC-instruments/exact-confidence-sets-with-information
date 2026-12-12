"""The local comparators in reproduce/_comparators.py, checked against their definitions.

Each check is anchored to a value fixed in advance: the enumeration's closed-form path
probabilities, the normal-mixture half-width at the first observation, the nesting every
confidence sequence promises, and time-uniform coverage computed exactly over every binary
path of a short horizon.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))

from _comparators import (  # noqa: E402
    betting_cs,
    empirical_bernstein_cs,
    enumerate_bernoulli_paths,
    hoeffding_cs,
    mixture_cs,
)

SEQUENCES = (hoeffding_cs, empirical_bernstein_cs, betting_cs, mixture_cs)


def test_enumeration_lists_every_path_with_its_probability() -> None:
    n, p = 6, 0.3
    paths, probs = enumerate_bernoulli_paths(n, p)
    assert paths.shape == (2**n, n)
    assert len({tuple(row) for row in paths}) == 2**n
    k = paths.sum(axis=1)
    assert np.array_equal(probs, p**k * (1.0 - p) ** (n - k))
    assert abs(float(probs.sum()) - 1.0) < 1e-14
    with pytest.raises(ValueError):
        enumerate_bernoulli_paths(0, p)


def test_mixture_half_width_at_the_first_observation_is_the_closed_form() -> None:
    alpha, sigma2, rho = 0.05, 2.0, 1.0
    center, lower, upper = mixture_cs(np.array([0.7, 0.1, 0.4]), alpha=alpha, sigma2=sigma2, rho=rho)
    v = sigma2  # the intrinsic time after one observation
    w = math.sqrt(2.0 * (v + rho) * (0.5 * math.log((v + rho) / rho) + math.log(1.0 / alpha)))
    assert center[0] == 0.7
    assert math.isclose(upper[0] - center[0], w, rel_tol=1e-14)
    assert math.isclose(center[0] - lower[0], w, rel_tol=1e-14)


@pytest.mark.parametrize("cs", SEQUENCES, ids=lambda f: f.__name__)
def test_every_sequence_is_nested(cs) -> None:
    x = np.random.default_rng(20260814).random(300)
    _, lower, upper = cs(x, alpha=0.05)
    assert np.all(np.diff(lower) >= 0.0)
    assert np.all(np.diff(upper) <= 0.0)
    assert np.all(lower <= upper)


@pytest.mark.parametrize("cs", (hoeffding_cs, empirical_bernstein_cs, betting_cs), ids=lambda f: f.__name__)
@pytest.mark.parametrize("mu", (0.2, 0.5))
def test_time_uniform_coverage_by_exact_enumeration(cs, mu: float) -> None:
    # P(mu lies in [L_t, U_t] at every t <= n), summed exactly over all 2^n Bernoulli(mu) paths.
    n, alpha = 10, 0.1
    paths, probs = enumerate_bernoulli_paths(n, mu)
    covered = 0.0
    for path, prob in zip(paths, probs, strict=True):
        _, lower, upper = cs(path, alpha=alpha)
        if np.all((lower <= mu) & (mu <= upper)):
            covered += float(prob)
    assert covered >= 1.0 - alpha
