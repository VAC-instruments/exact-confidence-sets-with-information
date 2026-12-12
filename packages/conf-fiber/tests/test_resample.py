"""The BCa interval against its ground truths.

Every expected value comes from an independent route — the closed-form
t-interval, a percentile bootstrap rebuilt from the identical resampling
stream, or the algebra of the degenerate case — never from running the
function under test and recording what it said. Random draws use fixed-seed
``numpy.random.Generator``s.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import conf_fiber as fb


def _mean(v: np.ndarray) -> float:
    return float(np.mean(v))


def test_bca_mean_interval_brackets_the_truth_and_tracks_the_t_interval():
    # On a large Gaussian sample the BCa interval for the mean must agree with
    # the classical t-interval to a small fraction of its width.
    x = np.random.default_rng(28).normal(loc=0.3, scale=1.2, size=400)
    theta, lo, hi = fb.bca_bootstrap_ci(x, _mean, np.random.default_rng(11), n_boot=4000)
    assert theta == pytest.approx(float(x.mean()), rel=1e-12)
    assert lo < 0.3 < hi  # brackets the true mean
    t_lo, t_hi = stats.t.interval(0.95, df=x.size - 1, loc=float(x.mean()), scale=float(stats.sem(x)))
    width = t_hi - t_lo
    assert lo == pytest.approx(t_lo, abs=0.15 * width)
    assert hi == pytest.approx(t_hi, abs=0.15 * width)


def test_bca_reduces_to_percentile_for_a_symmetric_statistic_on_symmetric_data():
    # For the mean of a symmetric sample the bias correction and acceleration
    # both vanish asymptotically, so BCa must sit on top of the percentile
    # interval. The percentile interval is rebuilt from the IDENTICAL bootstrap
    # stream (same seed, same draw order), so the only difference left is the
    # (z0, a) quantile adjustment itself.
    x = np.random.default_rng(19).uniform(-1.0, 1.0, size=201)
    n_boot = 3000
    _, lo, hi = fb.bca_bootstrap_ci(x, _mean, np.random.default_rng(5), n_boot=n_boot)
    r = np.random.default_rng(5)
    boot = np.array([float(x[r.integers(0, x.size, size=x.size)].mean()) for _ in range(n_boot)])
    p_lo, p_hi = np.quantile(boot, [0.025, 0.975])
    width = p_hi - p_lo
    assert lo == pytest.approx(p_lo, abs=0.1 * width)
    assert hi == pytest.approx(p_hi, abs=0.1 * width)


def test_interval_widens_as_alpha_shrinks():
    # Identical bootstrap draws at every level (fresh generator, same seed), so
    # the quantile positions nest and the widths must strictly increase.
    x = np.random.default_rng(3).normal(size=120)
    widths = []
    for level in (0.80, 0.90, 0.95, 0.99):
        _, lo, hi = fb.bca_bootstrap_ci(x, _mean, np.random.default_rng(17), n_boot=2000, level=level)
        widths.append(hi - lo)
    assert all(later > earlier for earlier, later in zip(widths, widths[1:]))


def test_degenerate_constant_sample_returns_a_zero_width_interval():
    # A constant sample: every resample equals the point estimate, the
    # bias-correction proportion hits 0, and the implementation falls back to
    # the percentile interval of a constant bootstrap distribution — the exact
    # zero-width answer (c, c, c), not nan and not an exception.
    theta, lo, hi = fb.bca_bootstrap_ci(np.full(50, 3.25), _mean, np.random.default_rng(0), n_boot=200)
    assert theta == lo == hi == 3.25


def test_fewer_than_two_values_raise():
    with pytest.raises(ValueError, match="at least 2"):
        fb.bca_bootstrap_ci(np.array([1.0]), _mean, np.random.default_rng(0))


def test_operator_reexport_is_the_same_object():
    # 13 harness files import through conf_fiber.operator; the re-export must be
    # the resample function itself, not a copy.
    assert fb.operator.bca_bootstrap_ci is fb.resample.bca_bootstrap_ci
    assert fb.bca_bootstrap_ci is fb.resample.bca_bootstrap_ci
    assert fb.bca_bootstrap_ci.__module__ == "conf_fiber.resample"
