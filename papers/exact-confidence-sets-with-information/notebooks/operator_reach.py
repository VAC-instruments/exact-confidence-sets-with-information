"""The operator fiber's reach in operator norm, in closed form (numpy and scipy only).

The fiber is the sublevel set ``{Theta : log E_n < t}`` of the symmetrized trace e-value, and its
worst-direction radius is its reach: the largest operator norm of ``Theta - Xbar`` over the set.
Write ``s = eta n``, ``Delta = log Z_n(eta) - log Z_n(-eta)`` and
``C = exp(t + (log Z_n(eta) + log Z_n(-eta)) / 2)``. The fiber is then
``{sum_j cosh(s delta_j - Delta/2) < C}`` over the eigenvalues ``delta_j`` of ``S_n / n``. Each
eigenvalue but one costs at least ``cosh 0 = 1``, at ``delta = Delta / (2 s)``, so the reach is
``(|Delta|/2 + arccosh(C - d + 1)) / s``, approached as those eigenvalues tend to ``Delta / (2 s)``.
Along a rank-one direction they sit at zero, and the radius there is
``(Delta/2 + arccosh(C - (d - 1) cosh(Delta/2))) / s``. The two agree when ``Delta = 0``.

Also here: the BCa interval of the mean that the runs put on their per-batch radii, and the reading of
one configuration of ``results/operator_geometry/real_spectra_per_batch.json.gz``, which reproduces the
run's stored rank-one radii and intervals from the stored batches before it reads the reach.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def acosh_from_log(log_b: float) -> float:
    """``arccosh(B)`` from ``log B``, for ``B >= 1``, without forming ``B``."""
    assert log_b >= 0.0, log_b
    return log_b + math.log1p(math.sqrt(-math.expm1(-2.0 * log_b)))


def log_sub(log_a: float, log_b: float) -> float:
    """``log(a - b)`` for ``a > b``."""
    assert log_b < log_a, (log_a, log_b)
    return log_a + math.log1p(-math.exp(log_b - log_a))


def log_cosh(x: float) -> float:
    x = abs(x)
    return x + math.log1p(math.exp(-2.0 * x)) - math.log(2.0)


def rank_one_radius(d: int, n: int, eta: float, thr: float, lzp: float, lzn: float) -> float:
    """The fiber's radius along a rank-one projector, the direction the runs measured."""
    log_c = thr + 0.5 * (lzp + lzn)
    delta = lzp - lzn
    return (0.5 * delta + acosh_from_log(log_sub(log_c, math.log(d - 1) + log_cosh(0.5 * delta)))) / (eta * n)


def operator_reach(d: int, n: int, eta: float, thr: float, lzp: float, lzn: float) -> float:
    """The fiber's reach in operator norm about the sample mean."""
    log_c = thr + 0.5 * (lzp + lzn)
    return (0.5 * abs(lzp - lzn) + acosh_from_log(log_sub(log_c, math.log(d - 1)))) / (eta * n)


def reach_from_rank_one(d: int, n: int, eta: float, radius: float, abs_delta: float) -> float:
    """The reach, from the larger of the two rank-one radii and ``|Delta|`` at the same tilt and threshold.

    That radius is ``(|Delta|/2 + a) / s`` with ``cosh(a) = C - (d - 1) cosh(Delta/2)``, so
    ``C - (d - 1) = cosh(a) + 2 (d - 1) sinh(|Delta|/4)^2``.
    """
    s = eta * n
    h = 0.5 * abs_delta
    a = s * radius - h
    assert a >= 0.0, (radius, abs_delta)
    return (h + math.acosh(math.cosh(a) + 2.0 * (d - 1) * math.sinh(0.5 * h) ** 2)) / s


def bca_mean(values, rng: np.random.Generator, n_boot: int = 2000, level: float = 0.95) -> tuple[float, float, float]:
    """The runs' interval: the BCa bootstrap of the mean (Efron 1987), resamples drawn one at a time from ``rng``."""
    v = np.asarray(values, dtype=float)
    m = v.size
    theta = float(np.mean(v))
    boot = np.array([float(np.mean(v[rng.integers(0, m, size=m)])) for _ in range(n_boot)])
    prop = float(np.mean(boot < theta))
    if prop <= 0.0 or prop >= 1.0:
        lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
        return theta, float(lo), float(hi)
    z0 = norm.ppf(prop)
    jack = np.array([float(np.mean(np.delete(v, i))) for i in range(m)])
    jbar = jack.mean()
    denom = 6.0 * (np.sum((jbar - jack) ** 2) ** 1.5)
    a = 0.0 if denom == 0 else float(np.sum((jbar - jack) ** 3) / denom)
    zl, zu = norm.ppf((1 - level) / 2), norm.isf((1 - level) / 2)
    q = [norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in (zl, zu)]
    lo, hi = np.quantile(boot, np.clip(q, 0.0, 1.0))
    return theta, float(lo), float(hi)


def per_batch_reach(cell: dict) -> dict:
    """One configuration of the per-batch file: its rank-one radii reproduced, and the two fibers' reach.

    The calibrated fiber's value is the mean over the batches of its value at each batch's threshold, as
    the run averaged its radii. Its interval is the run's procedure on the run's resamples: the stored
    entropy seeds the stream whose first draw gave the fiber's stored interval and whose second gave the
    ball's. Returns ``rank_one`` and ``reach`` (each with ``fiber_markov`` and ``fiber_exhausted``), the
    reach interval ``fiber_exhausted_interval``, and the ball's ``oracle_ball_exact`` and its interval.
    """
    geo = (cell["config"]["d_effective"], cell["config"]["n_sub"], cell["tilt_eta"])
    z = (cell["log_partition_pos"], cell["log_partition_neg"])
    thr = cell["threshold_exhausted_per_batch"]
    r1 = cell["radius_fiber_exhausted_rank_one_per_batch"]
    for t, r in zip(thr, r1):
        assert math.isclose(rank_one_radius(*geo, t, *z), r, rel_tol=1e-12), (cell["cell_id"], t, r)
    rs = np.random.default_rng(cell["interval_stream_entropy"])
    pt, *iv = bca_mean(r1, rs)
    ball, *ball_iv = bca_mean(cell["radius_oracle_ball_exact_per_batch"], rs)
    # The endpoints pass through the normal quantile function, whose last digit may differ by platform.
    for got, stored in ((iv, cell["radius_fiber_exhausted_rank_one_interval"]),
                        (ball_iv, cell["radius_oracle_ball_exact_interval"])):
        assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(got, stored)), (cell["cell_id"], got, stored)
    reach, *reach_iv = bca_mean([operator_reach(*geo, t, *z) for t in thr],
                                np.random.default_rng(cell["interval_stream_entropy"]))
    return {
        "rank_one": {"fiber_markov": rank_one_radius(*geo, cell["threshold_markov"], *z), "fiber_exhausted": pt},
        "reach": {"fiber_markov": operator_reach(*geo, cell["threshold_markov"], *z), "fiber_exhausted": reach},
        "fiber_exhausted_interval": reach_iv,
        "oracle_ball_exact": ball,
        "oracle_ball_exact_interval": ball_iv,
    }
