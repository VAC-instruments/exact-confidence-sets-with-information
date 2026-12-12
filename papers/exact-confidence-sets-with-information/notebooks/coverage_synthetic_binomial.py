"""Exact binomial coverage of the confidence sets compared on the binomial proportion.

Coverage of a set C at the true proportion p is the finite sum
``sum_k Binom(k; n, p) 1[p in C(k, n)]``, so every coverage here is an enumeration with no
sampling error and no seed. The fixed-tilt fiber is the symmetric fixed-tilt e-process of a
Bernoulli mean with the exact Bernoulli cumulant generating function, at the one-shot tilt
``eta(p) = sqrt(2 log(1/alpha)) / (sigma(p) sqrt(n))`` fixed before the data at each candidate.
Its calibrated-threshold variant accepts at the per-candidate (1 - alpha)-quantile of the
statistic, computed by enumeration.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats
from scipy.special import gammaln

ALPHA = 0.05
FIBER = "fixed-tilt fiber"
CHERNOFF = "Chernoff (KL) interval"
STYLE = {
    FIBER: "#000000",
    CHERNOFF: "#CC79A7",
    "Wald": "#D55E00",
    "Wilson": "#0072B2",
    "Hoeffding": "#009E73",
}
PLOTTED = [FIBER, CHERNOFF, "Wald", "Wilson", "Hoeffding"]

# Two statistic values closer than this are the same lattice atom up to rounding. The tolerance
# only ever adds outcomes to an acceptance region, so it can raise coverage, never lower it.
TIE_ATOL = 1e-12
TIE_RTOL = 1e-9


def binomial_logpmf(n: int, thetas: np.ndarray) -> np.ndarray:
    """log P_theta(K = k) for k = 0..n, one row per candidate; shape (M, n + 1)."""
    th = np.asarray(thetas, dtype=np.float64).reshape(-1, 1)
    k = np.arange(n + 1, dtype=np.float64)[None, :]
    logc = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = logc + k * np.log(th) + (n - k) * np.log1p(-th)
    lp = np.where((k == 0) & (th == 0.0), 0.0, lp)
    lp = np.where((k == n) & (th == 1.0), 0.0, lp)
    return lp


def binomial_pmf(n: int, thetas: np.ndarray) -> np.ndarray:
    return np.exp(binomial_logpmf(n, thetas))


def bernoulli_centered_cgf(eta: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """log E_theta exp(eta (X - theta)) for X ~ Bernoulli(theta); stable for large |eta|."""
    eta = np.asarray(eta, dtype=np.float64)
    th = np.asarray(theta, dtype=np.float64)
    with np.errstate(divide="ignore"):
        a = np.logaddexp(np.log1p(-th), np.log(th) + eta)
    return a - eta * th


def bernoulli_sym_log_e(theta: np.ndarray, eta: np.ndarray, k: np.ndarray, n: int) -> np.ndarray:
    """log of (1/2)[e^{eta S - n L(eta)} + e^{-eta S - n L(-eta)}], S = k - n theta."""
    th = np.asarray(theta, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    s = np.asarray(k, dtype=np.float64) - n * th
    a = eta * s - n * bernoulli_centered_cgf(eta, th)
    b = -eta * s - n * bernoulli_centered_cgf(-eta, th)
    return np.logaddexp(a, b) - np.log(2.0)


def one_shot_tilt(theta: np.ndarray, n: int, alpha: float) -> np.ndarray:
    """eta(theta) = sqrt(2 log(1/alpha)) / (sigma(theta) sqrt(n)), sigma(theta) = sqrt(theta (1 - theta))."""
    th = np.asarray(theta, dtype=np.float64)
    return np.sqrt(2.0 * np.log(1.0 / alpha)) / (np.sqrt(th * (1.0 - th)) * np.sqrt(n))


def tie_tolerance(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return TIE_ATOL + TIE_RTOL * np.abs(np.where(np.isfinite(c), c, 0.0))


def calibrated_threshold(stat: np.ndarray, prob: np.ndarray, level: float, chunk: int = 2048) -> np.ndarray:
    """Per-row lower ``level``-quantile of ``stat`` under the row's probabilities."""
    stat = np.asarray(stat, dtype=np.float64)
    prob = np.asarray(prob, dtype=np.float64)
    m = stat.shape[0]
    out = np.empty(m)
    for s0 in range(0, m, chunk):
        st = stat[s0:s0 + chunk]
        pr = prob[s0:s0 + chunk]
        order = np.argsort(st, axis=1, kind="stable")
        sv = np.take_along_axis(st, order, axis=1)
        pv = np.take_along_axis(pr, order, axis=1)
        hit = np.cumsum(pv, axis=1) >= level
        if not hit[:, -1].all():
            raise ValueError("a row's probabilities never reach the level")
        j = np.argmax(hit, axis=1)
        out[s0:s0 + chunk] = sv[np.arange(sv.shape[0]), j]
    return out


def accept(stat: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Acceptance of the calibrated rule: stat <= c, with the atoms tied to c accepted too."""
    return np.asarray(stat) <= np.asarray(c) + tie_tolerance(c)


def _binary_kl(a, b):
    a = min(max(a, 1e-12), 1 - 1e-12)
    b = min(max(b, 1e-12), 1 - 1e-12)
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def _ci_chernoff_kl(k, n, alpha):
    p = k / n
    budget = np.log(2.0 / alpha)
    lo = 0.0 if k == 0 else optimize.brentq(lambda q: n * _binary_kl(p, q) - budget, 1e-12, p)
    hi = 1.0 if k == n else optimize.brentq(lambda q: n * _binary_kl(p, q) - budget, p, 1 - 1e-12)
    return lo, hi


def _ci_wald(k, n, alpha):
    p = k / n
    z = stats.norm.ppf(1 - alpha / 2)
    h = z * np.sqrt(max(p * (1 - p), 0.0) / n)
    return p - h, p + h


def _ci_wilson(k, n, alpha):
    p = k / n
    z = stats.norm.ppf(1 - alpha / 2)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z / d) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return c - h, c + h


def _ci_hoeffding(k, n, alpha):
    p = k / n
    h = np.sqrt(np.log(2.0 / alpha) / (2 * n))
    return p - h, p + h


def _ci_clopper_pearson(k, n, alpha):
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


INTERVALS = {CHERNOFF: _ci_chernoff_kl, "Wald": _ci_wald, "Wilson": _ci_wilson,
             "Hoeffding": _ci_hoeffding, "Clopper-Pearson": _ci_clopper_pearson}


def cis_for_n(n: int, alpha: float) -> dict:
    """Every interval method's interval at every count k = 0..n."""
    return {m: [f(k, n, alpha) for k in range(n + 1)] for m, f in INTERVALS.items()}


def coverage_interval(ps: np.ndarray, n: int, cis_m: list) -> np.ndarray:
    """Coverage of an interval method at every p: sum_k Binom(k; n, p) [p in CI(k)]."""
    pmf = binomial_pmf(n, ps)
    lo = np.array([c[0] for c in cis_m])
    hi = np.array([c[1] for c in cis_m])
    covered = (lo[None, :] <= ps[:, None]) & (ps[:, None] <= hi[None, :])
    return (pmf * covered).sum(axis=1)


def fiber_coverage(ps: np.ndarray, n: int, alpha: float) -> dict:
    """Coverage of the fixed-tilt fiber at every p, at the Markov threshold and calibrated."""
    k = np.arange(n + 1)
    stat = bernoulli_sym_log_e(ps[:, None], one_shot_tilt(ps, n, alpha)[:, None], k[None, :], n)
    pmf = binomial_pmf(n, ps)
    rejected = stat >= np.log(1.0 / alpha)
    c_cal = calibrated_threshold(stat, pmf, 1 - alpha)
    return {"coverage": (pmf * ~rejected).sum(axis=1),
            "coverage_calibrated": (pmf * accept(stat, c_cal[:, None])).sum(axis=1)}


def interval_covered(cis_m: list):
    """The counts an interval method covers at each p: the same counts summed by ``coverage_interval``."""
    lo = np.array([c[0] for c in cis_m])
    hi = np.array([c[1] for c in cis_m])

    def covered(ps: np.ndarray) -> np.ndarray:
        return (lo[None, :] <= ps[:, None]) & (ps[:, None] <= hi[None, :])

    return covered


def interval_jumps(cis_m: list) -> np.ndarray:
    """Every endpoint of an interval method's intervals: the only possible jumps of its coverage."""
    return np.array([x for c in cis_m for x in c], dtype=np.float64)


def fiber_covered(n: int, alpha: float):
    """The counts the fixed-tilt fiber accepts at each p at the Markov threshold: the same counts summed by
    ``fiber_coverage``."""
    k = np.arange(n + 1)

    def covered(ps: np.ndarray) -> np.ndarray:
        stat = bernoulli_sym_log_e(ps[:, None], one_shot_tilt(ps, n, alpha)[:, None], k[None, :], n)
        return ~(stat >= np.log(1.0 / alpha))

    return covered


def fiber_jumps(n: int, alpha: float, lo: float, hi: float, ngrid: int = 20001) -> np.ndarray:
    """Every p in [lo, hi] where the fixed-tilt fiber starts or stops accepting a count at the Markov
    threshold: each root of ``stat(p, k) = log(1/alpha)``, bracketed on an ``ngrid``-point grid and refined
    by Brent's method."""
    c = np.log(1.0 / alpha)
    grid = np.linspace(lo, hi, ngrid)
    roots = []
    for k in range(n + 1):
        def gap(p, k=k):
            return float(bernoulli_sym_log_e(p, one_shot_tilt(p, n, alpha), k, n)) - c

        rejected = bernoulli_sym_log_e(grid, one_shot_tilt(grid, n, alpha), k, n) >= c
        for i in np.flatnonzero(rejected[:-1] != rejected[1:]):
            roots.append(optimize.brentq(gap, grid[i], grid[i + 1], xtol=1e-15, rtol=4 * np.finfo(float).eps))
    return np.sort(np.array(roots, dtype=np.float64))


def coverage_at(ps: np.ndarray, n: int, covered) -> np.ndarray:
    """Exact coverage at every p: the binomial probability of the counts given by ``covered(ps)``."""
    return (binomial_pmf(n, ps) * covered(ps)).sum(axis=1)


def coverage_infimum(n: int, covered, jumps: np.ndarray, lo: float, hi: float) -> tuple[float, float, str]:
    """The infimum over p in [lo, hi] of a set's exact coverage, the p where it sits, and the side.

    ``covered(ps)`` gives the counts the set covers at each p; they change only at ``jumps``. Between two
    consecutive jumps the covered counts are one run k1..k2. The run's probability has derivative
    n [b(k1 - 1; n - 1, p) - b(k2; n - 1, p)] in p, which changes sign at most once, from positive to
    negative, so on each piece the coverage rises and then falls. Its infimum on the piece is therefore the
    limit at one of the piece's two ends. The infimum over [lo, hi] is the smallest of these limits and of the
    coverage at each jump, at lo and at hi. The side is "at" when the infimum is attained at p, "below" for
    the limit as p rises to p, and "above" for the limit as p falls to p.
    """
    jumps = np.asarray(jumps, dtype=np.float64)
    pts = np.unique(np.concatenate([[lo, hi], jumps[(jumps > lo) & (jumps < hi)]]))
    t = np.linspace(0.05, 0.95, 19)
    inner = pts[:-1, None] + np.diff(pts)[:, None] * t[None, :]
    held = covered(inner.ravel()).reshape(inner.shape + (n + 1,))
    run = held[:, 0, :]
    assert (held == run[:, None, :]).all(), "the covered counts change inside a piece"
    for row in run:
        k = np.flatnonzero(row)
        assert k.size == 0 or k[-1] - k[0] + 1 == k.size, "a piece's covered counts are not one run"
    pmf = binomial_pmf(n, pts)
    below = (pmf[1:] * run).sum(axis=1)
    above = (pmf[:-1] * run).sum(axis=1)
    inside = (binomial_pmf(n, inner.ravel()).reshape(held.shape) * run[:, None, :]).sum(axis=2)
    assert (inside >= np.minimum(below, above)[:, None] - 1e-12).all(), "a piece dips below its end limits"
    cands = [(coverage_at(pts, n, covered), pts, "at"), (below, pts[1:], "below"), (above, pts[:-1], "above")]
    return min(((float(v[i]), float(at[i]), side) for v, at, side in cands for i in [int(np.argmin(v))]),
               key=lambda c: c[0])


def wald_coverage_plane(alpha: float, ns: list, ngrid: int = 90):
    """Wald coverage minus the nominal level over the (p, n) plane."""
    ps = np.linspace(0.005, 0.5, ngrid)
    grid = np.zeros((len(ns), len(ps)))
    for i, n in enumerate(ns):
        cis_wald = [_ci_wald(k, n, alpha) for k in range(n + 1)]
        grid[i] = coverage_interval(ps, n, cis_wald) - (1 - alpha)
    return ps, np.array(ns), grid
