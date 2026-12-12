"""What a benchmark row measures.

Coverage is reported with a Wilson interval on the coverage estimate itself, so
a reader can tell a real shortfall from Monte Carlo noise. Widths are reported
as mean, median and quantiles; an infinite or empty set is counted, never
silently dropped.

Every row is also priced in nats, through :func:`conf_fiber.audit.audit`, the
package's one implementation of that accounting. A level-``alpha`` set is
granted ``log(1/alpha)`` nats. A set whose realized miscoverage is ``m``
demands ``log(1/m)``. The difference ``log(alpha/m)`` is its unspent budget:
positive when the set over-covers (wider than required at its level),
negative when it under-covers (its realized miscoverage exceeds ``alpha``).
Each of these carries the Wilson interval on coverage through the
monotone map from coverage to nats. With no observed miss the point estimate is
unbounded, and only a lower bound is reported.

Width ratios against a reference are paired: both methods ran on the same
replicates, so the standard error of a ratio comes from the per-replicate pairs.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm

from ..audit import audit

__all__ = [
    "NATS_KEYS",
    "checkpoint_widths",
    "interval_measurements",
    "interval_widths",
    "nats_measurements",
    "paired_width_ratio",
    "sequence_measurements",
    "wilson_interval",
]

#: The nat-scale keys every scored row carries, in display order.
NATS_KEYS = (
    "granted_nats",
    "demanded_nats",
    "demanded_nats_lo95",
    "demanded_nats_hi95",
    "unspent_nats",
    "unspent_nats_lo95",
    "unspent_nats_hi95",
    "over_coverage_factor",
    "over_coverage_factor_lo95",
    "over_coverage_factor_hi95",
    "nats_bound",
)


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``."""
    if n <= 0:
        return (math.nan, math.nan)
    z = float(norm.ppf(0.5 + confidence / 2.0))
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def _finite(v: float) -> float | None:
    return float(v) if math.isfinite(v) else None


def nats_measurements(covered: int, reps: int, alpha: float) -> dict[str, Any]:
    """Granted, demanded and unspent nats of one cell, each with a 95% interval.

    Parameters
    ----------
    covered : int
        Replicates whose set contained the true mean (for a sequence: paths that
        never lost it).
    reps : int
        Replicates in the cell.
    alpha : float
        The level the sets were built for.

    Returns
    -------
    dict
        ``granted_nats`` (``log(1/alpha)``), ``demanded_nats`` (``log(1/m)``,
        ``m`` the realized miscoverage), ``unspent_nats`` (``log(alpha/m)``) and
        ``over_coverage_factor`` (``alpha/m``), each with ``_lo95`` and ``_hi95``
        bounds carried through from the Wilson interval on coverage, and
        ``nats_bound``: ``"two-sided"``, or ``"lower-only"`` when no replicate
        missed. In that case the point estimate and the upper bounds are
        ``None`` (unbounded), and ``nats_note`` says so.

    Examples
    --------
    >>> d = nats_measurements(99, 100, 0.05)
    >>> round(d["granted_nats"], 4), round(d["demanded_nats"], 4), round(d["unspent_nats"], 4)
    (2.9957, 4.6052, 1.6094)
    >>> nats_measurements(100, 100, 0.05)["nats_bound"]
    'lower-only'
    """
    if reps <= 0:
        out: dict[str, Any] = dict.fromkeys(NATS_KEYS)
        out["granted_nats"] = -math.log(alpha)
        return out
    misses = reps - int(covered)
    lo_cov, hi_cov = wilson_interval(int(covered), reps)
    point = audit(min(1.0, max(0.0, covered / reps)), alpha)
    low = audit(lo_cov, alpha)  # less coverage, fewer nats demanded
    high = audit(hi_cov, alpha) if misses > 0 else None
    out = {
        "granted_nats": point.granted_nats,
        "demanded_nats": _finite(point.demanded_nats),
        "demanded_nats_lo95": _finite(low.demanded_nats),
        "demanded_nats_hi95": _finite(high.demanded_nats) if high else None,
        "unspent_nats": _finite(point.unspent_nats),
        "unspent_nats_lo95": _finite(low.unspent_nats),
        "unspent_nats_hi95": _finite(high.unspent_nats) if high else None,
        "over_coverage_factor": _finite(point.over_coverage_factor),
        "over_coverage_factor_lo95": _finite(low.over_coverage_factor),
        "over_coverage_factor_hi95": _finite(high.over_coverage_factor) if high else None,
        "nats_bound": "two-sided" if misses > 0 else "lower-only",
    }
    if misses == 0:
        out["nats_note"] = (
            f"no miss in {reps} replicates: the unspent budget is at least "
            f"{out['unspent_nats_lo95']:.3f} nats (95% lower bound); the point estimate "
            "and the upper bound are unbounded on this evidence"
        )
    return out


def interval_widths(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Per-replicate widths ``hi - lo``, with conventions for empty sets, same-infinity pairs and NaNs.

    An empty set (``hi < lo``) has width 0. An endpoint that is NaN gives NaN.
    Both endpoints at the same infinity give ``hi - lo = nan``. Such a pair does
    not locate the mean at all, so the convention here is an infinite width.
    :func:`sequence_measurements` filters its widths by ``isfinite | isinf``,
    which drops NaN, so a pair left as NaN would be missing from its infinite
    fraction. As an infinite width the pair enters that fraction.
    """
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    bad = np.isnan(lo) | np.isnan(hi)
    empty = (~bad) & (hi < lo)
    both_inf = (~bad) & np.isinf(lo) & np.isinf(hi) & (lo == hi)
    with np.errstate(invalid="ignore"):
        return np.where(bad, np.nan, np.where(empty, 0.0, np.where(both_inf, np.inf, hi - lo)))


def checkpoint_widths(lo: np.ndarray, hi: np.ndarray, checkpoints: list[int]) -> np.ndarray:
    """Widths of sequences at each checkpoint ``t`` (column ``t - 1``), shape ``(reps, len(checkpoints))``."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    cols = [int(t) - 1 for t in checkpoints]
    return interval_widths(lo[:, cols], hi[:, cols])


def paired_width_ratio(width: np.ndarray, reference_width: np.ndarray) -> dict[str, Any]:
    """The width of one method relative to a reference, on the same replicates.

    Both statistics are computed on the replicates where the reference width is
    positive and both widths are finite, so each estimates its quantity
    conditional on that subset. ``pairs`` is the number of replicates in the
    subset and ``frac_excluded`` the fraction left out.

    Parameters
    ----------
    width, reference_width : ndarray
        Per-replicate widths of the method and of the reference, computed on the
        same data (common random numbers), so replicate ``i`` of one is paired
        with replicate ``i`` of the other.

    Returns
    -------
    dict
        ``ratio_of_means`` (mean width over the reference's mean width) with its
        paired delta-method standard error ``ratio_of_means_se``,
        ``mean_of_ratios`` (the mean per-replicate ratio) with
        ``mean_of_ratios_se``, the number of ``pairs`` used, and
        ``frac_excluded``: the fraction of replicates left out because either
        width is infinite or NaN, or the reference's width is zero.

    Examples
    --------
    >>> d = paired_width_ratio(np.array([2.0, 4.0, 6.0]), np.array([1.0, 2.0, 2.0]))
    >>> round(d["ratio_of_means"], 4), round(d["mean_of_ratios"], 4)
    (2.4, 2.3333)
    """
    w = np.asarray(width, dtype=np.float64).ravel()
    r = np.asarray(reference_width, dtype=np.float64).ravel()
    if w.shape != r.shape:
        msg = f"paired widths need the same replicates; got {w.shape} and {r.shape}."
        raise ValueError(msg)
    ok = np.isfinite(w) & np.isfinite(r) & (r > 0)
    k = int(ok.sum())
    out: dict[str, Any] = {
        "pairs": k,
        "frac_excluded": float(1.0 - ok.mean()) if w.size else None,
        "ratio_of_means": None,
        "ratio_of_means_se": None,
        "mean_of_ratios": None,
        "mean_of_ratios_se": None,
    }
    if k == 0:
        return out
    wk, rk = w[ok], r[ok]
    rbar = float(rk.mean())
    rom = float(wk.mean()) / rbar
    ratios = wk / rk
    out["ratio_of_means"] = rom
    out["mean_of_ratios"] = float(ratios.mean())
    if k > 1:
        # delta method for a ratio of paired means: Var(W - R V) / (k * Vbar^2)
        out["ratio_of_means_se"] = float((wk - rom * rk).std(ddof=1) / (math.sqrt(k) * rbar))
        out["mean_of_ratios_se"] = float(ratios.std(ddof=1) / math.sqrt(k))
    return out


def _width_stats(width: np.ndarray) -> dict[str, float | None]:
    finite = np.isfinite(width)
    w = width[finite]
    out: dict[str, float | None] = {
        "frac_infinite": float(1.0 - finite.mean()) if width.size else None,
    }
    if w.size:
        q = np.quantile(w, [0.1, 0.5, 0.9])
        out.update(
            mean_width=float(w.mean()),
            median_width=float(q[1]),
            width_q10=float(q[0]),
            width_q90=float(q[2]),
            sd_width=float(w.std(ddof=1)) if w.size > 1 else 0.0,
        )
    else:
        out.update(mean_width=None, median_width=None, width_q10=None, width_q90=None, sd_width=None)
    return out


def interval_measurements(
    lo: np.ndarray, hi: np.ndarray, mean: float, *, alpha: float | None = None
) -> dict[str, Any]:
    """Coverage and width of one cell of fixed-n intervals, priced in nats when ``alpha`` is given."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    reps = lo.size
    bad = np.isnan(lo) | np.isnan(hi)
    empty = (~bad) & (hi < lo)
    covered = (~bad) & (lo <= mean) & (mean <= hi)
    k = int(covered.sum())
    clo, chi = wilson_interval(k, reps)
    width = interval_widths(lo, hi)
    out: dict[str, Any] = {
        "reps": reps,
        "covered": k,
        "coverage": k / reps if reps else None,
        "coverage_lo95": clo,
        "coverage_hi95": chi,
        "frac_nan": float(bad.mean()) if reps else None,
        "frac_empty": float(empty.mean()) if reps else None,
        "miss_below": float(((~bad) & (hi < mean)).mean()) if reps else None,
        "miss_above": float(((~bad) & (lo > mean)).mean()) if reps else None,
    }
    out.update(_width_stats(width[~bad]))
    if alpha is not None:
        out.update(nats_measurements(k, reps, alpha))
    return out


def sequence_measurements(
    lo: np.ndarray,
    hi: np.ndarray,
    mean: float,
    *,
    checkpoints: list[int],
    t_min: int = 1,
    alpha: float | None = None,
) -> dict[str, Any]:
    """Time-uniform miscoverage and widths at checkpoints for one cell of sequences.

    ``lo`` and ``hi`` have shape ``(reps, T)``; entry ``t - 1`` is the set after
    ``t`` observations. A path is a miss when the mean leaves the set at any
    time ``t >= t_min``. Widths are reported at each checkpoint ``t``, with
    ``miscoverage_by_t``, the fraction of paths that have missed by time ``t``.
    With ``alpha`` the time-uniform miscoverage, and the miscoverage by each
    checkpoint, are priced in nats.
    """
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    reps, horizon = lo.shape
    s = max(1, int(t_min)) - 1
    bad = np.isnan(lo[:, s:]) | np.isnan(hi[:, s:])
    out_of = bad | (lo[:, s:] > mean) | (hi[:, s:] < mean)
    missed = out_of.any(axis=1)
    k = int(missed.sum())
    mlo, mhi = wilson_interval(k, reps)
    first_miss = np.where(missed, out_of.argmax(axis=1) + s + 1, -1)
    widths: dict[str, Any] = {}
    for t in checkpoints:
        if 1 <= t <= horizon:
            w = interval_widths(lo[:, t - 1], hi[:, t - 1])
            stats = _width_stats(w[np.isfinite(w) | np.isinf(w)])
            entry: dict[str, Any] = {
                "mean_width": stats["mean_width"],
                "median_width": stats["median_width"],
                "frac_infinite": stats["frac_infinite"],
                "coverage_at_t": float(((lo[:, t - 1] <= mean) & (mean <= hi[:, t - 1])).mean()),
            }
            if t >= s + 1:
                k_t = int(np.count_nonzero(missed & (first_miss <= t)))
                entry["missed_by_t"] = k_t
                entry["miscoverage_by_t"] = k_t / reps if reps else None
                if alpha is not None:
                    nt = nats_measurements(reps - k_t, reps, alpha)
                    entry.update({f"{key}_by_t": nt[key] for key in
                                  ("unspent_nats", "unspent_nats_lo95", "unspent_nats_hi95", "nats_bound")})
            widths[str(t)] = entry
    out: dict[str, Any] = {
        "reps": reps,
        "horizon": horizon,
        "t_min": s + 1,
        "paths_missed": k,
        "miscoverage": k / reps if reps else None,
        "miscoverage_lo95": mlo,
        "miscoverage_hi95": mhi,
        "median_first_miss": float(np.median(first_miss[missed])) if k else None,
        "frac_nan": float(bad.any(axis=1).mean()),
        "widths": widths,
    }
    if alpha is not None:
        out.update(nats_measurements(reps - k, reps, alpha))
    return out
