"""The bounded-mean ledger, evaluated across a grid of candidate means.

This construction is specific to this paper and is kept here rather than in
``conf_fiber``: it gives the anytime and fixed-horizon members of the bounded-mean
ledger, set against the betting intervals in ``bounded_mean_ledger.py``, and it
is not a general-purpose primitive.

Both variants are wealth processes in the Kelly sense. Against a candidate mean
``m``, a bet ``b`` in ``[0, 1]`` pays ``b x / m + (1 - b)(1 - x)/(1 - m)`` per
observation, which has unit mean under ``m`` whatever ``b`` is, so any
*predictable* choice of ``b`` gives an exact e-process. Two choices appear:

* **Universal portfolio.** Mix over ``b`` against the Jeffreys prior. The
  mixture is itself a wealth process, and its log-wealth trails the best fixed
  bet in hindsight by a closed-form regret.
* **Flattened leader.** Track the empirical Kelly-optimal bet on the data
  before the current step and shrink it toward one half. The one-step lag keeps
  the bet predictable; the shrinkage keeps the wealth from being destroyed by an
  early extreme observation, and its weight decays as the record accumulates.

One ``(n, M, Q)`` tensor serves both variants plus the (non-predictable, so
inadmissible as a test) empirical Kelly leader at once, which is what makes an
adequately powered benchmark affordable on a laptop.

A note on the bet grid, since it is easy to mistake for an approximation that
could cost validity: it is used both as the quadrature for the Jeffreys mixture
and as the grid the empirical leader is maximized over. Grid resolution cannot
break validity -- any predictable bet gives an exact e-process, coarse or fine.
It can only cost a little width.
"""

from __future__ import annotations

import numpy as np

_Q = 256
_U = (np.arange(_Q) + 0.5) * (np.pi / 2) / _Q
_B = np.sin(_U) ** 2  # Jeffreys nodes, dense near 0 and 1
_LOGW = np.full(_Q, -np.log(_Q))  # uniform in u  <=>  Dirichlet(1/2, 1/2) in b


def _cum_tensor(x: np.ndarray, ms: np.ndarray):
    """``cum[t, m, q]`` = running log-wealth of bet ``q`` against mean ``m``."""
    a1 = x[:, None] / ms[None, :]
    a0 = (1.0 - x)[:, None] / (1.0 - ms)
    val = _B[None, None, :] * a1[:, :, None] + (1.0 - _B)[None, None, :] * a0[:, :, None]
    np.maximum(val, 1e-300, out=val)
    np.log(val, out=val)
    np.cumsum(val, axis=0, out=val)
    return val, a1, a0


def ledger_grid(x: np.ndarray, ms: np.ndarray, chunk: int = 64):
    """Running log-wealth of each variant, shape ``(n, M)`` apiece.

    Returns ``(universal_portfolio, flattened_leader, empirical_leader)``. The
    third is reported for reference only: the empirical leader peeks at the
    observation it is betting on, so it is not a valid e-process and must not be
    thresholded.
    """
    x = np.asarray(x, dtype=np.float64)
    n, m_count = x.size, ms.size
    up = np.empty((n, m_count))
    flat = np.empty((n, m_count))
    leader = np.empty((n, m_count))
    seen = np.arange(n, dtype=np.float64)[:, None]  # observations before step t
    for start in range(0, m_count, chunk):
        stop = min(start + chunk, m_count)
        cum, a1, a0 = _cum_tensor(x, ms[start:stop])
        # Universal portfolio: log-mixture over the bet grid, in a stable form.
        peak = cum.max(axis=2, keepdims=True)
        up[:, start:stop] = peak[:, :, 0] + np.log(
            np.exp(cum - peak + _LOGW[None, None, :]).sum(axis=2)
        )
        # Empirical Kelly leader, and the predictable bet derived from it.
        leader[:, start:stop] = cum.max(axis=2)
        b_hat = _B[cum.argmax(axis=2)]  # (n, stop - start), measurable at t
        b_prev = np.vstack([np.full((1, stop - start), 0.5), b_hat[:-1]])
        b_flat = np.where(
            seen > 0, (seen * b_prev + 0.5 * (1.0 - b_prev)) / (seen + 0.5), 0.5
        )
        flat[:, start:stop] = np.cumsum(
            np.log(np.maximum(b_flat * a1 + (1.0 - b_flat) * a0, 1e-300)), axis=0
        )
    return up, flat, leader


def _bracket(stat_row: np.ndarray, ms: np.ndarray, threshold: float) -> tuple[float, float]:
    accepted = stat_row < threshold
    if not accepted.any():
        return float("nan"), float("nan")
    idx = np.flatnonzero(accepted)
    return float(ms[idx[0]]), float(ms[idx[-1]])


def ledger_intervals(
    x: np.ndarray, alpha: float, anytime: bool, coarse: int = 129, fine: int = 129
) -> dict[str, tuple[float, float]]:
    """Invert both ledger variants into intervals for the mean.

    A two-stage grid -- a coarse bracket, then a fine local grid within the
    bracket -- reaches a spacing of the bracket's width over 128. It costs less
    than a single grid that fine when the bracket spans less than about a third
    of ``[0, 1]``.

    Parameters
    ----------
    x : ndarray
        Observations in ``[0, 1]``.
    alpha : float
        Level; the wealth threshold is ``1 / alpha``.
    anytime : bool
        When true, threshold the running maximum of the wealth, giving a set
        valid at every sample size. When false, threshold only the terminal
        wealth, giving the fixed-horizon member.

    Returns
    -------
    dict
        ``{'up': (lo, hi), 'flat': (lo, hi)}``.
    """
    threshold = np.log(1.0 / alpha)
    out: dict[str, tuple[float, float]] = {}
    ms_coarse = np.linspace(1e-4, 1 - 1e-4, coarse)
    up_coarse, flat_coarse, _ = ledger_grid(x, ms_coarse)
    for name, arr in (("up", up_coarse), ("flat", flat_coarse)):
        stat = arr.max(axis=0) if anytime else arr[-1]
        lo, hi = _bracket(stat, ms_coarse, threshold)
        if not np.isfinite(lo):
            out[name] = (float("nan"), float("nan"))
            continue
        step = ms_coarse[1] - ms_coarse[0]
        ms_fine = np.linspace(max(1e-4, lo - step), min(1 - 1e-4, hi + step), fine)
        up_fine, flat_fine, _ = ledger_grid(x, ms_fine)
        refined = up_fine if name == "up" else flat_fine
        stat = refined.max(axis=0) if anytime else refined[-1]
        out[name] = _bracket(stat, ms_fine, threshold)
    return out
