"""Sequential comparators for the reproduction scripts, and the exact path enumeration.

Four confidence sequences for a mean -- Hoeffding, predictable-plug-in empirical Bernstein,
hedged-capital betting and the Robbins normal mixture -- and the enumeration of every binary
path of a given length with its probability. ``reproduce/bounded_mean_ledger.py`` and
``reproduce/coverage_and_baselines.py`` compare against the sequences, and ``smoke_test.py``
uses the enumeration.

**Data contract.** Every confidence sequence consumes a 1-D stream ``x`` of per-step
observations and returns a ``(center, lower, upper)`` triple of arrays aligned index-for-index
to ``x``, with ``P(forall t: mu in [L_t, U_t]) >= 1 - alpha``. The intervals are nested
(running intersection), so a decision may be made at any data-dependent stopping time without
inflating the error.
"""

from __future__ import annotations

import itertools

import numpy as np

__all__ = [
    "hoeffding_cs",
    "empirical_bernstein_cs",
    "betting_cs",
    "mixture_cs",
    "enumerate_bernoulli_paths",
]


def _as_1d(x: np.ndarray) -> np.ndarray:
    """Coerce ``x`` to a contiguous 1-D ``float64`` array (the stream contract)."""
    a = np.asarray(x, dtype=np.float64)
    return np.atleast_1d(a).ravel()


def _cumulative_mean(x: np.ndarray) -> np.ndarray:
    """Running mean ``bar x_t = (1/t) sum_{i<=t} x_i``, aligned to ``x``."""
    x = _as_1d(x)
    t = np.arange(1, x.size + 1, dtype=np.float64)
    return np.cumsum(x) / t


def _cumulative_var(x: np.ndarray, *, prior_var: float = 0.0, prior_weight: float = 0.0) -> np.ndarray:
    """Running (predictable) variance estimate ``hat sigma^2_t``, aligned to ``x``.

    Uses the plug-in ``(sum x^2 - (sum x)^2 / t) / (t - 1)`` with an optional
    shrinkage prior ``prior_var`` carrying ``prior_weight`` pseudo-observations
    (the Waudby-Smith--Ramdas ``1/4``-shrinkage for ``[0, 1]`` data).
    """
    x = _as_1d(x)
    t = np.arange(1, x.size + 1, dtype=np.float64)
    s = np.cumsum(x)
    s2 = np.cumsum(x * x)
    num = (s2 - s * s / t) + prior_weight * prior_var
    den = np.maximum(t - 1.0 + prior_weight, 1.0)
    return num / den


def _normal_mixture_halfwidth(t: np.ndarray, sigma2: float, rho: float, alpha: float) -> np.ndarray:
    r"""Half-width of the Robbins normal-mixture sub-Gaussian CS on the mean.

    For increments with variance proxy ``sigma2`` and mixture scale ``rho``, the
    mixture e-process excludes a mean ``m`` once ``|S_t - t m|`` exceeds a curved
    boundary; dividing that boundary by ``t`` gives the half-width
    ``(1/t) sqrt(2 (V + rho) [1/2 log((V + rho)/rho) + log(1/alpha)])``,
    ``V = sigma2 t``.
    """
    v = sigma2 * t
    boundary = np.sqrt(2.0 * (v + rho) * (0.5 * np.log((v + rho) / rho) + np.log(1.0 / alpha)))
    return boundary / t


def _intersect(center: np.ndarray, lower: np.ndarray, upper: np.ndarray, *,
               clip: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Make a raw per-time interval a nested CS (running max of lowers / min of uppers)."""
    lower = np.maximum.accumulate(lower)
    upper = np.minimum.accumulate(upper)
    if clip is not None:
        lower = np.clip(lower, clip[0], clip[1])
        upper = np.clip(upper, clip[0], clip[1])
    upper = np.maximum(upper, lower)
    return center, lower, upper


def hoeffding_cs(x: np.ndarray, *, alpha: float = 0.05,
                 lo: float = 0.0, hi: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Hoeffding-style (variance-agnostic) confidence sequence for a bounded mean.

    For ``x_i in [lo, hi]`` the centered increments are ``sigma^2``-sub-Gaussian
    with the Hoeffding proxy ``sigma^2 = (hi - lo)^2 / 4``; the Robbins
    normal-mixture boundary at that proxy yields a time-uniform CS whose width
    shrinks at the ``sqrt(log t / t)`` rate — worst-case optimal but wasteful when
    the data have low variance (use :func:`empirical_bernstein_cs` then).

    Parameters
    ----------
    x : ndarray of float, shape ``(n,)``
        The bounded observation stream (coerced to 1-D ``float64``).
    alpha : float, optional
        Miscoverage level; coverage is ``1 - alpha`` uniformly over time.
        Default ``0.05``.
    lo : float, optional
        Lower bound of the observation range ``[lo, hi]``. Default ``0.0``.
    hi : float, optional
        Upper bound of the observation range ``[lo, hi]``. Default ``1.0``.

    Returns
    -------
    (center, lower, upper) : tuple of ndarray, each shape ``(n,)``
        Running mean and the nested interval, all aligned to ``x``.
    """
    x = _as_1d(x)
    t = np.arange(1, x.size + 1, dtype=np.float64)
    center = _cumulative_mean(x)
    w = _normal_mixture_halfwidth(t, sigma2=(hi - lo) ** 2 / 4.0, rho=1.0, alpha=alpha)
    return _intersect(center, center - w, center + w, clip=(lo, hi))


def empirical_bernstein_cs(x: np.ndarray, *, alpha: float = 0.05, c: float = 0.75,
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Waudby-Smith--Ramdas predictable-plug-in empirical-Bernstein CS for ``[0, 1]`` data.

    A closed-form, variance-adaptive confidence sequence. With running mean
    ``hat mu_i`` and variance ``hat sigma^2_i`` (``1/2`` and ``1/4`` priors), the
    predictable bets ``lambda_i = min(c, sqrt(2 log(2/alpha) /
    (hat sigma^2_{i-1} i log(1 + i))))`` give the weighted-mean center and the
    half-width ``(log(2/alpha) + sum_i psi_E(lambda_i) (x_i - hat mu_{i-1})^2) /
    sum_i lambda_i`` with ``psi_E(lambda) = -log(1 - lambda) - lambda``. The width
    tracks the empirical variance and is far tighter than Hoeffding on
    low-variance streams.

    Parameters
    ----------
    x : ndarray of float, shape ``(n,)``
        The ``[0, 1]``-valued observation stream (coerced to 1-D ``float64``).
    alpha : float, optional
        Miscoverage level. Default ``0.05``.
    c : float, optional
        Cap on the predictable bet ``lambda_i`` (keeps the wealth nonnegative).
        Default ``0.75``.

    Returns
    -------
    (center, lower, upper) : tuple of ndarray, each shape ``(n,)``
        Weighted-mean center and the nested interval, all aligned to ``x``.
    """
    x = _as_1d(x)
    n = x.size
    t = np.arange(1, n + 1, dtype=np.float64)
    # Running plug-in mean / variance (predictable: shift by one so bets use only the past).
    mu_hat = (0.5 + np.cumsum(x)) / (1.0 + t)  # 1/2-prior running mean
    mu_prev = np.concatenate(([0.5], mu_hat[:-1]))
    sig2 = _cumulative_var(x, prior_var=0.25, prior_weight=1.0)
    sig2_prev = np.concatenate(([0.25], sig2[:-1]))
    lam = np.minimum(c, np.sqrt(2.0 * np.log(2.0 / alpha) / (sig2_prev * t * np.log(1.0 + t))))
    lam = np.clip(lam, 1e-6, c)
    psi = -np.log1p(-lam) - lam  # empirical-Bernstein CGF bound
    denom = np.cumsum(lam)
    center = np.cumsum(lam * x) / denom
    w = (np.log(2.0 / alpha) + np.cumsum(psi * (x - mu_prev) ** 2)) / denom
    return _intersect(center, center - w, center + w, clip=(0.0, 1.0))


def betting_cs(x: np.ndarray, *, alpha: float = 0.05, n_grid: int = 401, lam0: float = 0.5,
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Waudby-Smith--Ramdas hedged-capital betting confidence sequence for ``[0, 1]`` data.

    The CS at time ``t`` is the set of candidate means ``m`` whose two hedged bets
    ``prod_{i<=t}(1 +- lambda_i (x_i - m))`` both stay at or below ``2/alpha`` — the
    means not yet rejected by either the ``mu >= m`` or ``mu <= m`` capital process.
    The bet sequence is the predictable tuning ``lambda_i = min(2, lam0 / sqrt(1 +
    hat sigma^2_{i-1} i))``, with ``hat sigma^2_0 = 1/4``. At ``mu = m`` each capital
    process is then a nonnegative martingale, so by Ville's inequality each crosses
    ``2/alpha`` with probability at most ``alpha/2``, and the set covers ``mu`` at
    every time at once with probability at least ``1 - alpha``. Inverted on a
    length-``n_grid`` mean grid and rounded outward: the interval runs from the last
    grid mean the ``+`` bet rejects to the first the ``-`` bet rejects.

    Parameters
    ----------
    x : ndarray of float, shape ``(n,)``
        The ``[0, 1]``-valued observation stream (coerced to 1-D ``float64``).
    alpha : float, optional
        Miscoverage level; each one-sided wealth is thresholded at ``2/alpha``, so
        coverage is ``1 - alpha`` uniformly over time. Default ``0.05``.
    n_grid : int, optional
        Number of candidate means on the ``[0, 1]`` grid the CS is inverted on.
        Default ``401``.
    lam0 : float, optional
        Base bet magnitude for the predictable tuning. The guarantee holds when every
        bet is at most one, which is the case for ``lam0 <= sqrt(5)/2``.
        Default ``0.5``.

    Returns
    -------
    (center, lower, upper) : tuple of ndarray, each shape ``(n,)``
        Running mean and the interval, all aligned to ``x``.
    """
    x = _as_1d(x)
    n = x.size
    t = np.arange(1, n + 1, dtype=np.float64)
    center = _cumulative_mean(x)
    sig2 = np.maximum(_cumulative_var(x, prior_var=0.25, prior_weight=1.0), 1e-6)
    sig2_prev = np.concatenate(([0.25], sig2[:-1]))
    lam = np.minimum(lam0 / np.sqrt(np.maximum(1.0 + sig2_prev * t, 1.0)), 2.0)
    m_grid = np.linspace(0.0, 1.0, n_grid)
    log_thresh = np.log(2.0 / alpha)
    xm = x[:, None] - m_grid[None, :]  # (n, G)
    log_k_plus = np.cumsum(np.log(np.maximum(1.0 + lam[:, None] * xm, 1e-12)), axis=0)
    log_k_minus = np.cumsum(np.log(np.maximum(1.0 - lam[:, None] * xm, 1e-12)), axis=0)
    # K+ falls and K- rises in m, so each rejects one block at an end of the grid. The
    # interval runs between the two blocks' inner ends, which bracket every unrejected mean.
    lower = np.zeros(n)
    upper = np.ones(n)
    for i in range(n):
        rej_plus = np.flatnonzero(log_k_plus[i] > log_thresh)
        rej_minus = np.flatnonzero(log_k_minus[i] > log_thresh)
        if rej_plus.size:
            lower[i] = m_grid[rej_plus[-1]]
        if rej_minus.size:
            upper[i] = m_grid[rej_minus[0]]
    return _intersect(center, lower, upper, clip=(0.0, 1.0))


def mixture_cs(x: np.ndarray, *, alpha: float = 0.05, sigma2: float = 1.0, rho: float = 1.0,
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Robbins normal-mixture confidence sequence for general sub-Gaussian increments.

    Unlike :func:`hoeffding_cs` (which fixes the ``[0, 1]`` Hoeffding proxy), this
    takes the caller's variance proxy ``sigma2`` for arbitrary-scale increments,
    with mixture scale ``rho`` (smaller ``rho`` = tighter early, looser late). The
    half-width is the same curved normal-mixture boundary divided by ``t``.

    Parameters
    ----------
    x : ndarray of float, shape ``(n,)``
        The sub-Gaussian increment stream (coerced to 1-D ``float64``).
    alpha : float, optional
        Miscoverage level. Default ``0.05``.
    sigma2 : float, optional
        Per-increment sub-Gaussian variance proxy. Default ``1.0``.
    rho : float, optional
        Normal-mixture scale (smaller = tighter early, looser late).
        Default ``1.0``.

    Returns
    -------
    (center, lower, upper) : tuple of ndarray, each shape ``(n,)``
        Running mean and the nested interval, all aligned to ``x``.
    """
    x = _as_1d(x)
    t = np.arange(1, x.size + 1, dtype=np.float64)
    center = _cumulative_mean(x)
    w = _normal_mixture_halfwidth(t, sigma2=sigma2, rho=rho, alpha=alpha)
    return _intersect(center, center - w, center + w)


def enumerate_bernoulli_paths(n: int, p: float) -> tuple[np.ndarray, np.ndarray]:
    r"""Every one of the ``2^n`` binary paths of length ``n`` with its i.i.d.
    ``Bernoulli(p)`` probability.

    Parameters
    ----------
    n : int
        Path length (``2^n`` rows; keep ``n <= 20``).
    p : float
        Per-step success probability.

    Returns
    -------
    paths : ndarray, shape ``(2^n, n)``
        Every ``{0, 1}`` sequence, one per row.
    probs : ndarray, shape ``(2^n,)``
        ``prod_t p^{x_t} (1 - p)^{1 - x_t}``. Sums to 1 exactly. Enables exact
        (non-Monte-Carlo) expectations of any path functional under the null.

    Raises
    ------
    ValueError
        If ``n < 1``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    paths = np.array(list(itertools.product((0.0, 1.0), repeat=n)), dtype=np.float64)
    k = paths.sum(axis=1)
    probs = p**k * (1.0 - p) ** (n - k)
    return paths, probs
