"""Variance-adaptive Chernoff intervals and sequences for an unbounded mean.

Ramdas and Martinez-Taboada (2026), "Variance-adaptive Chernoff bounds:
nonasymptotically valid, asymptotically sharp confidence sets for unbounded
means", arXiv:2610.42058, build confidence sets for a mean from a known
sub-Gaussian proxy ``s``, or from a known central moment of order ``p > 2``.
Their widths adapt to the true variance. The paper publishes no code, so each
comparator here is transcribed from the source, its equation labels are cited
in its registration, and every ambiguity is resolved in the comparator's
favor.

Registered methods:

* ``mtr-ci``: the reported interval (eq. 2.21). A sample-scatter exponential
  branch and a Gaussian-continuation ("heat") branch share one pilot split; the
  interval is centered at the scoring-sample mean and takes the smaller radius.
  The exponential branch uses the boxed cubic repair, as in the paper's Table 1.
* ``mtr-ci-logrepair``: the same interval with the logarithmic repair, a valid
  variant that is never wider.
* ``mtr-gaffke-ci``: the Gaffke-merger interval of Appendix B, for independent
  observations, with numerical endpoints.
* ``mtr-cs``: the LIL confidence sequence (eq. 3.9).
* ``normal-mixture-cs``: the paper's normal-mixture baseline
  (eq. 3.12).
* ``mtr-moment-ci-p3``, ``mtr-moment-ci-p4``: the moment-bound interval of
  Theorem 5.1, with ``M_p`` read from ``Context.moments``.
* ``mtr-moment-cs-p3``, ``mtr-moment-cs-p4``: the moment-bound sequence of
  Theorem 5.2.

The radius functions take summary statistics, so the paper's tables can be
checked at plug-in values without sampling.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import digamma
from scipy.stats import norm

from ..registry import Context, register

__all__ = [
    "GAMMA",
    "gaffke_merger",
    "lil_grid",
    "mtr_ci_branches",
    "mtr_cs_radius",
    "mtr_gaffke_interval",
    "mtr_heat_radius",
    "mtr_moment_ci_branches",
    "mtr_moment_cs_radius",
    "mtr_q_radius",
    "normal_mixture_radius",
    "pilot_statistics",
]

#: The constant sqrt(3) exp(-3/2) of the source's Lemma 2.1.
GAMMA = math.sqrt(3.0) * math.exp(-1.5)

_REF = "Ramdas and Martinez-Taboada (2026), arXiv:2610.42058"
_BLOCK = 2_000_000  # a batch of paths is processed in row blocks of about this many entries


# ── shared pieces ───────────────────────────────────────────────────────────
def _harmonic(n):
    return digamma(np.asarray(n, dtype=np.float64) + 1.0) + np.euler_gamma


def _check_planned(n: int) -> None:
    if n < 4:
        msg = f"the pilot split needs a planned sample size n >= 4; got n={n}."
        raise ValueError(msg)


def pilot_statistics(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The scalar pilot split of the source's Section 2.2, for each row of ``x``.

    The first ``k = floor(sqrt(n))`` observations form the pilot; the remaining
    ``N = n - k`` are scored.

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        One sample per row, ``n >= 4``.

    Returns
    -------
    vhat : ndarray, shape (reps,)
        Pilot variance with divisor ``k``.
    z : ndarray, shape (reps,)
        Mean of the scoring observations, the center of every pilot-based interval.
    q_scat : ndarray, shape (reps,)
        Scatter ``sum_i (Z_i - z)**2`` of the scoring observations.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    _check_planned(x.shape[1])
    k = math.isqrt(x.shape[1])
    pilot, score = x[:, :k], x[:, k:]
    vhat = np.mean((pilot - pilot.mean(axis=1, keepdims=True)) ** 2, axis=1)
    z = score.mean(axis=1)
    q_scat = np.sum((score - z[:, None]) ** 2, axis=1)
    return vhat, z, q_scat


def lil_grid(j) -> tuple[np.ndarray, np.ndarray]:
    """Spacing ``m_j`` and weight ``w_j`` of the calibrated bet grid (eq. 3.3).

    Level ``j`` holds the ``m_j`` bets ``b 2**(-j - k/m_j)``, ``0 <= k < m_j``, each
    with mass ``w_j / m_j``. The weights telescope, so the masses sum to one.

    Parameters
    ----------
    j : int or array_like of int
        Grid level, ``j >= 0``.

    Returns
    -------
    m : ndarray
        ``ceil(log(j + e))``.
    w : ndarray
        ``log(2) (1/log(j + 2) - 1/log(j + 3))``.
    """
    j = np.asarray(j, dtype=np.float64)
    m = np.where(j == 0.0, 1.0, np.ceil(np.log(j + math.e)))
    w = math.log(2.0) * (1.0 / np.log(j + 2.0) - 1.0 / np.log(j + 3.0))
    return m, w


def _grid_point(lam_star, cap):
    # eqs. 3.6-3.7: round lam_star up to the grid; a selected point never lies below it
    q = np.maximum(np.log2(cap / lam_star), 0.0)
    j = np.floor(q)
    m, w = lil_grid(j)
    kk = np.minimum(np.floor(m * (q - j)), m - 1.0)
    return cap * np.exp2(-j - kk / m), w / m


def _localized(b, lam, big_r):
    # eq. E.7 and Appendix E.3: invert h - lam h^2/2 <= b on the localization event h <= R
    u = np.minimum(big_r, b + lam * big_r**2 / 2.0)
    ok = (lam * big_r <= 1.0) & (2.0 * lam * b < 1.0)
    root = 2.0 * b / (1.0 + np.sqrt(np.maximum(1.0 - 2.0 * lam * b, 0.0)))
    return np.where(ok, np.minimum(u, root), u)


def _running(x):
    # running mean and scatter Q_n; Q_n accumulates by Welford's identity, which has no cancellation
    t = np.arange(1, x.shape[1] + 1, dtype=np.float64)
    mean = np.cumsum(x, axis=1) / t
    step = np.zeros_like(x)
    step[:, 1:] = (t[1:] - 1.0) / t[1:] * (x[:, 1:] - mean[:, :-1]) ** 2
    return t, mean, np.cumsum(step, axis=1)


def _in_blocks(fn, x):
    rows = max(1, _BLOCK // max(1, x.shape[1]))
    if x.shape[0] <= rows:
        return fn(x)
    parts = [fn(x[i : i + rows]) for i in range(0, x.shape[0], rows)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def _chernoff(x, alpha, s):
    r = s * math.sqrt(2.0 * math.log(2.0 / alpha) / x.shape[1])
    m = x.mean(axis=1)
    return m - r, m + r


# ── R3 and R5: the two branches of the sub-Gaussian interval ────────────────
def mtr_q_radius(vhat, q_scat, n: int, s: float, delta: float, *, repair: str = "cubic") -> np.ndarray:
    """Radius ``r_Q(delta)`` of the sharp empirical-Bernstein interval (eq. 2.1).

    The bet is the Appendix C.2 refinement (eq. C.6, eq. C.7): one
    Newton step on the pilot estimate of the radius, capped at ``1/(5s)``.

    Parameters
    ----------
    vhat, q_scat : array_like
        Pilot variance and scoring scatter, as returned by :func:`pilot_statistics`.
    n : int
        Planned total sample size, ``n >= 4``.
    s : float
        Known sub-Gaussian proxy.
    delta : float
        Error level in ``(0, 1)``.
    repair : {"cubic", "log"}
        ``"cubic"`` is the boxed term ``s**3 (1 - H/N) lam**2``. ``"log"`` is the
        valid variant ``(1 - H/N) log(1 + s**3 lam**3) / lam`` of Theorem 2.4,
        never larger at the same bet.

    Returns
    -------
    ndarray
        The radius, broadcast over ``vhat`` and ``q_scat``.
    """
    _check_planned(n)
    if repair not in ("cubic", "log"):
        msg = f"repair must be 'cubic' or 'log'; got {repair!r}."
        raise ValueError(msg)
    k = math.isqrt(n)
    big_n = n - k
    h = float(_harmonic(big_n))
    big_l = math.log(2.0 / delta)
    cap = 1.0 / (5.0 * s)
    vp = np.asarray(vhat, dtype=np.float64) + s * s / k + s * s * h / big_n
    cubic = s**3 * (big_n - h)
    lam0 = np.minimum(cap, np.sqrt(2.0 * big_l / (big_n * vp)))
    lam0 = np.minimum(lam0, (big_l / (2.0 * cubic)) ** (1.0 / 3.0))
    lam = np.minimum(cap, lam0 * (6.0 * big_l - big_n * vp * lam0**2) / (4.0 * big_l + 4.0 * cubic * lam0**3))
    r = big_l / (big_n * lam) + lam * (np.asarray(q_scat, dtype=np.float64) + s * s * h) / (2.0 * big_n)
    if repair == "cubic":
        return r + s**3 * (1.0 - h / big_n) * lam**2
    return r + (1.0 - h / big_n) * np.log1p((s * lam) ** 3) / lam


def mtr_heat_radius(vhat, q_scat, n: int, s: float, eps: float) -> np.ndarray:
    """Radius ``r_H(eps)`` of the Gaussian-continuation interval (eq. 2.18).

    Uses ``rho = 1/(8 log(n + e))`` and the reserves and budget of
    eq. 2.15 and eq. 2.16. When the scoring
    variance exceeds the pilot budget the radius is the coarse radius ``R``.

    Parameters
    ----------
    vhat, q_scat : array_like
        Pilot variance and scoring scatter, as returned by :func:`pilot_statistics`.
    n : int
        Planned total sample size, ``n >= 4``.
    s : float
        Known sub-Gaussian proxy.
    eps : float
        Error level in ``(0, 1)``.

    Returns
    -------
    ndarray
        The radius, broadcast over ``vhat`` and ``q_scat``.
    """
    _check_planned(n)
    big_n = n - math.isqrt(n)
    rho = 1.0 / (8.0 * math.log(n + math.e))
    big_r = s / math.sqrt(2.0 * eps * big_n * rho)
    tau = s * s * (36.0 * GAMMA * big_n / (eps * rho * (1.0 - 2.0 * rho))) ** (2.0 / 3.0)
    vhat = np.asarray(vhat, dtype=np.float64)
    q_scat = np.asarray(q_scat, dtype=np.float64)
    budget = big_n * (vhat + 8.0 * s * s * rho) + big_n * big_r**2 + 2.0 * tau
    fits = q_scat / big_n <= vhat + 8.0 * s * s * rho
    spare = np.sqrt(np.where(fits, budget - q_scat, 0.0))
    gauss = (np.sqrt(budget) * norm.isf(eps * (1.0 - 2.0 * rho) ** 2 / 2.0) + spare * norm.isf(rho)) / big_n
    return np.where(fits, np.minimum(big_r, gauss), big_r)


def mtr_ci_branches(
    vhat, q_scat, n: int, s: float, alpha: float, *, repair: str = "cubic"
) -> tuple[np.ndarray, np.ndarray]:
    """The two radii whose minimum is the reported interval (eq. 2.21).

    The error splits as ``alpha_Q = 10 alpha / (10 + log(n + e))`` and
    ``alpha_H = alpha - alpha_Q`` (eq. 2.20).

    Parameters
    ----------
    vhat, q_scat : array_like
        Pilot variance and scoring scatter, as returned by :func:`pilot_statistics`.
    n : int
        Planned total sample size, ``n >= 4``.
    s : float
        Known sub-Gaussian proxy.
    alpha : float
        Total error level.
    repair : {"cubic", "log"}
        The repair of the exponential branch; see :func:`mtr_q_radius`.

    Returns
    -------
    r_q : ndarray
        The exponential branch ``r_Q(alpha_Q)``.
    r_h : ndarray
        The Gaussian-continuation branch ``r_H(alpha_H)``.
    """
    alpha_q = 10.0 * alpha / (10.0 + math.log(n + math.e))
    r_q = mtr_q_radius(vhat, q_scat, n, s, alpha_q, repair=repair)
    return r_q, mtr_heat_radius(vhat, q_scat, n, s, alpha - alpha_q)


# ── R7 and R8: the sub-Gaussian sequences ───────────────────────────────────
def _cs_radius(q_n, n, h_n, s, alpha):
    cap = 1.0 / (5.0 * s)
    v_n = q_n + s * s * h_n
    rep = (n - h_n) / n

    def radius(lam, big_l):  # eq. 3.2
        return big_l / (n * lam) + lam * v_n / (2.0 * n) + rep * np.log1p((s * lam) ** 3) / lam

    g_n = np.log(np.log(math.exp(math.e) + n)) + math.log(20.0 / alpha)
    lam_star = np.minimum(np.minimum(cap, np.sqrt(2.0 * g_n / v_n)), (g_n / (2.0 * s**3 * n)) ** (1.0 / 3.0))
    lam, pi = _grid_point(lam_star, cap)
    r = radius(lam, np.log(10.0 / (alpha * pi)))
    for ell in range(4):
        r = np.minimum(r, radius(cap / 2.0**ell, math.log(10.0 / alpha)))
    return r


def mtr_cs_radius(q_n, n, s: float, alpha: float) -> np.ndarray:
    """Half-width ``r_n^CS`` of the LIL confidence sequence (eq. 3.9).

    The minimum of the selected grid bet (eq. 3.5 to eq. 3.8,
    error ``alpha pi_jk / 10`` per sign) and four coarse bets ``b 2**-l``,
    ``l = 0..3``, ``b = 1/(5s)`` (error ``alpha / 10`` per sign), each with the
    logarithmic repair of eq. 3.2.

    Parameters
    ----------
    q_n : array_like
        Scatter ``sum_{i <= n} (X_i - mean_n)**2``.
    n : array_like
        Number of observations, broadcast against ``q_n``.
    s : float
        Known sub-Gaussian proxy.
    alpha : float
        Error level.

    Returns
    -------
    ndarray
    """
    n = np.asarray(n, dtype=np.float64)
    return _cs_radius(np.asarray(q_n, dtype=np.float64), n, _harmonic(n), s, alpha)


def normal_mixture_radius(n, s: float, alpha: float) -> np.ndarray:
    """Half-width of the normal-mixture sequence (eq. 3.12).

    ``r_n = (s / n) sqrt((n + 1) (log(n + 1) + 2 log(1/alpha)))``: the natural
    MGF processes mixed against a centered normal prior of precision ``s**2``.

    Parameters
    ----------
    n : array_like
        Number of observations.
    s : float
        Known sub-Gaussian proxy.
    alpha : float
        Error level, for both sides together.

    Returns
    -------
    ndarray
    """
    n = np.asarray(n, dtype=np.float64)
    return s / n * np.sqrt((n + 1.0) * (np.log(n + 1.0) + 2.0 * math.log(1.0 / alpha)))


# ── R16 and R17: a known central moment of order p > 2 ──────────────────────
def _check_moment(p: float, m_p: float) -> None:
    if not p > 2.0 or not math.isfinite(m_p) or m_p <= 0.0:
        msg = f"the moment bound needs p > 2 and a finite M_p > 0; got p={p}, M_p={m_p}."
        raise ValueError(msg)


def _moment_inputs(p, m_p):
    # eq. E.1: q, r, M_q, V, kappa
    q = min(p, 3.0)
    r = m_p ** (1.0 / p)
    m_q = r**q
    return q, r, m_q, r * r, 3.0 ** ((1.0 - q) / 2.0) * m_q


def _moment_heat_radius(vhat, q_scat, n, eps, q, m_q, v):
    # eq. E.3 and eq. E.4, as written
    big_n = n - math.isqrt(n)
    ell = math.log(n + math.e)
    beta_h = eps / (4.0 * ell)
    a = (eps - beta_h) / 2.0
    eta = 1.0 / (8.0 * ell)
    r_h = math.sqrt(v / (big_n * beta_h))
    tau = (3.0 * m_q * big_n / (a * eta)) ** (2.0 / q)
    vhat = np.asarray(vhat, dtype=np.float64)
    q_scat = np.asarray(q_scat, dtype=np.float64)
    budget = big_n * (vhat + v / ell) + big_n * r_h**2 + 2.0 * tau
    fits = q_scat / big_n <= vhat + v / ell
    spare = np.sqrt(np.where(fits, budget - q_scat, 0.0))
    gauss = (np.sqrt(budget) * norm.isf(a * (1.0 - 2.0 * eta)) + norm.isf(eta) * spare) / big_n
    return np.where(fits, np.minimum(r_h, gauss), r_h)


def mtr_moment_ci_branches(
    vhat, q_scat, n: int, p: float, m_p: float, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """The two radii whose minimum is the moment-bound interval (eq. E.8).

    The practical branch localizes the candidate within ``R = sqrt(V/(N beta))``
    and inverts the power-repaired process at the pilot bet (eq. E.5,
    eq. E.6, eq. E.7). The Gaussian branch is the continuation
    interval at ``alpha_H = alpha - delta_n`` (eq. E.3, eq. E.4).

    Parameters
    ----------
    vhat, q_scat : array_like
        Pilot variance and scoring scatter, as returned by :func:`pilot_statistics`.
    n : int
        Planned total sample size, ``n >= 4``.
    p : float
        Order of the known moment, ``p > 2``.
    m_p : float
        Known bound ``M_p >= E |X - mu|**p``, positive.
    alpha : float
        Total error level.

    Returns
    -------
    r_p : ndarray
        The practical branch at ``delta_n = 10 alpha / (10 + log(n + e))``.
    r_h : ndarray
        The Gaussian-continuation branch at ``alpha - delta_n``.
    """
    _check_planned(n)
    _check_moment(p, m_p)
    q, r, m_q, v, kappa = _moment_inputs(p, m_p)
    k = math.isqrt(n)
    big_n = n - k
    delta = 10.0 * alpha / (10.0 + math.log(n + math.e))
    beta = delta / 4.0
    big_l = math.log(2.0 / (delta - beta))
    big_r = math.sqrt(v / (big_n * beta))
    vhat = np.asarray(vhat, dtype=np.float64)
    q_scat = np.asarray(q_scat, dtype=np.float64)
    lam = np.minimum(1.0 / r, np.sqrt(2.0 * big_l / (big_n * (vhat + v / k))))
    lam = np.minimum(lam, (big_l / (kappa * big_n)) ** (1.0 / q))
    b = big_l / (big_n * lam) + lam * q_scat / (2.0 * big_n) + kappa * lam ** (q - 1.0)
    r_p = _localized(b, lam, big_r)
    return r_p, _moment_heat_radius(vhat, q_scat, n, alpha - delta, q, m_q, v)


def mtr_moment_cs_radius(q_n, n, p: float, m_p: float, alpha: float) -> np.ndarray:
    """Half-width ``r_n^p`` of the moment-bound confidence sequence (Theorem 5.2).

    A dyadic Doob localizer ``R_n`` (eq. E.9) at total error ``alpha/2``,
    and the grid of eq. E.10 with cap ``1/(5r)``: four fixed bets of mass 1/5
    each and the selected grid point (eq. E.12) sharing the last 1/5,
    at total error ``alpha/2`` (eq. E.11). Each of the five bets is
    inverted on the localization event, and the half-width is the smallest.

    Parameters
    ----------
    q_n : array_like
        Scatter ``sum_{i <= n} (X_i - mean_n)**2``.
    n : array_like
        Number of observations, broadcast against ``q_n``.
    p : float
        Order of the known moment, ``p > 2``.
    m_p : float
        Known bound ``M_p >= E |X - mu|**p``, positive.
    alpha : float
        Error level.

    Returns
    -------
    ndarray
    """
    _check_moment(p, m_p)
    q, r, _, v, kappa = _moment_inputs(p, m_p)
    n = np.asarray(n, dtype=np.float64)
    q_n = np.asarray(q_n, dtype=np.float64)
    j = np.frexp(n)[1] - 1.0  # floor(log2 n), exactly
    beta = alpha / 2.0 * 6.0 / (math.pi**2 * (j + 1.0) ** 2)
    r_n = np.sqrt(v * np.exp2(j + 1.0) / beta) / n
    cap = 1.0 / (5.0 * r)
    g_n = np.log(np.log(math.exp(math.e) + n)) + math.log(20.0 / alpha)
    v_circ = q_n + n * r_n**2
    lam_star = np.minimum(cap, np.sqrt(2.0 * g_n / v_circ))
    lam_star = np.minimum(lam_star, (g_n / (2.0 * kappa * n)) ** (1.0 / q))
    lam, pi = _grid_point(lam_star, cap)

    def radius(lam, big_l):
        b = big_l / (n * lam) + lam * q_n / (2.0 * n) + kappa * lam ** (q - 1.0)
        return _localized(b, lam, r_n)

    out = radius(lam, np.log(20.0 / (alpha * pi)))
    for h in range(4):
        out = np.minimum(out, radius(cap / 2.0**h, math.log(20.0 / alpha)))
    return out


# ── R18: Gaffke's merger for independent observations (Appendix B) ──────────
def gaffke_merger(e) -> float:
    """Gaffke's merger ``K_n(e) = P{sum_i e_i D_i <= 1}`` (eq. B.1), evaluated exactly.

    ``(D_0, D_1, ..., D_n)`` is uniform Dirichlet; ``D_0`` has coefficient zero. The law
    of ``sum_i e_i D_i`` has density ``n B(u) / (a_n - a_0)``, with ``B`` the degree
    ``n - 1`` B-spline basis element on the sorted knots ``(0, e_1, ..., e_n)``; its
    integral up to one is the merger (the source's numerics, l.3341-3347). No Monte
    Carlo is used.

    Parameters
    ----------
    e : array_like, shape (n,)
        Nonnegative inputs.

    Returns
    -------
    float
        ``K_n(e)`` in ``[0, 1]``; one when every input is at most one.
    """
    e = np.asarray(e, dtype=np.float64).ravel()
    if e.size == 0 or float(e.max()) <= 1.0:  # sum_i e_i D_i <= max_i e_i
        return 1.0
    knots = np.sort(np.concatenate(([0.0], e)))
    area = BSpline.basis_element(knots, extrapolate=False).antiderivative()
    val = (area(1.0) - area(knots[0])) * e.size / (knots[-1] - knots[0])
    return float(np.clip(val, 0.0, 1.0))


def _crossing(holds, start, step, steps, *, rising):
    # The predicate is monotone in m: false below the crossing and true above it when rising, and the
    # reverse otherwise. Bracket the crossing by doubling steps from start, then bisect.
    lo = hi = start
    if holds(start) == rising:
        while holds(lo) == rising:
            lo -= step
            step *= 2.0
    else:
        while holds(hi) != rising:
            hi += step
            step *= 2.0
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if holds(mid) == rising:
            hi = mid
        else:
            lo = mid
    return lo, hi


def mtr_gaffke_interval(x, alpha: float, s: float, *, steps: int = 27) -> tuple[float, float]:
    """Gaffke-merger interval ``I_n^G`` for a sub-Gaussian mean from independent data (Appendix B).

    Inputs ``e_i^+(m) = (R + X_i - m)_+ / (R + delta)`` and ``e_i^-(m) = (R + m - X_i)_+ / (R + delta)``
    (eq. B.6), with ``R = 2 s sqrt(log(n + 1))`` (eq. B.10) and the stop-loss charge
    ``delta = int_R^inf exp(-u**2/(2 s**2)) du`` (eq. B.4). The endpoints are the
    crossings of ``p^+(m) = K_n(e^+(m))`` and ``p^-(m) = K_n(e^-(m))`` with ``alpha/2``
    (eq. B.7), each bracketed from the sample mean and refined by ``steps`` bisection
    steps; the reported endpoint is the outer side of its final bracket.

    Parameters
    ----------
    x : array_like, shape (n,)
        One sample of independent observations with a common mean.
    alpha : float
        Error level.
    s : float
        Known sub-Gaussian proxy.
    steps : int
        Bisection steps per endpoint; the source used 27.

    Returns
    -------
    (float, float)
        ``[min(L_n, U_n), max(L_n, U_n)]`` (eq. B.8).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    big_r = 2.0 * s * math.sqrt(math.log(n + 1.0))
    delta = s * math.sqrt(2.0 * math.pi) * float(norm.sf(big_r / s))
    scale = big_r + delta
    q = alpha / 2.0

    def up_reaches(m):  # p_n^+(m) >= q; p_n^+ is nondecreasing in m
        return gaffke_merger(np.maximum(big_r + x - m, 0.0) / scale) >= q

    def down_reaches(m):  # p_n^-(m) >= q; p_n^- is nonincreasing in m
        return gaffke_merger(np.maximum(big_r + m - x, 0.0) / scale) >= q

    start, step = float(x.mean()), s / math.sqrt(n)
    lower = _crossing(up_reaches, start, step, steps, rising=True)[0]
    upper = _crossing(down_reaches, start, step, steps, rising=False)[1]
    return min(lower, upper), max(lower, upper)


def _moment_bound(ctx: Context, p: float, name: str) -> float:
    for key, val in (ctx.moments or {}).items():
        if float(key) == p:
            return float(val)
    have = sorted(float(key) for key in (ctx.moments or {}))
    msg = (
        f"{name} needs the central absolute moment of order {p:g} as M_p; "
        f"the context supplies orders {have}."
    )
    raise ValueError(msg)


# ── the registered methods ──────────────────────────────────────────────────
def _mtr_ci(x, alpha, s, repair):
    n = x.shape[1]
    if n < 4:
        return _chernoff(x, alpha, s)
    vhat, z, q_scat = pilot_statistics(x)
    r_q, r_h = mtr_ci_branches(vhat, q_scat, n, s, alpha, repair=repair)
    r = np.minimum(r_q, r_h)
    return z - r, z + r


_CI_LABELS = (
    "eq. 2.21, eq. 2.20, eq. 2.1, eq. C.6, eq. C.7 (Appendix C.2), "
    "eq. 2.15, eq. 2.16, eq. 2.18; R1 Chernoff for n < 4"
)
_CI_NOTES = (
    "Pilot k = floor(sqrt(n)) sets the bet and the heat budget; the scoring sample sets the center z and "
    "the scatter Q. The center is z, not the full-sample mean. The planned n is the sample size passed in. "
    "Error split alpha_Q = 10 alpha/(10 + log(n + e)) to the exponential branch, the rest to the heat "
    "branch. The bet is the Appendix C.2 Newton bet, which the paper's Table 1 used; the simpler "
    "eq. 2.2 is also valid, and C.2 is the favorable reading. The heat branch uses the "
    "sub-Gaussian third-moment constant M = 6 gamma s^3 (Theorem C.1 with q = 3, V = s^2). Below n = 4 "
    "the interval is Chernoff's, mean +/- s sqrt(2 log(2/alpha)/n)."
)


@register(
    "mtr-ci",
    kind="interval",
    guarantee="conservative",
    assumes=("subgaussian",),
    needs=("proxy",),
    reference=_REF,
    implementation=f"transcribed: {_REF}, {_CI_LABELS}; boxed cubic repair",
    label="Ramdas-Martinez-Taboada CI",
    vectorized=True,
    notes=_CI_NOTES
    + " The exponential branch has the boxed cubic repair s^3 (1 - H/N) lambda^2, the form that reproduces "
    "the paper's Table 1.",
)
def mtr_ci(x, alpha, ctx):
    """The variance-adaptive interval eq. 2.21, boxed cubic repair; see :func:`mtr_ci_branches`."""
    return _mtr_ci(x, alpha, ctx.proxy, "cubic")


@register(
    "mtr-ci-logrepair",
    kind="interval",
    guarantee="conservative",
    assumes=("subgaussian",),
    needs=("proxy",),
    reference=_REF,
    implementation=f"transcribed: {_REF}, {_CI_LABELS}; logarithmic repair of Theorem 2.4",
    label="Ramdas-Martinez-Taboada CI, log repair",
    vectorized=True,
    notes=_CI_NOTES
    + " Favorable valid variant: the cubic repair is replaced by (1 - H/N) log(1 + s^3 lambda^3)/lambda, "
    "valid by Theorem 2.4. The bet is the same C.2 bet, so this interval is nested in mtr-ci on every "
    "sample. The paper's tables did not evaluate it.",
)
def mtr_ci_logrepair(x, alpha, ctx):
    """The variance-adaptive interval eq. 2.21, logarithmic repair; see :func:`mtr_ci_branches`."""
    return _mtr_ci(x, alpha, ctx.proxy, "log")


@register(
    "mtr-gaffke-ci",
    kind="interval",
    guarantee="conservative",
    assumes=("subgaussian",),
    needs=("proxy",),
    reference=(
        f"{_REF}, Appendix B; validity by Vlassis and Thomas (2026), arXiv:2607.08415, "
        "proving a conjecture of Gaffke (2005)"
    ),
    implementation=(
        f"transcribed: {_REF}, eq. B.1, eq. B.4, eq. B.6, "
        "eq. B.7, eq. B.8, eq. B.10 (Proposition B.1); the merger by the "
        "uniform-Dirichlet B-spline density, 27 bisection steps per endpoint (l.3341-3347)"
    ),
    label="Gaffke merger, unbounded (Ramdas-Martinez-Taboada)",
    notes=(
        "Valid for independent observations with a common mean, not under martingale dependence (the "
        "merger's validity theorem needs independence). Sub-Gaussian envelope R = 2 s sqrt(log(n + 1)) "
        "with charge delta = s sqrt(2 pi) (1 - Phi(R/s)). The merger is evaluated exactly, never by Monte "
        "Carlo. The source gives no bisection bracket: each endpoint is bracketed by doubling steps of "
        "s/sqrt(n) from the sample mean, refined by 27 bisections, and reported at the outer side of its "
        "bracket. The admissible completions of Appendix A are not used, as in the source's Table 3. "
        "Computed one sample at a time: about 0.1 s per interval at n = 1000."
    ),
)
def mtr_gaffke_ci(x, alpha, ctx):
    """The Gaffke-merger interval of Appendix B; see :func:`mtr_gaffke_interval`."""
    return mtr_gaffke_interval(x, alpha, ctx.proxy)


@register(
    "mtr-cs",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("subgaussian",),
    needs=("proxy",),
    reference=_REF,
    implementation=(
        f"transcribed: {_REF}, eq. 3.9, eq. 3.2, eq. 3.3, eq. 3.4, "
        "eq. 3.5 to eq. 3.7, eq. 3.8 (Theorem 3.1)"
    ),
    label="Ramdas-Martinez-Taboada LIL CS",
    vectorized=True,
    notes=(
        "Centered at the running mean. The default evaluated in the paper's Table 2: four coarse bets "
        "b 2^-l, l = 0..3, b = 1/(5s), at alpha/10 per sign, and the calibrated grid at alpha pi_jk/10 per "
        "sign, all with the logarithmic repair. Q_n accumulates by Welford's identity. The grid point is "
        "selected from the current data with g_n, which depends on alpha, so sets at two nearby levels need "
        "not nest; the coarse bets nest."
    ),
)
def mtr_cs(x, alpha, ctx):
    """The LIL confidence sequence eq. 3.9; see :func:`mtr_cs_radius`."""
    s = ctx.proxy

    def one(xb):
        t, mean, q_n = _running(xb)
        r = _cs_radius(q_n, t, np.cumsum(1.0 / t), s, alpha)
        return mean - r, mean + r

    return _in_blocks(one, x)


@register(
    "normal-mixture-cs",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("subgaussian",),
    needs=("proxy",),
    reference=(
        f"Robbins (1970); the normal-mixture boundary as written in {_REF}, eq. 3.12"
    ),
    implementation=f"transcribed: {_REF}, eq. 3.12",
    label="normal mixture, prior precision s^2",
    vectorized=True,
    all_levels=True,
    notes=(
        "Centered at the running mean; half-width (s/n) sqrt((n + 1)(log(n + 1) + 2 log(1/alpha))). The "
        "natural MGF processes are mixed against a centered normal prior of precision s^2, so one e-process "
        "serves both signs and every level. The prior is the fixed one of the paper's Table 2; a prior tuned "
        "to a chosen horizon narrows the sequence near that horizon."
    ),
)
def normal_mixture_cs(x, alpha, ctx):
    """The normal-mixture sequence eq. 3.12; see :func:`normal_mixture_radius`."""
    t = np.arange(1, x.shape[1] + 1, dtype=np.float64)
    mean = np.cumsum(x, axis=1) / t
    r = normal_mixture_radius(t, ctx.proxy, alpha)
    return mean - r, mean + r


def _moment_ci(p: float) -> Callable[[np.ndarray, float, Context], tuple[np.ndarray, np.ndarray]]:
    name = f"mtr-moment-ci-p{p:g}"

    def fn(x, alpha, ctx):
        m_p = _moment_bound(ctx, p, name)
        n = x.shape[1]
        if m_p == 0.0:  # every observation equals the mean
            return x[:, 0].copy(), x[:, 0].copy()
        if n < 4:  # Chebyshev, the source's rule below n = 4
            r = math.sqrt(m_p ** (2.0 / p) / (n * alpha))
            m = x.mean(axis=1)
            return m - r, m + r
        vhat, z, q_scat = pilot_statistics(x)
        r_p, r_h = mtr_moment_ci_branches(vhat, q_scat, n, p, m_p, alpha)
        r = np.minimum(r_p, r_h)
        return z - r, z + r

    fn.__name__ = name.replace("-", "_")
    fn.__doc__ = f"The moment-bound interval of Theorem 5.1, p = {p:g}; see :func:`mtr_moment_ci_branches`."
    return fn


def _moment_cs(p: float) -> Callable[[np.ndarray, float, Context], tuple[np.ndarray, np.ndarray]]:
    name = f"mtr-moment-cs-p{p:g}"

    def fn(x, alpha, ctx):
        m_p = _moment_bound(ctx, p, name)
        if m_p == 0.0:  # every observation equals the mean
            first = np.repeat(x[:, :1], x.shape[1], axis=1)
            return first, first.copy()

        def one(xb):
            t, mean, q_n = _running(xb)
            r = mtr_moment_cs_radius(q_n, t, p, m_p, alpha)
            return mean - r, mean + r

        return _in_blocks(one, x)

    fn.__name__ = name.replace("-", "_")
    fn.__doc__ = f"The moment-bound sequence of Theorem 5.2, p = {p:g}; see :func:`mtr_moment_cs_radius`."
    return fn


_MOMENT_NOTES = (
    "M_p is Context.moments[{p}], the law's exact central absolute moment of order {p}, the tightest valid "
    "bound; a law that does not supply that order raises ValueError. Derived inputs (eq. E.1): "
    "q = min(p, 3), r = M_p^(1/p), M_q = r^q, V = r^2, kappa = 3^((1 - q)/2) M_q. The repair is the power "
    "form kappa lambda^(q - 1) as written; the sharper log(1 + kappa lambda^q)/lambda that the source also "
    "permits is not used. If M_p = 0 the set is the singleton {{X_1}}."
)

for _p in (3.0, 4.0):
    register(
        f"mtr-moment-ci-p{_p:g}",
        kind="interval",
        guarantee="conservative",
        assumes=("moment",),
        needs=("moments",),
        reference=_REF,
        implementation=(
            f"transcribed: {_REF}, eq. E.8, eq. E.1, eq. E.5, eq. E.6, "
            "eq. E.7, eq. E.3, eq. E.4 (Theorem 5.1); Chebyshev for n < 4"
        ),
        label=f"Ramdas-Martinez-Taboada moment CI, p={_p:g}",
        vectorized=True,
        notes=_MOMENT_NOTES.format(p=f"{_p:g}")
        + " Pilot k = floor(sqrt(n)); center z, the scoring-sample mean. delta_n = 10 alpha/(10 + "
        "log(n + e)) goes to the practical branch (beta = delta_n/4 of it to the localizer "
        "R = sqrt(V/(N beta))), the rest to the heat branch. The bet cap is 1/r, as written. Below n = 4: "
        "mean +/- sqrt(V/(n alpha)).",
    )(_moment_ci(_p))
    register(
        f"mtr-moment-cs-p{_p:g}",
        kind="sequence",
        guarantee="time-uniform",
        assumes=("moment",),
        needs=("moments",),
        reference=_REF,
        implementation=(
            f"transcribed: {_REF}, eq. E.9, eq. E.10, eq. E.11, eq. E.12 "
            "(Theorem 5.2, Appendix E.3)"
        ),
        label=f"Ramdas-Martinez-Taboada moment CS, p={_p:g}",
        vectorized=True,
        notes=_MOMENT_NOTES.format(p=f"{_p:g}")
        + " Centered at the running mean. Doob localizer on dyadic blocks at total error alpha/2; four fixed "
        "bets b 2^-h, h = 0..3, b = 1/(5r), and the selected grid point, at total error alpha/2. Q_n "
        "accumulates by Welford's identity. The grid point depends on alpha through g_n, and rounding it up "
        "can switch off the smaller-root refinement, so sets at two nearby levels need not nest.",
    )(_moment_cs(_p))
