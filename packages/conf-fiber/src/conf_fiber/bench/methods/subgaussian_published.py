"""Confidence sequences for a sub-Gaussian mean from confseq's uniform boundaries.

When every observation is sub-Gaussian about the mean with a known proxy ``s``,
the centered sum ``S_t = sum_{i <= t} (X_i - mu)`` is a sub-Gaussian process with
intrinsic time ``V_t = s**2 t`` (Howard, Ramdas, McAuliffe and Sekhon 2021,
arXiv:1810.08240). A two-sided uniform boundary ``u`` with crossing probability
``alpha`` then gives the confidence sequence ``mean_t +/- u(s**2 t) / t``, valid at
every ``t`` at once and so at any stopping time. The boundaries are evaluated by
``confseq``, the implementation that accompanies that paper. This module states
the tuning of each boundary and registers:

* ``confseq-normal-mixture-cs``: the two-sided normal mixture (Proposition 5 and
  eq. (14) of arXiv:1810.08240v9) with mixture precision ``rho = s**2``. That is
  the fixed prior of the ``normal-mixture-cs`` baseline of arXiv:2610.42058, and
  the two agree to rounding.
* ``confseq-normal-mixture-horizon-cs``: the same mixture tuned to the horizon
  ``T`` the context supplies (``v_opt = s**2 T`` at ``alpha_opt = alpha``), the
  tuning of confseq's own conjugate-mixture Hoeffding sequence.
* ``confseq-poly-stitching-cs``: the polynomial stitched boundary (Theorem 1 and
  eq. (10)) with ``c = 0``, stitching exponent 1.4, ``eta = 2`` and
  ``v_min = s**2``, at ``alpha/2`` per side. This is the paper's own two-sided
  example, its eq. (2).

On a bounded law the proxy is Hoeffding's ``(b - a)/2``, so on bounded data the
same registrations are the Hoeffding normal-mixture and stitched sequences. No
running intersection is taken, as for ``mtr-cs`` and ``normal-mixture-cs``; it
would keep the guarantee and only narrow the sets.

Two more confseq boundaries were considered and are not registered.
``gamma_exponential_mixture_bound`` holds for sub-Gaussian increments at every
scale ``c > 0``, but it is one-sided and needs a scale that no sub-Gaussian law
supplies. At every time, level and tuning checked it was wider than the two-sided
normal mixture, and it approaches the normal mixture as ``c`` falls; its natural
use is the empirical-Bernstein process of bounded data. ``double_stitching_bound``
(in ``confseq.quantiles``) bounds the empirical quantile process (Howard and
Ramdas 2022, arXiv:1906.09712, Theorem 3), so it gives sequences for quantiles,
not for a mean.

The radius functions take the times, the proxy and the tuning, so each boundary
can be checked without sampling. ``confseq`` is imported on first use; without it
the methods are listed as unavailable and skipped.
"""

from __future__ import annotations

import math

import numpy as np

from ..registry import register

__all__ = [
    "ALPHA_OPT",
    "confseq_normal_mixture_radius",
    "confseq_poly_stitching_radius",
    "v_opt_for_precision",
]

_VERSION = "confseq==0.0.11"
_HOWARD = (
    "Howard, Ramdas, McAuliffe and Sekhon (2021), Ann. Statist. 49:1055-1080 (arXiv:1810.08240v9)"
)
_ROBBINS = "Robbins (1970), Ann. Math. Statist. 41:1397-1409, example 2"
#: confseq's default ``alpha_opt``; the fixed-prior mixture is tuned through it.
ALPHA_OPT = 0.05


def _boundaries():
    from confseq import boundaries  # an optional dependency, imported on first use

    return boundaries


def _check(s: float, alpha: float) -> None:
    if not (math.isfinite(s) and s > 0.0):
        msg = f"the sub-Gaussian proxy must be positive and finite; got s={s}."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie in (0, 1); got alpha={alpha}."
        raise ValueError(msg)


def _times(t) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    if not np.all(t > 0.0):
        msg = "the times must be positive."
        raise ValueError(msg)
    return t


def v_opt_for_precision(rho: float, alpha_opt: float = ALPHA_OPT) -> float:
    """The ``v_opt`` at which confseq tunes a normal mixture to precision ``rho``.

    confseq sets the precision of its normal mixtures from the intrinsic time
    ``v_opt`` and the level ``alpha_opt`` it optimizes for:
    ``rho = v_opt / (2 log(1/alpha_opt) + log(1 + 2 log(1/alpha_opt)))``. This
    inverts that map, so a mixture of a chosen precision can be evaluated.

    Parameters
    ----------
    rho : float
        Mixture precision, positive.
    alpha_opt : float
        The level passed to confseq beside ``v_opt``, in ``(0, 1)``.

    Returns
    -------
    float
        ``rho (2 log(1/alpha_opt) + log(1 + 2 log(1/alpha_opt)))``.

    Examples
    --------
    >>> round(v_opt_for_precision(1.0), 4)
    7.9362
    """
    if not (math.isfinite(rho) and rho > 0.0):
        msg = f"the mixture precision must be positive and finite; got rho={rho}."
        raise ValueError(msg)
    if not 0.0 < alpha_opt < 1.0:
        msg = f"alpha_opt must lie in (0, 1); got alpha_opt={alpha_opt}."
        raise ValueError(msg)
    ell = math.log(1.0 / alpha_opt)
    return rho * (2.0 * ell + math.log(1.0 + 2.0 * ell))


def confseq_normal_mixture_radius(
    t, s: float, alpha: float, *, v_opt: float, alpha_opt: float = ALPHA_OPT
) -> np.ndarray:
    """Half-width of the two-sided normal-mixture sequence, ``u(s**2 t) / t``, from confseq.

    ``u(v) = sqrt((v + rho) log((v + rho) / (alpha**2 rho)))`` is the two-sided
    normal-mixture boundary (eq. (14) and Proposition 5 of arXiv:1810.08240v9):
    ``|S_t| < u(V_t)`` at every ``t`` with probability at least ``1 - alpha``. The
    precision ``rho`` is set by confseq from ``v_opt`` and ``alpha_opt``; see
    :func:`v_opt_for_precision`.

    Parameters
    ----------
    t : array_like
        Numbers of observations, positive.
    s : float
        Known sub-Gaussian proxy, so ``V_t = s**2 t``.
    alpha : float
        Error level for both sides together, in ``(0, 1)``.
    v_opt : float
        Intrinsic time at which confseq tunes the mixture, positive.
    alpha_opt : float
        Level at which confseq tunes the mixture.

    Returns
    -------
    ndarray
        The half-width, with the shape of ``t``.
    """
    _check(s, alpha)
    t = _times(t)
    if not (math.isfinite(v_opt) and v_opt > 0.0):
        msg = f"v_opt must be positive and finite; got v_opt={v_opt}."
        raise ValueError(msg)
    u = _boundaries().normal_mixture_bound(s * s * t, alpha, v_opt, alpha_opt, False)
    return np.asarray(u, dtype=np.float64) / t


def confseq_poly_stitching_radius(
    t, s: float, alpha: float, *, v_min: float | None = None, exponent: float = 1.4, eta: float = 2.0
) -> np.ndarray:
    """Half-width of the two-sided polynomially stitched sequence, from confseq.

    Theorem 1 of arXiv:1810.08240v9 is one-sided, so each side uses its boundary
    at ``alpha/2`` (eq. (10) with ``c = 0``): ``k1 sqrt(v l(v))`` at
    ``v = max(s**2 t, v_min)``, with ``k1 = (eta**(1/4) + eta**(-1/4)) / sqrt(2)`` and
    ``l(v) = exponent log log(eta v / v_min) + log(zeta(exponent) / ((alpha/2) log(eta)**exponent))``.
    Below ``v_min`` the boundary keeps its value at ``v_min``, a case covered by
    Theorem 1.

    Parameters
    ----------
    t : array_like
        Numbers of observations, positive.
    s : float
        Known sub-Gaussian proxy, so ``V_t = s**2 t``.
    alpha : float
        Error level for both sides together, in ``(0, 1)``.
    v_min : float, optional
        Intrinsic time from which the boundary is in force; default ``s**2``, one
        observation.
    exponent : float
        The stitching exponent ``s > 1`` of the source (confseq's ``s``).
    eta : float
        Ratio of consecutive epochs, ``eta > 1``.

    Returns
    -------
    ndarray
        The half-width, with the shape of ``t``.
    """
    _check(s, alpha)
    t = _times(t)
    v_min = s * s if v_min is None else float(v_min)
    if not (math.isfinite(v_min) and v_min > 0.0) or not exponent > 1.0 or not eta > 1.0:
        msg = f"need v_min > 0, exponent > 1 and eta > 1; got v_min={v_min}, exponent={exponent}, eta={eta}."
        raise ValueError(msg)
    u = _boundaries().poly_stitching_bound(s * s * t, alpha / 2.0, v_min, 0.0, exponent, eta)
    return np.asarray(u, dtype=np.float64) / t


def _running_mean(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(1, x.shape[1] + 1, dtype=np.float64)
    return t, np.cumsum(x, axis=1) / t


_COMMON = {
    "kind": "sequence",
    "guarantee": "time-uniform",
    "assumes": ("subgaussian",),
    "vectorized": True,
    "requires": ("confseq",),
    "guarantee_status": "proved-in-source",
    "dependence": "martingale",
    "nested_in_alpha": True,
    "translation_equivariant": True,
    "scale_equivariant": True,
    "symmetric": True,
    "cost_tier": "T0",
}

_MIXTURE_REF = f"{_ROBBINS}; {_HOWARD}, Proposition 5 and eq. (14)"
_MIXTURE_GUARANTEE = (
    "arXiv:1810.08240v9, Proposition 5: if S_t and -S_t are sub-Gaussian with variance process V_t, "
    "then P(|S_t| < u(V_t) for every t) >= 1 - alpha"
)


@register(
    "confseq-normal-mixture-cs",
    needs=("proxy",),
    reference=_MIXTURE_REF,
    implementation=(
        "published: confseq.boundaries.normal_mixture_bound(v = s^2 t, alpha, v_opt = s^2 (2 log 20 + "
        f"log(1 + 2 log 20)), alpha_opt = 0.05, is_one_sided=False) ({_VERSION})"
    ),
    label="normal mixture (confseq), prior precision s^2",
    all_levels=True,
    guarantee_ref=_MIXTURE_GUARANTEE,
    variant_of="normal-mixture-cs",
    variant="paper-tuned",
    identical_to=("normal-mixture-cs",),
    notes=(
        "Centered at the running mean; no running intersection, as for normal-mixture-cs. confseq sets the "
        "mixture precision from the intrinsic time it is tuned for, rho = v_opt/(2 log(1/a) + "
        "log(1 + 2 log(1/a))) at a = alpha_opt. Here v_opt = s^2 (2 log 20 + log(1 + 2 log 20)) at a = 0.05, "
        "so rho = s^2: the centered normal prior of precision s^2 of the baseline of arXiv:2610.42058, "
        "whose half-width (s/t) sqrt((t + 1)(log(t + 1) + 2 log(1/alpha))) this reproduces to rounding. "
        "It is the prior confseq would choose for t = 8 observations at level 0.05; "
        "confseq-normal-mixture-horizon-cs is the same mixture tuned to the horizon. One two-sided mixture "
        "e-process serves both signs and every level. Proposition numbers follow arXiv:1810.08240v9; "
        "confseq's README numbers the same propositions one lower."
    ),
    **_COMMON,
)
def confseq_normal_mixture_cs(x, alpha, ctx):
    """The normal-mixture sequence at precision ``s**2``; see :func:`confseq_normal_mixture_radius`."""
    s = ctx.proxy
    t, mean = _running_mean(x)
    r = confseq_normal_mixture_radius(t, s, alpha, v_opt=v_opt_for_precision(s * s), alpha_opt=ALPHA_OPT)
    return mean - r, mean + r


@register(
    "confseq-normal-mixture-horizon-cs",
    needs=("proxy", "horizon"),
    reference=_MIXTURE_REF,
    implementation=(
        "published: confseq.boundaries.normal_mixture_bound(v = s^2 t, alpha, v_opt = s^2 T, "
        f"alpha_opt = alpha, is_one_sided=False) ({_VERSION})"
    ),
    label="normal mixture (confseq), tuned to the horizon",
    guarantee_ref=_MIXTURE_GUARANTEE,
    variant_of="confseq-normal-mixture-cs",
    variant="favorable",
    horizon_tuned=True,
    notes=(
        "Centered at the running mean; no running intersection. v_opt = s^2 T at the horizon T that the "
        "context supplies, and alpha_opt = alpha: the tuning of confseq's conjmix_hoeffding_twosided_cs, "
        "which on [0, 1] data with s = 1/2, clipped to [0, 1], it reproduces exactly. The resulting "
        "precision rho = s^2 T/(2 log(1/alpha) + log(1 + 2 log(1/alpha))) gives a half-width at T within "
        "0.05% of the smallest any normal mixture reaches there (the optimum of Proposition 3) for "
        "alpha <= 0.3. The tuning favors the sequence near T and widens it early; "
        "confseq-normal-mixture-cs is the untuned default. rho depends on alpha, so the sets at two levels "
        "are not sublevel sets of one e-process; they still nest."
    ),
    **_COMMON,
)
def confseq_normal_mixture_horizon_cs(x, alpha, ctx):
    """The normal-mixture sequence tuned to the horizon; see :func:`confseq_normal_mixture_radius`."""
    s, horizon = ctx.proxy, ctx.horizon
    if not horizon >= 1:
        msg = f"confseq-normal-mixture-horizon-cs is tuned to a horizon T >= 1; got T={horizon}."
        raise ValueError(msg)
    t, mean = _running_mean(x)
    r = confseq_normal_mixture_radius(t, s, alpha, v_opt=s * s * float(horizon), alpha_opt=alpha)
    return mean - r, mean + r


@register(
    "confseq-poly-stitching-cs",
    needs=("proxy",),
    reference=f"{_HOWARD}, Theorem 1 and eqs. (2), (8) and (10)",
    implementation=(
        "published: confseq.boundaries.poly_stitching_bound(v = s^2 t, alpha/2, v_min = s^2, c=0, "
        f"stitching exponent s=1.4, eta=2), one boundary per side ({_VERSION})"
    ),
    label="polynomial stitching (confseq)",
    guarantee_ref=(
        "arXiv:1810.08240v9, Theorem 1: P(S_t >= S_a(max(V_t, v_min)) for some t) <= a, one-sided, at "
        "a = alpha/2 for each sign; two-sided by a union bound, as in its eq. (2)"
    ),
    variant="published-default",
    notes=(
        "Centered at the running mean; no running intersection. Theorem 1 is one-sided, so each side takes "
        "alpha/2, as in the paper's two-sided example, eq. (2). c = 0 (the sub-Gaussian case); the stitching "
        "exponent 1.4 and eta = 2 are confseq's defaults and the paper's worked example (eq. (11)); "
        "v_min = s^2, the intrinsic time of one observation, which is the paper's m = 1 at a unit proxy. "
        "Below v_min confseq holds the boundary at its value at v_min, as Theorem 1 allows. At s = 1 the "
        "half-width is k1 sqrt(l(t)/t) with k1 = (2^(1/4) + 2^(-1/4))/sqrt(2) = 1.4355 and "
        "l(t) = 1.4 log log(2t) + log(2 zeta(1.4)/(alpha log(2)^1.4)); the paper prints it with its "
        "constants rounded up, 1.7 sqrt((log log(2t) + 0.72 log(10.4/alpha))/t). A larger v_min narrows the "
        "sequence late and widens it early; it is not tuned to the horizon here."
    ),
    **_COMMON,
)
def confseq_poly_stitching_cs(x, alpha, ctx):
    """The polynomially stitched sequence; see :func:`confseq_poly_stitching_radius`."""
    t, mean = _running_mean(x)
    r = confseq_poly_stitching_radius(t, ctx.proxy, alpha)
    return mean - r, mean + r
