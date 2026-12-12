"""Competitor radii: the published bounds against which the spectral fiber is measured.

Every bound below is transcribed from its primary source and re-verified
against it.  Each docstring carries the citation, the theorem number and the
URL.  A transcription error in a competitor's bound manufactures an advantage
out of nothing, which is the worst failure available in this comparison.

Per the uniform data contract of :mod:`conf_fiber.operator`, every function named ``radius_*``
returns a **per-observation** radius ``r``, wrapped in `CompetitorRadius`
beside the inputs that produced it: the associated set is
``{Theta : ||S_n(Theta)|| / n <= r}``, and bounds stated in their sources on
``S_n`` are divided by ``n`` on the way out, once, here.
"""

from __future__ import annotations

from dataclasses import dataclass, field as _dc_field

import numpy as np

from .calculus import assert_hermitian

__all__ = [
    "radius_matrix_bernstein",
    "radius_wang_ramdas_eb",
    "radius_mtr_empirical",
    "radius_mtr_oracle",
    "radius_exact_gaussian_ball",
    "radius_oracle_ball",
    "CompetitorRadius",
]


@dataclass(frozen=True)
class CompetitorRadius:
    """A competitor's per-observation radius plus the inputs that produced it."""

    radius: float
    method: str
    inputs: dict[str, float] = _dc_field(default_factory=dict)
    notes: str = ""


def _bernstein_invert(prefactor: float, variance: float, scale: float, alpha: float) -> float:
    """Solve ``prefactor * exp(-r^2/2 / (variance + scale*r/3)) = alpha`` for ``r``.

    The closed-form root of the resulting quadratic, which avoids the bracketing
    a numerical solve would need and is exact in the ``scale -> 0`` limit.
    """
    lam = float(np.log(prefactor / alpha))
    if lam <= 0.0:
        raise ValueError(f"prefactor {prefactor} is not above alpha {alpha}")
    b = scale * lam / 3.0
    return float(b + np.sqrt(b * b + 2.0 * variance * lam))


def radius_matrix_bernstein(
    d: int, n: int, sigma2: float, R: float, alpha: float
) -> CompetitorRadius:
    """Matrix Bernstein -- **the historical baseline, dominated everywhere**.

    Tropp, *An Introduction to Matrix Concentration Inequalities*, Theorem
    6.1.1 (https://arxiv.org/abs/1501.01571).  Verbatim: for independent
    centered ``S_k`` of common dimension ``d_1 x d_2`` with ``||S_k|| <= L``,
    ``Z = sum_k S_k`` and matrix variance statistic
    ``v(Z) = max{||E Z Z^*||, ||E Z^* Z||}``,

        P{ ||Z|| >= t } <= (d_1 + d_2) exp( -t^2/2 / (v(Z) + L t / 3) ).

    For Hermitian ``d x d`` summands the two terms of the maximum coincide and
    ``d_1 + d_2 = 2d``, which is the ``2d`` of the ``log(2d/alpha)`` level.
    Here ``v(Z) = n * sigma2`` with ``sigma2 = ||E W^2||`` per step, and
    ``L = R``.

    **This is retained only as the historical reference and must be labeled as
    such wherever it appears.**  It is beaten everywhere by the
    variance-adaptive and intrinsic-dimension bounds below, so a ratio against
    it is not evidence about the fiber's standing against current practice.

    The ``R = 0`` limit is the matrix Gaussian series bound (same source,
    Theorem 4.1.1), ``P{||Z|| >= t} <= 2d exp(-t^2 / (2 v(Z)))``, which is the
    correct comparator for a Gaussian noise family that has no almost-sure
    bound.  The closed form below reduces to it exactly.

    Parameters
    ----------
    d, n : int
        Dimension and number of observations.
    sigma2 : float
        ``||E W_t^2||`` for one step, so that ``v(Z) = n * sigma2``.
    R : float
        Almost-sure bound ``||W_t|| <= R``.  Pass ``0.0`` for the Gaussian
        limit.
    alpha : float
        Nominal level.

    Returns
    -------
    CompetitorRadius
        ``radius`` is per observation: ``t / n``.
    """
    t = _bernstein_invert(2.0 * d, n * sigma2, R, alpha)
    return CompetitorRadius(
        radius=t / n,
        method="matrix-bernstein",
        inputs={"d": float(d), "n": float(n), "sigma2": sigma2, "R": R, "alpha": alpha},
        notes="historical baseline (Tropp Thm 6.1.1); dominated everywhere",
    )


def radius_wang_ramdas_eb(
    X: np.ndarray,
    alpha: float,
    *,
    shift: float,
    scale: float,
    two_sided: bool = True,
    check: bool = True,
) -> CompetitorRadius:
    """Sharp matrix empirical Bernstein -- **the strongest practical competitor**.

    Wang and Ramdas, *Sharp Matrix Empirical Bernstein Inequalities*, Theorem
    3.1, equation (17) (https://arxiv.org/abs/2411.09516).  Verbatim: let
    ``n >= 2`` be even and ``X_1, ..., X_n`` be ``S_d^{[0,1]}``-valued
    independent random matrices with common mean ``M`` and variance ``V``, and
    let ``V*_n`` be the paired variance estimator of equation (15),

        V*_n = (1/n) ( (X_1 - X_2)^2 + (X_3 - X_4)^2 + ... + (X_{n-1} - X_n)^2 ).

    Then for any ``alpha in (0, 1)``, ``P( lambda_max(Xbar_n - M) >= D ) <=
    alpha`` with

        D = log(nd/((n-1)alpha)) / (3n)
            + sqrt( 2 ||V*_n|| log(nd/((n-1)alpha)) / n )
            + (sqrt(5/3) + 1) sqrt( log(nd/((n-1)alpha)) log(2nd/alpha) ) / n.

    It takes **no variance input**, requiring only eigenvalues in ``[0, 1]``,
    and its first-order term matches oracle matrix Bernstein exactly, including
    the ``sqrt(2)`` and the ``log(d/alpha)``.

    Two costs are made explicit rather than hidden:

    * The theorem is **one-sided** (``lambda_max``).  With ``two_sided=True``
      the bound is applied at ``alpha/2``, a union bound over the two signs.
      The lower tail uses ``I - Xtilde``, which is again ``[0,1]``-valued and
      has the *same* paired variance, so the two one-sided radii coincide.
    * Applying it to a location model needs an affine rescaling
      ``Xtilde = (X + shift * I) / scale`` into ``[0, 1]``; the radius rescales
      by ``scale``.  A loose ``scale`` inflates the radius and manufactures a
      fiber advantage, so ``scale`` is a required argument and is **returned in
      ``inputs``** for per-cell reporting.  Only the boundedness terms carry
      it: the first-order term is scale-free, which is exactly why a loose
      ``scale`` shows up in the second-order terms.
    * ``n`` odd: the source discards one observation.  This does so too, and
      records it in ``notes``.

    Parameters
    ----------
    X : ndarray, shape (n, d, d)
        The raw observations of the location model, before rescaling.
    alpha : float
        Nominal level.
    shift, scale : float
        The affine map into ``[0, 1]``.  Admissibility is checked.
    two_sided : bool
        Union over the two signs at ``alpha/2``.

    Returns
    -------
    CompetitorRadius
        ``radius`` is per observation, on the same scale as ``X``.
    """
    X = np.asarray(X)
    if check:
        assert_hermitian(X, where="radius_wang_ramdas_eb(X)")
    n_raw, d = X.shape[0], X.shape[-1]
    note = ""
    n = n_raw
    if n % 2 == 1:
        n -= 1
        X = X[:n]
        note = f"n odd ({n_raw}); one observation discarded per the source"
    if n < 2:
        raise ValueError(f"need n >= 2 after the parity adjustment, got {n}")

    Xt = (X + shift * np.eye(d, dtype=X.dtype)) / scale
    lam = np.linalg.eigvalsh(Xt)
    lo, hi = float(lam.min()), float(lam.max())
    if lo < -1e-9 or hi > 1.0 + 1e-9:
        raise ValueError(
            f"affine map leaves eigenvalues in [{lo:.4f}, {hi:.4f}], not [0, 1]; "
            "adjust shift/scale"
        )

    diffs = Xt[0::2] - Xt[1::2]
    V_star = np.einsum("kij,kjl->il", diffs, diffs) / n
    v_norm = float(np.linalg.eigvalsh(V_star).max())

    a = alpha / 2.0 if two_sided else alpha
    L1 = float(np.log(n * d / ((n - 1) * a)))
    L2 = float(np.log(2 * n * d / a))
    term_bound = L1 / (3.0 * n)
    term_var = float(np.sqrt(2.0 * v_norm * L1 / n))
    term_est = (np.sqrt(5.0 / 3.0) + 1.0) * float(np.sqrt(L1 * L2)) / n
    radius_rescaled = term_bound + term_var + term_est

    return CompetitorRadius(
        radius=scale * radius_rescaled,
        method="wang-ramdas-empirical-bernstein",
        inputs={
            "n_used": float(n),
            "d": float(d),
            "alpha": alpha,
            "scale": scale,
            "shift": shift,
            "paired_variance_norm_rescaled": v_norm,
            "term_boundedness": scale * term_bound,
            "term_variance": scale * term_var,
            "term_estimation": scale * term_est,
            "eig_min_rescaled": lo,
            "eig_max_rescaled": hi,
        },
        notes=note,
    )


def _bessel_pairwise_std(z: np.ndarray) -> float:
    """``sqrt( (1/(m(m-1))) sum_{i<j} (z_i - z_j)^2 )`` -- the Bessel-corrected sample std."""
    z = np.asarray(z, dtype=float)
    m = z.size
    if m < 2:
        raise ValueError(f"need at least 2 observations, got {m}")
    return float(np.sqrt(np.sum((z - z.mean()) ** 2) / (m - 1)))


def radius_mtr_empirical(
    X: np.ndarray,
    alpha: float,
    *,
    c: float | None = None,
    B: float | None = None,
    deltas: tuple[float, float, float] | None = None,
    check: bool = True,
) -> CompetitorRadius:
    """Empirical intrinsic-dimension empirical Bernstein.

    Martinez-Taboada and Ramdas, *Intrinsic-dimension empirical Bernstein
    inequalities for bounded self-adjoint operators*, Theorem 5.5, equation
    (5.9) (https://arxiv.org/abs/2605.15278).  Verbatim:

        R_n(d1, d2, d3) = sigma_u(d3) sqrt( (2/n) log( (2/d1) [tau_u(d2)/sigma_u^2(d3) or 1] ) )
                        + (2c/(3n))    log( (2/d1) [tau_u(d2)/sigma_u^2(d3) or 1] )

    and if ``d1 + d2 + d3 <= delta`` then
    ``{m : ||S_n/n - m|| <= R_n}`` is a ``(1 - delta)``-confidence set for the
    mean.  ``[x or 1]`` is ``max(x, 1)``.

    The estimators, from Section 5.1 and equations (5.5)-(5.8) of the same
    source, use the paper's independent-blocks construction:

        X'_i  = (1/2) (X_{2i-1} - X_{2i})^2,        i = 1..n/2,   E X'_i  = Sigma
        X''_i = (1/2) (X'_{2i-1} - X'_{2i})^2,      i = 1..n/4,   E X''_i = Sigma'
        Sigma_n  = (2/n)  sum_i X'_i ,   Sigma'_n = (4/n) sum_i X''_i
        tau_u(d)  = tr(Sigma_n)  + s_{n/2}(Z)  sqrt(2 log(2/d)/(n/2)) + 7(2B) log(2/d)/(3(n/2 - 1))
        tau'_u(d) = tr(Sigma'_n) + s_{n/4}(Z') sqrt(2 log(2/d)/(n/4)) + 7(4Bc^2) log(2/d)/(3(n/4 - 1))
        sigma_u^2(tau; d) = ||2 S'_{n/2}/n|| + sqrt(2 tau log(2/d)/(n/2)) + (2c^2/(3(n/2))) log(2/d)
        sigma_u^2(d3)     = sigma_u^2( tau'_u(d3/2) ; d3/2 )

    with ``Z_i = tr(X'_i)``, ``Z'_i = tr(X''_i)``, and ``s_m`` the
    Bessel-corrected sample standard deviation.

    Assumption 5.1 requires ``||X_i|| <= c`` and ``tr(X_i^2) <= B`` for the
    **raw observations**.  Both are almost-sure bounds.  Passing ``None``
    substitutes the sample maximum, which is *not* an almost-sure bound and
    makes the resulting radius optimistic; the substitution is recorded in
    ``notes`` so that the number cannot be quoted without the caveat.

    This is the competitor expected to beat the fiber on steeply decaying
    spectra, where the trace-to-norm ratio weights a zero-variance direction at
    zero and the entropic functional keeps a floor set by ``d``.

    Parameters
    ----------
    X : ndarray, shape (n, d, d)
        Raw observations.  The blocks need ``n`` divisible by 4 with
        ``n/4 >= 2``; surplus observations are discarded and recorded.
    alpha : float
        Nominal level ``delta``.
    c, B : float or None
        Almost-sure bounds; ``None`` substitutes the sample maximum.
    deltas : tuple or None
        ``(delta_1, delta_2, delta_3)`` summing to at most ``alpha``.
        Defaults to an even three-way split.
    """
    X = np.asarray(X)
    if check:
        assert_hermitian(X, where="radius_mtr_empirical(X)")
    n_raw = X.shape[0]
    n = (n_raw // 4) * 4
    if n // 4 < 2:
        raise ValueError(
            f"the n/4 block needs at least 2 elements, so n >= 8 is required; got {n_raw}"
        )
    notes = [] if n == n_raw else [f"n {n_raw} -> {n} to fill the n/4 blocks"]

    Xu = X[:n]
    if c is None:
        c = float(np.abs(np.linalg.eigvalsh(Xu)).max())
        notes.append("c from the sample maximum, not an almost-sure bound")
    if B is None:
        B = float(np.max(np.real(np.einsum("kij,kji->k", Xu, Xu))))
        notes.append("B from the sample maximum, not an almost-sure bound")

    d1, d2, d3 = deltas if deltas is not None else (alpha / 3.0,) * 3
    if d1 + d2 + d3 > alpha + 1e-12:
        raise ValueError(f"deltas sum to {d1 + d2 + d3}, above alpha={alpha}")

    diffs = Xu[0::2] - Xu[1::2]                      # n/2 blocks
    Xp = 0.5 * np.einsum("kij,kjl->kil", diffs, diffs)
    diffs2 = Xp[0::2] - Xp[1::2]                     # n/4 blocks
    Xpp = 0.5 * np.einsum("kij,kjl->kil", diffs2, diffs2)

    Sigma_n = Xp.mean(axis=0)
    Sigma_np = Xpp.mean(axis=0)
    Z = np.real(np.einsum("kii->k", Xp))
    Zp = np.real(np.einsum("kii->k", Xpp))
    m2, m4 = n // 2, n // 4

    tau_u = (
        float(np.real(np.trace(Sigma_n)))
        + _bessel_pairwise_std(Z) * np.sqrt(2.0 * np.log(2.0 / d2) / m2)
        + 7.0 * (2.0 * B) * np.log(2.0 / d2) / (3.0 * (m2 - 1))
    )
    tau_up = (
        float(np.real(np.trace(Sigma_np)))
        + _bessel_pairwise_std(Zp) * np.sqrt(2.0 * np.log(2.0 / (d3 / 2)) / m4)
        + 7.0 * (4.0 * B * c * c) * np.log(2.0 / (d3 / 2)) / (3.0 * (m4 - 1))
    )
    log_half = np.log(2.0 / (d3 / 2))
    sigma_u2 = (
        float(np.linalg.eigvalsh(Sigma_n).max())
        + np.sqrt(2.0 * max(tau_up, 0.0) * log_half / m2)
        + (2.0 * c * c / (3.0 * m2)) * log_half
    )
    ell = float(np.log((2.0 / d1) * max(tau_u / sigma_u2, 1.0)))
    radius = np.sqrt(sigma_u2) * np.sqrt(2.0 * ell / n) + (2.0 * c / (3.0 * n)) * ell

    return CompetitorRadius(
        radius=float(radius),
        method="mtr-empirical-bernstein",
        inputs={
            "n_used": float(n),
            "d": float(X.shape[-1]),
            "alpha": alpha,
            "c": c,
            "B": B,
            "tau_u": tau_u,
            "tau_u_prime": tau_up,
            "sigma_u2": sigma_u2,
            "empirical_intrinsic_dimension": max(tau_u / sigma_u2, 1.0),
        },
        notes="; ".join(notes),
    )


def radius_mtr_oracle(
    d: int,
    n: int,
    V: np.ndarray | None,
    R: float,
    alpha: float,
    *,
    trace_V: float | None = None,
    norm_V: float | None = None,
    two_sided: bool = True,
) -> CompetitorRadius:
    """Oracle intrinsic-dimension master theorem.

    Martinez-Taboada and Ramdas, *Intrinsic dimension concentration
    inequalities for self-adjoint operators*, Corollary A.1
    (https://arxiv.org/abs/2602.13465).  Verbatim: assume ``E X_i = 0`` and the
    Bernstein condition ``E|X_i|^k <= (1/2) k! c^{k-2} DeltaV_i`` almost surely,
    define ``V_n = sum_{i<=n} DeltaV_i``, and let ``sigma^2 >= ||V_n||``.  Then

        P( sup_{i<=n} lambda_max(S_i) >= r ) <= (e/(e-1)) (tr(V_n)/sigma^2)
                                                 exp( -r^2 / (2(sigma^2 + c r)) )

    as well as

        P( sup_{i<=n} ||S_i|| >= r ) <= 2 (tr(V_n)/sigma^2)
                                          exp( -r^2 / (2(sigma^2 + c r)) ).

    **The two prefactors belong to different statements**: ``e/(e-1) ~ 1.582``
    is the one-sided ``lambda_max`` form and ``2`` is the two-sided operator-norm
    form.  A norm-ball radius is a two-sided quantity, so ``two_sided=True``
    (the default) uses the prefactor ``2``; using ``e/(e-1)`` there would
    understate the competitor's radius by roughly a fifth of a prefactor and
    flatter it, which is the mirror image of the transcription error that
    manufactures a fiber advantage.  Both are exposed.

    The Bernstein condition's constant for bounded summands: ``||W|| <= R``
    gives ``E|W|^k <= R^{k-2} E W^2``, and ``R^{k-2} <= (1/2) k! c^{k-2}``
    binds first at ``k = 3``, where it requires ``c >= R/3``.  So ``c = R/3``,
    ``DeltaV_i = E W_i^2``, and the denominator ``sigma^2 + c r`` reproduces
    Tropp's ``v + L t / 3`` -- the two agree on everything but the prefactor,
    which is the intrinsic dimension in place of ``2d``.

    Parameters
    ----------
    d, n : int
        Dimension and number of observations.
    V : ndarray or None
        Per-step variance proxy ``E W_t^2``; the totals are ``n`` times it.
        Pass ``None`` and supply ``trace_V``/``norm_V`` to work from spectra.
    R : float
        Almost-sure bound ``||W_t|| <= R``.
    alpha : float
        Nominal level.
    trace_V, norm_V : float or None
        Per-step trace and operator norm of the variance proxy, for the
        spectral route.

    Returns
    -------
    CompetitorRadius
        ``radius`` is per observation: ``r / n``.
    """
    if V is not None:
        assert_hermitian(V, where="radius_mtr_oracle(V)")
        spec = np.linalg.eigvalsh(V)
        trace_V, norm_V = float(spec.sum()), float(spec.max())
    if trace_V is None or norm_V is None:
        raise ValueError("supply V, or both trace_V and norm_V")

    intdim = trace_V / norm_V
    prefactor = 2.0 * intdim if two_sided else (np.e / (np.e - 1.0)) * intdim
    sigma2 = n * norm_V
    lam = float(np.log(prefactor / alpha))
    if lam <= 0.0:
        raise ValueError(
            f"intrinsic-dimension prefactor {prefactor:.4f} is not above alpha={alpha}; "
            "the bound is vacuous in this cell and must be reported as such"
        )
    c = R / 3.0
    r = c * lam + np.sqrt((c * lam) ** 2 + 2.0 * sigma2 * lam)
    return CompetitorRadius(
        radius=float(r / n),
        method="mtr-oracle" + ("" if two_sided else "-onesided"),
        inputs={
            "d": float(d),
            "n": float(n),
            "alpha": alpha,
            "intrinsic_dimension": intdim,
            "prefactor": prefactor,
            "R": R,
            "bernstein_c": c,
            "trace_V": trace_V,
            "norm_V": norm_V,
        },
        notes="two-sided operator-norm prefactor 2*intdim"
        if two_sided
        else "one-sided lambda_max prefactor (e/(e-1))*intdim",
    )


def _quantile_with_se(values: np.ndarray, q: float, rng, n_boot: int) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    est = float(np.quantile(v, q))
    if rng is None:
        return est, float("nan")
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    return est, float(np.std(np.quantile(v[idx], q, axis=1), ddof=1))


def radius_exact_gaussian_ball(
    spectrum: np.ndarray,
    n: int,
    alpha: float,
    *,
    rng: np.random.Generator,
    n_mc: int = 200_000,
    n_boot: int = 400,
) -> CompetitorRadius:
    """The exactly-calibrated operator-norm ball for the Gaussian location model.

    **Not a published bound.**  For the Gaussian family of `GaussianFamily`,
    the residual ``S_n(Theta)/n`` has a law that does not depend on ``Theta``,
    so the exact ``(1 - alpha)`` quantile of ``||S_n||/n`` under that known law
    is an operator-norm ball with *exactly* nominal coverage and zero
    calibration slack.  Nobody appears to have published it, and a referee can
    construct it in five minutes, so it is included as a baseline rather than
    left for one to discover.

    **This is the strongest norm ball that exists for this model**, and the
    fiber is not expected to beat it in worst-direction radius.  The fiber's
    case against it is volume and its structural properties, not width; any
    comparison that reports the volume result without the radius loss is
    incomplete.

    Because the generators commute, ``S_n`` is diagonal in the family's own
    basis with entries ``sqrt(n lambda_j) z_j``, ``z`` standard normal, so the
    Monte Carlo needs no eigendecomposition and the quantile can be driven to
    arbitrary precision cheaply.  Its standard error is returned and must be
    reported alongside the radius.

    Parameters
    ----------
    spectrum : ndarray, shape (d,)
        Per-step variance spectrum ``lambda_j`` of the family.
    n : int
        Number of observations.
    alpha : float
        Nominal level.
    rng : numpy.random.Generator
        Explicit generator; the quantile is a Monte-Carlo estimate.
    n_mc, n_boot : int
        Monte-Carlo draws, and bootstrap resamples for the quantile's error.
    """
    lam = np.asarray(spectrum, dtype=float)
    z = rng.standard_normal(size=(n_mc, lam.size))
    op = np.max(np.abs(z) * np.sqrt(n * lam), axis=1) / n
    est, se = _quantile_with_se(op, 1.0 - alpha, rng, n_boot)
    return CompetitorRadius(
        radius=est,
        method="exact-gaussian-ball",
        inputs={
            "n": float(n),
            "d": float(lam.size),
            "alpha": alpha,
            "n_mc": float(n_mc),
            "quantile_standard_error": se,
        },
        notes="exactly calibrated; zero slack; not a published bound",
    )


def radius_oracle_ball(
    op_norms: np.ndarray,
    n: int,
    alpha: float,
    *,
    rng: np.random.Generator | None = None,
    n_boot: int = 400,
) -> CompetitorRadius:
    """The exactly-calibrated norm ball for a general law, from its own statistic.

    The sibling of `radius_exact_gaussian_ball` for a noise family whose law is
    known but whose norm quantile has no closed form: the empirical
    ``(1 - alpha)`` quantile of ``||S_n||`` divided by ``n``.  Zero calibration
    slack by construction on a continuous law, so a volume ratio against it
    measures **shape alone**; on a discrete law the quantile covers at least
    ``1 - alpha``.

    Parameters
    ----------
    op_norms : ndarray
        Realized ``||S_n||`` values (not divided by ``n``).
    n : int
        Number of observations.
    alpha : float
        Nominal level.
    """
    est, se = _quantile_with_se(np.asarray(op_norms, dtype=float) / n, 1.0 - alpha, rng, n_boot)
    return CompetitorRadius(
        radius=est,
        method="oracle-calibrated-ball",
        inputs={
            "n": float(n),
            "alpha": alpha,
            "n_draws": float(np.size(op_norms)),
            "quantile_standard_error": se,
        },
        notes="exactly calibrated from the statistic's own law; not a published bound",
    )
