"""Shared substrate for the operator confidence-set evaluations.

One module builds the spectral fiber and the competitor bounds from a single
implementation, so the two sides of the comparison share one arithmetic.

Uniform data contract
---------------------
Every public function speaks plain NumPy.

* A Hermitian operator is a ``(d, d)`` complex array (or real symmetric when
  ``field="real"``); a family of them is a ``(K, d, d)`` stack.  Every matrix
  function goes through ``numpy.linalg.eigh`` -- never a general-matrix
  ``expm``/``logm``, whose branch returns non-Hermitian output on inputs that
  are Hermitian only to float64 tolerance.
* Every quantity named ``log_*`` is in **nats**.
* Every function named ``radius_*`` and ``fiber_radius`` returns a
  **per-observation** radius ``r``: the associated set is
  ``{Theta : ||S_n(Theta)|| / n <= r}`` for a norm ball, and the corresponding
  reach of the fiber along a direction for ``fiber_radius``.  Bounds stated in
  their sources on ``S_n`` are divided by ``n`` on the way out, once, here.
* Randomness is explicit: every sampler takes an ``rng``
  (``numpy.random.Generator``).  There is no module-level random state.

The construction under test
---------------------------
For ``X_t = Theta + W_t`` with ``W_t`` independent, mean zero and Hermitian,
write ``S_n(Theta) = sum_t (X_t - Theta)``.  With

    Z_n(eta) = Tr exp( sum_t log E e^{eta W_t} )

the symmetrized trace exponential

    E_n(eta) = ( Tr e^{eta S_n} / Z_n(eta) + Tr e^{-eta S_n} / Z_n(-eta) ) / 2

is an e-value, and the fiber is its sublevel set ``{Theta : E_n < 1/alpha}``.

Two references for the trace
----------------------------
The construction above charges the trace against ``e^x``.  Its ``phi_``-prefixed
sibling charges it against Minsker's ``phi(x) = e^x - x - 1``:

    Etilde_n(eta) = ( Tr cosh(eta S_n) - d ) / ( (Z_+ + Z_-)/2 - d )

which is an e-value under the same master bound, whose sublevel set is a
**strict subset** of the plain one on a symmetric law, and whose dimensional
surcharge has no floor -- a direction carrying no noise contributes ``e^0 = 1``
to ``Tr e^A`` and ``e^0 - 1 = 0`` to its shifted counterpart.  Both live here
side by side on purpose: the plain form is what the two-threshold comparison
and several coverage results are stated for, and a driver reporting one should
say which.  `phi_containment` is where the strict-subset claim is scoped --
it holds for symmetric laws and is unproven otherwise, while the **e-value
property holds either way**.

Module layout
-------------
The Hermitian functional calculus lives in :mod:`conf_fiber.calculus`, the
competitor radii in :mod:`conf_fiber.radii`, and the benchmark noise families in
:mod:`conf_fiber.substrates`.  Every name they define is re-imported below, so
this module remains a single import surface for all of them.

Everything is CPU-only, deterministic given a seed, and free of network or
filesystem side effects.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
# ``_dc_field`` is no longer used below but stays importable from this module.
from dataclasses import dataclass, field as _dc_field  # noqa: F401

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

# Re-exported so that the interval is importable from this module too.
from .resample import bca_bootstrap_ci

# The Hermitian functional calculus, the competitor radii and the substrates
# live in their own modules.  Their names -- private helpers included -- are
# re-imported explicitly by name, so code that reaches them as attributes of
# ``conf_fiber.operator`` works unchanged.
from .calculus import (
    _EXP_CLIP,
    _LOG_FLOOR,
    _log_cosh_minus_one,
    _log_expm1,
    _log_trace_expm1,
    assert_hermitian,
    expmh,
    logmh,
    lse_trace,
    powmh,
)
from .calculus import _HERM_TOL as _HERM_TOL
from .radii import (
    CompetitorRadius,
    radius_exact_gaussian_ball,
    radius_matrix_bernstein,
    radius_mtr_empirical,
    radius_mtr_oracle,
    radius_oracle_ball,
    radius_wang_ramdas_eb,
)
from .radii import (
    _bernstein_invert as _bernstein_invert,
    _bessel_pairwise_std as _bessel_pairwise_std,
    _quantile_with_se as _quantile_with_se,
)
from .substrates import (
    GaussianFamily,
    atom_bound,
    atom_variance_proxy,
    commuting_atoms,
    decay_spectrum,
    sample_atom_sums,
    shaped_atoms,
    skewed_atoms,
    spiked_spectrum,
    tied_spectrum,
)
from .substrates import _atom_summary as _atom_summary, _gue as _gue

__all__ = [
    # functional calculus
    "assert_hermitian",
    "expmh",
    "logmh",
    "powmh",
    "lse_trace",
    # information functionals
    "von_neumann_entropy",
    "umegaki",
    "gibbs_state",
    "GibbsState",
    "op_mci_residual",
    "gamma_dim",
    "gamma_dim_from_spectrum",
    "gamma_dim_phi",
    "gamma_dim_phi_from_spectrum",
    "phi_domination_chain",
    "intrinsic_dimension",
    "intrinsic_dimension_from_spectrum",
    "gamma_nc",
    "entropic_effective_dimension",
    "psi_bennett",
    "gamma_psi",
    "gamma_scal",
    "gamma_scal_from_spectrum",
    "log_scalarized_trace_bound",
    # e-value and fiber
    "atom_cgf",
    "atom_sum_spectra",
    "log_trace_mgf_from_spectra",
    "exact_log_trace_mgf",
    "partition_logZ",
    "sym_trace_evalue",
    "sym_trace_evalue_from_spectrum",
    "fiber_radius",
    "fiber_radius_from_spectrum",
    "worst_direction_radius",
    "fiber_threshold_markov",
    "fiber_threshold_exhausted",
    "ExhaustedThreshold",
    # the phi-substituted e-value and its fiber
    "phi_partition_logZ",
    "phi_trace_evalue",
    "phi_trace_evalue_from_spectrum",
    "phi_fiber_radius",
    "phi_fiber_radius_from_spectrum",
    "phi_worst_direction_radius",
    "phi_fiber_threshold_markov",
    "phi_containment",
    "PhiContainment",
    # competitor radii
    "radius_matrix_bernstein",
    "radius_wang_ramdas_eb",
    "radius_mtr_empirical",
    "radius_mtr_oracle",
    "radius_exact_gaussian_ball",
    "radius_oracle_ball",
    "CompetitorRadius",
    # geometry
    "hermitian_basis",
    "hermitian_real_dimension",
    "frobenius_unit_direction",
    "norm_ball_radial",
    "volume_ratio_radial",
    "VolumeRatio",
    "containment_diagnostic",
    "Containment",
    "bca_bootstrap_ci",
    # substrates
    "decay_spectrum",
    "spiked_spectrum",
    "tied_spectrum",
    "commuting_atoms",
    "shaped_atoms",
    "skewed_atoms",
    "atom_variance_proxy",
    "atom_bound",
    "sample_atom_sums",
    "GaussianFamily",
]


# --------------------------------------------------------------------------
# 2. Information functionals and the operator budget identity
# --------------------------------------------------------------------------

def von_neumann_entropy(rho: np.ndarray, *, check: bool = True) -> float:
    """``S(rho) = -Tr rho log rho`` in nats, computed on the spectrum.

    Eigenvalues at or below zero (float64 noise on a rank-deficient state)
    contribute nothing, matching the ``0 log 0 = 0`` convention.
    """
    if check:
        assert_hermitian(rho, where="von_neumann_entropy")
    w = np.linalg.eigvalsh(rho)
    w = w[w > _LOG_FLOOR]
    return float(-np.sum(w * np.log(w)))


def umegaki(
    rho: np.ndarray,
    sigma: np.ndarray | None = None,
    *,
    log_sigma: np.ndarray | None = None,
    check: bool = True,
) -> float:
    """Umegaki relative entropy ``D(rho || sigma) = Tr rho (log rho - log sigma)``.

    Extended to positive ``sigma`` that are not states by the same formal
    convention the scalar identity uses.

    Pass ``log_sigma`` whenever it is available in closed form.  Forming
    ``log sigma`` by exponentiating an exponent and taking the logarithm back
    loses precision as the spectrum spreads -- see `gibbs_state`, which returns
    ``log rho*`` built directly from the exponent for exactly this reason.
    """
    if check:
        assert_hermitian(rho, where="umegaki(rho)")
    if log_sigma is None:
        if sigma is None:
            raise ValueError("supply either sigma or log_sigma")
        log_sigma = logmh(sigma, check=check)
    elif check:
        assert_hermitian(log_sigma, where="umegaki(log_sigma)")
    return float(-von_neumann_entropy(rho, check=False) - np.real(np.trace(rho @ log_sigma)))


@dataclass(frozen=True)
class GibbsState:
    """The Gibbs state of an exponent, with its logarithm carried exactly.

    Attributes
    ----------
    rho : ndarray
        ``e^L / Tr e^L``.
    log_rho : ndarray
        ``L - log Z * I``, formed from the exponent rather than by taking the
        logarithm of ``rho``.
    log_Z : float
        ``log Tr e^L``.
    """

    rho: np.ndarray
    log_rho: np.ndarray
    log_Z: float


def gibbs_state(L: np.ndarray, *, check: bool = True) -> GibbsState:
    """Gibbs state ``rho* = e^L / Tr e^L`` together with ``log rho*``.

    ``log rho* = L - (log Tr e^L) I`` **by construction**, not by an
    exponentiate-then-take-logarithm round trip.  The distinction is not
    cosmetic: the round trip loses precision monotonically as the spectrum of
    ``L`` spreads, because the small eigenvalues of ``rho*`` underflow toward
    the logarithm's floor, and it fails outright once the spread reaches the
    float64 exponent range.  Built from the exponent, the identity residual
    holds at ~1e-14 at every spread.
    """
    if check:
        assert_hermitian(L, where="gibbs_state")
    log_Z = lse_trace(L, check=False)
    eye = np.eye(L.shape[-1], dtype=L.dtype)
    log_rho = L - log_Z * eye
    return GibbsState(rho=expmh(log_rho, check=False), log_rho=log_rho, log_Z=log_Z)


def op_mci_residual(
    Pis: Sequence[np.ndarray] | np.ndarray,
    alpha: Sequence[float] | np.ndarray,
    rho: np.ndarray,
    *,
    log_sigma_route: str = "exponent",
    check: bool = True,
) -> dict[str, float | np.ndarray]:
    """Both sides of the operator-valued mixed coincidence identity.

    For positive-definite ``Pi_1, ..., Pi_W`` on a ``d``-dimensional space,
    exponents ``a in R_{>=0}^W`` with ``abar = sum_i a_i``, and any density
    operator ``rho``, the identity reads

        log Z(a) = D(rho || rho*_a)
                   - sum_i a_i D(rho || Pi_i)
                   - (abar - 1) S(rho)

    where ``L = sum_i a_i log Pi_i``, ``Z(a) = Tr e^L`` and
    ``rho*_a = e^L / Z(a)``.  The Gibbs variational form

        log Z(a) = max_rho [ S(rho) + sum_i a_i Tr(rho log Pi_i) ]

    with unique maximizer ``rho*_a`` is checked at ``rho*_a`` itself and
    returned as ``variational_residual``.

    Parameters
    ----------
    Pis : sequence of ndarray, or ndarray of shape (W, d, d)
        Positive-definite operators.
    alpha : sequence of float
        Exponents, length ``W``.
    rho : ndarray, shape (d, d)
        Density operator: Hermitian, positive semidefinite, unit trace.
    log_sigma_route : {"exponent", "roundtrip"}
        How ``log rho*_a`` is formed.  ``"exponent"`` (the default, and the
        only route that should be used for a reported number) takes
        ``L - log Z * I``.  ``"roundtrip"`` exponentiates and takes the
        logarithm back; it exists so a harness can *measure* the precision
        difference rather than assert it.

    Returns
    -------
    dict
        ``lhs`` (``log Z``), ``rhs``, ``residual`` (``lhs - rhs``),
        ``log10_abs_residual``, the three separate terms, ``variational_lhs``,
        ``variational_rhs``, ``variational_residual``, ``entropy``,
        ``alpha_bar``, and ``spectrum_spread`` (the width of ``L``'s spectrum
        in nats, which is the axis along which the round-trip route degrades).
    """
    Pis = np.asarray(Pis)
    a = np.asarray(alpha, dtype=float)
    if Pis.shape[0] != a.shape[0]:
        raise ValueError(f"got {Pis.shape[0]} operators and {a.shape[0]} exponents")
    if check:
        assert_hermitian(Pis, where="op_mci_residual(Pis)")
        assert_hermitian(rho, where="op_mci_residual(rho)")
        trace_err = abs(float(np.real(np.trace(rho))) - 1.0)
        if trace_err > 1e-10:
            raise ValueError(f"rho is not a state: |Tr rho - 1| = {trace_err:.3e}")

    log_Pis = np.stack([logmh(P, check=check) for P in Pis])
    L = np.tensordot(a, log_Pis, axes=(0, 0))
    if check:
        assert_hermitian(L, where="op_mci_residual(L)")

    gibbs = gibbs_state(L, check=False)
    if log_sigma_route == "exponent":
        log_rho_star = gibbs.log_rho
    elif log_sigma_route == "roundtrip":
        log_rho_star = logmh(gibbs.rho, check=False)
    else:
        raise ValueError(f"unknown log_sigma_route {log_sigma_route!r}")

    entropy = von_neumann_entropy(rho, check=False)
    alpha_bar = float(a.sum())

    term_star = umegaki(rho, log_sigma=log_rho_star, check=False)
    terms_pi = np.array(
        [umegaki(rho, log_sigma=log_Pis[i], check=False) for i in range(len(a))]
    )
    term_mix = float(np.dot(a, terms_pi))
    term_entropy = (alpha_bar - 1.0) * entropy

    lhs = gibbs.log_Z
    rhs = term_star - term_mix - term_entropy
    residual = lhs - rhs

    # Gibbs variational form, evaluated at the claimed maximizer.
    var_rhs = von_neumann_entropy(gibbs.rho, check=False) + float(
        np.real(np.trace(gibbs.rho @ L))
    )

    spec = np.linalg.eigvalsh(L)
    return {
        "lhs": lhs,
        "rhs": rhs,
        "residual": residual,
        "log10_abs_residual": float(np.log10(max(abs(residual), 1e-323))),
        "term_relative_entropy_to_gibbs": term_star,
        "term_mixture": term_mix,
        "term_entropy": term_entropy,
        "entropy": entropy,
        "alpha_bar": alpha_bar,
        "variational_lhs": lhs,
        "variational_rhs": var_rhs,
        "variational_residual": lhs - var_rhs,
        "spectrum_spread": float(spec.max() - spec.min()),
    }


def gamma_dim(A: np.ndarray, *, check: bool = True) -> float:
    """Dimensional surcharge ``Gamma_dim = log Tr e^A - lambda_max(A)``.

    Lies in ``[0, S(rho*_A)] subset [0, log d]`` with ``rho*_A = e^A / Tr e^A``.
    On a flat spectrum it equals ``log d`` exactly, by algebra.
    """
    if check:
        assert_hermitian(A, where="gamma_dim")
    return gamma_dim_from_spectrum(np.linalg.eigvalsh(A))


def gamma_dim_from_spectrum(spec: np.ndarray) -> float:
    """``Gamma_dim`` from the spectrum alone: ``logsumexp(spec) - max(spec)``.

    Both this functional and the intrinsic dimension depend on the noise only
    through spectra, so a comparison of the two is a spectral computation and
    costs the same at ``d = 10000`` as at ``d = 10``.
    """
    spec = np.asarray(spec, dtype=float)
    return float(logsumexp(spec) - spec.max())


def gamma_dim_phi(A: np.ndarray, *, check: bool = True) -> float:
    """Dimensional surcharge under the phi reference: ``log(Tr e^A - d) - lambda_max(A)``.

    The sibling of `gamma_dim`, charging the trace against ``phi(x) = e^x-x-1``
    rather than against ``e^x``.  Both price the same step; they differ in what
    a direction carrying **no noise** costs.  Under ``e^x`` such a direction
    contributes ``e^0 = 1`` to ``Tr e^A``, so `gamma_dim` keeps a floor set by
    the ambient dimension; under ``phi`` it contributes ``e^0 - 1 = 0``, and
    the floor is gone.

    Consequences, all checkable and all checked in
    ``test_operator_fiber_phi.py``:

    * At ``A = diag(a, 0, ..., 0)`` -- the manuscript's own worked example, of
      intrinsic dimension one -- this equals ``log(1 - e^{-a})`` **exactly and
      independently of** ``d``, against ``gamma_dim = log(1 + (d-1) e^{-a})``
      which grows without bound in ``d``.
    * It is **negative** for every finite ``a``: the shifted reference charges
      less than the largest eigenvalue alone, so the surcharge is a discount.
    * It is unbounded below as ``A -> 0``, which is correct: a noiseless
      direction determines the parameter exactly and the set collapses to a
      point, where `gamma_dim` returns the positive ``log d``.

    Unlike `gamma_dim`, which lies in ``[0, log d]``, this functional has no
    lower bound and no upper bound in ``log d``; it is not a rescaling of its
    sibling and the two must not be compared as if on one scale.
    """
    if check:
        assert_hermitian(A, where="gamma_dim_phi")
    return gamma_dim_phi_from_spectrum(np.linalg.eigvalsh(A))


def gamma_dim_phi_from_spectrum(spec: np.ndarray) -> float:
    """``Gamma_dim^phi`` from the spectrum alone: ``log sum_j expm1(w_j) - max(w)``.

    Spectral, like `gamma_dim_from_spectrum`, so the comparison of the two
    costs the same at ``d = 100000`` as at ``d = 10``.
    """
    spec = np.asarray(spec, dtype=float)
    return float(_log_trace_expm1(spec, where="gamma_dim_phi") - spec.max())


def phi_domination_chain(
    A_spec: np.ndarray,
    V_spec: np.ndarray,
    psi: float,
) -> dict[str, float]:
    """The chain that places the phi normalizer below the intrinsic-dimension one.

    Under the standing majorization ``log E e^{eta W_t} <= psi(eta) DeltaV_t``
    that the intrinsic-dimension inequalities assume, at every tilt

        Tr e^{A_n} - d  <=  Tr e^{psi V_n} - d  <=  intdim(V_n) (e^{psi ||V_n||} - 1)

    Step one is Loewner monotonicity of the trace exponential applied to the
    majorization; step two is the intrinsic-dimension relaxation itself, which
    follows from ``(e^x - 1)/x`` being increasing.  The right-hand side is the
    prefactor Martinez-Taboada and Ramdas carry, so the middle term is their
    own derivation's intermediate line and the left term is what the exact
    cumulant generating operator supplies in its place: the chain stops two
    relaxations earlier, at the last exact quantity.

    Everything is returned in **logs**, because the three terms routinely
    differ by hundreds of nats and the two gaps are the quantities of interest.

    Parameters
    ----------
    A_spec : ndarray, shape (d,)
        Spectrum of the total cumulant generating operator ``A_n``.
    V_spec : ndarray, shape (d,)
        Spectrum of the total variance proxy ``V_n``.
    psi : float
        The scalar ``psi(eta)`` of the majorization.

    Returns
    -------
    dict
        ``log_exact``, ``log_majorant``, ``log_relaxed``, the two gaps
        ``gap_majorization = log_majorant - log_exact`` and
        ``gap_relaxation = log_relaxed - log_majorant`` (both nonnegative when
        the chain holds), and ``gap_total``.
    """
    A_spec = np.asarray(A_spec, dtype=float)
    V_spec = np.asarray(V_spec, dtype=float)
    if psi <= 0.0:
        raise ValueError(f"psi must be positive, got {psi}")
    log_exact = _log_trace_expm1(A_spec, where="phi_domination_chain(A)")
    log_major = _log_trace_expm1(psi * V_spec, where="phi_domination_chain(V)")
    norm_V = float(V_spec.max())
    log_relaxed = float(
        np.log(intrinsic_dimension_from_spectrum(V_spec)) + _log_expm1(psi * norm_V)
    )
    return {
        "log_exact": log_exact,
        "log_majorant": log_major,
        "log_relaxed": log_relaxed,
        "gap_majorization": log_major - log_exact,
        "gap_relaxation": log_relaxed - log_major,
        "gap_total": log_relaxed - log_exact,
    }


def intrinsic_dimension(V: np.ndarray, *, check: bool = True) -> float:
    """Intrinsic dimension ``Tr V / ||V||`` of a positive-semidefinite ``V``."""
    if check:
        assert_hermitian(V, where="intrinsic_dimension")
    return intrinsic_dimension_from_spectrum(np.linalg.eigvalsh(V))


def intrinsic_dimension_from_spectrum(spec: np.ndarray) -> float:
    """``Tr V / ||V|| = sum(spec) / max(spec)``, from the spectrum alone."""
    spec = np.asarray(spec, dtype=float)
    return float(spec.sum() / spec.max())


def entropic_effective_dimension(A: np.ndarray, *, check: bool = True) -> float:
    """``exp(S(rho*_A))``: the effective number of directions ``rho*_A`` spreads over.

    Equals ``d`` when the spectrum of ``A`` is flat and is strictly below ``d``
    otherwise.
    """
    if check:
        assert_hermitian(A, where="entropic_effective_dimension")
    return float(np.exp(von_neumann_entropy(gibbs_state(A, check=False).rho, check=False)))


def gamma_nc(
    Pi1: np.ndarray,
    Pi2: np.ndarray,
    a1: float,
    a2: float,
    *,
    imag_tol: float = 1e-12,
    check: bool = True,
) -> dict[str, float]:
    """Noncommutative deficit ``log Tr(Pi_1^{a_1} Pi_2^{a_2}) - log Z(a)``.

    Nonnegative by the Golden--Thompson inequality, and for ``a_1, a_2 > 0`` it
    vanishes if and only if ``Pi_1`` and ``Pi_2`` commute.

    ``Pi_1^{a_1} Pi_2^{a_2}`` is not Hermitian, but its trace is real and
    positive: the product is similar to ``Pi_2^{a_2/2} Pi_1^{a_1} Pi_2^{a_2/2}``,
    which is positive definite.  The imaginary part is therefore **asserted**
    small and the real part taken -- never an absolute value, which would mask
    a sign error rather than surface one.

    Returns
    -------
    dict
        ``gamma_nc``, ``log_trace_product``, ``log_Z``, ``imag_part`` and
        ``commutator_index`` (the normalized commutator norm
        ``||[log Pi_1, log Pi_2]||_F / (||log Pi_1||_F ||log Pi_2||_F)``, the
        natural stratification axis for the deficit).
    """
    if check:
        assert_hermitian(Pi1, where="gamma_nc(Pi1)")
        assert_hermitian(Pi2, where="gamma_nc(Pi2)")
    prod_trace = np.trace(powmh(Pi1, a1, check=False) @ powmh(Pi2, a2, check=False))
    imag = float(np.imag(prod_trace))
    real = float(np.real(prod_trace))
    if abs(imag) > imag_tol * max(1.0, abs(real)):
        raise ValueError(
            f"Tr(Pi_1^a1 Pi_2^a2) has imaginary part {imag:.3e} relative to {real:.3e}"
        )
    if real <= 0.0:
        raise ValueError(f"Tr(Pi_1^a1 Pi_2^a2) = {real:.3e} is not positive")

    log_P1, log_P2 = logmh(Pi1, check=False), logmh(Pi2, check=False)
    L = a1 * log_P1 + a2 * log_P2
    log_Z = lse_trace(L, check=False)
    comm = log_P1 @ log_P2 - log_P2 @ log_P1
    denom = np.linalg.norm(log_P1, "fro") * np.linalg.norm(log_P2, "fro")
    return {
        "gamma_nc": float(np.log(real) - log_Z),
        "log_trace_product": float(np.log(real)),
        "log_Z": log_Z,
        "imag_part": imag,
        "commutator_index": float(np.linalg.norm(comm, "fro") / denom) if denom > 0 else 0.0,
    }


# --------------------------------------------------------------------------
# 3. The e-value, the partition function and the fiber
# --------------------------------------------------------------------------

def atom_cgf(atoms: np.ndarray, eta: float) -> np.ndarray:
    """Per-step cumulant generating operator ``log E e^{eta W}`` for a uniform atom law.

    With ``W`` uniform over the ``K`` centered Hermitian atoms, ``E e^{eta W}``
    is the **exact finite sum** ``(1/K) sum_k e^{eta A_k}``, so the normalizer
    it feeds carries no Monte-Carlo error.
    """
    atoms = np.asarray(atoms)
    assert_hermitian(atoms, where="atom_cgf(atoms)")
    mean_exp = expmh(eta * atoms, check=False).mean(axis=0)
    return logmh(mean_exp, check=False)


def partition_logZ(
    atoms_or_cgf: np.ndarray | Callable[[float], np.ndarray],
    eta: float,
    n: int,
) -> float:
    """``log Z_n(eta) = log Tr exp( n * log E e^{eta W} )``.

    Parameters
    ----------
    atoms_or_cgf : ndarray of shape (K, d, d), or callable
        Either the atom stack of a uniform bounded law -- in which case the
        cumulant generating operator is the exact finite sum of `atom_cgf` --
        or a callable ``eta -> log E e^{eta W}`` supplying it in closed form.
    eta : float
        Tilt.  Call twice, at ``+eta`` and ``-eta``, to obtain the pair the
        symmetrized e-value needs.
    n : int
        Number of observations; the summands are identically distributed, so
        the sum of per-step cumulant generating operators is ``n`` times one.
    """
    cgf = atoms_or_cgf(eta) if callable(atoms_or_cgf) else atom_cgf(atoms_or_cgf, eta)
    return lse_trace(n * np.asarray(cgf), check=False)


def sym_trace_evalue_from_spectrum(
    spectrum: np.ndarray,
    eta: float,
    log_Z_pos: float,
    log_Z_neg: float | None = None,
) -> float:
    """``log E_n`` from the spectrum of ``S_n`` -- the hot path.

    ``E_n`` depends on ``S_n`` only through its spectrum, so a caller that
    solves along a fixed direction can eigendecompose once and rescale.
    """
    if log_Z_neg is None:
        log_Z_neg = log_Z_pos
    a = eta * np.asarray(spectrum, dtype=float)
    return float(
        logsumexp([logsumexp(a) - log_Z_pos, logsumexp(-a) - log_Z_neg]) - np.log(2.0)
    )


def sym_trace_evalue(
    S: np.ndarray,
    eta: float,
    log_Z_pos: float,
    log_Z_neg: float | None = None,
    *,
    check: bool = True,
) -> float:
    """``log E_n(eta)`` for the symmetrized two-sided trace-exponential e-value.

    Computes, entirely in logs,

        log E_n = logsumexp( log Tr e^{eta S} - log Z_n(eta),
                             log Tr e^{-eta S} - log Z_n(-eta) ) - log 2

    which is the logarithm of ``eq. (op-sym-evalue)``.  Evaluating it through
    ``Tr expm`` instead overflows as soon as the spectrum of ``eta S`` reaches
    ~710 nats, and the overflow presents as a spurious convexity violation
    rather than as an error.

    **The two normalizers are separate arguments for a reason.**  They coincide
    only when the noise law is symmetric.  Reusing ``Z_n(eta)`` for the
    ``-eta`` branch of a skewed law is not a small approximation: at the tilt
    the radius optimizer selects, the two can differ by ten nats, and the
    resulting statistic has been measured with mean in the thousands rather
    than at most one.  A statistic whose mean is far above one, thresholded at
    ``1/alpha``, carries no coverage guarantee at all, and its sublevel set is
    spuriously small -- so the error inflates the construction's apparent
    advantage rather than degrading it.  ``log_Z_neg`` defaults to
    ``log_Z_pos`` only as a convenience for laws that are symmetric **by
    construction**; pass it explicitly otherwise.
    """
    if check:
        assert_hermitian(S, where="sym_trace_evalue")
    return sym_trace_evalue_from_spectrum(np.linalg.eigvalsh(S), eta, log_Z_pos, log_Z_neg)


def fiber_threshold_markov(alpha: float) -> float:
    """The always-valid Markov threshold on ``log E_n``: ``log(1/alpha)``.

    The set ``{Theta : E_n < 1/alpha}`` has coverage at least ``1 - alpha`` for
    every ``n``, every ``d`` and every ``eta``.  Kept distinct from
    `fiber_threshold_exhausted`: this one is granted by Markov's inequality and
    needs nothing but the e-value property, and it leaves the over-coverage the
    Markov step does not spend.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    return float(np.log(1.0 / alpha))


@dataclass(frozen=True)
class ExhaustedThreshold:
    """The exhausted-budget threshold and the Monte-Carlo error on it."""

    threshold: float
    standard_error: float
    n_draws: int
    alpha: float


def fiber_threshold_exhausted(
    stats: np.ndarray, alpha: float, *, rng: np.random.Generator | None = None,
    n_boot: int = 400,
) -> ExhaustedThreshold:
    """The exhausted-budget threshold: the sample ``1 - alpha`` quantile of ``log E_n``.

    Solving the coverage identity for the threshold, rather than accepting the
    one Markov grants, spends the whole budget. Markov's threshold over-covers;
    with this one, coverage lands at ``1 - alpha`` on a continuous law. On a
    discrete law the quantile is attained with positive probability, and
    membership here is strict (``log E_n <`` the threshold), so the set can
    cover less than ``1 - alpha``; the shortfall is at most the mass the law
    puts on the quantile. The gap between this and `fiber_threshold_markov` is
    the unspent Markov slack.

    This threshold is a *reference*, not a deployable set: it needs the
    sampling distribution of ``E_n``, which a practitioner does not have.  It
    is reported so the Markov slack can be separated from the master-bound
    slack rather than pooled with that slack. This library does not call the
    function outside its own tests. Its units are the log scale, the units
    read by `fiber_radius` and `fiber_radius_from_spectrum`. `invert_eprocess`
    instead reads a float threshold on the natural scale, so a caller who wires
    this threshold into `invert_eprocess` exponentiates first and a caller who
    passes it to a radius must not.

    Parameters
    ----------
    stats : ndarray
        Realized ``log E_n`` values -- the same units `fiber_threshold_markov`
        returns, so the two are directly comparable.
    alpha : float
        Nominal level.
    rng, n_boot
        Bootstrap resources for the quantile's standard error.  With ``rng``
        omitted the standard error is returned as ``nan`` rather than silently
        estimated from a seed the caller did not choose.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    stats = np.asarray(stats, dtype=float)
    if stats.size == 0:
        raise ValueError("stats is empty")
    thr = float(np.quantile(stats, 1.0 - alpha))
    if rng is None:
        se = float("nan")
    else:
        idx = rng.integers(0, stats.size, size=(n_boot, stats.size))
        se = float(np.std(np.quantile(stats[idx], 1.0 - alpha, axis=1), ddof=1))
    return ExhaustedThreshold(
        threshold=thr, standard_error=se, n_draws=int(stats.size), alpha=float(alpha)
    )


def fiber_radius(
    U: np.ndarray,
    n: int,
    eta: float,
    thresh: float,
    logZ: float,
    logZ_neg: float | None = None,
    *,
    s_max: float = 1e8,
    xtol: float = 1e-14,
    check: bool = True,
) -> float:
    """Radius of the fiber along an arbitrary Hermitian direction ``U``.

    Returns the ``s > 0`` solving

        log E_n(eta; n s U) = thresh

    i.e. the reach of ``{Theta : log E_n < thresh}`` along ``U``, measured
    per observation.  Displacing the parameter by ``s U`` displaces
    ``S_n(Theta)`` by ``n s U``, which is the ``n`` in the equation.

    ``U`` is an **arbitrary Hermitian direction**, not necessarily a rank-one
    projector: the volume estimator sweeps the whole Frobenius sphere of
    ``Herm_d`` and needs the radial function at every direction on it.  Because
    ``log E_n`` sees ``S_n`` only through its spectrum, ``U`` is
    eigendecomposed once and rescaled along the root-find.

    The map ``s -> log E_n(n s U)`` is strictly increasing for ``U != 0``
    (``Tr cosh`` is even and increasing in each ``|eigenvalue|``), so the
    bracket is unambiguous.

    Returns
    -------
    float
        The radius; ``0.0`` if the origin already exceeds ``thresh``, and
        ``nan`` if no bracket is found below ``s_max`` -- a direction along
        which the radial function is effectively unbounded.  Callers **report
        the nan fraction**; dropping such directions silently biases a volume
        ratio downward and turns it into a lower bound without saying so.
    """
    if check:
        assert_hermitian(U, where="fiber_radius(U)")
    return fiber_radius_from_spectrum(
        np.linalg.eigvalsh(U), n, eta, thresh, logZ, logZ_neg, s_max=s_max, xtol=xtol
    )


def fiber_radius_from_spectrum(
    w: np.ndarray,
    n: int,
    eta: float,
    thresh: float,
    logZ: float,
    logZ_neg: float | None = None,
    *,
    s_max: float = 1e8,
    xtol: float = 1e-14,
) -> float:
    """`fiber_radius` from the direction's spectrum alone -- the hot path.

    ``log E_n`` sees ``S_n`` only through its spectrum, so a caller that
    already knows the eigenvalues of the direction (a rank-one projector, a
    tied profile, a rescaling of one it has solved before) can skip the
    eigendecomposition.  This is also the only route available at ambient
    dimensions where the ``(d, d)`` direction matrix does not fit in memory:
    at ``d = 100000`` a dense complex direction is 160 GB, while its spectrum
    is 800 KB.

    Bit-identical to `fiber_radius` on the same direction; the latter is a
    thin wrapper that eigendecomposes and calls this.
    """
    w = np.asarray(w, dtype=float)
    if logZ_neg is None:
        logZ_neg = logZ
    if not np.any(np.abs(w) > 0):
        return float("nan")

    def g(s: float) -> float:
        return sym_trace_evalue_from_spectrum(n * s * w, eta, logZ, logZ_neg) - thresh

    if g(0.0) > 0.0:
        return 0.0
    hi = 1.0
    while g(hi) < 0.0:
        hi *= 2.0
        if hi > s_max:
            return float("nan")
    return float(brentq(g, 0.0, hi, xtol=xtol))


def worst_direction_radius(
    d: int,
    n: int,
    eta: float,
    thresh: float,
    logZ: float,
    logZ_neg: float | None = None,
    **kwargs,
) -> float:
    """The fiber's reach in **operator norm**: its radius along a rank-one direction.

    Among Hermitian directions of unit operator norm, a rank-one projector is
    where the fiber reaches furthest.  At fixed ``||S||`` the statistic
    ``Tr cosh(eta S) = sum_j cosh(eta s_j)`` is smallest when the spectrum is
    concentrated in one eigenvalue, since every further eigenvalue only adds to
    the sum; so the constraint binds latest there.  The value is independent of
    which rank-one projector is used, because the statistic depends on ``S``
    only through its spectrum.

    This is the quantity that is compared against the competitors' norm-ball
    radii.
    """
    U = np.zeros((d, d), dtype=complex)
    U[0, 0] = 1.0
    return fiber_radius(U, n, eta, thresh, logZ, logZ_neg, check=False, **kwargs)


# --------------------------------------------------------------------------
# 3b. The phi-substituted e-value and its fiber
#
# Everything above charges the trace against ``e^x``.  Everything here charges
# it against Minsker's ``phi(x) = e^x - x - 1``, which is the substitution by
# which the intrinsic-dimension literature obtains an intrinsic dimension in
# the first place.  Symmetrizing, ``(phi(x) + phi(-x))/2 = cosh x - 1``, and
# the linear terms cancel, so the two-sided form needs no mean-zero hypothesis
# that the plain one does not already carry.
#
# The two constructions coexist deliberately.  The plain form is what the
# two-threshold comparison and several coverage results are stated for; the
# phi form is a strict refinement of it on symmetric laws.  Neither replaces
# the other and a driver reporting one should say which.
# --------------------------------------------------------------------------

def phi_partition_logZ(
    atoms_or_cgf: np.ndarray | Callable[[float], np.ndarray],
    eta: float,
    n: int,
) -> float:
    """``log( Z_n(eta) - d ) = log( Tr exp(sum_t log E e^{eta W_t}) - d )``.

    The phi sibling of `partition_logZ`, and the reason it exists as its own
    function rather than as ``log(exp(partition_logZ(...)) - d)``: in the
    small-noise regime -- the regime where the substitution does the most work
    -- ``Z_n`` approaches ``d`` and forming the difference from the two
    separately-large quantities cancels every significant digit.  Computing it
    from the spectrum of ``A_n`` as ``sum_j expm1(w_j)`` does not.

    Parameters
    ----------
    atoms_or_cgf : ndarray of shape (K, d, d), or callable
        Either the atom stack of a uniform bounded law -- in which case the
        cumulant generating operator is the exact finite sum of `atom_cgf` --
        or a callable ``eta -> log E e^{eta W}`` supplying it in closed form.
        The same argument `partition_logZ` takes, so a caller holds one object
        and asks both.
    eta : float
        Tilt.  Call at ``+eta`` and ``-eta`` to obtain the pair the
        symmetrized statistic needs; they coincide only for a symmetric law.
    n : int
        Number of observations.

    Returns
    -------
    float
        ``log(Z_n(eta) - d)`` in nats.  Raises if the argument is not the
        cumulant generating operator of a centered law, for which the quantity
        is positive.
    """
    cgf = atoms_or_cgf(eta) if callable(atoms_or_cgf) else atom_cgf(atoms_or_cgf, eta)
    return _log_trace_expm1(
        np.linalg.eigvalsh(n * np.asarray(cgf)), where="phi_partition_logZ"
    )


def phi_trace_evalue_from_spectrum(
    spectrum: np.ndarray,
    eta: float,
    log_Zphi_pos: float,
    log_Zphi_neg: float | None = None,
) -> float:
    """``log Etilde_n`` from the spectrum of ``S_n`` -- the hot path.

    Computes, entirely in logs,

        log Etilde_n = log sum_j (cosh(eta s_j) - 1)
                       - [ logaddexp(log(Z_+ - d), log(Z_- - d)) - log 2 ]

    which is the logarithm of ``(Tr cosh(eta S_n) - d) / ((Z_+ + Z_-)/2 - d)``.

    **Zero eigenvalues contribute exactly zero to the numerator.**  That single
    arithmetic fact is the whole of the improvement: under ``e^x`` each of them
    contributes one, which is where the plain statistic's dependence on the
    ambient dimension enters and where its floor comes from.  A caller may
    therefore pass only the nonzero eigenvalues and get an identical answer.
    """
    if log_Zphi_neg is None:
        log_Zphi_neg = log_Zphi_pos
    terms = _log_cosh_minus_one(eta * np.asarray(spectrum, dtype=float))
    log_den = float(np.logaddexp(log_Zphi_pos, log_Zphi_neg) - np.log(2.0))
    with np.errstate(invalid="ignore"):
        log_num = float(logsumexp(terms))
    return log_num - log_den


def phi_trace_evalue(
    S: np.ndarray,
    eta: float,
    log_Zphi_pos: float,
    log_Zphi_neg: float | None = None,
    *,
    check: bool = True,
) -> float:
    """``log Etilde_n(eta)``, the phi-substituted trace-exponential e-value.

    For ``X_t = Theta + W_t`` with ``W_t`` independent, centered and Hermitian,
    ``S_n(Theta) = sum_t (X_t - Theta)``, and ``Z_pm = Tr e^{A_pm}`` with
    ``A_pm = sum_t log E e^{pm eta W_t}``,

        Etilde_n(eta) = ( Tr cosh(eta S_n) - d ) / ( (Z_+ + Z_-)/2 - d ).

    **It is an e-value.**  The numerator is nonnegative pointwise because
    ``cosh >= 1``; and the master bound gives ``E Tr e^{pm eta S_n} <= Z_pm``,
    hence ``E[Tr cosh(eta S_n) - d] <= (Z_+ + Z_-)/2 - d``, so ``E Etilde_n <= 1``
    under exactly the hypotheses the plain statistic already needs.  Nothing
    about this requires the law to be symmetric: the linear terms of
    ``phi(x)`` and ``phi(-x)`` cancel in the average.

    **Its sublevel set is a strict subset of the plain one, on symmetric laws.**
    When ``Z_+ = Z_- = Z`` both statistics are monotone transforms of the same
    ``T = Tr cosh(eta S_n)``, and the two sets are ``{T < Z/alpha}`` and
    ``{T < (Z-d)/alpha + d}``, whose levels differ by ``d(1/alpha - 1) > 0`` --
    for every ``eta != 0``, every ``d``, every ``n`` and every ``alpha < 1``.
    See `phi_containment`, which is also where that claim is *scoped*: on an
    asymmetric law the plain statistic is not a function of ``T`` alone, the
    two are genuinely different statistics, and containment is not automatic.

    **Why the normalization is pooled and not per-branch.**  The obvious
    alternative, averaging ``(Tr e^{eta S_n} - d)/(Z_+ - d)`` against its
    reflection, is **not** an e-value: ``Tr e^{eta S_n} >= d`` requires
    ``Tr S_n >= 0``, so a single branch goes negative on half the sample space.
    Only the pooled form is nonnegative pointwise, and it is the one
    implemented here.

    Parameters
    ----------
    S : ndarray, shape (d, d)
        The Hermitian sum ``S_n(Theta)``.
    eta : float
        Tilt.
    log_Zphi_pos, log_Zphi_neg : float
        ``log(Z_+ - d)`` and ``log(Z_- - d)`` from `phi_partition_logZ`.
        **These are the shifted normalizers**, not ``log Z_pm``; passing the
        latter is a silent error of exactly the size of the effect being
        measured.  ``log_Zphi_neg`` defaults to ``log_Zphi_pos`` only for laws
        that are symmetric by construction; pass it explicitly otherwise.

    Returns
    -------
    float
        ``log Etilde_n``, in nats.  ``-inf`` at ``S = 0``, where the statistic
        is exactly zero -- the plain statistic returns ``log d - log Z`` there
        instead, and that difference is the floor.
    """
    if check:
        assert_hermitian(S, where="phi_trace_evalue")
    return phi_trace_evalue_from_spectrum(
        np.linalg.eigvalsh(S), eta, log_Zphi_pos, log_Zphi_neg
    )


def phi_fiber_threshold_markov(alpha: float) -> float:
    """The always-valid Markov threshold on ``log Etilde_n``: ``log(1/alpha)``.

    **Numerically identical to `fiber_threshold_markov`, and that is the
    point.**  Markov's inequality needs nothing but the e-value property, which
    both statistics have, so both sets are thresholded at the same nominal
    level -- and the phi set is nonetheless the smaller of the two, because the
    statistic underneath it is the larger one at every point that is not the
    origin.  The improvement is in the statistic, not in the threshold, and a
    reader shown only the thresholds would not see it.

    Kept as its own function so a driver's call site says which construction it
    is thresholding.  `fiber_threshold_exhausted` needs no phi sibling at all:
    it is a quantile of whatever realized statistic it is handed.
    """
    return fiber_threshold_markov(alpha)


def phi_fiber_radius_from_spectrum(
    w: np.ndarray,
    n: int,
    eta: float,
    thresh: float,
    log_Zphi: float,
    log_Zphi_neg: float | None = None,
    *,
    s_max: float = 1e8,
    s_min: float = 1e-200,
    xtol: float = 1e-14,
) -> float:
    """Reach of the phi fiber along a direction, from that direction's spectrum.

    Returns the ``s > 0`` solving ``log Etilde_n(eta; n s U) = thresh``,
    measured per observation, for a direction ``U`` with eigenvalues ``w``.
    The map ``s -> log Etilde_n`` is strictly increasing for ``w != 0``, since
    ``cosh x - 1`` is even and increasing in ``|x|``, so the bracket is
    unambiguous.

    The bracket's lower end is found rather than fixed at zero: unlike the
    plain statistic, which is positive at the origin, this one is exactly zero
    there and its logarithm is ``-inf``, which a root-finder cannot be handed.

    Returns
    -------
    float
        The radius; ``nan`` if no bracket is found below ``s_max``, and
        ``0.0`` if the threshold is not cleared anywhere above ``s_min``.
        Callers **report the nan fraction**; dropping such directions silently
        turns a volume ratio into an unlabeled lower bound.
    """
    w = np.asarray(w, dtype=float)
    if log_Zphi_neg is None:
        log_Zphi_neg = log_Zphi
    if not np.any(np.abs(w) > 0):
        return float("nan")

    def g(s: float) -> float:
        return phi_trace_evalue_from_spectrum(n * s * w, eta, log_Zphi, log_Zphi_neg) - thresh

    hi = 1.0
    while g(hi) < 0.0:
        hi *= 2.0
        if hi > s_max:
            return float("nan")
    lo = hi / 2.0
    while g(lo) >= 0.0:
        lo /= 2.0
        if lo < s_min:
            return 0.0
    return float(brentq(g, lo, hi, xtol=xtol))


def phi_fiber_radius(
    U: np.ndarray,
    n: int,
    eta: float,
    thresh: float,
    log_Zphi: float,
    log_Zphi_neg: float | None = None,
    *,
    check: bool = True,
    **kwargs,
) -> float:
    """Radius of the phi fiber along an arbitrary Hermitian direction ``U``.

    The phi sibling of `fiber_radius`, with the same contract: ``U`` is an
    arbitrary Hermitian direction, not necessarily a rank-one projector, and
    the returned radius is per observation.
    """
    if check:
        assert_hermitian(U, where="phi_fiber_radius(U)")
    return phi_fiber_radius_from_spectrum(
        np.linalg.eigvalsh(U), n, eta, thresh, log_Zphi, log_Zphi_neg, **kwargs
    )


def phi_worst_direction_radius(
    d: int,
    n: int,
    eta: float,
    thresh: float,
    log_Zphi: float,
    log_Zphi_neg: float | None = None,
    **kwargs,
) -> float:
    """The phi fiber's reach in **operator norm**: its radius along a rank-one direction.

    Among Hermitian directions of unit operator norm a rank-one projector is
    still where the fiber reaches furthest, by the same argument and more
    cleanly: ``sum_j (cosh(eta s_j) - 1)`` is a sum of nonnegative terms, so at
    fixed ``||S||`` it is smallest when the spectrum is concentrated in one
    eigenvalue and the constraint binds latest there.

    ``d`` does **not** enter the numerator.  It is retained in the signature so
    this is a drop-in sibling of `worst_direction_radius`, and because the
    contrast is the finding: the plain statistic's numerator carries ``d - 1``
    unit terms from the directions the rank-one projector leaves empty, and
    this one carries none.  The ambient dimension reaches the phi radius only
    through ``log_Zphi``, where it belongs -- as a property of the noise.
    """
    if d < 1:
        raise ValueError(f"d must be at least 1, got {d}")
    return phi_fiber_radius_from_spectrum(
        np.array([1.0]), n, eta, thresh, log_Zphi, log_Zphi_neg, **kwargs
    )


@dataclass(frozen=True)
class PhiContainment:
    """Levels of the two fibers on the statistic they share, and the scope of the claim.

    ``proved`` is ``False`` and both levels are ``nan`` outside the regime
    where the containment is established.  A caller that ignores the flag gets
    ``nan`` rather than a number, which is the intended behavior.
    """

    plain_level: float
    phi_level: float
    gap_nats: float
    gap_raw: float
    proved: bool
    scope: str


def phi_containment(
    d: int,
    alpha: float,
    log_Z: float,
    log_Zphi: float,
    *,
    log_Z_neg: float | None = None,
    log_Zphi_neg: float | None = None,
    strict: bool = True,
    sym_tol: float = 1e-12,
) -> PhiContainment:
    """Where the two fibers cut the statistic they share, and whether they may be compared.

    On a **symmetric** law both ``E_n`` and ``Etilde_n`` are monotone
    transforms of ``T = Tr cosh(eta S_n)``, so both sublevel sets are
    ``{T < level}`` and the comparison is exact:

        plain level = Z / alpha,        phi level = (Z - d)/alpha + d,

    differing by ``d (1/alpha - 1) > 0`` -- so the phi set is a strict subset
    for every ``eta != 0``, every ``d``, every ``n`` and every ``alpha < 1``.

    On an **asymmetric** law it is not.  There ``E_n`` normalizes each branch
    by its own ``Z_pm`` before averaging, while ``Etilde_n`` pools, so the two
    are not monotone transforms of one another and neither set need contain the
    other. The **e-value property is unaffected** -- `phi_trace_evalue` is
    valid on any centered law and does not consult this function -- and per-
    branch phi normalization does not rescue containment either, because
    ``Tr e^{eta S_n} - d`` is negative wherever ``Tr S_n < 0``. Containment on
    an asymmetric law is a numerical question about two particular statistics
    and has to be measured pointwise, not asserted.

    Parameters
    ----------
    d : int
        Ambient dimension.
    alpha : float
        Nominal level.
    log_Z, log_Zphi : float
        ``log Z_+`` from `partition_logZ` and ``log(Z_+ - d)`` from
        `phi_partition_logZ`, at the same tilt.
    log_Z_neg, log_Zphi_neg : float or None
        The ``-eta`` branch.  Omitted means symmetric by construction.
    strict : bool
        Raise on the asymmetric case (the default).  With ``strict=False`` the
        result is returned with ``proved=False`` and ``nan`` levels.
    sym_tol : float
        Absolute tolerance in nats within which the two branches count as
        equal.

    Returns
    -------
    PhiContainment
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    asym = max(
        abs(log_Z - log_Z_neg) if log_Z_neg is not None else 0.0,
        abs(log_Zphi - log_Zphi_neg) if log_Zphi_neg is not None else 0.0,
    )
    if asym > sym_tol:
        scope = (
            f"asymmetric noise law (branch normalizers differ by {asym:.3e} nats > "
            f"{sym_tol:.1e}); the two statistics are not monotone transforms of a "
            "common one and containment is unproven -- measure it pointwise"
        )
        if strict:
            raise ValueError(
                "phi_containment is established for symmetric laws only: " + scope
            )
        return PhiContainment(
            plain_level=float("nan"),
            phi_level=float("nan"),
            gap_nats=float("nan"),
            gap_raw=float("nan"),
            proved=False,
            scope=scope,
        )
    log_alpha = float(np.log(alpha))
    plain_level = float(log_Z - log_alpha)
    phi_level = float(np.logaddexp(log_Zphi - log_alpha, np.log(d)))
    return PhiContainment(
        plain_level=plain_level,
        phi_level=phi_level,
        gap_nats=plain_level - phi_level,
        gap_raw=float(d * (1.0 / alpha - 1.0)),
        proved=True,
        scope="symmetric noise law; strict containment for every eta != 0",
    )


# --------------------------------------------------------------------------
# 5. Geometry in Herm_d
# --------------------------------------------------------------------------

def hermitian_basis(d: int, field: str = "complex") -> np.ndarray:
    """An orthonormal basis of ``Herm_d`` in the Frobenius inner product.

    Returned as a ``(D, d, d)`` stack with ``<E_a, E_b> = Re Tr(E_a E_b) =
    delta_ab``.  The count ``D`` is the **real** dimension of the space and is
    obtained by construction rather than from a formula: ``d`` diagonal
    generators plus, for each off-diagonal pair, one real and (in the complex
    case) one imaginary generator.

    Parameters
    ----------
    d : int
        Matrix dimension.
    field : {"complex", "real"}
        Complex Hermitian (``D = d^2``) or real symmetric
        (``D = d(d+1)/2``).
    """
    if field not in ("complex", "real"):
        raise ValueError(f"field must be 'complex' or 'real', got {field!r}")
    dtype = complex if field == "complex" else float
    out = []
    for j in range(d):
        E = np.zeros((d, d), dtype=dtype)
        E[j, j] = 1.0
        out.append(E)
    r = 1.0 / np.sqrt(2.0)
    for j in range(d):
        for k in range(j + 1, d):
            E = np.zeros((d, d), dtype=dtype)
            E[j, k] = E[k, j] = r
            out.append(E)
            if field == "complex":
                E = np.zeros((d, d), dtype=dtype)
                E[j, k] = -1j * r
                E[k, j] = 1j * r
                out.append(E)
    return np.stack(out)


def hermitian_real_dimension(d: int, field: str = "complex") -> int:
    """The real dimension ``D`` of ``Herm_d``, **by an explicit basis count**.

    ``d^2`` for complex Hermitian operators and ``d(d+1)/2`` for real symmetric
    ones.  Counted from `hermitian_basis` rather than hard-coded, because the
    radial volume estimator raises radii to the ``D``-th power and a silently
    wrong ``D`` changes every reported number by orders of magnitude.
    """
    return int(hermitian_basis(d, field).shape[0])


def frobenius_unit_direction(
    d: int, rng: np.random.Generator, *, field: str = "complex", size: int | None = None
) -> np.ndarray:
    """Uniform draw(s) on the **Frobenius** unit sphere of ``Herm_d``.

    Built as ``sum_a g_a E_a`` over the orthonormal basis with ``g`` standard
    normal, then normalized -- the construction that makes uniformity on the
    real ``D``-sphere manifest.

    The star-body radial identity integrates over this sphere.  Normalizing
    directions by **operator** norm instead uses the wrong measure and the
    wrong reference radius, and gives an answer wrong by many orders of
    magnitude.  Every radial evaluation downstream asserts ``||U||_F = 1``.
    """
    basis = hermitian_basis(d, field)
    D = basis.shape[0]
    shape = (D,) if size is None else (size, D)
    g = rng.standard_normal(size=shape)
    U = np.tensordot(g, basis, axes=(-1, 0))
    nrm = np.linalg.norm(U, axis=(-2, -1), keepdims=True)
    return U / nrm


def norm_ball_radial(U: np.ndarray, r: float) -> float:
    """Radial function of the operator-norm ball ``{Delta : ||Delta|| <= r}``.

    Exactly ``r / ||U||_op`` for a Frobenius-unit direction ``U``: the scaling
    ``s U`` leaves the ball precisely when ``s ||U||_op = r``.  Closed form, so
    the ball's side of a volume ratio carries no solver error at all.
    """
    op = float(np.abs(np.linalg.eigvalsh(U)).max())
    return r / op if op > 0 else float("inf")


@dataclass(frozen=True)
class VolumeRatio:
    """Output of the star-body radial volume estimator."""

    log10_ratio: float
    log10_ratio_ci: tuple[float, float]
    kish_ess: float
    reference_kish_ess: float
    n_dirs: int
    n_failed_a: int
    n_failed_b: int
    real_dimension: int
    radii_a: np.ndarray
    radii_b: np.ndarray


def volume_ratio_radial(
    body_a_radius_fn: Callable[[np.ndarray], float],
    body_b_radius_fn: Callable[[np.ndarray], float],
    d: int,
    n_dirs: int,
    rng: np.random.Generator,
    *,
    field: str = "complex",
    n_boot: int = 400,
    frobenius_tol: float = 1e-10,
) -> VolumeRatio:
    """``log10 vol(A) / vol(B)`` by the star-body radial identity.

    For star bodies containing the origin,

        vol(K) / vol(L) = E_U[ r_K(U)^D ] / E_U[ r_L(U)^D ],

    with ``U`` uniform on the **Frobenius** unit sphere of ``Herm_d`` and ``D``
    its real dimension.  Three implementation points, each of which has been
    got wrong at least once and each of which is enforced here:

    1. **Frobenius, not operator, normalization.**  The identity integrates
       over the Frobenius sphere.  Normalizing by operator norm gives an answer
       wrong by many orders of magnitude.  ``||U||_F = 1`` is asserted on every
       direction.
    2. **Log domain throughout.**  ``D = d^2`` makes the ``D``-th powers
       overflow instantly -- at ``d = 20``, ``D = 400`` and the ratio is near
       ``1e-16``, so the expectations are accumulated by log-sum-exp and only
       their difference is exponentiated.
    3. **Paired directions.**  Both bodies are evaluated on the *same* draws,
       so the ratio is far better conditioned than either expectation.
       (Antithetic pairing of ``U`` with ``-U`` is deliberately *not* done:
       both bodies here are centrally symmetric, so ``-U`` returns the same
       radius and buys nothing.)

    Directions where either radial function returns ``nan`` are dropped from
    **both** sums, preserving the pairing, and counted.  A nonzero
    ``n_failed_a`` means the reported ratio is a **lower bound**, since the
    dropped directions carry an unbounded radial function; report it as one.

    Two effective sample sizes are returned, and **both** must be read before a
    ratio is quoted.  ``kish_ess`` is the Kish effective sample size of body
    A's exponentiated radial weights.  ``reference_kish_ess`` is the same for
    body B, and when B is a norm ball it is the one that governs: its radial
    function is exactly ``r_B0 / ||U||_op``, so its weights are
    ``||U||_op^{-D}`` -- a property of the **geometry alone**, independent of
    body A and computable before any solve.  On the Frobenius sphere
    ``||U||_op`` ranges over a factor of about ``sqrt(d)``, so those weights
    span ``d^{D/2}`` and the denominator of the ratio concentrates on a handful
    of directions once ``D`` is large.  At ``d = 20`` (``D = 400``) the
    reference ESS is single digits even at ten thousand directions, and the
    estimate is then **not converged**: it moves by decades and its interval
    *widens* as directions are added.  A cell whose reference ESS is small is
    not supported by its sample at any level of care on body A's side; the
    remedy is a different estimator or a smaller ``D``, never a truncated
    weight, and never quoting the point estimate anyway.

    Parameters
    ----------
    body_a_radius_fn, body_b_radius_fn : callable
        ``U -> radius``, taking a Frobenius-unit Hermitian direction.
    d : int
        Matrix dimension.
    n_dirs : int
        Number of directions.
    rng : numpy.random.Generator
        Explicit generator.
    field : {"complex", "real"}
        Determines ``D`` via `hermitian_real_dimension`.
    n_boot : int
        Bootstrap resamples over directions for the interval.
    """
    D = hermitian_real_dimension(d, field)
    dirs = frobenius_unit_direction(d, rng, field=field, size=n_dirs)
    ra = np.empty(n_dirs)
    rb = np.empty(n_dirs)
    for i in range(n_dirs):
        U = dirs[i]
        nrm = float(np.linalg.norm(U, "fro"))
        if abs(nrm - 1.0) > frobenius_tol:
            raise ValueError(f"direction {i} has ||U||_F = {nrm!r}, not 1")
        ra[i] = body_a_radius_fn(U)
        rb[i] = body_b_radius_fn(U)

    ok = np.isfinite(ra) & np.isfinite(rb) & (ra > 0) & (rb > 0)
    n_failed_a = int(np.sum(~(np.isfinite(ra) & (ra > 0))))
    n_failed_b = int(np.sum(~(np.isfinite(rb) & (rb > 0))))
    if ok.sum() < 2:
        raise ValueError("fewer than two usable directions; the cell is not estimable")

    la = D * np.log(ra[ok])
    lb = D * np.log(rb[ok])
    log_ratio = float(logsumexp(la) - logsumexp(lb))
    log_ess = float(2.0 * logsumexp(la) - logsumexp(2.0 * la))
    log_ess_ref = float(2.0 * logsumexp(lb) - logsumexp(2.0 * lb))

    idx = rng.integers(0, la.size, size=(n_boot, la.size))
    boot = logsumexp(la[idx], axis=1) - logsumexp(lb[idx], axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])

    ln10 = float(np.log(10.0))
    return VolumeRatio(
        log10_ratio=log_ratio / ln10,
        log10_ratio_ci=(float(lo) / ln10, float(hi) / ln10),
        kish_ess=float(np.exp(log_ess)),
        reference_kish_ess=float(np.exp(log_ess_ref)),
        n_dirs=int(ok.sum()),
        n_failed_a=n_failed_a,
        n_failed_b=n_failed_b,
        real_dimension=D,
        radii_a=ra,
        radii_b=rb,
    )


@dataclass(frozen=True)
class Containment:
    """Containment diagnostic between two paired radial samples."""

    containment_fraction: float
    max_radius_ratio: float
    log10_intersection_over_b: float
    consistency_ok: bool
    n_dirs: int


def containment_diagnostic(
    radii_a: np.ndarray,
    radii_b: np.ndarray,
    d: int,
    *,
    field: str = "complex",
) -> Containment:
    """How much of body A sits outside body B -- **a diagnostic, not a gate**.

    The fiber's radius is *larger* than the ball's in the worst direction, so
    the fiber is **not contained** in the ball.  Rejection sampling from the
    ball therefore estimates ``vol(A and B)/vol(B)``, which is a **different
    quantity** from ``vol(A)/vol(B)``, and the two estimators *must* disagree.
    Gating one against the other for agreement is a defect, not a check.  What
    is legitimate is to measure how far apart they are and why.

    Returns the share of directions on which A reaches past B, the worst such
    ratio, the radially-reconstructed ``log10 vol(A and B)/vol(B)`` (from
    ``min(r_A, r_B)``), and the consistency relation
    ``vol(A and B) <= min(vol A, vol B)``, which *is* a real check.
    """
    D = hermitian_real_dimension(d, field)
    ra, rb = np.asarray(radii_a, float), np.asarray(radii_b, float)
    ok = np.isfinite(ra) & np.isfinite(rb) & (ra > 0) & (rb > 0)
    ra, rb = ra[ok], rb[ok]
    if ra.size == 0:
        raise ValueError("no usable directions")
    rmin = np.minimum(ra, rb)
    l_int = logsumexp(D * np.log(rmin))
    l_a, l_b = logsumexp(D * np.log(ra)), logsumexp(D * np.log(rb))
    return Containment(
        containment_fraction=float(np.mean(ra > rb)),
        max_radius_ratio=float(np.max(ra / rb)),
        log10_intersection_over_b=float((l_int - l_b) / np.log(10.0)),
        consistency_ok=bool(l_int <= min(l_a, l_b) + 1e-9),
        n_dirs=int(ra.size),
    )


# --------------------------------------------------------------------------
# 8. The remaining two entries of the slack ledger, and the exact left end
#    of the chain they are measured across.
#
# The chain the ledger prices is
#
#     E Tr e^{eta S_n}  <=  Tr e^{A}  <=  Tr e^{psi(eta) V}
#                       <=  d + (e^{psi(eta)||V||} - 1) Tr V / ||V||
#
# with ``A = sum_t log E e^{eta W_t}`` and ``V = sum_t E W_t^2``.  Its three
# gaps are the noncommutative deficit, the surrogate surcharge and the
# scalarization surcharge.  ``gamma_nc``, ``gamma_dim`` and the partition
# function above already cover the first two rungs; what is added here is the
# scalar ``psi`` those statements are taken at, the closed form of the third
# rung, the variational receipt for the second, and the **exact** left end,
# which is not the partition function and cannot be read off it.
#
# Everything is in the log domain.  The right end of the chain reaches several
# hundred nats at moderate tilt, where every raw quantity is ``inf`` in float64
# and a share computed from raw differences is ``nan``.
# --------------------------------------------------------------------------

def psi_bennett(eta: float, b: float) -> float:
    """Bennett scalar ``psi(eta) = (e^{eta b} - 1 - eta b) / b^2`` for ``||W|| <= b``.

    This is the ``psi`` of the Loewner domination ``log E e^{eta W} <= psi(eta) E W^2``
    for a centered summand bounded by ``b``, and it is the sharpest scalar
    available from the bound alone: ``w -> (e^{eta w} - 1 - eta w) / w^2``
    increases on the whole real line, so ``e^{eta w} <= 1 + eta w + psi(eta) w^2``
    holds for every ``w <= b`` and for no smaller constant.  Taking expectations
    at ``E W = 0`` and using operator monotonicity of the logarithm together
    with ``log(I + X) <= X`` gives the operator statement.

    The Bernstein and sub-Gaussian scalars of the same family are looser
    choices of the same object; the deficit this creates against the exact
    cumulant generating operator is `gamma_psi`, and it does not vanish with
    the tilt any faster than ``psi`` itself departs from the true exponent.

    Evaluated by ``expm1(x) - x`` rather than ``exp(x) - 1 - x``: at small
    ``eta b`` the quantity is ``(eta b)^2 / 2``, and the unshifted subtraction
    cancels every significant digit exactly where the ledger's small-tilt end
    lives.
    """
    b = float(b)
    if b <= 0.0:
        raise ValueError(f"the almost-sure bound b must be positive, got {b}")
    x = float(eta) * b
    if x > _EXP_CLIP:
        raise OverflowError(
            f"eta * b = {x:.4g} exceeds {_EXP_CLIP:g}; psi_bennett overflows float64. "
            "The ledger's chain is evaluated in the log domain, but psi itself is a "
            "scalar multiplier and must be finite -- reduce the tilt or the bound."
        )
    return float((np.expm1(x) - x) / (b * b))


def gamma_psi(
    A: np.ndarray,
    V: np.ndarray,
    psi: float,
    *,
    loewner_tol: float = 1e-10,
    check: bool = True,
) -> dict[str, float]:
    """Surrogate surcharge ``Gamma_psi = log Tr e^{psi V} - log Tr e^{A}``, with its receipts.

    The definition is a difference of two log-partition functions; the content
    is that it equals each of two variational forms,

        Tr[rho*_{psi V} D] - D(rho*_{psi V} || rho*_A)
      = Tr[rho*_{A}     D] + D(rho*_{A}     || rho*_{psi V}),
        D := psi V - A >= 0,

    which bracket it between the two trace terms and make it vanish exactly at
    ``psi V = A``.  Both forms are returned beside the definition so the
    agreement is a measured residual rather than an assumption.

    Every logarithm of a Gibbs state here comes from `gibbs_state`, which builds
    ``log rho* = L - (log Z) I`` from the exponent.  Routing it through
    ``logmh(expmh(.))`` instead is not a rounding difference: at the spreads
    this chain reaches the small eigenvalues of ``rho*`` underflow, and the
    relative entropies come back wrong by hundreds of nats while every other
    quantity in the row still looks reasonable.

    Returns
    -------
    dict
        ``gamma_psi`` (the definition), ``form_gibbs_psi``, ``form_gibbs_A``,
        ``residual_form_psi``, ``residual_form_A``, the bracket endpoints
        ``trace_term_A`` <= ``gamma_psi`` <= ``trace_term_psi``, the two
        relative entropies, and ``loewner_min_eig`` -- the smallest eigenvalue
        of ``psi V - A``, which the hypothesis requires nonnegative and which
        is measured rather than assumed.
    """
    if check:
        assert_hermitian(A, where="gamma_psi(A)")
        assert_hermitian(V, where="gamma_psi(V)")
    L_psi = psi * np.asarray(V)
    D = L_psi - np.asarray(A)
    min_eig = float(np.linalg.eigvalsh(D).min())
    if min_eig < -loewner_tol * max(1.0, float(np.abs(np.linalg.eigvalsh(D)).max())):
        raise ValueError(
            f"psi V - A has smallest eigenvalue {min_eig:.6e}: the Loewner hypothesis "
            "psi(eta) V >= A fails, so the surcharge is not the quantity claimed"
        )

    g_psi = gibbs_state(L_psi, check=False)
    g_A = gibbs_state(np.asarray(A), check=False)
    gamma = float(g_psi.log_Z - g_A.log_Z)

    # einsum rather than trace-of-a-matmul: the complex BLAS path emits spurious
    # divide-by-zero and overflow warnings on correct input, and it forms the
    # whole product to keep only its diagonal.
    tr_psi = float(np.real(np.einsum("ij,ji->", g_psi.rho, D)))
    tr_A = float(np.real(np.einsum("ij,ji->", g_A.rho, D)))
    kl_psi_A = umegaki(g_psi.rho, log_sigma=g_A.log_rho, check=False)
    kl_A_psi = umegaki(g_A.rho, log_sigma=g_psi.log_rho, check=False)

    form_psi = tr_psi - kl_psi_A
    form_A = tr_A + kl_A_psi
    return {
        "gamma_psi": gamma,
        "form_gibbs_psi": form_psi,
        "form_gibbs_A": form_A,
        "residual_form_psi": float(abs(form_psi - gamma)),
        "residual_form_A": float(abs(form_A - gamma)),
        "trace_term_psi": tr_psi,
        "trace_term_A": tr_A,
        "kl_psi_to_A": float(kl_psi_A),
        "kl_A_to_psi": float(kl_A_psi),
        "loewner_min_eig": min_eig,
        "log_trace_exp_psiV": float(g_psi.log_Z),
        "log_trace_exp_A": float(g_A.log_Z),
    }


def log_scalarized_trace_bound(spec: np.ndarray, psi: float) -> float:
    """``log( d + (e^{psi ||V||} - 1) Tr V / ||V|| )`` from the spectrum of ``V``.

    The right end of the ledger's chain -- the level a scalarized bound reports,
    in which the only trace-shaped quantity surviving is the intrinsic dimension
    ``Tr V / ||V||``.  Formed as ``logaddexp(log d, .)`` with the second term
    ``log(e^{psi ||V||} - 1) - log ||V|| + log Tr V``, so nothing is
    exponentiated: at a tilt where ``psi ||V||`` is a few hundred nats the
    direct expression is ``inf`` and every share computed from it is ``nan``.
    """
    spec = np.asarray(spec, dtype=float)
    if spec.size == 0:
        raise ValueError("empty spectrum in log_scalarized_trace_bound")
    if spec.min() < -1e-12 * max(1.0, float(spec.max())):
        raise ValueError(
            f"V has a negative eigenvalue {spec.min():.6e}; it is a sum of squares "
            "and must be positive semidefinite"
        )
    spec = np.clip(spec, 0.0, None)
    vmax, trace = float(spec.max()), float(spec.sum())
    if vmax <= 0.0:
        raise ValueError("V is identically zero; the chain's right end is undefined")
    log_term = float(_log_expm1(psi * vmax)) - np.log(vmax) + np.log(trace)
    return float(np.logaddexp(np.log(spec.size), log_term))


def gamma_scal_from_spectrum(spec: np.ndarray, psi: float) -> dict[str, float]:
    """Scalarization surcharge from the spectrum of ``V``, in the log domain.

    Computes

        Gamma_scal = (e^{psi ||V||} - 1) Tr V / ||V|| - (Tr e^{psi V} - d)
                   = sum_j v_j [ (e^{psi ||V||} - 1)/||V|| - (e^{psi v_j} - 1)/v_j ]

    with each bracket read at its limit ``psi`` where ``v_j = 0``.  Every
    bracket is nonnegative because ``v -> (e^{psi v} - 1)/v`` increases on
    ``v >= 0`` and no ``v_j`` exceeds ``||V||``, so the eigenvalue form is a sum
    of nonnegative terms and accumulates in the log domain without cancellation.
    The difference form does not: at large ``psi ||V||`` both of its terms
    overflow, and below that they agree to a handful of significant digits
    because they are nearly equal.  The eigenvalue form is therefore the one
    computed, and ``residual_against_difference_form`` reports the relative
    agreement of the two wherever the difference form is finite -- ``nan`` where
    it is not, which is a statement about float64 and not about the identity.

    The surcharge vanishes exactly when every nonzero eigenvalue equals
    ``||V||``, equivalently when ``Tr V / ||V||`` is the rank of ``V``.

    Returns
    -------
    dict
        ``log_gamma_scal``, ``gamma_scal`` (``inf`` where it overflows),
        ``log_scalarized_bound``, ``log_trace_exp_psiV``,
        ``residual_against_difference_form``, ``intrinsic_dimension`` and
        ``rank`` at the module's positivity floor.
    """
    spec = np.asarray(spec, dtype=float)
    if spec.min() < -1e-12 * max(1.0, float(spec.max())):
        raise ValueError(
            f"V has a negative eigenvalue {spec.min():.6e}; it is a sum of squares "
            "and must be positive semidefinite"
        )
    spec = np.clip(spec, 0.0, None)
    vmax = float(spec.max())
    if vmax <= 0.0:
        raise ValueError("V is identically zero; the scalarization surcharge is undefined")
    psi = float(psi)
    if psi <= 0.0:
        raise ValueError(f"psi must be positive for the bracket to be ordered, got {psi}")

    # log of the common factor (e^{psi ||V||} - 1) / ||V||.
    log_hi = float(_log_expm1(psi * vmax)) - np.log(vmax)
    # log of (e^{psi v_j} - 1) / v_j, at its limit psi where v_j = 0.
    pos = spec > 0.0
    log_lo = np.full(spec.shape, np.log(psi))
    log_lo[pos] = _log_expm1(psi * spec[pos]) - np.log(spec[pos])
    # bracket_j = e^{log_hi} (1 - e^{log_lo - log_hi}); the ratio is <= 1 by monotonicity.
    ratio = np.exp(np.minimum(log_lo - log_hi, 0.0))
    with np.errstate(divide="ignore"):
        log_bracket = log_hi + np.log1p(-ratio)
    contrib = np.log(spec[pos]) + log_bracket[pos]
    log_gamma = float(logsumexp(contrib)) if contrib.size else -np.inf

    log_bound = log_scalarized_trace_bound(spec, psi)
    log_trace = float(logsumexp(psi * spec))
    gamma = float(np.exp(log_gamma)) if log_gamma < _EXP_CLIP else float("inf")

    # The difference form, evaluated in the log domain.  Subtracting the two
    # rungs directly is the one route that cannot be trusted anywhere: at large
    # ``psi ||V||`` both terms overflow, and at small ``psi`` they agree to
    # within a part in ``10^7`` and the subtraction keeps almost no digits.
    # ``log(e^hi - e^lo) = hi + log(1 - e^{lo-hi})`` has neither problem, with
    # the inner term taken by ``log(-expm1(.))`` near zero and by
    # ``log1p(-exp(.))`` away from it -- the two branches of ``log1mexp``, whose
    # crossover is at ``-log 2``.
    u = log_trace - log_bound  # < 0 strictly, since Gamma_scal > 0 off the null
    if u < 0.0:
        log_diff = log_bound + (
            float(np.log(-np.expm1(u))) if u > -np.log(2.0)
            else float(np.log1p(-np.exp(u)))
        )
        residual_log = float(abs(log_gamma - log_diff))
    else:
        log_diff, residual_log = float("nan"), float("nan")
    with np.errstate(over="ignore", invalid="ignore"):
        diff_form = float(np.exp(log_bound)) - float(np.exp(log_trace))
    if np.isfinite(diff_form) and diff_form > 0.0 and np.isfinite(gamma):
        residual = float(abs(diff_form - gamma) / max(diff_form, gamma))
    else:
        residual = float("nan")
    return {
        "log_gamma_scal": log_gamma,
        "gamma_scal": gamma,
        "log_scalarized_bound": log_bound,
        "log_trace_exp_psiV": log_trace,
        "log_gamma_scal_difference_form": log_diff,
        "residual_log_against_difference_form": residual_log,
        "residual_against_difference_form": residual,
        "intrinsic_dimension": float(spec.sum() / vmax),
        "rank": int(np.count_nonzero(spec > _LOG_FLOOR)),
    }


def gamma_scal(V: np.ndarray, psi: float, *, check: bool = True) -> dict[str, float]:
    """`gamma_scal_from_spectrum` on the spectrum of a positive-semidefinite ``V``."""
    if check:
        assert_hermitian(V, where="gamma_scal")
    return gamma_scal_from_spectrum(np.linalg.eigvalsh(V), psi)


def atom_sum_spectra(atoms: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact law of the spectrum of ``S_n = sum_{t=1}^n W_t`` for a uniform atom law.

    ``S_n`` depends on the ``n`` draws only through **how many times** each atom
    appears -- matrix addition is commutative even where matrix multiplication
    is not -- so the law of ``S_n`` is supported on the ``C(K+n-1, n)`` count
    vectors of total ``n``, with multinomial weights.  Enumerating those is
    exact, and for the grids this ledger runs on it is also far cheaper than a
    Monte-Carlo draw large enough to resolve ``E Tr e^{eta S_n}``, whose
    integrand is heavy-tailed by construction.

    The spectra do not depend on the tilt, so one enumeration serves a whole
    sweep: pair this once with `log_trace_mgf_from_spectra` at each ``eta``.

    Returns
    -------
    (log_weights, spectra)
        ``log_weights`` of shape ``(M,)`` summing to zero in the log domain,
        ``spectra`` of shape ``(M, d)``.
    """
    from itertools import combinations_with_replacement

    atoms = np.asarray(atoms)
    assert_hermitian(atoms, where="atom_sum_spectra(atoms)")
    K = atoms.shape[0]
    n = int(n)
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")

    log_fact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1, dtype=float)))])
    counts = np.array(
        [np.bincount(c, minlength=K) for c in combinations_with_replacement(range(K), n)],
        dtype=float,
    )
    log_w = log_fact[n] - log_fact[counts.astype(int)].sum(axis=1) - n * np.log(K)
    # einsum rather than a reshape-and-matmul: the real count matrix against a
    # complex atom stack sends the BLAS path down a branch that emits spurious
    # divide-by-zero and overflow warnings on correct input, and a warning that
    # fires on every correct call is one a reader learns to ignore.
    sums = np.einsum("mk,kij->mij", counts, atoms)
    return log_w, np.linalg.eigvalsh(sums)


def log_trace_mgf_from_spectra(log_weights: np.ndarray, spectra: np.ndarray, eta: float) -> float:
    """``log E[Tr e^{eta S_n}]`` from an exact enumeration of the law of ``S_n``.

    The left end of the ledger's chain, and the one quantity in it that is a
    property of the **law** rather than of the two operators ``A`` and ``V``.
    It is strictly below ``log Z_n(eta)`` unless the summands commute, and the
    gap is the noncommutative deficit the chain's first rung prices.
    """
    spectra = np.asarray(spectra, dtype=float)
    inner = logsumexp(float(eta) * spectra, axis=-1)
    return float(logsumexp(np.asarray(log_weights, dtype=float) + inner))


def exact_log_trace_mgf(atoms: np.ndarray, eta: float, n: int) -> float:
    """``log E[Tr e^{eta S_n}]`` for a uniform atom law, exactly -- the one-shot form.

    Composes `atom_sum_spectra` with `log_trace_mgf_from_spectra`.  Call the two
    separately when sweeping the tilt: the enumeration is the expensive half and
    does not depend on ``eta``.
    """
    log_w, spectra = atom_sum_spectra(atoms, n)
    return log_trace_mgf_from_spectra(log_w, spectra, eta)
