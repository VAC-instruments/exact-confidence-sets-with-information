"""Value tests for the slack ledger's last two entries and its exact left end.

Covers the additions ``operator_fiber`` carries for the operator ledger: the
Bennett scalar ``psi_bennett``, the surrogate surcharge ``gamma_psi`` with its
two variational forms, the scalarization surcharge ``gamma_scal`` and the
scalarized level it is measured against, and the exact enumeration
``atom_sum_spectra`` / ``log_trace_mgf_from_spectra`` / ``exact_log_trace_mgf``
that supplies ``E Tr e^{eta S_n}`` without Monte-Carlo error.

Each test states a closed form or an exact expectation and checks the
implementation against it.  Run under pytest for a pass/fail gate, or as a
script for an expected-versus-actual report:

    python -m pytest test_operator_fiber_ledger.py -q
    python test_operator_fiber_ledger.py

Sibling of ``test_operator_fiber_phi.py``, which covers the phi-substituted
reference; nothing here touches those functions.
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pytest
from scipy.special import logsumexp

from conf_fiber import operator as of

#: The one identity every relative-entropy quantity below rests on, reported at
#: the top of the script-mode report so a reader can see which route is taken.
LOG_ROUTE = "log rho* = L - (log Tr e^L) I, formed from the exponent, never logmh(expmh(.))"


def rademacher_cgf(lam: np.ndarray):
    """``eta -> log E e^{eta W}`` for ``W = sum_j eps_j sqrt(lambda_j) P_j``.

    Diagonal with entries ``log cosh(eta sqrt(lambda_j))``, exactly.  The
    variance proxy is ``diag(lambda)`` and the almost-sure operator-norm bound
    is ``max_j sqrt(lambda_j)``.
    """
    lam = np.asarray(lam, dtype=float)

    def cgf(eta: float) -> np.ndarray:
        return np.diag(np.log(np.cosh(eta * np.sqrt(lam)))).astype(complex)

    return cgf


def _rotate(spec: np.ndarray, rng) -> np.ndarray:
    """``U diag(spec) U^*`` for a Haar-ish unitary -- a spectrum in general position."""
    d = spec.size
    Z = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    Q, _ = np.linalg.qr(Z)
    return Q @ np.diag(spec).astype(complex) @ np.conj(Q.T)


# --------------------------------------------------------------------------
# The Bennett scalar
# --------------------------------------------------------------------------

def test_psi_bennett_small_argument_is_the_gaussian_scalar():
    """``psi(eta) -> eta^2 / 2`` as ``eta b -> 0``, which is where the two agree."""
    for b in (0.5, 1.0, 3.0):
        for eta in (1e-8, 1e-6, 1e-4):
            assert of.psi_bennett(eta, b) == pytest.approx(eta * eta / 2.0, rel=1e-5)


def test_psi_bennett_closed_value():
    """``psi(1, 1) = e - 2`` exactly."""
    assert of.psi_bennett(1.0, 1.0) == pytest.approx(np.e - 2.0, rel=0, abs=1e-15)


def test_psi_bennett_is_the_sharpest_constant():
    """``e^{eta w} <= 1 + eta w + psi w^2`` on ``w <= b``, with equality at ``w = b``.

    The scalar is the value at ``b`` of the increasing function
    ``w -> (e^{eta w} - 1 - eta w) / w^2``, so the inequality is tight there and
    strict below; no smaller constant works.
    """
    rng = np.random.default_rng(0)
    for eta, b in itertools.product((0.1, 1.0, 3.0), (0.5, 1.0, 2.0)):
        psi = of.psi_bennett(eta, b)
        w = np.concatenate([rng.uniform(-b, b, 200), [b, -b, 0.0]])
        slack = 1.0 + eta * w + psi * w**2 - np.exp(eta * w)
        assert slack.min() >= -1e-12
        assert abs(1.0 + eta * b + psi * b**2 - np.exp(eta * b)) < 1e-12


def test_psi_bennett_dominates_an_exact_cumulant_generating_operator():
    """``psi(eta) V >= log E e^{eta W}`` in the Loewner order on a Rademacher family."""
    lam = of.decay_spectrum(6, 1.0)
    cgf = rademacher_cgf(lam)
    b = float(np.sqrt(lam).max())
    V = np.diag(lam).astype(complex)
    for eta in (0.05, 0.5, 2.0, 5.0):
        gap = of.psi_bennett(eta, b) * V - cgf(eta)
        assert np.linalg.eigvalsh(gap).min() >= -1e-12


# --------------------------------------------------------------------------
# The scalarization surcharge
# --------------------------------------------------------------------------

def test_gamma_scal_vanishes_on_the_flat_spectrum():
    """Every nonzero eigenvalue equals ``||V||``, so the step is lossless: exactly zero."""
    for d in (2, 5, 20):
        for psi in (1e-3, 1.0, 50.0):
            out = of.gamma_scal_from_spectrum(np.full(d, 2.0), psi)
            assert out["gamma_scal"] == 0.0
            assert out["log_gamma_scal"] == -np.inf
            assert out["intrinsic_dimension"] == pytest.approx(d)


def test_gamma_scal_vanishes_on_a_rank_one_spectrum():
    """The other face of the same equality case: intrinsic dimension equals the rank."""
    for d in (3, 10):
        spec = np.zeros(d)
        spec[0] = 1.7
        for psi in (0.01, 2.0):
            out = of.gamma_scal_from_spectrum(spec, psi)
            assert out["gamma_scal"] == 0.0
            assert out["intrinsic_dimension"] == pytest.approx(1.0)
            assert out["rank"] == 1


def test_gamma_scal_two_level_closed_form():
    """``V = diag(1, c)`` gives ``Gamma_scal = (e^psi - 1) c - (e^{psi c} - 1)``."""
    for psi, c in itertools.product((0.05, 0.9, 4.0), (0.05, 0.3, 0.8)):
        want = (np.exp(psi) - 1.0) * c - (np.exp(psi * c) - 1.0)
        got = of.gamma_scal_from_spectrum(np.array([1.0, c]), psi)["gamma_scal"]
        assert got == pytest.approx(want, rel=1e-11)


def test_gamma_scal_is_nonnegative_and_matches_the_difference_form():
    """Both closed forms agree wherever float64 can compare them, on random spectra."""
    rng = np.random.default_rng(7)
    for _ in range(40):
        d = int(rng.integers(2, 12))
        spec = np.sort(rng.uniform(0.0, 3.0, d))[::-1]
        psi = float(rng.uniform(1e-3, 5.0))
        out = of.gamma_scal_from_spectrum(spec, psi)
        assert out["gamma_scal"] >= 0.0
        diff = np.exp(out["log_scalarized_bound"]) - np.exp(out["log_trace_exp_psiV"])
        assert out["gamma_scal"] == pytest.approx(diff, rel=1e-6)


def test_gamma_scal_operator_and_spectrum_routes_agree():
    """``gamma_scal(V)`` equals ``gamma_scal_from_spectrum(eig(V))`` on a rotated V."""
    rng = np.random.default_rng(11)
    spec = of.decay_spectrum(8, 1.5, scale=2.0)
    V = _rotate(spec, rng)
    for psi in (0.02, 1.0, 30.0):
        a = of.gamma_scal(V, psi)["log_gamma_scal"]
        b = of.gamma_scal_from_spectrum(spec, psi)["log_gamma_scal"]
        assert a == pytest.approx(b, rel=1e-12)


def test_gamma_scal_survives_a_spectrum_that_overflows_the_raw_form():
    """At ``psi ||V|| = 10^5`` the raw quantity is ``inf``; the log form is finite and exact.

    ``log Gamma_scal`` must sit strictly between the two rungs it separates:
    below the scalarized level and above nothing in particular, but its
    exponential must reproduce the log-domain difference of the two.
    """
    spec = of.decay_spectrum(10, 1.0, scale=1.0)
    psi = 1e5
    out = of.gamma_scal_from_spectrum(spec, psi)
    assert np.isfinite(out["log_gamma_scal"])
    assert out["gamma_scal"] == np.inf  # the raw value genuinely does not fit
    assert out["log_gamma_scal"] < out["log_scalarized_bound"]
    assert out["residual_log_against_difference_form"] < 1e-9


def test_scalarized_bound_is_above_the_trace_it_replaces():
    """``d + (e^{psi||V||}-1) Tr V/||V|| >= Tr e^{psi V}`` -- the third rung is a rung."""
    rng = np.random.default_rng(3)
    for _ in range(30):
        d = int(rng.integers(2, 15))
        spec = rng.uniform(0.0, 2.0, d)
        spec[0] = 2.0
        psi = float(rng.uniform(1e-3, 8.0))
        assert (of.log_scalarized_trace_bound(spec, psi)
                >= float(logsumexp(psi * spec)) - 1e-12)


# --------------------------------------------------------------------------
# The surrogate surcharge
# --------------------------------------------------------------------------

def test_gamma_psi_vanishes_on_a_gaussian_family():
    """``psi(eta) = eta^2/2`` makes ``psi V = A`` identically, so the surcharge is zero."""
    for d, beta in itertools.product((3, 6), (0.5, 2.0)):
        fam = of.GaussianFamily(spectrum=of.decay_spectrum(d, beta))
        for n, eta in itertools.product((1, 5), (0.05, 1.0, 4.0)):
            out = of.gamma_psi(n * fam.cgf(eta), n * fam.variance_proxy, eta * eta / 2.0)
            assert out["gamma_psi"] == pytest.approx(0.0, abs=1e-12)
            assert out["kl_psi_to_A"] == pytest.approx(0.0, abs=1e-12)


def test_gamma_psi_variational_forms_reproduce_the_definition():
    """Both forms of the proposition equal ``log Tr e^{psi V} - log Tr e^{A}``."""
    lam = of.decay_spectrum(6, 1.0)
    cgf, b = rademacher_cgf(lam), float(np.sqrt(lam).max())
    V = np.diag(lam).astype(complex)
    for n, eta in itertools.product((1, 4, 10), (0.05, 0.5, 2.0)):
        out = of.gamma_psi(n * cgf(eta), n * V, of.psi_bennett(eta, b))
        scale = max(1.0, abs(out["gamma_psi"]))
        assert out["residual_form_psi"] / scale < 1e-11
        assert out["residual_form_A"] / scale < 1e-11


def test_gamma_psi_is_bracketed_by_its_two_trace_terms():
    """``Tr[rho*_A D] <= Gamma_psi <= Tr[rho*_{psi V} D]``, and all three are nonnegative."""
    rng = np.random.default_rng(21)
    for _ in range(15):
        d = int(rng.integers(2, 9))
        atoms = of.shaped_atoms(d, of.decay_spectrum(d, 1.0), 6, rng, R=1.0)["atoms"]
        V = 4 * of.atom_variance_proxy(atoms)
        b = of.atom_bound(atoms)
        for eta in (0.1, 1.0, 3.0):
            out = of.gamma_psi(4 * of.atom_cgf(atoms, eta), V, of.psi_bennett(eta, b))
            assert out["trace_term_A"] >= -1e-12
            assert out["trace_term_A"] <= out["gamma_psi"] + 1e-9
            assert out["gamma_psi"] <= out["trace_term_psi"] + 1e-9


def test_gamma_psi_refuses_a_failed_loewner_hypothesis():
    """A scalar too small to dominate is raised, not silently priced."""
    lam = of.decay_spectrum(4, 1.0)
    V = np.diag(lam).astype(complex)
    # At eta = 2 the leading entry of the exact cumulant generating operator is
    # log cosh(2) = 1.325 against a variance of 1, so any scalar below that
    # fails to dominate.  The Bennett scalar there is 4.389, comfortably above:
    # halving it would still dominate, which is why the failing case is pinned
    # to a value derived from the exact operator rather than to a fraction of
    # the Bennett one.
    too_small = float(np.log(np.cosh(2.0))) - 0.1
    with pytest.raises(ValueError, match="Loewner"):
        of.gamma_psi(rademacher_cgf(lam)(2.0), V, too_small)


def test_gamma_psi_log_route_beats_the_exponentiate_then_take_log_round_trip():
    """The relative entropies must come from ``gibbs_state``'s directly built logs.

    Routing them through ``logmh(expmh(.))`` instead is not a rounding
    difference.  As the exponent's spectrum spreads, the small eigenvalues of
    ``rho*`` underflow toward the logarithm's floor and the round trip returns a
    relative entropy wrong by hundreds of nats, while every other quantity in
    the row still looks reasonable.  This pins the direction and the magnitude
    of that failure so a future refactor cannot reintroduce it quietly.
    """
    V = np.diag(of.decay_spectrum(6, 2.0)).astype(complex)
    A = 0.5 * V
    psi = 1500.0  # spreads log rho*_{psi V} over ~1460 nats
    direct = of.gamma_psi(A, V, psi)
    assert direct["residual_form_psi"] / abs(direct["gamma_psi"]) < 1e-12

    g_psi, g_A = of.gibbs_state(psi * V), of.gibbs_state(A)
    honest = of.umegaki(g_A.rho, log_sigma=g_psi.log_rho)
    round_trip = of.umegaki(g_A.rho, of.expmh(g_psi.log_rho))
    # The round trip UNDERSTATES: the small eigenvalues of rho*_{psi V} land on
    # the logarithm's floor, so the directions that contribute most of the
    # divergence are charged at the floor instead of at their true depth.  The
    # direction matters as much as the size -- a defect that inflated the
    # divergence would announce itself, and this one does not.
    assert honest > round_trip
    assert honest - round_trip > 400.0


# --------------------------------------------------------------------------
# The exact left end of the chain
# --------------------------------------------------------------------------

def test_atom_sum_spectra_weights_are_a_probability_law():
    """The multiset weights are the multinomial law and sum to one."""
    rng = np.random.default_rng(5)
    atoms = of.shaped_atoms(4, of.decay_spectrum(4, 1.0), 5, rng, R=1.0)["atoms"]
    for n in (1, 3, 6):
        log_w, spectra = of.atom_sum_spectra(atoms, n)
        assert float(np.exp(logsumexp(log_w))) == pytest.approx(1.0, rel=1e-12)
        assert spectra.shape == (log_w.size, 4)


def test_atom_sum_spectra_matches_brute_force_ordered_enumeration():
    """Summing over the ``K^n`` ordered tuples gives the same answer, exactly.

    Matrix addition is commutative, so only the counts matter -- this is the
    claim the enumeration rests on, checked rather than asserted.
    """
    rng = np.random.default_rng(13)
    K, n, d = 4, 4, 5
    atoms = of.shaped_atoms(d, of.decay_spectrum(d, 1.0), K, rng, R=1.0)["atoms"]
    for eta in (0.3, 1.5):
        brute = float(logsumexp([
            logsumexp(eta * np.linalg.eigvalsh(sum(atoms[i] for i in t)))
            for t in itertools.product(range(K), repeat=n)
        ]) - n * np.log(K))
        assert of.exact_log_trace_mgf(atoms, eta, n) == pytest.approx(brute, rel=1e-12)


def test_exact_mgf_sits_below_the_partition_function():
    """The master bound ``E Tr e^{eta S_n} <= Z_n(eta)``, strictly for noncommuting atoms."""
    rng = np.random.default_rng(17)
    atoms = of.shaped_atoms(6, of.decay_spectrum(6, 1.0), 6, rng, R=1.0)["atoms"]
    log_w, spectra = of.atom_sum_spectra(atoms, 6)
    for eta in (0.1, 0.5, 2.0):
        lhs = of.log_trace_mgf_from_spectra(log_w, spectra, eta)
        rhs = of.partition_logZ(atoms, eta, 6)
        assert lhs < rhs
        assert of.exact_log_trace_mgf(atoms, eta, 6) == pytest.approx(lhs, rel=1e-14)


def test_exact_mgf_meets_the_partition_function_on_commuting_atoms():
    """Sharing an eigenbasis makes the master bound an equality -- the first entry's null."""
    rng = np.random.default_rng(19)
    atoms = of.commuting_atoms(6, of.decay_spectrum(6, 1.0), 6, rng)
    log_w, spectra = of.atom_sum_spectra(atoms, 5)
    for eta in (0.2, 1.0, 3.0):
        gap = of.partition_logZ(atoms, eta, 5) - of.log_trace_mgf_from_spectra(
            log_w, spectra, eta)
        assert abs(gap) < 1e-12


@pytest.mark.filterwarnings("ignore:.*encountered in matmul:RuntimeWarning")
def test_exact_mgf_agrees_with_the_monte_carlo_sampler():
    """The enumeration and ``sample_atom_sums`` describe the same law.

    The warning filter covers spurious float64 warnings the existing sampler's
    real-by-complex matmul emits on correct input; nothing here changes that
    function.
    """
    rng = np.random.default_rng(23)
    atoms = of.shaped_atoms(4, of.decay_spectrum(4, 1.0), 4, rng, R=1.0)["atoms"]
    n, eta = 3, 0.4
    draws = of.sample_atom_sums(atoms, n, 200_000, rng)
    mc = float(np.log(np.mean(np.exp(eta * np.linalg.eigvalsh(draws)).sum(axis=1))))
    assert of.exact_log_trace_mgf(atoms, eta, n) == pytest.approx(mc, rel=5e-3)


# --------------------------------------------------------------------------
# Script mode
# --------------------------------------------------------------------------

def _main() -> int:
    print(f"log route: {LOG_ROUTE}\n")
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = []
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except AssertionError as exc:
            failed.append(fn.__name__)
            print(f"  FAIL  {fn.__name__}: {str(exc).splitlines()[0][:120]}")
    print(f"\n{len(fns) - len(failed)}/{len(fns)} passed")
    if failed:
        print("failed: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
