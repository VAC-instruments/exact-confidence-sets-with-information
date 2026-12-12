"""Value tests for the phi-substituted operator e-value in ``operator_fiber``.

Each test states a closed form or an exact expectation and checks the
implementation against it, in the substrate's own terms.  Run under pytest for
a pass/fail gate, or as a script for an expected-versus-actual report:

    python -m pytest test_operator_fiber_phi.py -q
    python test_operator_fiber_phi.py

The wide domination sweep is the one expensive test and is marked ``slow``;
``python test_operator_fiber_phi.py --quick`` skips it.
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pytest

from conf_fiber import operator as of

# Reported at the top of every value-test report so a reader can see which
# arithmetic identity the shifted statistic is built on.
STABLE_FORM = "cosh x - 1 = 2 sinh^2(x/2), evaluated as |x| + 2 log(-expm1(-|x|)) - log 2"


# --------------------------------------------------------------------------
# Closed forms the tests check against
# --------------------------------------------------------------------------

def rademacher_cgf(lam: np.ndarray):
    """``eta -> log E e^{eta W}`` for ``W = sum_j eps_j sqrt(lambda_j) P_j``.

    Independent Rademacher signs on an orthonormal frame make the law
    symmetric and the cumulant generating operator diagonal with entries
    ``log cosh(eta sqrt(lambda_j))``, exactly.  The variance proxy is
    ``diag(lambda)`` with no fluctuation and the almost-sure bound is
    ``max_j sqrt(lambda_j)``.

    The entries go through `_log_cosh_stable`, not ``np.log(np.cosh(x))``.
    That is not fastidiousness: at ``x = 1e-7`` the naive form carries **2.1 %
    relative error**, because ``cosh(x) = 1 + 5e-15`` is only ~22 ulps above
    one and the leading digits are gone before the logarithm is taken.  Feeding
    that into `phi_partition_logZ` moves ``log(Z - d)`` by 0.021 nats and looks
    exactly like a bug in the shifted partition function -- which is how this
    helper's first version presented.  The small-argument regime is the one the
    substitution exists for, so the substrate is careful there and anything
    handing it a normalizer must be too.
    """
    root = np.sqrt(np.asarray(lam, dtype=float))

    def cgf(eta: float) -> np.ndarray:
        return np.diag(_log_cosh_stable(eta * root))

    return cgf


def rademacher_cgf_spectrum(lam: np.ndarray, eta: float) -> np.ndarray:
    """The spectrum of the same object, without forming the ``(d, d)`` matrix."""
    return np.log(np.cosh(eta * np.sqrt(np.asarray(lam, dtype=float))))


def _log_cosh_stable(x: np.ndarray) -> np.ndarray:
    """``log cosh x``, accurate at both ends and free of overflow.

    Two branches, because neither alone is enough.  The large-argument form
    ``u + log1p(e^{-2u}) - log 2`` never overflows but **cancels catastrophically
    as u -> 0**: it subtracts two numbers near ``log 2`` to produce a result of
    order ``u^2/2``, which at ``u = 1e-7`` leaves 0.08 % relative error.  The
    small-argument form ``log1p(2 sinh^2(u/2))`` is exact there -- ``np.sinh``
    carries full relative precision at small argument -- but ``sinh`` overflows
    above ``u ~ 710``.  Splitting at 20 gives both.

    The naive ``np.log(np.cosh(x))`` is worse than either and is the form that
    first appeared here; it fed a 2.1 % error into a normalizer and presented
    as a bug in `phi_partition_logZ`.
    """
    u = np.abs(np.asarray(x, dtype=float))
    small = np.log1p(2.0 * np.sinh(np.minimum(u, 20.0) / 2.0) ** 2)
    large = u + np.log1p(np.exp(-2.0 * u)) - np.log(2.0)
    return np.where(u < 20.0, small, large)


def _rademacher_logZ_pair(lam: np.ndarray, eta: float, n: int) -> tuple[float, float]:
    """``(log Z_n, log(Z_n - d))`` for the Rademacher law, spectrally."""
    spec = n * _log_cosh_stable(eta * np.sqrt(np.asarray(lam, dtype=float)))
    from scipy.special import logsumexp

    return float(logsumexp(spec)), of._log_trace_expm1(spec)


# --------------------------------------------------------------------------
# 1. The scalar primitives against their definitions
# --------------------------------------------------------------------------

def test_log_cosh_minus_one_matches_definition_in_the_safe_range():
    """Agreement with the direct form where the direct form is actually valid.

    The lower end is ``1e-2``, not ``1e-8``: ``cosh(x) - 1`` is ``x^2/2``, so it
    falls below float64's resolution of one at ``x ~ 2.1e-8`` and carries
    reduced precision well above that.  The next test is the other half of this
    one.
    """
    x = np.concatenate([np.logspace(-2, 2, 400), -np.logspace(-2, 2, 400)])
    got = of._log_cosh_minus_one(x)
    want = np.log(np.cosh(x) - 1.0)
    assert np.max(np.abs(got - want)) < 1e-10


def test_the_direct_form_collapses_where_this_one_does_not():
    """The direct form returns ``-inf`` below ``x ~ 2.1e-8``; this one is exact.

    ``np.cosh(1e-8) - 1.0`` is **exactly** ``0.0`` in float64 -- ``cosh`` is
    ``1 + 5e-17`` and the increment is below the spacing of one -- so the
    reference the previous test compares against is not merely imprecise there,
    it is ``-inf``.  This is the cancellation the substitution's whole point
    lives inside, since a direction carrying little noise is exactly where the
    shifted statistic is small.
    """
    x = np.array([1e-8, 1e-10, 1e-12])
    with np.errstate(divide="ignore"):
        direct = np.log(np.cosh(x) - 1.0)
    assert np.all(np.isneginf(direct))
    got = of._log_cosh_minus_one(x)
    assert np.all(np.isfinite(got))
    assert np.max(np.abs(got - np.log(x**2 / 2.0))) < 1e-12


def test_log_cosh_minus_one_is_exact_where_the_direct_form_cancels():
    # cosh x - 1 -> x^2/2; np.cosh(x) - 1 loses every digit below x ~ 1e-8.
    x = np.array([1e-10, 1e-12, 1e-150])
    got = of._log_cosh_minus_one(x)
    want = np.log(x**2 / 2.0)
    assert np.max(np.abs(got - want)) < 1e-12
    assert np.all(np.isfinite(got))


def test_log_cosh_minus_one_survives_where_the_direct_form_overflows():
    x = np.array([700.0, 5_000.0, 1e6])
    got = of._log_cosh_minus_one(x)
    assert np.all(np.isfinite(got))
    assert np.max(np.abs(got - (x - np.log(2.0)))) < 1e-9


def test_log_cosh_minus_one_is_minus_inf_at_zero():
    assert of._log_cosh_minus_one(0.0) == -np.inf


def test_log_trace_expm1_matches_the_direct_sum_in_the_safe_range():
    rng = np.random.default_rng(0)
    for _ in range(200):
        spec = rng.normal(size=rng.integers(1, 40)) * rng.uniform(0.1, 3.0)
        if np.sum(np.expm1(spec)) <= 0:
            continue
        assert abs(of._log_trace_expm1(spec) - np.log(np.sum(np.expm1(spec)))) < 1e-12


def test_log_trace_expm1_handles_negative_eigenvalues():
    spec = np.array([2.0, -0.5, -1.0, 0.0])
    assert abs(of._log_trace_expm1(spec) - np.log(np.sum(np.expm1(spec)))) < 1e-13


def test_log_trace_expm1_refuses_a_nonpositive_total():
    with pytest.raises(ValueError, match="not the cumulant generating operator"):
        of._log_trace_expm1(np.array([-1.0, -2.0]))
    with pytest.raises(ValueError, match="Tr e\\^A - d <= 0"):
        of._log_trace_expm1(np.array([1e-9, -5.0, -5.0]))


# --------------------------------------------------------------------------
# 2. E[Etilde_n] <= 1  -- the e-value property
# --------------------------------------------------------------------------

def _exact_mean_evalues(lam, eta, n, d):
    """Exact ``E[E_n]`` and ``E[Etilde_n]`` by enumerating all ``2^(n d)`` signs.

    The Rademacher law on a commuting frame makes ``S_n`` diagonal with
    entries ``sqrt(lambda_j) sum_t eps_{tj}``; the per-coordinate sums are
    independent Binomial-shifted, so the exact expectation factorizes and no
    enumeration over ``2^(n d)`` is needed -- only over the ``n + 1`` values
    each coordinate sum can take.
    """
    from scipy.stats import binom

    lam = np.asarray(lam, dtype=float)
    k = np.arange(n + 1)
    w = binom.pmf(k, n, 0.5)
    sums = (2 * k - n).astype(float)  # sum_t eps in {-n, ..., n}
    log_Z, log_Zphi = _rademacher_logZ_pair(lam, eta, n)

    # E Tr cosh(eta S_n) = sum_j E cosh(eta sqrt(lam_j) M) with M the coord sum.
    e_cosh = np.array(
        [float(np.sum(w * np.cosh(eta * np.sqrt(lj) * sums))) for lj in lam]
    )
    mean_plain = float(e_cosh.sum() / np.exp(log_Z))
    mean_phi = float((e_cosh - 1.0).sum() / np.exp(log_Zphi))
    return mean_plain, mean_phi


@pytest.mark.parametrize("d,beta,eta,n", [(4, 0.0, 0.3, 8), (6, 1.5, 0.7, 5), (3, 3.0, 1.2, 6)])
def test_phi_evalue_has_mean_at_most_one(d, beta, eta, n):
    lam = of.decay_spectrum(d, beta)
    mean_plain, mean_phi = _exact_mean_evalues(lam, eta, n, d)
    assert mean_phi <= 1.0 + 1e-12
    assert mean_plain <= 1.0 + 1e-12


def test_phi_evalue_mean_is_exactly_one_on_a_gaussian_law():
    """Both statistics have mean exactly one where the master bound is tight.

    For a commuting Gaussian law ``E e^{eta W} = e^{A_1}`` exactly, so
    ``E Tr e^{eta S_n} = Tr e^{A_n}`` with no slack, and the shifted ratio
    inherits it: subtracting ``d`` from a numerator and its own expectation
    leaves the ratio at one.
    """
    rng = np.random.default_rng(11)
    d, n, eta = 5, 4, 0.6
    lam = of.decay_spectrum(d, 1.0)
    # Gaussian S_n is diagonal with entries sqrt(n lam_j) g_j.
    draws = rng.standard_normal((400_000, d)) * np.sqrt(n * lam)
    spec_A = n * 0.5 * eta**2 * lam  # log E e^{eta W} = eta^2 lam / 2
    from scipy.special import logsumexp

    log_Z = float(logsumexp(spec_A))
    log_Zphi = of._log_trace_expm1(spec_A)
    num_plain = np.cosh(eta * draws).sum(axis=1)
    mean_plain = float(num_plain.mean() / np.exp(log_Z))
    mean_phi = float((num_plain - d).mean() / np.exp(log_Zphi))
    # 4e5 draws; the Monte-Carlo standard error is the tolerance here.
    assert abs(mean_plain - 1.0) < 0.01
    assert abs(mean_phi - 1.0) < 0.01


# --------------------------------------------------------------------------
# 3. Strict containment against the plain fiber at matched alpha
# --------------------------------------------------------------------------

@pytest.mark.parametrize("d", [2, 5, 50, 1000])
@pytest.mark.parametrize("beta", [0.0, 1.0, 3.0])
@pytest.mark.parametrize("alpha", [0.5, 0.05, 0.001])
def test_phi_sublevel_set_is_a_strict_subset(d, beta, alpha):
    lam = of.decay_spectrum(d, beta)
    n, eta = 32, 0.4
    log_Z, log_Zphi = _rademacher_logZ_pair(lam, eta, n)
    c = of.phi_containment(d, alpha, log_Z, log_Zphi)
    assert c.proved
    assert c.gap_nats > 0.0
    # The gap on the raw statistic is exactly d(1/alpha - 1), by construction.
    raw = np.exp(c.plain_level) - np.exp(c.phi_level)
    assert abs(raw - d * (1.0 / alpha - 1.0)) < 1e-6 * max(1.0, abs(raw))
    # and the phi radius is at or below the plain radius, in the same cell.
    thr = of.fiber_threshold_markov(alpha)
    r_plain = of.fiber_radius_from_spectrum(np.array([1.0] + [0.0] * (d - 1)), n, eta, thr, log_Z)
    r_phi = of.phi_worst_direction_radius(d, n, eta, thr, log_Zphi)
    assert r_phi <= r_plain + 1e-12


def test_containment_refuses_the_asymmetric_case_by_default():
    with pytest.raises(ValueError, match="symmetric laws only"):
        of.phi_containment(10, 0.05, 3.0, 2.0, log_Z_neg=3.5, log_Zphi_neg=2.4)


def test_containment_flags_rather_than_fabricates_when_not_strict():
    c = of.phi_containment(
        10, 0.05, 3.0, 2.0, log_Z_neg=3.5, log_Zphi_neg=2.4, strict=False
    )
    assert not c.proved
    assert np.isnan(c.plain_level) and np.isnan(c.phi_level) and np.isnan(c.gap_nats)
    assert "asymmetric" in c.scope


def test_phi_evalue_itself_accepts_an_asymmetric_law():
    """The e-value property is unaffected by asymmetry; only containment is scoped."""
    S = np.diag([1.0, -0.5, 0.2])
    v = of.phi_trace_evalue(S, 0.4, 2.0, 2.4)
    assert np.isfinite(v)


# --------------------------------------------------------------------------
# 3b. WHERE THE SUBSTITUTION BITES, AND WHERE IT PROVABLY DOES NOT
#
# The improvement is a statement about a FIXED level.  At a level read off the
# statistic's own realized law it vanishes identically, and that is not an
# approximation -- on a symmetric law the two statistics are related by a
# strictly increasing affine map, quantiles commute with monotone maps, and the
# two sublevel sets are the SAME SET.  Any measurement taken at the
# exhausted-budget threshold on a symmetric law is therefore phi-invariant
# exactly, and any measurement taken at the Markov threshold carries the full
# effect.  This is the control a driver should run before reporting either.
# --------------------------------------------------------------------------

def _symmetric_draws(d, beta, n, eta, n_mc, seed):
    lam = of.decay_spectrum(d, beta)
    spec_A = n * _log_cosh_stable(eta * np.sqrt(lam))
    from scipy.special import logsumexp

    log_Z, log_Zphi = float(logsumexp(spec_A)), of._log_trace_expm1(spec_A)
    rng = np.random.default_rng(seed)
    S = (rng.integers(0, 2, size=(n_mc, n, d)) * 2 - 1).sum(axis=1) * np.sqrt(lam)
    plain = np.array([of.sym_trace_evalue_from_spectrum(s, eta, log_Z, log_Z) for s in S])
    phi = np.array([of.phi_trace_evalue_from_spectrum(s, eta, log_Zphi, log_Zphi) for s in S])
    return plain, phi, log_Z, log_Zphi


@pytest.mark.slow
@pytest.mark.parametrize(
    "d,beta,n,eta,alpha", [(3, 0.0, 16, 0.5, 0.05), (5, 2.0, 32, 0.9, 0.05), (5, 2.0, 32, 0.9, 0.2)]
)
def test_exhausted_threshold_set_is_identical_under_phi_on_a_symmetric_law(d, beta, n, eta, alpha):
    plain, phi, _, _ = _symmetric_draws(d, beta, n, eta, 20_000, seed=3)
    t_plain = of.fiber_threshold_exhausted(plain, alpha).threshold
    t_phi = of.fiber_threshold_exhausted(phi, alpha).threshold
    # Identical membership, up to ties at the quantile on a discrete atom law.
    disagree = int(np.sum((plain < t_plain) != (phi < t_phi)))
    assert disagree <= 1, disagree


def test_phi_is_a_strictly_increasing_affine_map_of_the_plain_statistic():
    """``Etilde = (Z E - d)/(Z - d)`` exactly, on a symmetric law."""
    plain, phi, log_Z, log_Zphi = _symmetric_draws(5, 1.0, 16, 0.6, 2_000, seed=5)
    want = (np.exp(plain + log_Z) - 5.0) / np.exp(log_Zphi)
    assert np.max(np.abs(np.exp(phi) - want) / want) < 1e-9


@pytest.mark.slow
def test_the_containment_holds_above_one_and_reverses_below_it():
    """``Etilde >= E`` exactly when ``E >= 1``, which is where the level sits.

    From ``Etilde - E = d(E - 1)/(Z - d)``: the phi statistic is the larger one
    on ``{E >= 1}`` and the smaller one on ``{E < 1}``.  So the phi sublevel set
    is contained in the plain one at every level **above** ``log 1 = 0``, and
    the inclusion **reverses** below it.  Every threshold this construction
    uses is above it -- ``log(1/alpha) > 0`` for ``alpha < 1`` -- so the
    containment is never in doubt in practice, but the statement is about the
    level, not about the statistic, and it is worth having that on record.
    """
    plain, phi, _, _ = _symmetric_draws(8, 1.0, 8, 0.3, 20_000, seed=3)
    assert np.all(phi[plain >= 0.0] >= plain[plain >= 0.0] - 1e-12)
    assert np.all(phi[plain < 0.0] <= plain[plain < 0.0] + 1e-12)

    # Above one: nested and strictly smaller, at a level the draws resolve.
    for q in (0.9, 0.99):
        lvl = float(np.quantile(plain, q))
        assert lvl > 0.0
        assert not np.any((phi < lvl) & ~(plain < lvl))
        assert int(np.sum(phi < lvl)) < int(np.sum(plain < lvl))

    # And at the Markov threshold, nesting holds in every cell -- including one
    # where the noise is large enough that no draw of 20000 lands in the gap.
    thr = of.fiber_threshold_markov(0.05)
    for d, beta, n, eta in [(5, 2.0, 32, 0.9), (8, 1.0, 4, 0.05)]:
        p, f, _, _ = _symmetric_draws(d, beta, n, eta, 20_000, seed=3)
        assert not np.any((f < thr) & ~(p < thr))


# --------------------------------------------------------------------------
# 4. The floor formula
# --------------------------------------------------------------------------

@pytest.mark.parametrize("d", [10, 100, 1000, 100000])
@pytest.mark.parametrize("a", [0.25, 1.0, 3.0, 8.0])
def test_phi_surcharge_is_log1m_exp_minus_a_independently_of_d(d, a):
    spec = np.concatenate([[a], np.zeros(d - 1)])
    got = of.gamma_dim_phi_from_spectrum(spec)
    want = float(np.log1p(-np.exp(-a)))
    assert abs(got - want) < 1e-12
    # and the plain surcharge is the manuscript's closed form, which grows in d.
    plain = of.gamma_dim_from_spectrum(spec)
    assert abs(plain - float(np.log1p((d - 1) * np.exp(-a)))) < 1e-12


def test_phi_surcharge_matches_the_dense_operator_route():
    d, a = 12, 1.0
    A = np.diag(np.concatenate([[a], np.zeros(d - 1)])).astype(complex)
    assert abs(of.gamma_dim_phi(A) - of.gamma_dim_phi_from_spectrum(np.linalg.eigvalsh(A))) < 1e-15


def test_phi_surcharge_is_unbounded_below_in_the_zero_noise_limit():
    vals = [of.gamma_dim_phi_from_spectrum(np.concatenate([[a], np.zeros(999)]))
            for a in [1e-2, 1e-4, 1e-6]]
    assert vals[0] > vals[1] > vals[2]
    assert vals[-1] < -13.0


# --------------------------------------------------------------------------
# 5. Convexity, and the rank-one worst direction
# --------------------------------------------------------------------------

@pytest.mark.parametrize("d", [2, 3, 5, 8])
def test_phi_statistic_is_convex_along_hermitian_segments(d):
    rng = np.random.default_rng(1234 + d)
    log_Zphi = 2.0
    eta, viol = 0.7, 0
    for _ in range(1000):
        A = of._gue(d, rng, 1)[0] * 2.0
        B = of._gue(d, rng, 1)[0] * 2.0
        t = rng.uniform(0.05, 0.95)
        mid = t * A + (1 - t) * B
        def f(M):
            return np.exp(of.phi_trace_evalue(M, eta, log_Zphi, check=False))
        if f(mid) > t * f(A) + (1 - t) * f(B) + 1e-9:
            viol += 1
    assert viol == 0


@pytest.mark.slow
@pytest.mark.parametrize("d", [3, 5, 10])
def test_rank_one_is_the_worst_direction(d):
    """At unit operator norm, no spectrum reaches further than a rank-one projector."""
    rng = np.random.default_rng(7 + d)
    n, eta, thr, log_Zphi = 16, 0.5, 3.0, 2.0
    r_rank_one = of.phi_worst_direction_radius(d, n, eta, thr, log_Zphi)
    viol = 0
    for _ in range(2000):
        w = rng.uniform(-1, 1, size=d)
        w /= np.abs(w).max()  # unit operator norm
        r = of.phi_fiber_radius_from_spectrum(w, n, eta, thr, log_Zphi)
        if r > r_rank_one + 1e-12:
            viol += 1
    assert viol == 0


# --------------------------------------------------------------------------
# 6. Consistency of the new entry points with the existing ones
# --------------------------------------------------------------------------

@pytest.mark.parametrize("d", [3, 10, 200])
def test_plain_spectral_radius_is_bit_identical_to_the_dense_route(d):
    lam = of.decay_spectrum(d, 1.0)
    n, eta, alpha = 16, 0.5, 0.05
    log_Z, _ = _rademacher_logZ_pair(lam, eta, n)
    thr = of.fiber_threshold_markov(alpha)
    dense = of.worst_direction_radius(d, n, eta, thr, log_Z)
    spectral = of.fiber_radius_from_spectrum(
        np.array([1.0] + [0.0] * (d - 1)), n, eta, thr, log_Z
    )
    assert dense == spectral


@pytest.mark.parametrize("d", [4, 25])
def test_phi_zero_eigenvalues_contribute_nothing(d):
    """Passing only the nonzero eigenvalues gives an identical answer."""
    n, eta, thr, log_Zphi = 16, 0.5, 3.0, 2.0
    full = of.phi_fiber_radius_from_spectrum(
        np.array([1.0] + [0.0] * (d - 1)), n, eta, thr, log_Zphi
    )
    trimmed = of.phi_fiber_radius_from_spectrum(np.array([1.0]), n, eta, thr, log_Zphi)
    assert full == trimmed == of.phi_worst_direction_radius(d, n, eta, thr, log_Zphi)


def test_phi_partition_agrees_with_the_plain_one_where_both_are_safe():
    lam = of.decay_spectrum(8, 1.0)
    cgf = rademacher_cgf(lam)
    lz = of.partition_logZ(cgf, 0.9, 20)
    lzp = of.phi_partition_logZ(cgf, 0.9, 20)
    assert abs(np.exp(lzp) - (np.exp(lz) - 8)) < 1e-8 * np.exp(lzp)


def test_phi_partition_is_accurate_where_the_naive_difference_cancels():
    """Small noise: Z_n - d is ~1e-12 of Z_n and the naive difference is noise."""
    lam = of.decay_spectrum(1000, 0.0, scale=1e-8)
    cgf = rademacher_cgf(lam)
    lz = of.partition_logZ(cgf, 1e-3, 1)
    lzp = of.phi_partition_logZ(cgf, 1e-3, 1)
    # closed form: log cosh(eta sqrt(lam)) ~ eta^2 lam / 2 per coordinate
    want = float(np.log(1000 * (1e-3) ** 2 * 1e-8 / 2.0))
    assert abs(lzp - want) < 1e-6
    naive = np.exp(lz) - 1000.0
    assert naive <= 0.0 or abs(np.log(naive) - want) > 1e-3  # the naive route fails


def test_phi_markov_threshold_equals_the_plain_one():
    for a in (0.5, 0.1, 0.01):
        assert of.phi_fiber_threshold_markov(a) == of.fiber_threshold_markov(a)


def test_domination_chain_holds():
    """Tr e^A - d <= Tr e^{psi V} - d <= intdim(V) (e^{psi ||V||} - 1)."""
    bad = []
    for d, beta, eta in itertools.product([10, 100, 1000], [0.0, 2.0, 4.0], [0.05, 0.3, 1.0]):
        lam = of.decay_spectrum(d, beta)
        n = 32
        # log cosh(eta sqrt(lam)) <= eta^2 lam / 2 gives psi(eta) = eta^2/2.
        A_spec = n * _log_cosh_stable(eta * np.sqrt(lam))
        V_spec = n * lam
        ch = of.phi_domination_chain(A_spec, V_spec, eta**2 / 2.0)
        if ch["gap_majorization"] < -1e-12 or ch["gap_relaxation"] < -1e-12:
            bad.append((d, beta, eta, ch))
    assert not bad, bad[:3]


# --------------------------------------------------------------------------
# 7. The wide domination sweep against the intrinsic-dimension oracle
# --------------------------------------------------------------------------

SWEEP_D = [10, 100, 1_000, 10_000, 100_000]
SWEEP_BETA = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0]
SWEEP_SCALE = [0.05, 0.1, 0.5, 1.0, 2.0, 4.0]


def domination_sweep(n: int = 64, alpha: float = 0.05, etas: np.ndarray | None = None):
    """Worst-direction radii of both fibers against the oracle, over the grid.

    Substrate is the Rademacher operator law, which is bounded (so the oracle
    intrinsic-dimension corollary applies verbatim) and has an exact
    closed-form cumulant generating operator (so the fiber's normalizer carries
    no Monte-Carlo error).  Both fibers are optimized over the same tilt grid.
    """
    if etas is None:
        etas = np.exp(np.linspace(np.log(1e-3), np.log(30.0), 90))
    thr = of.fiber_threshold_markov(alpha)
    rows = []
    for d, beta, scale in itertools.product(SWEEP_D, SWEEP_BETA, SWEEP_SCALE):
        lam = of.decay_spectrum(d, beta, scale=scale)
        R = float(np.sqrt(lam.max()))
        mtr = of.radius_mtr_oracle(
            d, n, None, R, alpha, trace_V=float(lam.sum()), norm_V=float(lam.max())
        ).radius
        best_plain, best_phi = np.inf, np.inf
        for eta in etas:
            spec = n * _log_cosh_stable(eta * np.sqrt(lam))
            from scipy.special import logsumexp

            log_Z = float(logsumexp(spec))
            log_Zphi = of._log_trace_expm1(spec)
            rp = of.fiber_radius_from_spectrum(
                np.concatenate([[1.0], np.zeros(d - 1)]), n, eta, thr, log_Z
            )
            rf = of.phi_worst_direction_radius(d, n, eta, thr, log_Zphi)
            if np.isfinite(rp):
                best_plain = min(best_plain, rp)
            if np.isfinite(rf):
                best_phi = min(best_phi, rf)
        rows.append(
            {
                "d": d, "beta": beta, "scale": scale,
                "intdim": float(lam.sum() / lam.max()),
                "plain": best_plain, "phi": best_phi, "mtr": mtr,
                "plain_over_mtr": best_plain / mtr,
                "phi_over_mtr": best_phi / mtr,
                "phi_over_plain": best_phi / best_plain,
            }
        )
    return rows


@pytest.mark.slow
def test_wide_domination_sweep():
    rows = domination_sweep()
    assert len(rows) == 180
    phi_wider = [r for r in rows if r["phi_over_mtr"] > 1.0]
    assert not phi_wider, phi_wider[:3]
    assert all(r["phi_over_plain"] <= 1.0 + 1e-12 for r in rows)


# --------------------------------------------------------------------------
# Script mode: expected versus actual
# --------------------------------------------------------------------------

def _report() -> int:
    quick = "--quick" in sys.argv
    print(f"phi value tests -- stable form used: {STABLE_FORM}\n")
    fails = 0

    def check(name, got, want, tol=None, fmt="{:.6f}"):
        nonlocal fails
        if tol is None:
            ok = got == want
            detail = f"expected {want!r}  actual {got!r}"
        else:
            ok = abs(got - want) <= tol
            detail = f"expected {fmt.format(want)}  actual {fmt.format(got)}  |d|={abs(got-want):.2e} tol={tol:.1e}"
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        fails += 0 if ok else 1

    print("V1  E[Etilde_n] <= 1 (exact, Rademacher)")
    for d, beta, eta, n in [(4, 0.0, 0.3, 8), (6, 1.5, 0.7, 5), (3, 3.0, 1.2, 6)]:
        mp, mf = _exact_mean_evalues(of.decay_spectrum(d, beta), eta, n, d)
        print(f"       d={d:>4} beta={beta:<4} eta={eta:<4} n={n}: "
              f"E[E_n]={mp:.9f}  E[Etilde_n]={mf:.9f}   both <= 1: "
              f"{'yes' if max(mp, mf) <= 1 + 1e-12 else 'NO'}")
        fails += 0 if max(mp, mf) <= 1 + 1e-12 else 1

    print("\nV2  strict containment at matched alpha (symmetric law)")
    for d, beta, alpha in [(10, 0.0, 0.05), (1000, 1.0, 0.05), (1000, 3.0, 0.001)]:
        lam = of.decay_spectrum(d, beta)
        log_Z, log_Zphi = _rademacher_logZ_pair(lam, 0.4, 32)
        c = of.phi_containment(d, alpha, log_Z, log_Zphi)
        raw = float(np.exp(c.plain_level) - np.exp(c.phi_level))
        check(f"     d={d} beta={beta} alpha={alpha}: raw level gap = d(1/a-1)",
              raw, d * (1 / alpha - 1), tol=1e-6 * d * (1 / alpha - 1), fmt="{:.4f}")

    print("\nV3  the floor formula  Gamma_dim^phi = log(1 - e^{-a})")
    for d, a in [(10, 1.0), (100, 1.0), (1000, 1.0), (1000, 3.0)]:
        spec = np.concatenate([[a], np.zeros(d - 1)])
        g_phi = of.gamma_dim_phi_from_spectrum(spec)
        g_plain = of.gamma_dim_from_spectrum(spec)
        check(f"     d={d:>5} a={a}: Gamma_dim^phi", g_phi, float(np.log1p(-np.exp(-a))), tol=1e-12, fmt="{:.5f}")
        print(f"              Gamma_dim={g_plain:.5f}  nats removed={g_plain - g_phi:.3f}")

    print("\nV4  convexity of Etilde_n along Hermitian segments")
    rng = np.random.default_rng(1234)
    viol = 0
    for d in (2, 3, 5, 8):
        for _ in range(1000):
            A, B = of._gue(d, rng, 1)[0] * 2.0, of._gue(d, rng, 1)[0] * 2.0
            t = rng.uniform(0.05, 0.95)
            def f(M):
                return np.exp(of.phi_trace_evalue(M, 0.7, 2.0, check=False))
            if f(t * A + (1 - t) * B) > t * f(A) + (1 - t) * f(B) + 1e-9:
                viol += 1
    check("     violations in 4000 segments", viol, 0)

    print("\nV5  rank-one is the worst direction")
    rng = np.random.default_rng(7)
    viol = 0
    for d in (3, 5, 10, 20):
        r1 = of.phi_worst_direction_radius(d, 16, 0.5, 3.0, 2.0)
        for _ in range(5000):
            w = rng.uniform(-1, 1, size=d)
            w /= np.abs(w).max()
            if of.phi_fiber_radius_from_spectrum(w, 16, 0.5, 3.0, 2.0) > r1 + 1e-12:
                viol += 1
    check("     unit-norm spectra beating rank-one in 20000 draws", viol, 0)

    if quick:
        print("\nV6  wide domination sweep: SKIPPED (--quick)")
    else:
        print("\nV6  wide domination sweep, 180 cells, against radius_mtr_oracle")
        rows = domination_sweep()
        pw = [r for r in rows if r["plain_over_mtr"] > 1.0]
        fw = [r for r in rows if r["phi_over_mtr"] > 1.0]
        print(f"       plain wider than MT-R in {len(pw)}/180 cells; "
              f"worst ratio {max(r['plain_over_mtr'] for r in rows):.4f}")
        print(f"       phi   wider than MT-R in {len(fw)}/180 cells; "
              f"worst ratio {max(r['phi_over_mtr'] for r in rows):.4f}")
        worst = max(rows, key=lambda r: r["plain_over_mtr"])
        print(f"       worst plain cell: d={worst['d']} beta={worst['beta']} "
              f"scale={worst['scale']} ratio={worst['plain_over_mtr']:.4f}")
        check("     phi cells wider than MT-R", len(fw), 0)
        check("     phi never wider than plain",
              sum(1 for r in rows if r["phi_over_plain"] > 1 + 1e-12), 0)

    print(f"\n{'ALL PASS' if fails == 0 else str(fails) + ' FAILURE(S)'}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(_report())
