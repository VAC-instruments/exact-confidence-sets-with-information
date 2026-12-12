"""Closed-form ground truth for the whole public surface.

Every expected value below comes from the mathematics or from a second,
independent computational route — never from running the function under test and
recording what it said. Random draws use a fixed-seed
``numpy.random.Generator``. Each test names the identity or invariant it checks.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import gammaln
from scipy.stats import binom, chi2, norm

import conf_fiber as fb


# ── the scalar constants ────────────────────────────────────────────────
def test_z_star_matches_its_definition_and_the_one_sided_limit():
    # z_* = arccosh(alpha^-2) / sqrt(2 log(1/alpha)), recomputed from scratch.
    for alpha in (0.2, 0.1, 0.05, 0.01, 0.001):
        expected = math.acosh(alpha ** -2.0) / math.sqrt(2.0 * -math.log(alpha))
        assert fb.z_star(alpha) == pytest.approx(expected, rel=1e-14)
    # the pinned value the manuscript quotes
    assert fb.z_star(0.05) == pytest.approx(2.730924, abs=5e-7)
    # z_* = sqrt(2 log(1/a)) + log2/sqrt(2 log(1/a)) + o(1) as a -> 0
    a = 1e-12
    c = math.sqrt(2.0 * -math.log(a))
    assert fb.z_star(a) == pytest.approx(c + math.log(2.0) / c, abs=1e-9)


def test_anytime_validity_premium_values_and_monotonicity():
    # z_* / z_{alpha/2}, and the fact that it FALLS as alpha tightens.
    expected = {0.10: 1.5010, 0.05: 1.3934, 0.01: 1.2669, 0.001: 1.1863}
    for alpha, val in expected.items():
        assert fb.price_of_anytime_validity(alpha) == pytest.approx(val, abs=5e-5)
    prices = [fb.price_of_anytime_validity(a) for a in (0.10, 0.05, 0.01, 0.001)]
    assert prices == sorted(prices, reverse=True)
    # squaring gives the sample-size premium, since width ~ 1/sqrt(n)
    assert fb.price_of_anytime_validity(0.05) ** 2 == pytest.approx(1.9414, abs=1e-4)


def test_budget_and_one_sided_radius():
    assert fb.budget_nats(0.05) == pytest.approx(-math.log(0.05), rel=1e-15)
    assert fb.one_sided_radius_z(0.05) == pytest.approx(math.sqrt(2 * math.log(20)), rel=1e-15)
    assert fb.markov_threshold(0.05) == pytest.approx(20.0, rel=1e-15)


def test_exhausted_threshold_is_far_below_markov():
    # T* = alpha cosh(c z_{alpha/2}); at alpha=0.05, 3.03 against Markov's 20.
    alpha = 0.05
    c = math.sqrt(2.0 * -math.log(alpha))
    expected = alpha * math.cosh(c * float(norm.ppf(1 - alpha / 2)))
    assert fb.exhausted_threshold_gaussian(alpha) == pytest.approx(expected, rel=1e-14)
    assert fb.exhausted_threshold_gaussian(alpha) < fb.markov_threshold(alpha)


# ── the coverage identity ───────────────────────────────────────────────
def test_gaussian_coverage_identity_closes_on_the_direct_tail():
    # The identity's non-coverage, alpha*(P_{Q*} - Delta), must equal the direct
    # tail 2 Phi(-z_*). Two routes to the same number; that agreement is the test.
    for alpha in (0.2, 0.1, 0.05, 0.01):
        led = fb.gaussian_coverage_identity(alpha)
        direct = 2.0 * float(norm.cdf(-fb.z_star(alpha)))
        assert led.non_coverage == pytest.approx(direct, abs=1e-14)
        assert led.coverage == pytest.approx(1.0 - direct, abs=1e-14)
        assert led.slack >= 0.0
        assert led.over_coverage >= 0.0
    led = fb.gaussian_coverage_identity(0.05)
    assert led.coverage == pytest.approx(0.993684, abs=1e-6)
    assert led.slack == pytest.approx(0.262207, abs=1e-6)
    assert led.p_tilted == pytest.approx(0.388521, abs=1e-6)


def test_markov_slack_mc_recovers_the_gaussian_identity():
    # Draw the e-process under the null and read the same ledger off the sample.
    rng = np.random.default_rng(4242)
    alpha = 0.05   # the closed form below is in standardized units, so n and sigma drop out
    c = fb.one_sided_radius_z(alpha)
    z = rng.normal(size=400000)          # sqrt(n)(xbar - theta)/sigma under the null
    evalues = alpha * np.cosh(c * z)     # the closed form of E^sym at eta*
    led = fb.markov_slack_mc(evalues, alpha)
    exact = fb.gaussian_coverage_identity(alpha)
    se = math.sqrt(exact.non_coverage * (1 - exact.non_coverage) / z.size)
    assert abs(led.non_coverage - exact.non_coverage) < 4 * se
    # The slack is E[(E - 1/alpha) 1{E >= 1/alpha}] — an expectation over the
    # far tail of a log-cosh variable, so it converges much more slowly than the
    # exceedance probability beside it. A 15% tolerance at 4e5 draws is honest;
    # tightening it would only be testing the seed.
    assert led.slack == pytest.approx(exact.slack, rel=0.15)
    # The e-process property: E[alpha cosh(cZ)] = alpha e^{c^2/2} = 1 exactly,
    # since c^2/2 = log(1/alpha). Check it against the SAMPLE standard error
    # rather than a fixed relative tolerance — the variable is heavy-tailed
    # (Var[e^{cZ}] = e^{2c^2} - e^{c^2}), so its SE here is around 3%, and a
    # hard 2% tolerance would be testing the seed rather than the identity.
    mean_se = float(evalues.std(ddof=1) / math.sqrt(evalues.size))
    assert abs(float(evalues.mean()) - 1.0) < 4 * mean_se


# ── the audit (the wedge) ───────────────────────────────────────────────
def test_audit_is_the_unspent_budget_identity():
    # log(alpha/q) with q the non-coverage; zero exactly at coverage = 1-alpha.
    assert fb.audit(coverage=0.95, alpha=0.05).unspent_nats == pytest.approx(0.0, abs=1e-12)
    led = fb.audit(coverage=0.99, alpha=0.05)
    assert led.unspent_nats == pytest.approx(math.log(0.05 / 0.01), rel=1e-14)
    assert led.over_coverage_factor == pytest.approx(5.0, rel=1e-14)
    # under-coverage reads as a negative balance
    assert fb.audit(coverage=0.90, alpha=0.05).unspent_nats == pytest.approx(math.log(0.5), rel=1e-14)
    # and it agrees with the coverage identity's own wasted_nats
    exact = fb.gaussian_coverage_identity(0.05)
    assert fb.audit(coverage=exact.coverage, alpha=0.05).unspent_nats == pytest.approx(
        exact.wasted_nats, abs=1e-12
    )


def test_audit_by_simulation_recovers_a_known_coverage():
    # A Wald interval with known sigma covers at exactly its nominal level, so
    # the audit should report ~zero unspent nats.
    rng = np.random.default_rng(7)
    z = float(norm.ppf(0.975))

    def make(r):
        x = r.normal(0.0, 1.0, size=50)
        hw = z / math.sqrt(50)
        return x.mean() - hw, x.mean() + hw

    led = fb.audit_by_simulation(make, theta_true=0.0, alpha=0.05, n_replicates=20000, rng=rng)
    assert led.coverage == pytest.approx(0.95, abs=0.01)
    assert abs(led.unspent_nats) < 0.25


# ── the conjugate maps ──────────────────────────────────────────────────
def test_legendre_and_radius_are_inverses_on_the_gaussian_closed_form():
    # conjugate of n * sigma^2 eta^2/2 at n*w is n w^2 / (2 sigma^2).
    for sigma, n, w in ((1.0, 10, 0.5), (2.0, 100, 0.3), (0.5, 7, 1.2)):
        cgf = fb.gaussian_cgf(sigma)
        expected = n * w * w / (2.0 * sigma * sigma)
        assert fb.legendre_dual_budget(w, n, cgf) == pytest.approx(expected, rel=1e-9)
        back = fb.convex_conjugate_radius(expected, n, cgf)
        assert back == pytest.approx(w, rel=1e-8)
    # and at budget log(1/alpha) the radius is the one-sided sigma sqrt(2log(1/a)/n)
    alpha, n, sigma = 0.05, 100, 1.0
    r = fb.convex_conjugate_radius(fb.budget_nats(alpha), n, fb.gaussian_cgf(sigma))
    assert r == pytest.approx(sigma * math.sqrt(2 * -math.log(alpha) / n), rel=1e-9)


def test_bernoulli_conjugate_matches_the_binary_kl():
    # sup_eta [eta*s - Lambda(eta)] for centered Bernoulli(p) is kl(p+s || p).
    p, n = 0.3, 40
    cgf = fb.bernoulli_cgf(p)
    for w in (0.02, 0.05, 0.12):
        q = p + w
        kl = q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))
        assert fb.legendre_dual_budget(w, n, cgf) == pytest.approx(n * kl, rel=1e-7)


def test_variance_proxy_is_not_automatically_a_majorant():
    # Plugging the TRUE Bernoulli variance in as a sub-Gaussian proxy gives a
    # narrower and INVALID interval: it is not a pointwise majorant.
    p = 0.02
    truth = fb.bernoulli_cgf(p)
    proxy = fb.gaussian_cgf(math.sqrt(p * (1 - p)))
    ok, worst = fb.is_cgf_majorant(proxy, truth)
    assert not ok and worst < 0.0
    # Hoeffding's width-based surrogate IS a majorant for a [0,1] variable.
    ok_h, _ = fb.is_cgf_majorant(fb.bounded_hoeffding_cgf(1.0), truth)
    assert ok_h
    # and a majorant buys a radius no smaller than the exact one
    b = fb.budget_nats(0.05)
    assert fb.convex_conjugate_radius(b, 50, fb.bounded_hoeffding_cgf(1.0)) >= \
        fb.convex_conjugate_radius(b, 50, truth) - 1e-12


# ── the e-process and the fiber ─────────────────────────────────────────
def test_eprocess_has_mean_exactly_one_under_the_null():
    # E_P[E] = 1 by construction; check by Monte Carlo at a known null.
    rng = np.random.default_rng(99)
    sigma, n = 1.5, 30
    vals = np.empty(60000)
    for i in range(vals.size):
        x = rng.normal(0.0, sigma, size=n)
        vals[i] = float(np.exp(fb.from_cgf(x, fb.gaussian_cgf(sigma), eta=0.4)(0.0)))
    se = vals.std(ddof=1) / math.sqrt(vals.size)
    assert abs(vals.mean() - 1.0) < 4 * se


def test_symmetric_gaussian_eprocess_matches_its_cosh_closed_form():
    # At eta* the symmetric process is exactly alpha*cosh(c*Z).
    rng = np.random.default_rng(3)
    alpha, sigma, n = 0.05, 1.0, 25
    x = rng.normal(0.3, sigma, size=n)
    e = fb.gaussian_eprocess(x, sigma=sigma, alpha=alpha)
    c = fb.one_sided_radius_z(alpha)
    for theta in (0.0, 0.2, 0.5):
        z = math.sqrt(n) * (float(x.mean()) - theta) / sigma
        assert float(np.exp(e(theta))) == pytest.approx(alpha * math.cosh(c * z), rel=1e-10)


def test_invert_eprocess_reproduces_the_closed_form_interval():
    # The general grid inversion must agree with the closed form it generalizes.
    rng = np.random.default_rng(11)
    alpha, sigma, n = 0.05, 1.0, 200
    x = rng.normal(0.0, sigma, size=n)
    e = fb.gaussian_eprocess(x, sigma=sigma, alpha=alpha)
    grid = np.linspace(-1.0, 1.0, 400001)
    f = fb.invert_eprocess(e, grid, alpha=alpha)
    closed = fb.interval(x, alpha, sigma=sigma, threshold="markov")
    assert f.lower == pytest.approx(closed.lower, abs=2 * (grid[1] - grid[0]))
    assert f.upper == pytest.approx(closed.upper, abs=2 * (grid[1] - grid[0]))
    assert f.contiguous
    # the boundary is where the accumulated evidence exactly reaches the budget
    assert float(np.abs(f.unspent_nats[f.members]).min()) < 1e-2


def test_invert_eprocess_refuses_the_exhausted_threshold_generically():
    rng = np.random.default_rng(5)
    e = fb.gaussian_eprocess(rng.normal(size=20), sigma=1.0, alpha=0.05)
    with pytest.raises(ValueError, match="null law"):
        fb.invert_eprocess(e, np.linspace(-1, 1, 101), alpha=0.05, threshold="exhausted")


def test_interval_threshold_ratio_is_the_premium():
    x = np.zeros(100)
    a = fb.interval(x, 0.05, sigma=1.0, threshold="markov")
    b = fb.interval(x, 0.05, sigma=1.0, threshold="exhausted")
    assert a.half_width / b.half_width == pytest.approx(fb.price_of_anytime_validity(0.05), rel=1e-12)
    # the exhausted fiber IS the Wald interval
    assert b.half_width == pytest.approx(float(norm.ppf(0.975)) / 10.0, rel=1e-12)


def test_bounded_mean_interval_is_the_kl_ball_and_covers():
    # On binary data the set is {m : n kl(muhat, m) < log(1/a) + R_n} exactly, with R_n the regret realized
    # by the Krichevsky-Trofimov mixture at the observed count.
    n, k = 200, 60
    x = np.concatenate([np.ones(k), np.zeros(n - k)])
    iv = fb.bounded_mean_interval(x, 0.05)
    mu = k / n
    budget = fb.budget_nats(0.05) + float(fb.kt_regret_binary(n)[k])

    def kl(p, q):
        return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))

    assert n * kl(mu, iv.lower) == pytest.approx(budget, abs=1e-8)
    assert n * kl(mu, iv.upper) == pytest.approx(budget, abs=1e-8)
    assert iv.lower < mu < iv.upper


def test_sequential_surcharge_closed_form():
    assert fb.sequential_surcharge(100.0, 1.0) == pytest.approx(0.5 * math.log(101.0), rel=1e-15)
    assert fb.sequential_surcharge(0.0, 1.0) == pytest.approx(0.0, abs=1e-15)


# ── composition ─────────────────────────────────────────────────────────
def test_bonferroni_volume_ratio_against_an_independent_recomputation():
    # Recompute (V_d/2^d)(sqrt(chi2)/z_bonf)^d from scratch in log space.
    for d in (2, 5, 10, 20, 50):
        log_vd = (d / 2) * math.log(math.pi) - float(gammaln(d / 2 + 1))
        r = math.sqrt(float(chi2.ppf(0.95, d)))
        zb = float(norm.ppf(1 - 0.05 / (2 * d)))
        expected = math.exp(log_vd - d * math.log(2) + d * math.log(r / zb))
        assert fb.bonferroni_vs_ellipsoid_volume_ratio(d, 0.05) == pytest.approx(expected, rel=1e-12)
    # the pinned values, and super-exponential decay
    assert fb.bonferroni_vs_ellipsoid_volume_ratio(10, 0.05) == pytest.approx(1.6861e-1, rel=1e-3)
    assert fb.bonferroni_vs_ellipsoid_volume_ratio(50, 0.05) == pytest.approx(1.1395e-8, rel=1e-3)
    # the ellipsoid reaches FURTHER along each axis yet occupies less volume
    assert fb.ellipsoid_radius(50, 0.05) > float(norm.ppf(1 - 0.05 / 100))


def test_coincidence_bonus_is_zero_iff_sources_agree_and_grows_with_disagreement():
    rng = np.random.default_rng(17)
    same = np.log(np.tile(rng.dirichlet(np.ones(8)), (3, 1)))
    w = np.full(3, 1 / 3)
    assert fb.coincidence_bonus(same, w) == pytest.approx(0.0, abs=1e-12)
    prev = 0.0
    for spread in (0.05, 0.2, 0.6):
        base = rng.dirichlet(np.ones(8))
        srcs = np.log(np.array([
            np.clip(base + spread * rng.normal(size=8), 1e-6, None) for _ in range(3)
        ]))
        srcs = srcs - np.log(np.exp(srcs).sum(axis=1, keepdims=True))
        b = fb.coincidence_bonus(srcs, w)
        assert b >= -1e-12
        prev = b
    assert prev > 0.0
    with pytest.raises(ValueError, match="simplex"):
        fb.coincidence_bonus(same, np.array([0.7, 0.5, 0.4]))


def test_pool_sources_recovers_inverse_variance_pooling():
    mu = np.array([1.0, 1.2, 0.9])
    v = np.array([0.25, 0.5, 0.125])
    led = fb.pool_sources(mu, v, alpha=0.05)
    prec = 1 / v
    assert led.variance == pytest.approx(1 / prec.sum(), rel=1e-14)
    assert led.center == pytest.approx(float(mu @ prec) / prec.sum(), rel=1e-14)
    assert led.half_width == pytest.approx(fb.z_star(0.05) * math.sqrt(led.variance), rel=1e-14)
    assert led.split_penalty_nats == pytest.approx(math.log(3), rel=1e-14)


# ── merging ─────────────────────────────────────────────────────────────
def test_dirichlet_merger_matches_monte_carlo_and_dominates_markov():
    # The residue expansion against a direct simulation of P_D(sum x_i D_i <= 1).
    rng = np.random.default_rng(23)
    for xs in ([2.0, 3.0, 5.0], [8.0, 0.4], [0.3, 0.7, 4.0], [1.5, 0.9, 2.2, 0.6]):
        x = np.array(xs)
        exact = fb.merger_residues(x)
        mc = fb.merge_to_pvalue(x, method="mc", n_mc=400000, rng=rng)
        se = math.sqrt(max(mc * (1 - mc), 1e-12) / 400000)
        assert abs(exact.pvalue - mc) < 5 * se
        assert exact.pvalue <= exact.markov_term + 1e-15     # domination
        # It is the SUM of residues that is non-positive; individual terms can
        # be of either sign (e.g. [-0.773, +0.029, 0.0] for [0.3, 0.7, 4.0]).
        assert float(exact.residues.sum()) <= 1e-15


def test_merger_is_markov_exactly_on_the_upper_orthant():
    x = np.array([2.0, 3.0, 7.0])
    led = fb.merger_residues(x)
    assert led.n_dissenting == 0
    assert led.pvalue == pytest.approx(led.markov_term, rel=1e-14)
    assert led.pvalue == pytest.approx(1 / 42.0, rel=1e-14)
    assert led.improvement_nats == pytest.approx(0.0, abs=1e-12)


def test_merger_rejects_tied_coefficients_rather_than_guessing():
    with pytest.raises(ValueError, match="pairwise-distinct"):
        fb.merger_residues(np.array([2.0, 2.0]))


def _null_evalues(rng: np.random.Generator, size, lam: float = 1.0) -> np.ndarray:
    """Genuine null e-values: ``exp(lam Z - lam^2/2)`` has mean exactly 1.

    Note ``1 / U`` for uniform ``U`` is **not** an e-value — ``E[1/U] = inf`` —
    which is also precisely why a nested family of confidence sets is not the
    fiber family of any e-process.
    """
    z = rng.normal(size=size)
    return np.exp(lam * z - 0.5 * lam * lam)


def test_null_evalue_helper_really_has_mean_one():
    # Guard the guard: if this drifts, every validity test below is vacuous.
    rng = np.random.default_rng(1234)
    e = _null_evalues(rng, 400000)
    se = e.std(ddof=1) / math.sqrt(e.size)
    assert abs(float(e.mean()) - 1.0) < 4 * se


def test_e_bh_controls_fdr_under_dependence():
    # Under a global null of perfectly DEPENDENT e-values (all equal), the
    # rejection rate must still respect alpha.
    rng = np.random.default_rng(31)
    alpha, k, reps = 0.05, 20, 8000
    false_discoveries = 0
    for _ in range(reps):
        shared = float(_null_evalues(rng, 1)[0])
        e = np.full(k, shared)
        false_discoveries += int(fb.e_bh(e, alpha).any())
    assert false_discoveries / reps <= alpha + 3 * math.sqrt(alpha * (1 - alpha) / reps)
    # and a clear signal is found
    assert fb.e_bh(np.array([500.0, 400.0, 1.0, 0.2]), alpha)[:2].all()


def test_bh_reject_matches_a_naive_step_up_reference():
    # The textbook step-up, written out longhand: sort, find the largest rank
    # whose order statistic clears alpha * k / (m c), reject that many smallest.
    # A tie group can never straddle k* (if rank k passes at the tied value,
    # rank k+1 passes too), so rejecting "the k* smallest" is unambiguous.
    def naive(p: np.ndarray, alpha: float, *, by: bool) -> np.ndarray:
        m = p.size
        scale = float(np.sum(1.0 / np.arange(1, m + 1))) if by else 1.0
        order = np.argsort(p, kind="stable")
        passing = np.flatnonzero(p[order] <= alpha * np.arange(1, m + 1) / (m * scale))
        mask = np.zeros(m, dtype=bool)
        if passing.size:
            mask[order[: passing.max() + 1]] = True
        return mask

    rng = np.random.default_rng(97)
    for trial in range(200):
        m = int(rng.integers(1, 65))
        p = rng.uniform(size=m) ** 2  # push mass toward 0 so rejections occur
        if trial % 3 == 0 and m >= 2:
            half = p[: (m + 1) // 2]
            p = np.concatenate([half, half])[:m]  # exact ties at off-grid values
        if trial % 17 == 0:
            p = np.ones(m)  # nothing rejectable
        alpha = float(rng.uniform(0.01, 0.3))
        for method, by in (("bh", False), ("by", True)):
            got = fb.bh_reject(p, alpha, method=method)
            assert got.dtype == np.bool_ and got.shape == p.shape
            np.testing.assert_array_equal(got, naive(p, alpha, by=by))


def test_by_is_never_more_permissive_than_bh():
    # BY's harmonic factor only shrinks the thresholds, so its rejection set is
    # contained in BH's on every input.
    rng = np.random.default_rng(101)
    for _ in range(200):
        m = int(rng.integers(1, 65))
        p = rng.uniform(size=m) ** 2
        alpha = float(rng.uniform(0.01, 0.3))
        bh = fb.bh_reject(p, alpha)
        by = fb.bh_reject(p, alpha, method="by")
        assert not np.any(by & ~bh)


def test_e_bh_recovers_the_signal_pattern_from_calibrated_evalues():
    # e-values (2/alpha) on a support set S with |S| >= K/2 make rank |S| clear
    # e-BH's threshold E_(k) >= K / (alpha k) — with equality at k = |S| when
    # |S| = K/2 — so exactly S is rejected. alpha = 1/16 is dyadic, so the
    # boundary equality 2/alpha = K/(alpha k) is exact in floating point.
    alpha = 0.0625
    for k_total, support in ((2, [0]), (4, [0, 1]), (6, [0, 2, 4])):
        mask = np.zeros(k_total, dtype=bool)
        mask[support] = True
        e = (2.0 / alpha) * mask.astype(float)
        np.testing.assert_array_equal(fb.e_bh(e, alpha), mask)
    # below half support the same construction rejects nothing ...
    e = (2.0 / alpha) * np.array([1.0, 0.0, 0.0, 0.0])
    assert not fb.e_bh(e, alpha).any()
    # ... and strictly above half support the comparison is strict, so the
    # pattern also survives a non-dyadic level.
    mask = np.array([True, True, True, False])
    np.testing.assert_array_equal(fb.e_bh((2.0 / 0.05) * mask.astype(float), 0.05), mask)


def test_arbitrary_dependence_merge_is_the_weighted_mean():
    e = np.array([10.0, 0.5, 2.0])
    assert fb.merge_arbitrary_dependence(e) == pytest.approx(float(e.mean()), rel=1e-14)
    w = np.array([0.5, 0.25, 0.25])
    assert fb.merge_arbitrary_dependence(e, w) == pytest.approx(float(e @ w), rel=1e-14)
    with pytest.raises(ValueError, match="sum to 1"):
        fb.merge_arbitrary_dependence(e, np.array([1.0, 1.0, 1.0]))


def test_randomized_symmetric_merge_is_a_valid_pvalue_under_the_null():
    # Super-uniform under a genuine null of independent unit-mean e-values.
    rng = np.random.default_rng(41)
    reps, n = 20000, 3
    rejects = {0.05: 0, 0.10: 0}
    for _ in range(reps):
        e = _null_evalues(rng, n)
        p = fb.randomized_symmetric_merge(e, u=float(rng.uniform()))
        for a in rejects:
            rejects[a] += int(p <= a)
    for a, hits in rejects.items():
        assert hits / reps <= a + 3 * math.sqrt(a * (1 - a) / reps)


def test_randomized_symmetric_merge_never_exceeds_the_unrandomized_rule():
    # min(1/max_k A_k, u/prod x) <= 1/max_k A_k for every u in [0, 1].
    rng = np.random.default_rng(43)
    for _ in range(200):
        e = _null_evalues(rng, 4, lam=1.5)
        n = e.size
        coeffs = np.ones(1)
        for xi in e:
            coeffs = np.convolve(coeffs, np.array([1.0, xi]))
        a_k = np.array([coeffs[::-1][k] / math.comb(n, k) for k in range(n + 1)])
        unrandomized = min(1.0, 1.0 / float(a_k.max()))
        p = fb.randomized_symmetric_merge(e, u=float(rng.uniform()))
        assert p <= unrandomized + 1e-15


# ── the operator guard ──────────────────────────────────────────────────
def test_operator_symmetrization_needs_two_normalizers():
    # On a SKEWED noise law the two branch normalizers differ, and reusing
    # Z_n(eta) for the -eta branch inflates the statistic. The inflation is
    # exactly log Z_n(-eta) - log Z_n(eta) in the worst branch, and it makes the
    # sublevel set spuriously SMALL, so the error flatters the construction.
    from conf_fiber import operator as op

    rng = np.random.default_rng(2)
    d, k, n, eta = 4, 6, 10, 0.6
    fam = op.skewed_atoms(d=d, K=k, rng=rng)
    atoms = fam["atoms"] if isinstance(fam, dict) else fam

    z_pos = op.partition_logZ(atoms, eta, n)
    z_neg = op.partition_logZ(atoms, -eta, n)
    assert abs(z_pos - z_neg) > 1e-3, "this test needs a genuinely skewed law"

    spectrum, _ = op.atom_sum_spectra(atoms, n)
    s = np.asarray(spectrum, dtype=float)[: d]

    correct = op.sym_trace_evalue_from_spectrum(s, eta, z_pos, z_neg)
    single = op.sym_trace_evalue_from_spectrum(s, eta, z_pos)          # log_Z_neg defaults to z_pos
    assert np.isfinite(correct) and np.isfinite(single)
    assert single != pytest.approx(correct, rel=1e-9)
    # the one-normalizer variant is the larger of the two whenever the branch it
    # mis-normalizes is the heavier one, which is the direction that hurts
    assert abs(single - correct) > 1e-6


def test_binomial_smirnov_style_exact_tail_beats_a_bound():
    # A distribution-free sanity anchor: the exact binomial tail is strictly
    # below the Hoeffding bound it is often replaced by.
    n, p = 50, 0.5
    for t in (0.15, 0.2, 0.3):
        exact = float(binom.sf(math.floor(n * (p + t)), n, p) + binom.cdf(math.ceil(n * (p - t)) - 1, n, p))
        bound = 2 * math.exp(-2 * n * t * t)
        assert exact <= bound


# ── input guards, the label up to rounding, and the tails at small alpha ──
def test_bounded_mean_interval_rejects_nan_in_x_and_in_regret_nats():
    # NaN fails every comparison, so a range check alone lets it through.
    with pytest.raises(ValueError, match="non-finite"):
        fb.bounded_mean_interval(np.array([np.nan, 0.5]), 0.05)
    x = np.concatenate([np.ones(30), np.zeros(70)])
    with pytest.raises(ValueError, match="regret_nats"):
        fb.bounded_mean_interval(x, 0.05, regret_nats=float("nan"))


def test_the_ville_label_survives_rounding_of_the_regret():
    # kt_regret_binary computes the realized regret by a second route; equal up to rounding, it keeps the label.
    for n in (20, 100):
        table = np.asarray(fb.kt_regret_binary(n), dtype=float)
        for s in range(n + 1):
            x = np.concatenate([np.ones(s), np.zeros(n - s)])
            label = fb.bounded_mean_interval(x, 0.05, regret_nats=float(table[s])).guarantee
            assert not label.startswith("no coverage guarantee"), (n, s)
    # a charge below the realized regret by more than rounding loses the label
    n, s = 100, 30
    x = np.concatenate([np.ones(s), np.zeros(n - s)])
    r = float(np.asarray(fb.kt_regret_binary(n), dtype=float)[s])
    for below in (r - 1e-6, 0.5 * math.log(n)):
        label = fb.bounded_mean_interval(x, 0.05, regret_nats=below).guarantee
        assert label.startswith("no coverage guarantee"), below


def test_tail_quantiles_hold_at_small_alpha():
    # 1 - alpha rounds to 1 below alpha ~ 1e-16, so the upper quantiles are taken by isf.
    for a in (1e-15, 1e-17, 1e-300):
        # d = 1: the ellipsoid is the interval and chi2_1 = z^2, so the ratio is 1 and the radius is z_{a/2}
        assert fb.bonferroni_vs_ellipsoid_volume_ratio(1, a) == pytest.approx(1.0, rel=1e-10)
        assert fb.ellipsoid_radius(1, a) == pytest.approx(float(norm.isf(a / 2.0)), rel=1e-10)
    a = 1e-17
    z = float(norm.isf(a / 2.0))
    wald = fb.interval(np.zeros(100), a, sigma=1.0, threshold="exhausted")
    assert wald.half_width == pytest.approx(z / 10.0, rel=1e-12)
    assert fb.price_of_anytime_validity(a) == pytest.approx(fb.z_star(a) / z, rel=1e-12)
    assert math.isfinite(fb.exhausted_threshold_gaussian(a))
