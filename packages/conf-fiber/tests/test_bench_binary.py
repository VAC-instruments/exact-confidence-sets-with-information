"""Fast checks of the binary family in ``conf_fiber.bench.methods.binary_exact``.

The exact Blaker and Sterne tables are checked four ways: against expected
widths computed by an independent grid-and-bisection inversion of the same
acceptance rules (the transcription these tables are ported from), against the
acceptance rule itself evaluated by sorting every count on a dense grid of
proportions, against Blaker's (2000) containment in Clopper-Pearson's interval,
and against statsmodels' ``binom_test`` inversion wherever Sterne's acceptance
set is an interval. The exact-coverage helper is checked against two closed
forms and against the Monte Carlo runner. The relative-entropy Chernoff interval
is checked against its defining equation and against the grid inversion it is
ported from. Each published variant is checked against the implementation it is
a variant of.
"""

from __future__ import annotations

import functools
import importlib.util
import itertools
import math

import numpy as np
import pytest
from scipy.stats import beta as beta_dist
from scipy.stats import binom, binomtest

from conf_fiber import bench
from conf_fiber.bench.methods import binary_exact as bx

HAS_STATSMODELS = importlib.util.find_spec("statsmodels") is not None
needs_statsmodels = pytest.mark.skipif(not HAS_STATSMODELS, reason="statsmodels is not installed")

# Expected widths at alpha = 0.05, from the independent grid-and-bisection inversion (a 4,001-point
# grid, 45 bisection steps per endpoint): (n, p) -> (Sterne, Blaker, Clopper-Pearson).
REFERENCE_WIDTHS = {
    (10, 0.1): (0.41020361037642705, 0.4071324651326227, 0.4233471818390144),
    (10, 0.3): (0.5194587608297891, 0.5213454773467939, 0.5589611751986339),
    (10, 0.5): (0.5452589920094174, 0.5486358991470055, 0.5998783922193311),
    (25, 0.1): (0.24674030554954635, 0.2436104517625068, 0.25943919771585827),
    (25, 0.3): (0.3467179109231109, 0.3487084674367411, 0.3717283441798171),
    (25, 0.5): (0.37886915699281376, 0.38264595600812934, 0.4019425673610961),
    (50, 0.1): (0.17284234398512555, 0.17061732884295253, 0.180488374494109),
    (50, 0.3): (0.251969786209409, 0.2532515050274343, 0.26454519409813465),
    (50, 0.5): (0.27475063790518317, 0.27704035486763356, 0.28677699684998614),
    (100, 0.1): (0.1213570221174427, 0.12033713982228988, 0.1256172091176425),
    (100, 0.3): (0.1811381657681484, 0.1817869479870966, 0.1863578586857471),
    (100, 0.5): (0.19719052745729157, 0.1980930503126667, 0.20239474416953956),
}

TABLES = {"sterne": bx.sterne_intervals, "blaker": bx.blaker_intervals}


def _accepted_on_grid(n, p, ordering, alpha):
    # The acceptance rule by sorting: the p-value of count k is the mass of every count at most as
    # extreme, ties included; shape (len(p), n + 1).
    s = np.arange(n + 1)
    pmf = binom.pmf(s, n, p[:, None])
    if ordering == "sterne":
        score = binom.logpmf(s, n, p[:, None])
    else:
        score = np.minimum(binom.logcdf(s, n, p[:, None]), binom.logsf(s - 1, n, p[:, None]))
    order = np.argsort(score, axis=1, kind="stable")
    ranked = np.take_along_axis(score, order, axis=1)
    mass = np.cumsum(np.take_along_axis(pmf, order, axis=1), axis=1)
    tol = 1e-12 * np.maximum(1.0, np.abs(np.where(np.isfinite(ranked), ranked, 0.0)))
    for j in range(n - 1, -1, -1):  # a tie takes the mass through the end of its run
        tied = (ranked[:, j + 1] <= ranked[:, j] + tol[:, j]) | np.isneginf(ranked[:, j + 1])
        mass[:, j] = np.where(tied, mass[:, j + 1], mass[:, j])
    pval = np.empty_like(mass)
    np.put_along_axis(pval, order, mass, axis=1)
    return pval > alpha


@functools.cache
def _statsmodels_table(n, alpha):
    return bx.count_intervals("binom-test-inversion", n, alpha, check_order=False)


def _clopper_pearson(n, alpha):
    k = np.arange(n + 1)
    lo = np.where(k == 0, 0.0, beta_dist.ppf(alpha / 2, np.maximum(k, 1), n - k + 1))
    hi = np.where(k == n, 1.0, beta_dist.ppf(1 - alpha / 2, k + 1, np.maximum(n - k, 1)))
    return lo, hi


# ── the exact orderings ─────────────────────────────────────────────────────
@pytest.mark.parametrize(("n", "p"), sorted(REFERENCE_WIDTHS))
def test_tables_reproduce_the_reference_widths(n, p):
    sterne, blaker, cp = REFERENCE_WIDTHS[(n, p)]
    for ordering, ref in (("sterne", sterne), ("blaker", blaker)):
        _, width = bx.exact_coverage(*TABLES[ordering](n, 0.05), [p])
        # the outward rounding makes these at most 1e-10 wider, never narrower
        assert ref - 1e-12 <= width[0] <= ref + 1e-10, (ordering, width[0] - ref)
    cp_table = bx.count_intervals("clopper-pearson-scipy", n, 0.05, check_order=False)
    _, width = bx.exact_coverage(*cp_table, [p])
    assert width[0] == pytest.approx(cp, abs=1e-11)


@pytest.mark.parametrize(
    ("ordering", "n", "alpha"),
    [
        ("sterne", 50, 0.05),
        ("sterne", 20, 0.1),
        ("blaker", 40, 0.01),
        ("blaker", 30, 0.05),
        ("sterne", 7, 0.2),
    ],
)
def test_hull_holds_every_accepted_proportion_and_flags_every_gap(ordering, n, alpha):
    lower, upper = TABLES[ordering](n, alpha)
    extra = np.random.default_rng(n).uniform(0, 1, 2000)
    p = np.sort(np.concatenate((np.linspace(1e-6, 1 - 1e-6, 10001), extra)))
    accepted = _accepted_on_grid(n, p, ordering, alpha)
    for k in range(n + 1):
        inside = p[accepted[:, k]]
        assert inside.size
        assert inside.min() >= lower[k] - 1e-12, k
        assert inside.max() <= upper[k] + 1e-12, k
    first = accepted.argmax(axis=0)
    last = accepted.shape[0] - 1 - accepted[::-1].argmax(axis=0)
    on_grid = [k for k in range(n + 1) if not accepted[first[k] : last[k] + 1, k].all()]
    # every gap and every island here is at least 8.7e-4 wide, so the 1e-4 grid resolves them all
    assert on_grid == bx.nonconvex_counts(n, alpha, ordering).tolist()


@pytest.mark.parametrize(
    ("ordering", "n", "alpha"),
    [("sterne", 50, 0.05), ("sterne", 100, 0.01), ("blaker", 40, 0.01), ("blaker", 25, 0.1)],
)
def test_hull_endpoints_are_tight(ordering, n, alpha):
    lower, upper = TABLES[ordering](n, alpha)
    k = np.arange(n + 1)
    d = 1e-8
    assert np.all(bx.exact_pvalue(k, n, lower + d, ordering) > alpha)
    assert np.all(bx.exact_pvalue(k, n, upper - d, ordering) > alpha)
    has_lo, has_hi = lower > d, upper < 1 - d
    assert np.all(bx.exact_pvalue(k[has_lo], n, lower[has_lo] - d, ordering) <= alpha)
    assert np.all(bx.exact_pvalue(k[has_hi], n, upper[has_hi] + d, ordering) <= alpha)


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.2])
def test_blaker_lies_inside_clopper_pearson(alpha):
    # Blaker (2000), Theorem 1
    for n in (1, 2, 3, 5, 8, 13, 21, 34, 55):
        lo, hi = bx.blaker_intervals(n, alpha)
        cp_lo, cp_hi = _clopper_pearson(n, alpha)
        assert np.all(lo >= cp_lo - 1e-9), n
        assert np.all(hi <= cp_hi + 1e-9), n


@pytest.mark.parametrize("ordering", ["sterne", "blaker"])
def test_intervals_nest_across_levels(ordering):
    tables = [TABLES[ordering](30, a) for a in np.geomspace(0.005, 0.45, 12)]
    for (lo1, hi1), (lo2, hi2) in itertools.pairwise(tables):
        assert np.all(lo1 <= lo2 + 1e-12)
        assert np.all(hi1 >= hi2 - 1e-12)


@pytest.mark.parametrize("ordering", ["sterne", "blaker"])
def test_one_observation_has_closed_form_endpoints(ordering):
    # n = 1: the set at count 1 is (alpha, 1], and by symmetry the set at count 0 is [0, 1 - alpha)
    lo, hi = TABLES[ordering](1, 0.05)
    assert lo == pytest.approx([0.0, 0.05], abs=1e-9)
    assert hi == pytest.approx([0.95, 1.0], abs=1e-9)


def test_exact_pvalue_for_sterne_is_scipys_two_sided_binomtest():
    rng = np.random.default_rng(3)
    for _ in range(150):
        n = int(rng.integers(1, 60))
        k = int(rng.integers(0, n + 1))
        p = float(rng.uniform(0.01, 0.99))
        assert bx.exact_pvalue(k, n, p, "sterne") == pytest.approx(binomtest(k, n, p).pvalue, abs=1e-10)


def test_exact_pvalue_for_blaker_is_the_acceptability_function():
    rng = np.random.default_rng(4)
    for _ in range(60):
        n = int(rng.integers(1, 40))
        k = int(rng.integers(0, n + 1))
        p = float(rng.uniform(0.01, 0.99))
        tails = [min(binom.cdf(j, n, p), binom.sf(j - 1, n, p)) for j in range(n + 1)]
        want = sum(binom.pmf(j, n, p) for j in range(n + 1) if tails[j] <= tails[k] * (1 + 1e-10))
        assert bx.exact_pvalue(k, n, p, "blaker") == pytest.approx(want, abs=1e-12)


@needs_statsmodels
@pytest.mark.slow
@pytest.mark.parametrize(("n", "alpha"), [(20, 0.1), (50, 0.05), (25, 0.05)])
def test_sterne_agrees_with_statsmodels_where_its_set_is_an_interval(n, alpha):
    lo, hi = bx.sterne_intervals(n, alpha)
    sm_lo, sm_hi = _statsmodels_table(n, alpha)
    differ = np.flatnonzero((np.abs(sm_lo - lo) > 1e-6) | (np.abs(sm_hi - hi) > 1e-6))
    assert set(differ) <= set(bx.nonconvex_counts(n, alpha, "sterne"))
    # where they differ, statsmodels returns a sub-interval, and the hull's extra piece holds accepted
    # proportions
    assert np.all(sm_lo[differ] >= lo[differ] - 1e-9)
    assert np.all(sm_hi[differ] <= hi[differ] + 1e-9)
    for k in differ:
        if hi[k] - sm_hi[k] > 1e-6:
            assert bx.exact_pvalue(k, n, hi[k] - 1e-8, "sterne") > alpha
        if sm_lo[k] - lo[k] > 1e-6:
            assert bx.exact_pvalue(k, n, lo[k] + 1e-8, "sterne") > alpha


# ── exact coverage ──────────────────────────────────────────────────────────
VALID = ["blaker", "sterne", "chernoff-kl", "clopper-pearson-scipy", "clopper-pearson", "hoeffding"]


@pytest.mark.parametrize("name", VALID)
@pytest.mark.parametrize(("n", "alpha"), [(10, 0.05), (30, 0.1), (60, 0.01)])
def test_valid_methods_cover_at_every_proportion(name, n, alpha):
    m = bench.get_method(name)
    if not m.available:
        pytest.skip(f"{name} needs {m.missing_packages()}")
    r = bx.exact_binary_measurements(m, n, alpha, points=999)
    assert r["min_coverage_exact"]
    assert r["min_coverage"] >= 1 - alpha - 1e-9, r
    assert r["frac_below_nominal"] == 0.0


@needs_statsmodels
@pytest.mark.xfail(
    strict=True,
    reason="statsmodels' binom_test inversion root-finds one crossing per side and drops accepted islands "
    "of Sterne's set (count 0 gives [0, 0.0671]; the hull is [0, 0.0750]); exact coverage 0.94814 near "
    "p = 0.0750",
)
def test_binom_test_inversion_covers_at_every_proportion():
    lo, hi = _statsmodels_table(50, 0.05)
    cov, _ = bx.exact_coverage(lo, hi, np.linspace(0.07, 0.08, 2001))
    assert cov.min() >= 0.95 - 1e-9


def test_exact_coverage_matches_a_fixed_radius_closed_form():
    # [k/n - c, k/n + c] covers p iff n (p - c) <= k <= n (p + c); its width is 2c at every count
    c = 0.123456789
    for n in (7, 40):
        k = np.arange(n + 1)
        p = (np.arange(1, 400) + 0.37) / 400
        cov, width = bx.exact_coverage(k / n - c, k / n + c, p)
        want = binom.cdf(np.floor(n * (p + c)), n, p) - binom.cdf(np.ceil(n * (p - c)) - 1, n, p)
        assert np.allclose(cov, want, rtol=0, atol=1e-13)
        assert np.allclose(width, 2 * c, rtol=0, atol=1e-13)


def test_exact_coverage_of_clopper_pearson_at_one_observation():
    # n = 1: count 0 gives [0, 1 - alpha/2], count 1 gives [alpha/2, 1]; the expected width is 1 - alpha/2
    alpha = 0.2
    lo, hi = bx.count_intervals("clopper-pearson-scipy", 1, alpha)
    assert lo == pytest.approx([0.0, alpha / 2], abs=1e-9)
    assert hi == pytest.approx([1 - alpha / 2, 1.0], abs=1e-9)
    p = np.linspace(0.003, 0.997, 333)
    cov, width = bx.exact_coverage(lo, hi, p)
    want = (1 - p) * (p <= 1 - alpha / 2) + p * (p >= alpha / 2)
    assert np.allclose(cov, want, rtol=0, atol=1e-12)
    assert np.allclose(width, 1 - alpha / 2, rtol=0, atol=1e-9)
    r = bx.exact_binary_measurements("clopper-pearson-scipy", 1, alpha)
    assert r["min_coverage"] == pytest.approx(1 - alpha / 2, abs=1e-9)
    assert r["min_coverage_exact"]


@pytest.mark.parametrize("name", ["blaker", "chernoff-kl"])
def test_exact_coverage_agrees_with_the_monte_carlo_runner(name):
    reps = 4000
    (row,) = bench.run([name], ["bernoulli-0.3"], n=[40], alpha=[0.1], reps=reps, seed=11, on_error="raise")
    meas = row["measurements"]
    cov, width = bx.exact_coverage(*bx.count_intervals(name, 40, 0.1), [0.3])
    assert abs(meas["coverage"] - cov[0]) <= 4.5 * math.sqrt(cov[0] * (1 - cov[0]) / reps)
    assert abs(meas["mean_width"] - width[0]) <= 4.5 * meas["sd_width"] / math.sqrt(reps)


def test_count_intervals_refuses_what_a_count_does_not_determine():
    with pytest.raises(ValueError, match="order"):
        bx.count_intervals("mtr-ci", 12, 0.1)  # a pilot split reads the order
    with pytest.raises(ValueError, match="gaussian"):
        bx.count_intervals("z-known-sigma", 12, 0.1)
    with pytest.raises(ValueError, match="sequence"):
        bx.count_intervals("normal-mixture-cs", 12, 0.1)
    lo, hi = bx.count_intervals("student-t", 12, 0.1)  # reads the count only, on binary data
    assert lo.shape == hi.shape == (13,)


# ── the relative-entropy Chernoff interval ──────────────────────────────────
def _kl(u, m):
    return sum(a * math.log(a / b) for a, b in ((u, m), (1 - u, 1 - m)) if a > 0)


def _kl_grid(u, ms):
    with np.errstate(divide="ignore"):
        left = u * (np.log(u) - np.log(ms)) if u > 0 else 0.0
        right = (1 - u) * (np.log1p(-u) - np.log1p(-ms)) if u < 1 else 0.0
    return left + right


def test_chernoff_kl_endpoints_solve_the_relative_entropy_equation():
    rng = np.random.default_rng(8)
    m = bench.get_method("chernoff-kl")
    x = (rng.random((40, 60)) < rng.uniform(0.02, 0.98, (40, 1))).astype(float)
    lo, hi = m.interval(x, 0.05, bench.Context(bounds=(0.0, 1.0)))
    budget = math.log(2 / 0.05) / 60
    for u, a, b in zip(x.mean(axis=1), lo, hi, strict=True):
        for end in (a, b):
            if 0 < end < 1:
                assert _kl(u, end) == pytest.approx(budget, rel=1e-8)
        assert a <= u <= b
    h_lo, h_hi = bench.get_method("hoeffding").interval(x, 0.05, bench.Context(bounds=(0.0, 1.0)))
    assert np.all(lo >= h_lo - 1e-12)  # kl(u, m) >= 2 (u - m)^2
    assert np.all(hi <= h_hi + 1e-12)


def test_chernoff_kl_contains_its_grid_transcription_within_one_step():
    # the source took the first and last accepted points of linspace(1e-9, 1 - 1e-9, 4001)
    ms = np.linspace(1e-9, 1 - 1e-9, 4001)
    step = ms[1] - ms[0]
    for u, n in ((0.0, 25), (0.04, 25), (0.3, 100), (0.5, 10), (0.97, 400), (1.0, 60)):
        ok = np.flatnonzero(n * _kl_grid(u, ms) <= math.log(2 / 0.05))
        lo, hi = bx.kl_ball(u, math.log(2 / 0.05) / n)
        assert lo <= ms[ok[0]] <= lo + step + 1e-9
        assert hi - step - 1e-9 <= ms[ok[-1]] <= hi


def test_chernoff_kl_rescales_to_the_support():
    rng = np.random.default_rng(9)
    z = rng.beta(2, 5, (6, 30))
    m = bench.get_method("chernoff-kl")
    lo0, hi0 = m.interval(z, 0.1, bench.Context(bounds=(0.0, 1.0)))
    lo1, hi1 = m.interval(-1 + 4 * z, 0.1, bench.Context(bounds=(-1.0, 3.0)))
    assert np.allclose(lo1, -1 + 4 * lo0, rtol=0, atol=1e-12)
    assert np.allclose(hi1, -1 + 4 * hi0, rtol=0, atol=1e-12)


def test_kl_ball_edges():
    r = 0.3
    lo, hi = bx.kl_ball([0.0, 1.0, 0.4], [r, r, 0.0])
    assert lo[0] == 0.0
    assert hi[0] == pytest.approx(1 - math.exp(-r), rel=1e-9)
    assert hi[1] == 1.0
    assert lo[1] == pytest.approx(math.exp(-r), rel=1e-9)
    assert lo[2] == pytest.approx(0.4, abs=1e-9)
    assert hi[2] == pytest.approx(0.4, abs=1e-9)
    lo, hi = bx.kl_ball(0.2, np.linspace(0.0, 2.0, 30))
    assert np.all(np.diff(lo) <= 1e-15)
    assert np.all(np.diff(hi) >= -1e-15)


# ── the published variants and the registrations ───────────────────────────
VARIANTS = [
    ("clopper-pearson-scipy", "clopper-pearson", 1e-9, False),
    ("wilson-scipy", "wilson", 1e-12, False),
    ("wilson-astropy", "wilson", 1e-12, False),
    ("wald-binomial-astropy", "wald-binomial", 1e-12, False),
    ("jeffreys-astropy", "jeffreys", 1e-12, True),
]


@pytest.mark.parametrize(("name", "base", "tol", "edges_differ"), VARIANTS, ids=[v[0] for v in VARIANTS])
def test_published_variants_agree_with_the_implementation_they_vary(name, base, tol, edges_differ):
    m, b = bench.get_method(name), bench.get_method(base)
    assert m.variant_of == base
    if not (m.available and b.available):
        pytest.skip("an implementation is not installed")
    for n in (1, 7, 40):
        for alpha in (0.05, 0.2):
            lo, hi = bx.count_intervals(m, n, alpha)
            blo, bhi = bx.count_intervals(b, n, alpha, check_order=False)
            mid = slice(1, n) if edges_differ else slice(0, n + 1)
            assert np.allclose(lo[mid], blo[mid], rtol=0, atol=tol)
            assert np.allclose(hi[mid], bhi[mid], rtol=0, atol=tol)
            if edges_differ:  # Brown, Cai and DasGupta's modification: 0 at count 0, 1 at count n
                assert lo[0] == 0.0
                assert hi[n] == 1.0
                assert blo[0] > 0.0
                assert bhi[n] < 1.0
                assert hi[0] == pytest.approx(bhi[0], abs=tol)
                assert lo[n] == pytest.approx(blo[n], abs=tol)


def test_registrations():
    names = [
        "blaker",
        "sterne",
        "chernoff-kl",
        "clopper-pearson-scipy",
        "wilson-scipy",
        "wilson-astropy",
        "jeffreys-astropy",
        "wald-binomial-astropy",
        "bayes-uniform",
    ]
    registered = {m.name: m for m in bench.list_methods()}
    for name in names:
        m = registered[name]
        assert m.extra.get("depends_on_count") is True
        assert m.variant_of is None or m.variant_of in registered
        assert ("astropy" in m.requires) == m.implementation.startswith("published: astropy")
    assert registered["sterne"].variant_of == "binom-test-inversion"
    assert registered["sterne"].variant == "replication"
    assert registered["bayes-uniform"].guarantee == "none"
    assert registered["chernoff-kl"].assumes == ("bounded",)
    assert registered["chernoff-kl"].needs == ("bounds",)
    binary_valid = {m.name for m in bench.list_methods(assumes="binary", guarantee="conservative")}
    assert {"blaker", "sterne", "clopper-pearson-scipy"} <= binary_valid


def test_binary_methods_refuse_data_that_are_not_binary():
    with pytest.raises(ValueError, match="binary"):
        bench.get_method("blaker").interval(np.full((2, 10), 0.5), 0.05, bench.Context())
