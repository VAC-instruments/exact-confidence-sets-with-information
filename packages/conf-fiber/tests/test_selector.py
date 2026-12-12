"""The exact lattice threshold, and the one-call entry point built on it.

The load-bearing tests here are the ones that would have caught the two defects
this module was written to remove: a threshold that is invalid because ties were
split, and a docstring claiming a record that belongs to a different member.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import beta as beta_dist
from scipy.stats import binom

import conf_fiber as fb
from conf_fiber.lattice import (
    TIE_TOL,
    exact_threshold_binary,
    is_binary,
    kt_regret_binary,
    lattice_logwealth,
)

ALPHA = 0.05


# ----------------------------------------------------------------- the lattice


def test_tie_grouping_is_what_makes_the_threshold_valid():
    """The documented hazard, pinned.

    At n=100, m=1/2 the lattice is symmetric under s <-> n-s, so tied values
    reach the same real number down different float paths. Selecting the lower
    copy of a split pair gives a threshold whose TRUE tail is 0.056888 against a
    nominal 0.05. The grouped threshold must sit above it.
    """
    n, m = 100, 0.5
    lk = lattice_logwealth(n, m)
    pmf = binom.pmf(np.arange(n + 1), n, m)

    t = exact_threshold_binary(n, m, ALPHA)
    assert pmf[lk >= t - TIE_TOL].sum() <= ALPHA

    below = np.sort(np.unique(lk))
    below = below[below < t - TIE_TOL]
    assert below.size, "expected a smaller attained value to exist"
    bad_tail = pmf[lk >= below[-1] - TIE_TOL].sum()
    assert bad_tail > ALPHA
    # the paper's recorded value for exactly this configuration
    assert bad_tail == pytest.approx(0.056888, abs=5e-6)


@pytest.mark.parametrize("n", [10, 25, 50, 100, 200])
@pytest.mark.parametrize("m", [0.05, 0.25, 0.5, 0.9])
@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.01])
def test_threshold_never_over_rejects(n, m, alpha):
    """The defining property: the tail at the returned threshold is <= alpha."""
    t = exact_threshold_binary(n, m, alpha)
    if not np.isfinite(t):
        return
    lk = lattice_logwealth(n, m)
    pmf = binom.pmf(np.arange(n + 1), n, m)
    assert pmf[lk >= t - TIE_TOL].sum() <= alpha + 1e-12


def test_kt_regret_matches_the_sequential_mixture():
    """An orthogonal route to the same number.

    :func:`kt_regret_binary` evaluates the Beta(1/2,1/2) mixture in closed form
    through ``gammaln``. The sequential form reaches it by a different path
    entirely: KT predicts ``(i + 1/2) / (t + 1)`` after ``i`` ones in ``t``
    observations, and the product of those predictions over the sequence is the
    same probability.

    Numerical quadrature is NOT a usable third route here and is deliberately
    not used: the prior has integrable singularities at 0 and 1, so a uniform
    trapezoid rule errs by 0.14 nats at ``s in {0, n}`` while being exact in the
    interior. The failure appearing only at the boundary is the signature of the
    instrument, not of the quantity.
    """
    n = 12
    r = kt_regret_binary(n)
    for s in (0, 1, 5, 6, 11, 12):
        log_kt = (
            sum(np.log(i + 0.5) for i in range(s))
            + sum(np.log(j + 0.5) for j in range(n - s))
            - sum(np.log(t + 1.0) for t in range(n))
        )
        log_ml = 0.0
        if 0 < s < n:
            log_ml = s * np.log(s / n) + (n - s) * np.log((n - s) / n)
        assert r[s] == pytest.approx(log_ml - log_kt, abs=1e-12)


def test_is_binary_separates_the_guide_rows():
    assert is_binary(np.array([0.0, 1.0, 1.0, 0.0]))
    assert not is_binary(np.array([0.0, 0.5, 1.0]))
    assert not is_binary(np.array([0.3]))


# ------------------------------------------------- the member, against Blaker


def _clopper_pearson(k, n, alpha=ALPHA):
    lo = 0.0 if k == 0 else beta_dist.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.isf(alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def _blaker_width(k, n, alpha=ALPHA):
    def acceptability(th):
        if th <= 0:
            return 1.0 if k == 0 else 0.0
        if th >= 1:
            return 1.0 if k == n else 0.0
        g1 = binom.sf(k - 1, n, th)
        g2 = binom.cdf(k, n, th)
        small = min(g1, g2)
        pmf = binom.pmf(np.arange(n + 1), n, th)
        opp = (
            binom.cdf(np.arange(n + 1), n, th)
            if g1 <= g2
            else binom.sf(np.arange(n + 1) - 1, n, th)
        )
        return small + pmf[opp <= small].sum()

    lo0, hi0 = _clopper_pearson(k, n, alpha)
    grid = np.linspace(max(0.0, lo0 - 0.02), min(1.0, hi0 + 0.02), 20001)
    ok = np.array([acceptability(t) >= alpha for t in grid])
    return float(grid[ok][-1] - grid[ok][0])


@pytest.mark.slow
@pytest.mark.parametrize(("n", "k"), [(25, 8), (50, 25), (100, 30), (200, 60)])
def test_exact_member_ties_blaker_and_markov_does_not(n, k):
    """The claim the docstring makes, and the one it used to make wrongly.

    The exact member ties Blaker; the Markov member is ~1.4-1.8x wider. Before
    2026-09-15 the Markov member's docstring claimed the tie.
    """
    x = np.concatenate([np.ones(k), np.zeros(n - k)])
    blaker = _blaker_width(k, n)
    exact = 2 * fb.bounded_mean_interval(x, ALPHA, threshold="exact").half_width
    markov = 2 * fb.bounded_mean_interval(x, ALPHA).half_width

    assert 0.96 <= exact / blaker <= 1.03, "the exact member should tie Blaker"
    assert markov / blaker > 1.30, "the Markov member is materially wider, not a tie"
    assert exact < markov


@pytest.mark.parametrize(
    ("n", "m"),
    [(10, 0.5), pytest.param(25, 0.25, marks=pytest.mark.slow), pytest.param(40, 0.1, marks=pytest.mark.slow)],
)
def test_exact_member_covers_by_enumeration(n, m):
    """Coverage computed exactly over the lattice, not simulated."""
    pmf = binom.pmf(np.arange(n + 1), n, m)
    covered = 0.0
    for s in range(n + 1):
        x = np.concatenate([np.ones(s), np.zeros(n - s)])
        iv = fb.bounded_mean_interval(x, ALPHA, threshold="exact")
        if iv.lower <= m <= iv.upper:
            covered += pmf[s]
    assert covered >= 1.0 - ALPHA - 1e-9


def test_exact_refuses_general_bounded_data_and_says_why():
    with pytest.raises(ValueError, match="lattice enumeration"):
        fb.bounded_mean_interval(np.array([0.1, 0.5, 0.9]), ALPHA, threshold="exact")


def test_unknown_threshold_name_is_rejected():
    with pytest.raises(ValueError, match="markov"):
        fb.bounded_mean_interval(np.array([0.0, 1.0]), ALPHA, threshold="exhausted")


# ------------------------------------------------------------- the entry point


def test_look_has_no_default_and_the_refusal_names_both_guarantees():
    x = np.concatenate([np.ones(30), np.zeros(70)])
    with pytest.raises(ValueError) as exc:
        fb.confidence_interval(x, ALPHA)
    text = str(exc.value)
    assert "look='once'" in text
    assert "look='monitored'" in text
    assert "depends on the data" in text, "the width ratio of the two looks is not one number"


def test_binary_fixed_n_routes_to_the_exact_member():
    x = np.concatenate([np.ones(30), np.zeros(70)])
    rec = fb.confidence_interval(x, ALPHA, look="once")
    assert rec.member == "exact lattice threshold"
    assert rec.cost == ""
    # the Markov member charges the realized Krichevsky-Trofimov regret at the observed count
    assert rec.unspent_nats == pytest.approx(float(kt_regret_binary(100)[30]), abs=1e-12)


def test_monitoring_routes_to_ville_and_is_wider():
    x = np.concatenate([np.ones(30), np.zeros(70)])
    once = fb.confidence_interval(x, ALPHA, look="once")
    watched = fb.confidence_interval(x, ALPHA, look="monitored")
    assert "Ville" in watched.member
    assert watched.interval.half_width > once.interval.half_width


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (np.array([1.0, 2.0, 3.0]), "bounded observations"),
        (np.array([np.nan, 0.5]), "non-finite"),
        (np.array([]), "at least one"),
    ],
)
def test_bad_input_fails_loudly(bad, match):
    with pytest.raises(ValueError, match=match):
        fb.confidence_interval(bad, ALPHA, look="once")


def test_unbounded_refusal_names_the_measured_cost_of_guessing_sigma():
    with pytest.raises(ValueError) as exc:
        fb.confidence_interval(np.array([-1.0, 0.5, 2.0]), ALPHA, look="once")
    assert "0.348" in str(exc.value)


def test_recommendation_is_usable_as_a_plain_pair():
    x = np.concatenate([np.ones(5), np.zeros(5)])
    rec = fb.confidence_interval(x, ALPHA, look="once")
    lo, hi = rec.as_tuple()
    assert lo == rec.lower and hi == rec.upper


# ------------------------------------------------- the extremal two-point bet


def test_wealth_is_mean_one_by_exact_enumeration():
    """The property everything else rests on.

    On binary data of length n there are 2^n paths with known probabilities, so
    the expected terminal wealth is an exact finite sum. If it is not one, no
    threshold on it means what it claims.
    """
    from itertools import product

    from conf_fiber.betting import _extremal_wealth, predictable_variance

    n, m = 8, 0.35
    total = 0.0
    for path in product([0.0, 1.0], repeat=n):
        x = np.array(path)
        prob = m ** x.sum() * (1 - m) ** (n - x.sum())
        total += prob * _extremal_wealth(x, predictable_variance(x), m, 0.05, upper=True)
    assert total == pytest.approx(1.0, abs=5e-12)


def test_two_point_atoms_match_their_moments():
    for m, v in [(0.5, 0.04), (0.1, 0.05), (0.9, 0.04), (0.25, 0.001), (0.5, 0.2)]:
        a, b, w = fb.two_point_atoms(m, v)
        assert 0.0 <= a <= m <= b <= 1.0
        assert 0.0 <= w <= 1.0
        mean = w * b + (1 - w) * a
        assert mean == pytest.approx(m, abs=1e-9)
        var = w * (b - m) ** 2 + (1 - w) * (a - m) ** 2
        assert var == pytest.approx(min(v, m * (1 - m)), rel=1e-6, abs=1e-9)


def test_predictable_variance_uses_only_the_past():
    """Changing an observation must not move the variance the bet already used."""
    from conf_fiber.betting import predictable_variance

    x = np.array([0.1, 0.9, 0.4, 0.6, 0.2])
    y = x.copy()
    y[3] = 0.05
    vx, vy = predictable_variance(x), predictable_variance(y)
    assert np.allclose(vx[:4], vy[:4])


@pytest.mark.slow
@pytest.mark.parametrize("law", ["beta25", "bernoulli", "lowvar"])
def test_extremal_bet_covers(law):
    """Coverage over 600 replicates. The guarantee is by construction; this checks
    the implementation of it, which is a different proposition."""
    rng = np.random.default_rng(4)
    urng = np.random.default_rng(5)
    draw, m0 = {
        "beta25": (lambda r, s: r.beta(2, 5, s), 2 / 7),
        "bernoulli": (lambda r, s: (r.random(s) < 0.3).astype(float), 0.3),
        "lowvar": (lambda r, s: r.beta(10, 30, s), 0.25),
    }[law]
    reps, n = 600, 40
    covered = 0
    for _ in range(reps):
        iv = fb.extremal_two_point_interval(draw(rng, n), ALPHA, rng=urng)
        covered += iv.lower <= m0 <= iv.upper
    floor = 1.0 - ALPHA - 3.0 * (ALPHA * (1.0 - ALPHA) / reps) ** 0.5
    assert covered / reps >= floor


def test_extremal_bet_beats_the_granted_budget_member():
    """The reason it is the member the selector runs on general bounded data."""
    rng = np.random.default_rng(11)
    x = rng.beta(10, 30, 100)
    ex = fb.extremal_two_point_interval(x, 0.05, rng=np.random.default_rng(2))
    mk = fb.bounded_mean_interval(x, 0.05)
    assert ex.half_width < mk.half_width


def test_extremal_bet_rejects_unbounded_data():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fb.extremal_two_point_interval(np.array([-0.5, 0.5]), 0.05)


def test_randomized_inversion_is_reproducible_given_a_generator():
    x = np.random.default_rng(0).beta(2, 5, 60)
    a = fb.extremal_two_point_interval(x, 0.05, rng=np.random.default_rng(9))
    b = fb.extremal_two_point_interval(x, 0.05, rng=np.random.default_rng(9))
    assert a.as_tuple() == b.as_tuple()


def test_general_bounded_now_routes_to_the_extremal_bet_with_no_cost_note():
    x = np.random.default_rng(0).beta(2.0, 5.0, 120)
    rec = fb.confidence_interval(x, 0.05, look="once", rng=np.random.default_rng(1))
    assert rec.member == "extremal two-point bet, randomized inversion"
    assert rec.cost == "", "this is now the best member the library has for the regime"


def test_no_route_fills_cost():
    """No route fills the cost field in this release."""
    cases = [
        (np.concatenate([np.ones(20), np.zeros(30)]), "once"),
        (np.concatenate([np.ones(20), np.zeros(30)]), "monitored"),
        (np.random.default_rng(0).beta(2, 5, 60), "monitored"),
        # general [0, 1] data read once, at small n*var (Beta(10, 30), variance 0.00457)
        (np.random.default_rng(0).beta(10, 30, 60), "once"),
        # and at larger n*var (Beta(1, 1), variance 0.0833)
        (np.random.default_rng(0).beta(1, 1, 60), "once"),
    ]
    for x, look in cases:
        rec = fb.confidence_interval(x, 0.05, look=look, rng=np.random.default_rng(0))
        assert rec.cost == "", f"{look} route should carry no cost note"
        assert rec.why
