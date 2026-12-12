"""Checks of the bounded-mean fixed-n family in ``conf_fiber.bench.methods.bounded_fixed``.

The ports are checked against an audited transcription of each source, run on the
three samples below at alpha = 0.1: closed forms to rounding, the bisection drivers
to their tolerance on the outer side, and the grid inversions on the outer side of
the reference grid's endpoints, within one of its steps. Where a published
implementation exists (confseq), the port is checked against it. The rest are
facts the sources state: Bentkus's critical value against an independent solve,
Anderson never wider than Hoeffding, the Orabona-Jun statistic below the mixture
it bounds, the Chebyshev quadrature against adaptive quadrature, affine
equivariance on any support, and coverage on a continuous law, which the contract
tests do not reach.
"""

from __future__ import annotations

import importlib.util
import math
import warnings

import numpy as np
import pytest
from scipy import integrate

from conf_fiber import bench
from conf_fiber.bench.methods import bounded_fixed as bf

HAS_CONFSEQ = importlib.util.find_spec("confseq") is not None
needs_confseq = pytest.mark.skipif(not HAS_CONFSEQ, reason="confseq is not installed")

ALPHA = 0.1
UNIT = bench.Context(bounds=(0.0, 1.0))

# Rounded draws: Beta(2, 5), Bernoulli(0.3) and Uniform(0, 1).
DATA = {
    "beta": [0.289, 0.193, 0.16, 0.282, 0.213, 0.092, 0.435, 0.373, 0.108, 0.241, 0.462, 0.149, 0.083,
        0.302, 0.201, 0.116, 0.535, 0.041, 0.41, 0.527, 0.364, 0.157, 0.268, 0.318, 0.056, 0.656, 0.36,
        0.351, 0.174, 0.355, 0.033, 0.317, 0.582, 0.512, 0.163, 0.258, 0.239, 0.215, 0.295, 0.148],
    "bern": [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0],
    "unif": [0.021, 0.311, 0.938, 0.538, 0.812, 0.658, 0.611, 0.191, 0.574, 0.04, 0.802, 0.96, 0.854,
        0.051, 0.339, 0.318, 0.113, 0.627, 0.797, 0.314, 0.863, 0.797, 0.129, 0.767, 0.883],
}

# The audited transcription's endpoints on DATA at ALPHA. "grid401": the first and last accepted points of a
# 401-point grid on [1e-4, 1 - 1e-4]; "grid4001": the same on 4001 points of [1e-6, 1 - 1e-6]; "grid_solver":
# Bentkus's infimum in y over a 256-point grid, which can only raise W*.
REF = {
    "beta": {
        "prpl_eb": (0.11560949686900354, 0.4360405031309966),
        "hedged_grid4001": (0.22000056, 0.3812502375),
        "maurer_pontil": (0.0, 0.563078064441322),
        "anderson": (0.17551033501579855, 0.4533716940647309),
        "bentkus_grid_solver": (0.09355132215726616, 0.45809867784273384),
        "ge": (0.20742442889912166, 0.34351487582181495),
        "ge_u": (0.23741866886977953, 0.33891713185787475),
        "product": (0.2159727612602933, 0.348350382713289),
        "star_candidate": (0.18870384028973375, 0.37104634128224667),
        "agrapa_grid401": (0.21755649999999999, 0.37002599999999997),
        "agrapa_c75_grid401": (0.21755649999999999, 0.35003),
        "lbow_grid401": (0.21255749999999998, 0.37002599999999997),
        "lbow_c75_grid401": (0.21255749999999998, 0.365027),
        "sr_grid401": (0.21755649999999999, 0.380024),
        "rb_grid401": (0.22005599999999997, 0.360028),
        "oj_grid401": (0.21255749999999998, 0.3725255),
    },
    "bern": {
        "prpl_eb": (0.07384913274498695, 0.5349812525966358),
        "hedged_grid4001": (0.1727506545, 0.42725014549999996),
        "maurer_pontil": (0.0, 0.9065339692112937),
        "anderson": (0.14321897429572308, 0.5901143590376103),
        "bentkus_grid_solver": (0.15456201583010723, 0.5787713175032261),
        "ge": (0.2088118005779776, 0.509210114348886),
        "ge_u": (0.2366665169275406, 0.497436616574884),
        "product": (0.1717511729382994, 0.5928518770268206),
        "star_candidate": (0.1806910174765725, 0.4447136876347719),
        "agrapa_grid401": (0.1425715, 0.4125175),
        "agrapa_c75_grid401": (0.120076, 0.4125175),
        "lbow_grid401": (0.135073, 0.43751249999999997),
        "lbow_c75_grid401": (0.13257349999999998, 0.44001199999999996),
        "sr_grid401": (0.165067, 0.584983),
        "rb_grid401": (0.1575685, 0.4225155),
        "oj_grid401": (0.1575685, 0.4225155),
    },
    "unif": {
        "prpl_eb": (0.24919044612866842, 0.8104788499727131),
        "hedged_grid4001": (0.38075023849999995, 0.668999662),
        "maurer_pontil": (0.0007288352082474026, 1.0),
        "anderson": (0.31609070417939855, 0.7538097566339081),
        "bentkus_grid_solver": (0.2988513108718417, 0.7657886891281583),
        "ge": (0.4108252545739536, 0.6821682663716344),
        "ge_u": (0.4317150974149264, 0.6671575202057435),
        "product": (0.3771694398147767, 0.6881510397381602),
        "star_candidate": (0.35980122471328324, 0.6823686003762917),
        "agrapa_grid401": (0.3625275, 0.6624675),
        "agrapa_c75_grid401": (0.35752849999999997, 0.664967),
        "lbow_grid401": (0.35003, 0.674965),
        "lbow_c75_grid401": (0.35003, 0.674965),
        "sr_grid401": (0.375025, 0.689962),
        "rb_grid401": (0.3625275, 0.6624675),
        "oj_grid401": (0.3525295, 0.6774645),
    },
}

# W* of Bentkus's bound by an independent route: a 2049-point scan in y, Brent's method in y, then in W.
W_STAR = {
    (10, 0.05): 3.807553597171939,
    (10, 0.025): 4.368154712877343,
    (30, 0.05): 6.36312511062124,
    (30, 0.025): 7.210151952581168,
    (100, 0.05): 11.2882552485539,
    (100, 0.025): 12.75820017623633,
    (1000, 0.05): 34.72819560779598,
    (1000, 0.025): 39.111507217404686,
}

GRID401 = (1.0 - 2e-4) / 400
GRID4001 = (1.0 - 2e-6) / 4000

CONFSEQ = {"wsr-hedged-ci", "wsr-hedged-ci-tuned", "wsr-prpl-eb-ci", "wsr-prpl-eb-ci-tuned", "wsr-prpl-hoeffding-ci"}
BOOTSTRAP = {"bootstrap-percentile", "bootstrap-basic", "bootstrap-bca"}
PORTS = {
    "wsr-prpl-eb-ci-port", "wsr-hedged-ci-port", "maurer-pontil", "anderson", "bentkus", "bernstein-known-variance",
    "ge-betting", "ge-betting-randomized", "wsr-product-bet-ci", "star-bets", "star-bets-randomized",
    "wsr-agrapa-ci", "wsr-agrapa-ci-c0.75", "wsr-lbow-ci", "wsr-lbow-ci-c0.75", "shekhar-ramdas-ci",
    "ryu-bhatt-ci", "orabona-jun-ci",
}
FAMILY = CONFSEQ | BOOTSTRAP | PORTS

HULL = {
    "wsr-hedged-ci-port": ("hedged_grid4001", GRID4001),
    "wsr-agrapa-ci": ("agrapa_grid401", GRID401),
    "wsr-agrapa-ci-c0.75": ("agrapa_c75_grid401", GRID401),
    "wsr-lbow-ci": ("lbow_grid401", GRID401),
    "wsr-lbow-ci-c0.75": ("lbow_c75_grid401", GRID401),
    "shekhar-ramdas-ci": ("sr_grid401", GRID401),
    "ryu-bhatt-ci": ("rb_grid401", GRID401),
    "orabona-jun-ci": ("oj_grid401", GRID401),
}


def _x(key):
    return np.asarray(DATA[key], dtype=np.float64)[None, :]


# ── registration ────────────────────────────────────────────────────────────
def test_every_member_is_registered_with_consistent_metadata():
    names = {m.name for m in bench.list_methods()}
    assert names >= FAMILY
    for name in FAMILY:
        m = bench.get_method(name)
        assert m.kind == "interval"
        assert m.variant_of is None or m.variant_of in names
        if name in CONFSEQ:
            assert m.requires == ("confseq",)
            assert m.implementation.startswith("published: confseq.")
        elif name in BOOTSTRAP:
            assert m.implementation.startswith("published: scipy.stats.bootstrap")
            assert m.guarantee == "asymptotic" and m.randomized and m.needs == ()
        else:
            assert m.requires == ()
            assert m.implementation.startswith("transcribed:")
            assert m.guarantee == "conservative" and "bounds" in m.needs
    assert bench.get_method("bernstein-known-variance").oracle
    assert bench.get_method("wsr-hedged-ci-port").variant_of == "wsr-hedged-ci-tuned"
    assert bench.get_method("wsr-prpl-eb-ci-port").variant_of == "wsr-prpl-eb-ci-tuned"


# ── closed forms ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("key", list(DATA))
def test_closed_forms_match_the_audited_transcription(key):
    for fn, ref in ((bf.prpl_eb_interval, "prpl_eb"), (bf.maurer_pontil_interval, "maurer_pontil"),
                    (bf.anderson_interval, "anderson")):
        lo, hi = fn(_x(key), ALPHA)
        assert lo[0] == pytest.approx(REF[key][ref][0], abs=1e-12), ref
        assert hi[0] == pytest.approx(REF[key][ref][1], abs=1e-12), ref


@pytest.mark.parametrize(("n", "level"), list(W_STAR))
def test_bentkus_critical_value_matches_an_independent_solve(n, level):
    assert bf.bentkus_w_star(n, level) == pytest.approx(W_STAR[(n, level)], rel=1e-12)


@pytest.mark.parametrize("key", list(DATA))
def test_bentkus_interval_is_inside_its_grid_solved_reference(key):
    lo, hi = bench.get_method("bentkus").interval(_x(key), ALPHA, UNIT)
    ref_lo, ref_hi = REF[key]["bentkus_grid_solver"]
    assert ref_lo <= lo[0] <= ref_lo + 1e-5
    assert ref_hi - 1e-5 <= hi[0] <= ref_hi


def test_bentkus_with_one_observation_is_the_support():
    assert bf.bentkus_w_star(1, 0.05) == math.inf
    lo, hi = bench.get_method("bentkus").interval(np.array([[0.4]]), 0.1, UNIT)
    assert (lo[0], hi[0]) == (0.0, 1.0)


def test_anderson_is_never_wider_than_hoeffding():
    rng = np.random.default_rng(31)
    for _ in range(200):
        n = int(rng.integers(2, 150))
        x = rng.random((1, n)) if rng.random() < 0.5 else (rng.random((1, n)) < rng.uniform(0.02, 0.98)) * 1.0
        alpha = float(rng.choice([0.1, 0.05, 0.01]))
        lo, hi = bf.anderson_interval(x, alpha)
        r = math.sqrt(math.log(2.0 / alpha) / (2.0 * n))
        mean = float(x.mean())
        assert hi[0] - lo[0] <= min(mean + r, 1.0) - max(mean - r, 0.0) + 1e-12


def test_bernstein_endpoints_solve_the_tail_equation():
    rng = np.random.default_rng(5)
    x = rng.beta(2, 5, (4, 50))
    sigma, n, alpha = 0.16, 50, 0.05
    lo, hi = bf.bernstein_interval(x, alpha, sigma)
    big_l = math.log(2.0 / alpha)
    base = math.sqrt(2.0 * sigma**2 * big_l / n)
    mean = x.mean(axis=1)
    # the endpoint m with mean - m = base + (1 - m) L/(3n), and m - mean = base + m L/(3n)
    assert np.allclose(mean - lo, base + (1.0 - lo) * big_l / (3.0 * n), rtol=0, atol=1e-14)
    assert np.allclose(hi - mean, base + hi * big_l / (3.0 * n), rtol=0, atol=1e-14)


# ── bisection drivers ───────────────────────────────────────────────────────
def _candidate_star(*args):
    return bf.star_wealth(*args, lower_d3="candidate")


@pytest.mark.parametrize("key", list(DATA))
def test_betting_drivers_match_the_audited_transcription_on_the_outer_side(key):
    cases = (("ge", bf.ge_wealth, None), ("ge_u", bf.ge_wealth, np.array([[0.3, 0.7]])),
             ("product", bf.product_wealth, None), ("star_candidate", _candidate_star, None))
    for ref, wealth, u in cases:
        lo, hi = bf.betting_interval(_x(key), ALPHA, wealth, u=u)
        ref_lo, ref_hi = REF[key][ref]
        # the reference stops within 1e-9 on the accepted side, this port within 1e-10 on the rejected side
        assert 0.0 <= ref_lo - lo[0] <= 1.2e-9, ref
        assert 0.0 <= hi[0] - ref_hi <= 1.2e-9, ref


@pytest.mark.parametrize("key", list(DATA))
def test_registered_star_bets_shares_the_upper_tail_test(key):
    lo, hi = bench.get_method("star-bets").interval(_x(key), ALPHA, UNIT)
    ref_lo, _ = REF[key]["star_candidate"]
    assert 0.0 <= ref_lo - lo[0] <= 1.2e-9
    assert hi[0] >= lo[0]


def test_empty_sets_are_reported_as_degenerate_intervals():
    x = _x("beta")
    lo, hi = bf.betting_interval(x, ALPHA, bf.ge_wealth, u=np.full((1, 2), 1e-6))  # thresholds below 1
    assert lo[0] == hi[0]
    lo, hi = bf.hull_interval(lambda xx, mm: np.full(mm.shape, 5.0), np.zeros((2, 4)), 1.0)
    assert np.array_equal(lo, hi)


# ── grid inversions ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("name", list(HULL))
@pytest.mark.parametrize("key", list(DATA))
def test_hull_inversions_round_outward_within_one_reference_step(name, key):
    ref, step = HULL[name]
    lo, hi = bench.get_method(name).interval(_x(key), ALPHA, UNIT)
    ref_lo, ref_hi = REF[key][ref]
    assert ref_lo - step - 1e-9 <= lo[0] <= ref_lo
    assert ref_hi <= hi[0] <= ref_hi + step + 1e-9


def test_hull_interval_finds_a_set_narrower_than_its_grid():
    centre, half = 0.3141592653589793, 2e-5

    def stat(x, m):
        return np.abs(m - centre) / half

    lo, hi = bf.hull_interval(stat, np.zeros((3, 5)), 1.0, grid=65)
    assert np.all(np.abs(lo - (centre - half)) <= 1e-10) and np.all(lo <= centre - half)
    assert np.all(np.abs(hi - (centre + half)) <= 1e-10) and np.all(hi >= centre + half)


def test_orabona_jun_statistic_never_exceeds_the_mixture_it_bounds():
    rng = np.random.default_rng(3)
    m = np.linspace(0.01, 0.99, 99)[None, :]
    for trial in range(24):
        n = int(rng.integers(2, 40))
        if trial % 3 == 0:
            x = (rng.random((1, n)) < rng.uniform(0.1, 0.9)) * 1.0
        else:
            x = rng.beta(*rng.uniform(0.3, 4.0, 2), (1, n))
        oj = bf.orabona_jun_statistic(x, m)
        up = bf.universal_portfolio_statistic(x, m, nodes=256)
        assert np.all(oj <= up + 1e-9)
        if trial % 3 == 0:  # binary data and the exact maximizer: the two coincide
            assert np.allclose(oj, up, rtol=0, atol=1e-9)


def test_mixture_quadrature_matches_adaptive_quadrature():
    x = np.random.default_rng(8).beta(2, 3, 12)
    for m in (0.2, 0.45, 0.8):
        best = -np.inf
        for t in range(1, x.size + 1):

            def wealth(b, t=t, m=m):
                return np.prod(b * x[:t] / m + (1.0 - b) * (1.0 - x[:t]) / (1.0 - m)) / math.pi

            val, _ = integrate.quad(wealth, 0.0, 1.0, weight="alg", wvar=(-0.5, -0.5), epsabs=0.0, epsrel=1e-13)
            best = max(best, math.log(val))
        got = bf.universal_portfolio_statistic(x[None, :], np.array([[m]]))[0, 0]
        assert got == pytest.approx(best, abs=1e-10)


def test_binary_closed_form_matches_the_quadrature():
    x = (np.random.default_rng(4).random((3, 25)) < 0.35) * 1.0
    m = np.tile(np.linspace(0.05, 0.95, 7), (3, 1))
    closed = bf._kt_log_wealth(x, m).max(axis=1)
    quad = bf._mixture_scan(x, m, 13, lambda cum, t: np.log(np.mean(np.exp(cum), axis=3)))
    assert np.allclose(closed, quad, rtol=0, atol=1e-10)


# ── published implementations ───────────────────────────────────────────────
@needs_confseq
def test_prpl_eb_port_reproduces_confseq_with_its_centring():
    from confseq.predmix import predmix_empbern_ci, predmix_empbern_twosided_cs

    rng = np.random.default_rng(11)
    for trial in range(16):
        n = int(rng.integers(2, 80))
        x = rng.beta(2, 5, n) if trial % 2 else (rng.random(n) < 0.3) * 1.0
        for alpha in (0.1, 0.01):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lo, hi = predmix_empbern_ci(x, alpha=alpha)
                lo_cs, hi_cs = predmix_empbern_twosided_cs(x, alpha=alpha, truncation=0.5, running_intersection=True,
                                                           fixed_n=n)
            p_lo, p_hi = bf.prpl_eb_interval(x[None, :], alpha, center="plain", intersect=False)
            assert (p_lo[0], p_hi[0]) == pytest.approx((lo, hi), abs=1e-12)
            p_lo, p_hi = bf.prpl_eb_interval(x[None, :], alpha, center="plain", intersect=True)
            assert (p_lo[0], p_hi[0]) == pytest.approx((lo_cs[-1], hi_cs[-1]), abs=1e-12)


@needs_confseq
@pytest.mark.slow
def test_hedged_port_lies_inside_confseq_and_agrees_to_its_grid():
    port, published = bench.get_method("wsr-hedged-ci-port"), bench.get_method("wsr-hedged-ci-tuned")
    for key in DATA:
        p_lo, p_hi = port.interval(_x(key), ALPHA, UNIT)
        c_lo, c_hi = published.interval(_x(key), ALPHA, UNIT)
        assert c_lo[0] <= p_lo[0] <= c_lo[0] + 2e-3
        assert c_hi[0] - 2e-3 <= p_hi[0] <= c_hi[0]


@needs_confseq
def test_prpl_hoeffding_lies_inside_hoeffding():
    rng = np.random.default_rng(2)
    x = rng.random((6, 40))
    lo, hi = bench.get_method("wsr-prpl-hoeffding-ci").interval(x, ALPHA, UNIT)
    h_lo, h_hi = bench.get_method("hoeffding").interval(x, ALPHA, UNIT)
    assert np.all(lo >= h_lo - 1e-12) and np.all(hi <= h_hi + 1e-12)


@needs_confseq
@pytest.mark.slow
@pytest.mark.parametrize("name", ["wsr-hedged-ci", "wsr-hedged-ci-tuned"])
def test_confseq_grid_methods_cover_at_their_declared_smoke_size(name):
    m = bench.get_method(name)
    n, reps = m.extra["smoke_n"], m.extra["smoke_reps"]
    (row,) = bench.run([m], ["bernoulli-0.3"], n=[n], alpha=[ALPHA], reps=reps, seed=20261106, on_error="raise")
    floor = 1.0 - ALPHA - 4.0 * math.sqrt(ALPHA * (1.0 - ALPHA) / reps)
    assert row["measurements"]["coverage"] >= floor


def test_basic_bootstrap_reflects_the_percentile_interval():
    x = np.random.default_rng(6).beta(2, 5, (4, 30))
    p_lo, p_hi = bench.get_method("bootstrap-percentile").interval(x, ALPHA, bench.Context(rng=np.random.default_rng(5)))
    b_lo, b_hi = bench.get_method("bootstrap-basic").interval(x, ALPHA, bench.Context(rng=np.random.default_rng(5)))
    mean = x.mean(axis=1)
    assert np.allclose(b_lo, 2.0 * mean - p_hi, rtol=0, atol=1e-12)
    assert np.allclose(b_hi, 2.0 * mean - p_lo, rtol=0, atol=1e-12)


# ── equivariance and coverage on a continuous law ───────────────────────────
VECTORIZED = sorted(n for n in PORTS if bench.get_method(n).vectorized)


@pytest.mark.parametrize("name", VECTORIZED)
def test_affine_equivariance_on_any_support(name):
    m = bench.get_method(name)
    x = np.random.default_rng(9).beta(2, 5, (3, 25))
    a, b = -2.0, 3.0
    s01 = math.sqrt(2.0 * 5.0 / (49.0 * 8.0))
    seed = 4 if m.randomized else None
    lo0, hi0 = m.interval(x, ALPHA, bench.Context(bounds=(0.0, 1.0), sigma=s01,
                                                  rng=np.random.default_rng(seed) if m.randomized else None))
    lo1, hi1 = m.interval(a + (b - a) * x, ALPHA, bench.Context(bounds=(a, b), sigma=s01 * (b - a),
                                                                  rng=np.random.default_rng(seed) if m.randomized else None))
    assert np.allclose(lo1, a + (b - a) * lo0, rtol=0, atol=1e-8)
    assert np.allclose(hi1, a + (b - a) * hi0, rtol=0, atol=1e-8)


@pytest.mark.slow
def test_ports_cover_on_a_continuous_law():
    law = bench.get_law("beta-2-5")
    reps = 100
    rows = bench.run(sorted(PORTS), [law], n=[30], alpha=[ALPHA], reps=reps, seed=20261107, on_error="raise")
    assert {r["config"]["method"] for r in rows} == PORTS
    floor = 1.0 - ALPHA - 4.0 * math.sqrt(ALPHA * (1.0 - ALPHA) / reps)
    low = {r["config"]["method"]: r["measurements"]["coverage"] for r in rows
           if r["measurements"]["coverage"] < floor}
    assert not low, low


@needs_confseq
def test_agrapa_port_agrees_with_confseq_read_at_n():
    from confseq.betting import betting_cs
    from confseq.betting_strategies import lambda_aKelly

    port = bench.get_method("wsr-agrapa-ci")
    for key in DATA:
        x = np.asarray(DATA[key], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lo_cs, hi_cs = betting_cs(x, lambdas_fns_positive=[lambda_aKelly], lambdas_fns_negative=[lambda_aKelly],
                                      alpha=ALPHA, theta=1, trunc_scale=0.5, m_trunc=True, running_intersection=True)
        lo, hi = port.interval(x[None, :], ALPHA, UNIT)
        assert lo_cs[-1] <= lo[0] <= lo_cs[-1] + 2e-3
        assert hi_cs[-1] - 2e-3 <= hi[0] <= hi_cs[-1]
