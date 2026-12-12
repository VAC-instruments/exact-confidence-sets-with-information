"""Fast checks of the confseq boundaries registered in ``conf_fiber.bench.methods.subgaussian_published``.

The boundaries are computed by confseq, so every check that evaluates one is
skipped when confseq is not installed. The checks pin confseq's build against
the reference values of its own test suite; the stitched sequence against
Theorem 1 of Howard, Ramdas, McAuliffe and Sekhon (2021) and its printed
example; the fixed-prior normal mixture against the transcribed
``normal-mixture-cs``; and the horizon-tuned mixture against confseq's own
conjugate-mixture Hoeffding sequence and against the best normal mixture at the
horizon. The rest check the properties each registration declares, coverage
where the proxy is tight (Gaussian and Rademacher data at s = 1), and why the
gamma-exponential mixture is not registered.
"""

from __future__ import annotations

import importlib.util
import itertools
import math

import numpy as np
import pytest
from scipy.special import lambertw, zeta

from conf_fiber import bench
from conf_fiber.bench.methods import subgaussian_published as sg
from conf_fiber.bench.runner import compatible

HAVE_CONFSEQ = importlib.util.find_spec("confseq") is not None
needs_confseq = pytest.mark.skipif(not HAVE_CONFSEQ, reason="confseq is not installed")

NAMES = ("confseq-normal-mixture-cs", "confseq-normal-mixture-horizon-cs", "confseq-poly-stitching-cs")


def _two_sided_mixture(v, rho, alpha):
    # eq. (14) of arXiv:1810.08240v9
    return np.sqrt((v + rho) * (np.log1p(v / rho) + 2.0 * math.log(1.0 / alpha)))


# ── registration ────────────────────────────────────────────────────────────
def test_registrations_state_their_tuning():
    for name in NAMES:
        m = bench.get_method(name)
        assert m.kind == "sequence" and m.guarantee == "time-uniform"
        assert m.assumes == ("subgaussian",) and m.knowledge == "proxy" and not m.oracle
        assert m.requires == ("confseq",)
        assert m.implementation.startswith("published: confseq.boundaries.")
        assert m.dependence == "martingale" and m.guarantee_status == "proved-in-source"
        assert m.guarantee_ref and m.nested_in_alpha and m.stopping_times
    fixed, tuned, stitched = (bench.get_method(n) for n in NAMES)
    assert fixed.needs == ("proxy",) and fixed.all_levels and not fixed.horizon_tuned
    assert fixed.variant_of == "normal-mixture-cs" and fixed.identical_to == ("normal-mixture-cs",)
    assert tuned.needs == ("proxy", "horizon") and tuned.horizon_tuned and not tuned.all_levels
    assert tuned.variant == "favorable" and tuned.variant_of == fixed.name
    assert stitched.needs == ("proxy",) and stitched.variant == "published-default"
    assert not stitched.horizon_tuned and not stitched.all_levels


def test_listed_and_run_only_where_confseq_imports():
    law = bench.get_law("gaussian-1-s1")
    for name in NAMES:
        m = bench.get_method(name)
        ok, why = compatible(m, law)
        assert m.available is HAVE_CONFSEQ
        assert ok is HAVE_CONFSEQ
        if not HAVE_CONFSEQ:
            assert "confseq" in why


def test_radius_functions_refuse_bad_inputs():
    with pytest.raises(ValueError, match="proxy"):
        sg.confseq_normal_mixture_radius([1, 2], 0.0, 0.05, v_opt=1.0)
    with pytest.raises(ValueError, match="alpha"):
        sg.confseq_poly_stitching_radius([1, 2], 1.0, 1.5)
    with pytest.raises(ValueError, match="positive"):
        sg.confseq_poly_stitching_radius([0, 1], 1.0, 0.05)
    with pytest.raises(ValueError, match="precision"):
        sg.v_opt_for_precision(-1.0)


# ── confseq itself ──────────────────────────────────────────────────────────
@needs_confseq
def test_confseq_build_reproduces_its_reference_values():
    # The values in confseq's own C++ unit tests, which were computed by an R implementation; a broken
    # build of the compiled boundaries would fail here.
    from confseq import boundaries as b

    assert float(b.normal_mixture_bound(100, 0.05, 100, 0.05, False)) == pytest.approx(30.35209, abs=1e-5)
    assert float(b.normal_mixture_bound(100, 0.05, 100)) == pytest.approx(27.66071, abs=1e-5)
    assert float(b.gamma_exponential_mixture_bound(100, 0.05, 100, 2)) == pytest.approx(33.02017, abs=1e-5)
    assert float(b.poly_stitching_bound(100, 0.05, 10, 3)) == pytest.approx(64.48755, abs=1e-5)
    assert float(b.poly_stitching_bound(100, 0.05, 10, -1)) == pytest.approx(28.99389, abs=1e-5)


# ── the normal mixtures ─────────────────────────────────────────────────────
@needs_confseq
@pytest.mark.parametrize("s", [0.3, 1.0, 2.7])
def test_fixed_prior_mixture_agrees_with_the_transcribed_normal_mixture_cs(s):
    t = np.arange(1, 20001)
    for alpha in (1e-4, 0.05, 0.3):
        r = sg.confseq_normal_mixture_radius(t, s, alpha, v_opt=sg.v_opt_for_precision(s * s))
        assert np.allclose(r, _two_sided_mixture(s * s * t, s * s, alpha) / t, rtol=1e-13, atol=0)
    x = s * np.random.default_rng(20261106).standard_normal((4, 1500))
    ctx = bench.Context(proxy=s)
    published, transcribed = bench.get_method(NAMES[0]), bench.get_method("normal-mixture-cs")
    for alpha in (0.001, 0.05, 0.3):
        lo, hi = published.sequence(x, alpha, ctx)
        lo2, hi2 = transcribed.sequence(x, alpha, ctx)
        assert np.allclose(lo, lo2, rtol=1e-13, atol=1e-13 * s)
        assert np.allclose(hi, hi2, rtol=1e-13, atol=1e-13 * s)


@needs_confseq
@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # confseq's betting module imports matplotlib
def test_horizon_tuned_mixture_is_confseqs_conjugate_mixture_hoeffding():
    # confseq's own sequence for [0, 1] data uses V_t = t/4, v_opt = t_opt/4 and alpha_opt = alpha, and clips
    # to [0, 1]; the proxy of [0, 1] data is 1/2.
    from confseq.conjmix_bounded import conjmix_hoeffding_twosided_cs

    rng = np.random.default_rng(7)
    m = bench.get_method(NAMES[1])
    for horizon, alpha in ((50, 0.1), (777, 0.05), (3000, 0.01)):
        x = rng.beta(2.0, 5.0, horizon)
        lo, hi = m.sequence(x[None, :], alpha, bench.Context(proxy=0.5, horizon=horizon))
        lo_c, hi_c = conjmix_hoeffding_twosided_cs(x, t_opt=horizon, alpha=alpha)
        assert np.array_equal(np.maximum(lo[0], 0.0), lo_c)
        assert np.array_equal(np.minimum(hi[0], 1.0), hi_c)


@needs_confseq
@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.05, 0.1, 0.3])
def test_horizon_tuning_is_nearly_the_best_normal_mixture_at_the_horizon(alpha):
    # Proposition 3 of arXiv:1810.08240v9: the precision minimizing u(m) solves
    # m / rho = -W_{-1}(-alpha^2/e) - 1.
    best_ratio = float(-lambertw(-(alpha**2) / math.e, -1).real - 1.0)
    for s, horizon in itertools.product((0.5, 2.0), (100, 1000, 10000)):
        t = np.arange(1, horizon + 1)
        tuned = sg.confseq_normal_mixture_radius(t, s, alpha, v_opt=s * s * horizon, alpha_opt=alpha)
        fixed = sg.confseq_normal_mixture_radius(t, s, alpha, v_opt=sg.v_opt_for_precision(s * s))
        best = _two_sided_mixture(s * s * horizon, s * s * horizon / best_ratio, alpha) / horizon
        assert best <= tuned[-1] <= best * (1.0 + 5e-4)
        assert tuned[-1] < fixed[-1]  # narrower at the horizon,
        assert tuned[0] > fixed[0]  # and wider at the start


@needs_confseq
@pytest.mark.slow
def test_gamma_exponential_mixture_adds_nothing_for_a_subgaussian_mean():
    # Why confseq.gamma_exponential_mixture_bound is not registered: it holds for sub-Gaussian increments at
    # every scale c > 0, but at alpha/2 per side it is never narrower than the one-sided normal mixture at
    # alpha/2, which is never narrower than the two-sided mixture at alpha (all three at one precision rho),
    # and its excess shrinks as c falls.
    from confseq.boundaries import gamma_exponential_mixture_bound, normal_mixture_bound

    t = np.unique(np.geomspace(1.0, 1e5, 25).round())
    for s, t_opt, alpha in itertools.product((0.5, 2.0), (1.0, 100.0), (0.01, 0.1)):
        v, v_opt = s * s * t, s * s * t_opt
        two = np.asarray(normal_mixture_bound(v, alpha, v_opt, alpha, False))
        one = np.asarray(normal_mixture_bound(v, alpha / 2, v_opt, alpha / 2, True))
        assert np.all(one >= two)
        excess = []
        for c in (0.01, 0.1, 1.0):
            ge = np.asarray(gamma_exponential_mixture_bound(v, alpha / 2, v_opt, c * s, alpha / 2))
            assert np.all(ge >= one)
            excess.append(float(np.max(ge / one)) - 1.0)
        assert excess[0] < excess[1] < excess[2]
        assert excess[0] < 0.02


# ── the stitched boundary ───────────────────────────────────────────────────
@needs_confseq
@pytest.mark.parametrize("alpha", [0.001, 0.05, 0.3, 0.9])
def test_poly_stitching_is_theorem_1_and_its_printed_example(alpha):
    t = np.unique(np.geomspace(1.0, 1e6, 300).round())
    r = sg.confseq_poly_stitching_radius(t, 1.0, alpha)
    # eq. (10) of arXiv:1810.08240v9 with c = 0, s = 1.4, eta = 2, m = 1, at alpha/2 per side
    k1 = (2.0**0.25 + 2.0**-0.25) / math.sqrt(2.0)
    ell = 1.4 * np.log(np.log(2.0 * t)) + math.log(zeta(1.4) / (alpha / 2.0 * math.log(2.0) ** 1.4))
    assert np.allclose(r, k1 * np.sqrt(ell / t), rtol=1e-12, atol=0)
    # eq. (2): the same sequence with its constants rounded up to 1.7, 0.72 and 10.4
    printed = 1.7 * np.sqrt((np.log(np.log(2.0 * t)) + 0.72 * np.log(10.4 / alpha)) / t)
    assert np.all(printed >= r) and np.all(printed <= 1.01 * r)


@needs_confseq
def test_poly_stitching_is_flat_below_v_min():
    t = np.arange(1, 201)
    r = sg.confseq_poly_stitching_radius(t, 0.5, 0.05, v_min=0.25 * 64)
    boundary = r * t
    assert np.allclose(boundary[:64], boundary[63], rtol=1e-14, atol=0)
    assert np.all(np.diff(boundary[63:]) > 0)
    # the default v_min = s^2 is in force from the first observation
    assert np.all(np.diff(sg.confseq_poly_stitching_radius(t, 0.5, 0.05) * t) > 0)


# ── declared properties and coverage ────────────────────────────────────────
@needs_confseq
@pytest.mark.parametrize("name", NAMES)
def test_sequences_nest_in_alpha(name):
    m = bench.get_method(name)
    x = np.zeros((1, 300))
    ctx = bench.Context(proxy=1.3, horizon=300)
    widths = [np.subtract(*m.sequence(x, a, ctx)[::-1])[0] for a in np.geomspace(1e-4, 0.9, 40)]
    for wide, narrow in itertools.pairwise(widths):
        assert np.all(narrow <= wide * (1 + 1e-12))
        assert np.any(narrow < wide)


@needs_confseq
@pytest.mark.parametrize("name", NAMES)
def test_scale_reflection_and_causality(name):
    m = bench.get_method(name)
    x = np.random.default_rng(3).standard_normal((3, 120))
    ctx = bench.Context(proxy=1.0, horizon=120)
    lo, hi = m.sequence(x, 0.05, ctx)
    c = 3.5
    lo_s, hi_s = m.sequence(c * x, 0.05, bench.Context(proxy=c, horizon=120))
    assert np.allclose(lo_s, c * lo, rtol=1e-12, atol=1e-12)
    assert np.allclose(hi_s, c * hi, rtol=1e-12, atol=1e-12)
    lo_r, hi_r = m.sequence(-x, 0.05, ctx)
    assert np.allclose(lo_r, -hi, rtol=0, atol=1e-13)
    assert np.allclose(hi_r, -lo, rtol=0, atol=1e-13)
    y = x.copy()
    y[:, 60:] = 100.0
    lo_y, hi_y = m.sequence(y, 0.05, ctx)
    assert np.array_equal(lo_y[:, :60], lo[:, :60]) and np.array_equal(hi_y[:, :60], hi[:, :60])


@needs_confseq
def test_time_uniform_coverage_where_the_proxy_is_tight():
    # N(0, 1) meets the proxy s = 1 with equality, so the normal mixture's supermartingale is a martingale;
    # the Rademacher law (+-1, proxy 1) is the tight lattice case.
    alpha, reps = 0.1, 400
    rademacher = bench.two_point_law(-1.0, 1.0, 0.5, name="rademacher-s1")
    rows = bench.run(list(NAMES), ["gaussian-1-s1", rademacher], kind="sequence", horizon=1000,
                     alpha=[alpha], reps=reps, seed=20261106, on_error="raise")
    assert len(rows) == 2 * len(NAMES)
    ceiling = alpha + 4.0 * math.sqrt(alpha * (1.0 - alpha) / reps)
    for row in rows:
        assert row["exit_status"] == "ok"
        assert row["measurements"]["miscoverage"] <= ceiling, row["cell_id"]
