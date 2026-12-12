"""Fast checks of the package's own members in ``conf_fiber.bench.methods.native``, and of the ledger plugin.

The lockstep wrappers are checked against the public functions they evaluate:
the extremal bet row by row with a generator that has made the same draws, the
monitored member at every t, and the routers on mixed rows. The count-only
members are checked by exact summation over counts. The Gaussian members are
checked against their closed forms, against ``z-known-sigma`` and against
``normal-mixture-cs``.

The monitored member's time-uniform miscoverage on Bernoulli paths is computed
exactly, by forward recursion over (t, count) with the member's own endpoints.
The recursion is checked against enumeration of every path through the
registered method. The member charges the realized Krichevsky-Trofimov regret,
so Ville's inequality bounds that miscoverage by alpha, and the registration's
``guarantee_status`` must agree with the measurement. The same kl-ball charged
``0.5 log t``, passed explicitly, shows why the realized regret is charged: its
miscoverage exceeds alpha.

The ledger plugin of the paper's reproduction folder is imported, checked and
unregistered when the folder is present.
"""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom, chi2

import conf_fiber
from conf_fiber import bench, bounded_mean_interval, confidence_interval, extremal_two_point_interval
from conf_fiber.bench.methods import native as nat
from conf_fiber.combine import ellipsoid_radius
from conf_fiber.lattice import kt_regret_binary
from conf_fiber.threshold import price_of_anytime_validity

HAVE_CONFSEQ = importlib.util.find_spec("confseq") is not None

NATIVE = {
    "ecs-once", "ecs-monitored", "ecs-exact-lattice", "ecs-markov-mixture", "ecs-extremal-2pt",
    "ecs-gaussian-calibrated", "ecs-gaussian-markov", "ecs-markov-proxy", "ecs-conjugate-mixture-cs",
}
LEDGER = ("ecs-ledger-up", "ecs-ledger-flat", "ecs-ledger-up-cs", "ecs-ledger-flat-cs")
UNIT = bench.Context(bounds=(0.0, 1.0))


def _count_rows(n: int) -> np.ndarray:
    # one binary row per count s = 0..n
    return (np.arange(n)[None, :] < np.arange(n + 1)[:, None]).astype(np.float64)


def _exact_coverage(lo: np.ndarray, hi: np.ndarray, n: int, ps: np.ndarray) -> np.ndarray:
    # P_p(lo_S <= p <= hi_S) for S ~ Bin(n, p), with lo, hi indexed by the count
    pmf = binom.pmf(np.arange(n + 1)[None, :], n, ps[:, None])
    inside = (lo[None, :] <= ps[:, None]) & (ps[:, None] <= hi[None, :])
    return (pmf * inside).sum(axis=1)


# ── registrations ───────────────────────────────────────────────────────────
def test_registrations_carry_the_stated_guarantees():
    ms = {m.name: m for m in bench.list_methods() if m.name.startswith("ecs-") and m.name not in LEDGER}
    assert set(ms) == NATIVE
    pkg = conf_fiber.__name__
    for m in ms.values():
        assert pkg not in m.name
        assert m.implementation.startswith("native:")
        assert m.available and m.guarantee_ref
        text = " ".join((m.reference, m.implementation, m.notes, m.guarantee_ref))
        assert not re.search(r"\bE\d{4,5}\b|wiki[_]papers|brain[v]ac|releases/", text), m.name
    mon = ms["ecs-monitored"]
    assert (mon.kind, mon.guarantee, mon.guarantee_status) == ("sequence", "time-uniform", "proved-in-source")
    assert mon.all_levels and mon.stopping_times
    for name in ("ecs-gaussian-markov", "ecs-markov-proxy"):
        m = ms[name]
        assert m.guarantee == "conservative" and not m.all_levels and not m.stopping_times
    assert ms["ecs-gaussian-markov"].oracle and ms["ecs-markov-proxy"].knowledge == "proxy"
    assert ms["ecs-gaussian-calibrated"].guarantee == "exact"
    assert ms["ecs-gaussian-calibrated"].identical_to == ("z-known-sigma",)
    assert ms["ecs-conjugate-mixture-cs"].identical_to == ("normal-mixture-cs",)
    assert ms["ecs-conjugate-mixture-cs"].all_levels
    mix = ms["ecs-markov-mixture"]
    assert (mix.kind, mix.guarantee, mix.guarantee_status) == ("interval", "conservative", "proved-in-source")
    assert mix.all_levels and mix.stopping_times
    lattice = ms["ecs-exact-lattice"]
    assert lattice.assumes == ("binary",) and lattice.depends_on_count and lattice.knowledge == "nothing"
    assert ms["ecs-extremal-2pt"].randomized and ms["ecs-once"].randomized


def test_closed_form_examples():
    cases = [m for m in bench.list_methods() if m.name in NATIVE and m.examples]
    assert {m.name for m in cases} == {"ecs-gaussian-calibrated", "ecs-gaussian-markov", "ecs-markov-proxy"}
    for m in cases:
        for ex in m.examples:
            lo, hi = m.interval(np.asarray(ex["x"])[None, :], ex["alpha"], bench.Context(**ex["ctx"]))
            assert abs(lo[0] - ex["lower"]) <= ex["tol"] and abs(hi[0] - ex["upper"]) <= ex["tol"], m.name


# ── the lockstep wrappers against the public functions ─────────────────────
@pytest.mark.slow
@pytest.mark.parametrize("randomized", [True, False])
def test_lockstep_extremal_bet_equals_the_public_function(randomized):
    rng = np.random.default_rng(20261106)
    samples = (rng.beta(2.0, 5.0, (3, 25)), (rng.random((3, 15)) < 0.3).astype(float), rng.random((2, 6)))
    for x in samples:
        for alpha in (0.05, 0.2):
            lo, hi = nat.extremal_two_point_batch(x, alpha, randomized=randomized, rng=np.random.default_rng(7))
            gen = np.random.default_rng(7)
            ref = np.array([extremal_two_point_interval(r, alpha, randomized=randomized, rng=gen).as_tuple()
                            for r in x])
            # bitwise equal here; the tolerance allows a platform whose array log differs from its scalar log
            np.testing.assert_allclose(lo, ref[:, 0], rtol=0, atol=2e-9)
            np.testing.assert_allclose(hi, ref[:, 1], rtol=0, atol=2e-9)


def test_registered_extremal_bet_on_a_shifted_support():
    a, b = -1.0, 3.0
    x = a + (b - a) * np.random.default_rng(3).beta(0.5, 0.5, (3, 20))
    lo, hi = bench.get_method("ecs-extremal-2pt").interval(
        x, 0.1, bench.Context(bounds=(a, b), rng=np.random.default_rng(11)))
    gen = np.random.default_rng(11)
    for i, row in enumerate((x - a) / (b - a)):
        iv = extremal_two_point_interval(row, 0.1, randomized=True, rng=gen)
        assert lo[i] == pytest.approx(a + (b - a) * iv.lower, abs=1e-8)
        assert hi[i] == pytest.approx(a + (b - a) * iv.upper, abs=1e-8)


def test_once_router_equals_confidence_interval_on_mixed_rows():
    rng = np.random.default_rng(5)
    x = np.vstack([(rng.random(20) < 0.4).astype(float), rng.beta(2, 2, 20), (rng.random(20) < 0.1).astype(float),
                   rng.beta(5, 1, 20)])
    lo, hi = bench.get_method("ecs-once").interval(x, 0.05, bench.Context(bounds=(0.0, 1.0),
                                                                          rng=np.random.default_rng(2)))
    gen = np.random.default_rng(2)  # binary rows draw nothing, so the beta rows see the same uniforms
    ref = np.array([confidence_interval(r, 0.05, look="once", rng=gen).as_tuple() for r in x])
    np.testing.assert_allclose(lo, ref[:, 0], rtol=0, atol=2e-9)
    np.testing.assert_allclose(hi, ref[:, 1], rtol=0, atol=2e-9)


@pytest.mark.slow
def test_monitored_sequence_equals_the_public_function_at_every_t():
    rng = np.random.default_rng(8)
    m = bench.get_method("ecs-monitored")
    xb = (rng.random((3, 30)) < 0.3).astype(float)
    lo, hi = m.sequence(xb, 0.05, UNIT)
    ref = np.array([[confidence_interval(r[:t], 0.05, look="monitored").as_tuple() for t in range(1, 31)]
                    for r in xb])
    np.testing.assert_array_equal(lo, ref[:, :, 0])  # binary data: the same floats, step for step
    np.testing.assert_array_equal(hi, ref[:, :, 1])
    a, b = -2.0, 2.0
    xc = a + (b - a) * rng.beta(2, 5, (2, 25))
    lo, hi = m.sequence(xc, 0.1, bench.Context(bounds=(a, b)))
    for i, row in enumerate((xc - a) / (b - a)):
        for t in range(1, 26):
            iv = bounded_mean_interval(row[:t], 0.1, threshold="markov")
            assert lo[i, t - 1] == pytest.approx(a + (b - a) * iv.lower, abs=1e-12)
            assert hi[i, t - 1] == pytest.approx(a + (b - a) * iv.upper, abs=1e-12)


@pytest.mark.slow
def test_fixed_n_members_are_the_sequence_read_at_n():
    rng = np.random.default_rng(9)
    for x in (rng.beta(2, 5, (4, 40)), (rng.random((4, 40)) < 0.2).astype(float)):
        lo, hi = bench.get_method("ecs-markov-mixture").interval(x, 0.05, UNIT)
        slo, shi = bench.get_method("ecs-monitored").sequence(x, 0.05, UNIT)
        np.testing.assert_allclose(lo, slo[:, -1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(hi, shi[:, -1], rtol=0, atol=1e-12)
    xb = (rng.random((5, 25)) < 0.35).astype(float)
    lo, hi = bench.get_method("ecs-exact-lattice").interval(xb, 0.05)
    olo, ohi = bench.get_method("ecs-once").interval(xb, 0.05, bench.Context(bounds=(0.0, 1.0),
                                                                             rng=np.random.default_rng(0)))
    np.testing.assert_array_equal(lo, olo)
    np.testing.assert_array_equal(hi, ohi)
    for i, r in enumerate(xb):
        assert (lo[i], hi[i]) == bounded_mean_interval(r, 0.05, threshold="exact").as_tuple()


def test_gaussian_members_against_their_closed_forms():
    law = bench.get_law("gaussian-0.5-s1")
    x = law.sample(np.random.default_rng(4), 6, 30)
    ctx = law.context()
    for alpha in (0.1, 0.05, 0.01):
        lo, hi = bench.get_method("ecs-gaussian-calibrated").interval(x, alpha, ctx)
        zlo, zhi = bench.get_method("z-known-sigma").interval(x, alpha, ctx)
        np.testing.assert_allclose(lo, zlo, rtol=0, atol=1e-12)
        np.testing.assert_allclose(hi, zhi, rtol=0, atol=1e-12)
        mlo, mhi = bench.get_method("ecs-gaussian-markov").interval(x, alpha, ctx)
        np.testing.assert_allclose((mhi - mlo) / (hi - lo), price_of_anytime_validity(alpha), rtol=1e-12)
        plo, phi = bench.get_method("ecs-markov-proxy").interval(x, alpha, ctx)
        np.testing.assert_allclose((phi - plo) / (mhi - mlo), law.proxy / law.sigma, rtol=1e-12)


def test_conjugate_mixture_is_the_normal_mixture():
    law = bench.get_law("gaussian-1-s1")
    x = law.sample(np.random.default_rng(6), 3, 400)
    ctx = law.context(horizon=400)
    names = ["normal-mixture-cs"] + (["confseq-normal-mixture-cs"] if HAVE_CONFSEQ else [])
    for alpha in (0.1, 0.05, 0.01):
        lo, hi = bench.get_method("ecs-conjugate-mixture-cs").sequence(x, alpha, ctx)
        for name in names:
            rlo, rhi = bench.get_method(name).sequence(x, alpha, ctx)
            np.testing.assert_allclose(hi - lo, rhi - rlo, rtol=1e-10)
            np.testing.assert_allclose(hi + lo, rhi + rlo, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ["ecs-monitored", "ecs-conjugate-mixture-cs"])
def test_sequences_are_causal(name):
    m = bench.get_method(name)
    rng = np.random.default_rng(12)
    x = rng.beta(2, 5, (3, 40))
    y = x.copy()
    y[:, 20:] = rng.beta(5, 2, (3, 20))
    ctx = bench.Context(bounds=(0.0, 1.0), proxy=0.5)
    a, b = m.sequence(x, 0.1, ctx)
    c, d = m.sequence(y, 0.1, ctx)
    np.testing.assert_array_equal(a[:, :20], c[:, :20])
    np.testing.assert_array_equal(b[:, :20], d[:, :20])


@pytest.mark.slow
def test_scale_equivariance_where_declared():
    c = 2.5
    rng = np.random.default_rng(13)
    for m in bench.list_methods():
        if m.name not in NATIVE or not m.scale_equivariant:
            continue
        if "gaussian" in m.assumes:
            x, ctx0 = rng.normal(0.0, 0.5, (3, 20)), bench.Context(sigma=0.5)
            ctx1 = bench.Context(sigma=0.5 * c)
        else:
            x, ctx0 = rng.beta(2, 5, (3, 20)), bench.Context(bounds=(0.0, 1.0), proxy=0.5)
            ctx1 = bench.Context(bounds=(0.0, c), proxy=0.5 * c)
        call = m.interval if m.kind == "interval" else m.sequence
        lo0, hi0 = call(x, 0.1, bench.Context(**{**ctx0.__dict__, "rng": np.random.default_rng(1)}))
        lo1, hi1 = call(c * x, 0.1, bench.Context(**{**ctx1.__dict__, "rng": np.random.default_rng(1)}))
        np.testing.assert_allclose(lo1, c * lo0, rtol=1e-9, atol=1e-8, err_msg=m.name)
        np.testing.assert_allclose(hi1, c * hi0, rtol=1e-9, atol=1e-8, err_msg=m.name)


# ── exact coverage of the count-only members ────────────────────────────────
@pytest.mark.parametrize("n", [10, pytest.param(30, marks=pytest.mark.slow)])
def test_exact_lattice_coverage_by_summation_over_counts(n):
    alpha = 0.05
    lo, hi = bench.get_method("ecs-exact-lattice").interval(_count_rows(n), alpha)
    ps = (np.arange(400) + 0.5) / 400
    cover = _exact_coverage(lo, hi, n, ps)
    assert cover.min() >= 1.0 - alpha - 1e-12, (n, float(cover.min()), float(ps[cover.argmin()]))


def test_markov_mixture_fixed_n_coverage_by_summation_over_counts():
    # Ville's inequality bounds the miscoverage by alpha at every n; summation over counts checks the bound exactly
    alpha = 0.05
    ps = (np.arange(1000) + 0.5) / 1000
    m = bench.get_method("ecs-markov-mixture")
    for n in (1, 2, 3, 4, 10, 30):
        lo, hi = m.interval(_count_rows(n), alpha, UNIT)
        cover = _exact_coverage(lo, hi, n, ps)
        assert cover.min() >= 1.0 - alpha - 1e-12, (n, float(cover.min()))


# ── the monitored member's time-uniform miscoverage on Bernoulli paths ──────
def _endpoint_table(horizon: int, alpha: float, charge: str = "package"):
    # the kl-ball after t observations with s ones, for every 1 <= t <= horizon and 0 <= s <= t: charged as the
    # package charges ("package"), the lattice module's per-count regret ("kt"), or 0.5 log t ("half-log")
    t = np.concatenate([np.full(k + 1, k) for k in range(1, horizon + 1)])
    s = np.concatenate([np.arange(k + 1) for k in range(1, horizon + 1)])
    if charge == "package":
        lo, hi = nat.markov_kl_ball(s / t, t, alpha, count=s)
    elif charge == "kt":
        regret = np.concatenate([kt_regret_binary(k) for k in range(1, horizon + 1)])
        lo, hi = nat.markov_kl_ball(s / t, t, alpha, regret=regret)
    else:
        lo, hi = nat.markov_kl_ball(s / t, t, alpha, regret=np.array([0.5 * math.log(k) for k in t]))
    cuts = np.cumsum([k + 1 for k in range(1, horizon + 1)])[:-1]
    return [None, *np.split(lo, cuts)], [None, *np.split(hi, cuts)]


def _time_uniform_miss(lower, upper, ps: np.ndarray, horizon: int) -> np.ndarray:
    # P_p(p leaves C_t for some t <= horizon) for Bernoulli(p) paths, by forward recursion over the count
    mass = np.zeros((ps.size, horizon + 1))
    mass[:, 0] = 1.0
    missed = np.zeros(ps.size)
    for t in range(1, horizon + 1):
        new = np.zeros_like(mass)
        new[:, 1 : t + 1] = mass[:, :t] * ps[:, None]
        new[:, :t] += mass[:, :t] * (1.0 - ps)[:, None]
        out = (ps[:, None] < lower[t][None, :]) | (ps[:, None] > upper[t][None, :])
        live = new[:, : t + 1]
        missed += np.where(out, live, 0.0).sum(axis=1)
        live[out] = 0.0
        mass = new
    return missed


def test_recursion_agrees_with_every_path_through_the_registered_method():
    horizon, alpha = 10, 0.05
    paths = ((np.arange(2**horizon)[:, None] >> np.arange(horizon)) & 1).astype(np.float64)
    lo, hi = bench.get_method("ecs-monitored").sequence(paths, alpha, UNIT)
    lower, upper = _endpoint_table(horizon, alpha)
    count = paths.sum(axis=1)
    ps = np.array([0.03, 0.049, 0.2, 0.5, 0.93])
    for p, rec in zip(ps, _time_uniform_miss(lower, upper, ps, horizon), strict=True):
        missed = ((lo > p) | (hi < p)).any(axis=1)
        enum = float(np.sum(p**count * (1.0 - p) ** (horizon - count) * missed))
        assert rec == pytest.approx(enum, abs=1e-13), p
    # the table is the package's own interval at each (t, s)
    for t, s in ((1, 1), (2, 0), (3, 2), (7, 3), (10, 10)):
        iv = bounded_mean_interval(np.r_[np.ones(s), np.zeros(t - s)], alpha, threshold="markov")
        assert (lower[t][s], upper[t][s]) == (iv.lower, iv.upper)


def test_monitored_member_keeps_its_level_on_bernoulli_paths():
    alpha, horizon = 0.05, 200
    lower, upper = _endpoint_table(horizon, alpha)
    # the package's charge is the lattice module's per-count Krichevsky-Trofimov regret, reached by another route
    kt_lower, kt_upper = _endpoint_table(horizon, alpha, charge="kt")
    for t in range(1, horizon + 1):
        np.testing.assert_allclose(lower[t], kt_lower[t], rtol=0, atol=1e-12)
        np.testing.assert_allclose(upper[t], kt_upper[t], rtol=0, atol=1e-12)
    # after one observation equal to one the realized regret is log 2, so the set is (alpha / 2, 1]
    assert lower[1][1] == pytest.approx(alpha / 2.0, rel=1e-12)
    ps = (np.arange(200) + 0.5) / 200  # a grid that avoids the knife edge p = alpha
    miss = _time_uniform_miss(lower, upper, ps, horizon)
    status = bench.get_method("ecs-monitored").guarantee_status
    assert not status.startswith("disputed"), status
    # the kl-ball holds the mixture's Ville set, so Ville's inequality bounds the miscoverage by alpha
    assert miss.max() <= alpha + 1e-12, (status, float(miss.max()))


def test_half_log_charge_loses_the_level():
    # The charge 0.5 log t falls below the realized regret at every count. Passed explicitly as regret_nats, the
    # charge gives a kl-ball that misses more often than alpha, which is why the package charges the realized regret.
    alpha, horizon = 0.05, 200
    lower, upper = _endpoint_table(horizon, alpha, charge="half-log")
    for t, s in ((1, 1), (3, 2), (10, 4)):
        iv = bounded_mean_interval(np.r_[np.ones(s), np.zeros(t - s)], alpha, regret_nats=0.5 * math.log(t))
        assert (lower[t][s], upper[t][s]) == (iv.lower, iv.upper)
    # After one observation equal to one the set is (alpha, 1]; after (0, 1, 1) it excludes p = 0.049 again.
    # The two events are disjoint, so P_0.049(miss by t = 3) >= 0.049 + 0.951 * 0.049**2 > alpha.
    p = 0.049
    assert lower[1][1] == pytest.approx(alpha, rel=1e-12) and lower[3][2] > p
    by3 = _time_uniform_miss(lower, upper, np.array([p]), 3)[0]
    assert by3 >= p + (1.0 - p) * p * p - 1e-15 and by3 > alpha
    ps = (np.arange(200) + 0.5) / 200
    miss = _time_uniform_miss(lower, upper, ps, horizon)
    assert miss.max() > alpha, float(miss.max())


def test_dimension_free_ball_undercovers_from_three_dimensions():
    # combine.ellipsoid_radius(calibrated=False): its chi-square coverage falls below 1 - alpha from d = 3, as its
    # docstring states. The registry has no region kind yet; the ball registers as "none" when it gets one.
    alpha = 0.05
    cover = {d: chi2.cdf(ellipsoid_radius(d, alpha, calibrated=False) ** 2, d) for d in (1, 2, 3, 5, 10)}
    assert cover[1] > 1.0 - alpha and cover[2] == pytest.approx(1.0 - alpha, abs=1e-12)
    assert cover[3] == pytest.approx(0.887974, abs=1e-6) and cover[10] < 0.2
    assert all(chi2.cdf(ellipsoid_radius(d, alpha) ** 2, d) == pytest.approx(1.0 - alpha, abs=1e-12)
               for d in (1, 3, 10))


# ── the ledger plugin of the paper's reproduction folder ────────────────────
def _reproduction_folder() -> Path | None:
    here = Path(__file__).resolve().parents
    candidates = [here[2] / "exact-confidence-sets-with-information" / "reproduce"]
    if len(here) > 3:
        candidates.append(here[3] / "papers" / "exact-confidence-sets-with-information" / "reproduce")
    return next((c for c in candidates if (c / "bench_members.py").is_file()), None)


@pytest.fixture(scope="module")
def ledger_plugin():
    folder = _reproduction_folder()
    if folder is None:
        pytest.skip("the paper's reproduction folder is not beside the package")
    saved_path = list(sys.path)
    spec = importlib.util.spec_from_file_location("bench_members", folder / "bench_members.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_members"] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        for name in LEDGER:
            bench.unregister(name)
        sys.modules.pop("bench_members", None)
        sys.modules.pop("_ledger_grid", None)
        sys.path[:] = saved_path


def test_ledger_registrations(ledger_plugin):
    for name in LEDGER:
        m = bench.get_method(name)
        assert m.available and m.cost_tier == "T3" and m.implementation.startswith("native:")
        assert m.guarantee == ("time-uniform" if name.endswith("-cs") else "conservative")
        assert m.dependence == "martingale" and m.guarantee_status == "proved-in-source"
        assert m.running_intersection == name.endswith("-cs")


@pytest.mark.parametrize("variant", ["up", "flat"])
def test_ledger_intervals_contain_the_folder_sets(ledger_plugin, variant):
    from _ledger_grid import ledger_intervals

    rng = np.random.default_rng(14)
    x = np.vstack([rng.beta(2, 5, (2, 40)), (rng.random((1, 40)) < 0.3).astype(float)])
    lo, hi = bench.get_method(f"ecs-ledger-{variant}").interval(x, 0.1, UNIT)
    for i, row in enumerate(x):
        flo, fhi = ledger_intervals(row, 0.1, anytime=False)[variant]
        assert lo[i] <= flo and hi[i] >= fhi
        assert flo - lo[i] <= 1.0 / 128.0 and hi[i] - fhi <= 1.0 / 128.0


def test_ledger_sequences_run_through_the_runner(ledger_plugin):
    from _ledger_grid import ledger_intervals

    m = bench.get_method("ecs-ledger-up-cs")
    rng = np.random.default_rng(15)
    x = rng.beta(2, 5, (2, 30))
    lo, hi = m.sequence(x, 0.1, UNIT)
    assert lo.shape == (2, 30) and not np.isnan(lo).any()
    assert np.all(np.diff(lo, axis=1) >= 0.0) and np.all(np.diff(hi, axis=1) <= 0.0)  # running intersection
    # outward on this grid against inward on the folder's finer one: within one step of each grid per side
    gap = (1.0 - 2e-4) / (ledger_plugin.SEQUENCE_GRID - 1) + 1.0 / 128.0
    for i, row in enumerate(x):
        flo, fhi = ledger_intervals(row, 0.1, anytime=True)["up"]
        assert lo[i, -1] <= flo <= lo[i, -1] + gap and hi[i, -1] - gap <= fhi <= hi[i, -1]
    lo2, hi2 = m.sequence(x, 0.01, UNIT)
    assert np.all(lo2 <= lo) and np.all(hi2 >= hi)  # one grid at every level, so the sets nest exactly
    dyadic = rng.integers(0, 5, (2, 25)) / 4.0  # shifts by 0.375 are exact on this lattice
    a, b = bench.get_method("ecs-ledger-flat-cs").sequence(dyadic, 0.1, UNIT)
    c, d = bench.get_method("ecs-ledger-flat-cs").sequence(dyadic + 0.375, 0.1, bench.Context(bounds=(0.375, 1.375)))
    np.testing.assert_allclose(c, a + 0.375, rtol=0, atol=1e-12)
    np.testing.assert_allclose(d, b + 0.375, rtol=0, atol=1e-12)
    (row,) = bench.run(["ecs-ledger-up-cs"], ["beta-2-5"], kind="sequence", horizon=25, alpha=[0.1], reps=3, seed=1,
                       on_error="raise")
    assert row["exit_status"] == "ok" and row["measurements"]["reps"] == 3
