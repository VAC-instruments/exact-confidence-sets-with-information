"""Fast checks of the bounded-mean confidence sequences in ``conf_fiber.bench.methods.bounded_sequences``.

The ports are checked against a direct transcription of the source's routines:
the grid routine of the hedged capital at every time, and the PrPl
empirical-Bernstein sequence entry by entry. The confseq registrations are
checked against the published calls they make, against the ports (within both
grids, or given the same centering), and against the defining identity of each
conjugate-mixture boundary. The properties declared at registration (running
intersection, symmetry, scale) are checked on data, and the sets are checked to
nest across well-separated levels, which the registrations do not promise.

The two confseq grid methods cost about 0.1 s per path, so they appear here on a
handful of short paths. Their coverage follows from the containment check: each
of their sets contains the port's, path by path. Tests that call confseq skip
when it is not installed.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from conf_fiber import bench
from conf_fiber.bench.methods import bounded_sequences as bs

FAMILY = [
    "wsr-hedged-cs",
    "wsr-hedged-cs-mixture",
    "wsr-prpl-eb-cs",
    "wsr-prpl-hoeffding-cs",
    "conjmix-hoeffding-cs",
    "conjmix-empbern-cs",
    "conjmix-empbern-cs-full-alpha",
    "wsr-prpl-eb-cs-port",
    "wsr-hedged-cs-port",
    "wsr-hedged-cs-mixture-port",
]
PORTS = {
    "wsr-prpl-eb-cs-port": "wsr-prpl-eb-cs",
    "wsr-hedged-cs-port": "wsr-hedged-cs",
    "wsr-hedged-cs-mixture-port": "wsr-hedged-cs-mixture",
}
SLOW = {"wsr-hedged-cs", "wsr-hedged-cs-mixture"}  # confseq's grid: about 0.1 s per path
UNIT = bench.Context(bounds=(0.0, 1.0))
STEP_PORT = (1.0 - 2e-6) / 4000.0  # the ported grid's spacing
STEP_CONFSEQ = 1e-3


def _available(names):
    return [n for n in names if bench.get_method(n).available]


def _paths(law_name, reps, horizon, seed):
    return bench.get_law(law_name).sample(np.random.default_rng(seed), reps, horizon)


def _ctx(horizon, bounds=(0.0, 1.0)):
    return bench.Context(bounds=bounds, horizon=horizon)


# ── the source's routines, transcribed directly ─────────────────────────────
def _source_hedged(x, alpha, *, grid, mixture, c=0.5, theta=0.5):
    """Hedged-capital set at the last observation: running maximum of the statistic on the grid, then hull."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    t = np.arange(1, n + 1, dtype=np.float64)
    muhat = (0.5 + np.cumsum(x)) / (t + 1.0)
    sig = (0.25 + np.cumsum((x - muhat) ** 2)) / (t + 1.0)
    sig_prev = np.concatenate(([0.25], sig[:-1]))
    lam = np.sqrt(2.0 * np.log(2.0 / alpha) / (sig_prev * t * np.log1p(t)))
    ms = np.linspace(1e-6, 1 - 1e-6, grid)
    lp = np.minimum(np.abs(lam)[:, None], c / ms[None, :])
    lm = np.minimum(np.abs(lam)[:, None], c / (1.0 - ms[None, :]))
    d = x[:, None] - ms[None, :]
    lkp = np.cumsum(np.log1p(lp * d), axis=0)
    lkm = np.cumsum(np.log1p(-lm * d), axis=0)
    combine = np.logaddexp if mixture else np.maximum
    stat = combine(np.log(theta) + lkp, np.log1p(-theta) + lkm).max(axis=0)
    ok = stat < np.log(1.0 / alpha)
    if not ok.any():
        return math.nan, math.nan
    idx = np.flatnonzero(ok)
    return float(ms[idx[0]]), float(ms[idx[-1]])


def _source_prpl_eb(x, alpha, c=0.5):
    """The PrPl empirical-Bernstein sequence for one path, with the running intersection."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    t = np.arange(1, n + 1, dtype=np.float64)
    muhat = (0.5 + np.cumsum(x)) / (t + 1.0)
    sig = (0.25 + np.cumsum((x - muhat) ** 2)) / (t + 1.0)
    muhat_prev = np.concatenate(([0.5], muhat[:-1]))
    sig_prev = np.concatenate(([0.25], sig[:-1]))
    lam = np.minimum(np.sqrt(2.0 * np.log(2.0 / alpha) / (sig_prev * t * np.log1p(t))), c)
    v = 4.0 * (x - muhat_prev) ** 2
    psi = (-np.log1p(-lam) - lam) / 4.0
    num = np.cumsum(lam * x)
    den = np.cumsum(lam)
    marg = (np.log(2.0 / alpha) + np.cumsum(v * psi)) / den
    lo = np.maximum.accumulate(num / den - marg)
    hi = np.minimum.accumulate(num / den + marg)
    return np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)


# ── registrations ───────────────────────────────────────────────────────────
def test_the_family_is_registered_with_its_facts():
    for name in FAMILY:
        m = bench.get_method(name)
        assert m.kind == "sequence" and m.guarantee == "time-uniform"
        assert m.assumes == ("bounded",) and "bounds" in m.needs and m.knowledge == "range"
        assert m.dependence == "martingale" and m.running_intersection
        assert m.translation_equivariant and m.scale_equivariant and m.symmetric
        assert not m.nested_in_alpha and not m.all_levels
        public = " ".join((m.name, m.reference, m.implementation, m.notes, m.label))
        assert not re.search(r"\bP\d{1,3}\b|\bE\d{4,5}\b|brain[v]ac|wiki[_]papers|releases/", public, re.I), name
    for port, published in PORTS.items():
        m = bench.get_method(port)
        assert m.variant == "replication" and m.variant_of == published
        assert m.implementation.startswith("transcribed:") and not m.requires
        assert bench.get_method(published).implementation.startswith("published: confseq.")
    assert bench.get_method("wsr-hedged-cs").variant == "published-default"
    assert bench.get_method("wsr-hedged-cs-mixture").variant_of == "wsr-hedged-cs"
    assert bench.get_method("conjmix-empbern-cs-full-alpha").variant_of == "conjmix-empbern-cs"
    for name in ("conjmix-hoeffding-cs", "conjmix-empbern-cs", "conjmix-empbern-cs-full-alpha"):
        m = bench.get_method(name)
        assert m.horizon_tuned and "horizon" in m.needs
    for name in FAMILY:
        if not name.endswith("-port"):
            assert bench.get_method(name).requires == ("confseq",)


# ── the ports against the source's routines ─────────────────────────────────
@pytest.mark.parametrize("law_name", ["beta-2-5", "bernoulli-0.3", "beta-0.5-0.5", "bernoulli-0.01"])
def test_prpl_eb_port_equals_the_source_routine(law_name):
    x = _paths(law_name, 6, 150, 3)
    for alpha in (0.5, 0.1, 0.01):
        lo, hi = bs.prpl_eb_bounds(x, alpha)
        for i in range(x.shape[0]):
            slo, shi = _source_prpl_eb(x[i], alpha)
            assert np.array_equal(lo[i], slo) and np.array_equal(hi[i], shi)


@pytest.mark.parametrize("mixture", [False, True], ids=["max", "mixture"])
def test_hedged_port_equals_the_grid_routine_at_every_time(mixture):
    rng = np.random.default_rng(20261106)
    draws = {
        "bernoulli-0.3": (rng.random(50) < 0.3).astype(float),
        "bernoulli-0.03": (rng.random(50) < 0.03).astype(float),
        "beta-2-5": rng.beta(2, 5, 50),
        "beta-0.5-0.5": rng.beta(0.5, 0.5, 50),
        "beta-30-30": rng.beta(30, 30, 50),
    }
    for x in draws.values():
        for alpha in (0.5, 0.1, 0.01):
            lo, hi = bs.hedged_capital_bounds(x, alpha, mixture=mixture, grid=201)
            for t in range(1, x.size + 1):
                ref = _source_hedged(x[:t], alpha, grid=201, mixture=mixture)
                assert (lo[0, t - 1], hi[0, t - 1]) == ref or (math.isnan(ref[0]) and np.isnan(lo[0, t - 1]))
    # and at the registered grid, on two paths of 30
    for x in (draws["beta-2-5"][:30], draws["bernoulli-0.3"][:30]):
        lo, hi = bs.hedged_capital_bounds(x, 0.05, mixture=mixture)
        for t in (1, 7, 15, 30):
            assert (lo[0, t - 1], hi[0, t - 1]) == _source_hedged(x[:t], 0.05, grid=bs.HEDGED_GRID, mixture=mixture)


# A Bernoulli(0.05) path met in testing: two early ones, then zeros. On the registered grid every
# candidate is rejected at t = 76.
EMPTYING = np.array([1, 1, 0, 0, 0, 0, 0, 1] + [0] * 72, dtype=np.float64)


def test_an_emptied_port_reports_nan_or_an_inverted_pair():
    for mixture in (False, True):
        for grid in (401, bs.HEDGED_GRID):
            lo, hi = bs.hedged_capital_bounds(EMPTYING, 0.1, mixture=mixture, grid=grid)
            empty = np.isnan(lo[0])
            first = int(np.argmax(empty))
            assert empty.any() and first > 60
            assert empty[first:].all() and np.isnan(hi[0, first:]).all() and not np.isnan(hi[0, :first]).any()
            assert all(math.isnan(v) for v in _source_hedged(EMPTYING[: first + 1], 0.1, grid=grid, mixture=mixture))
            last = _source_hedged(EMPTYING[:first], 0.1, grid=grid, mixture=mixture)
            assert last == (lo[0, first - 1], hi[0, first - 1])
            ilo, ihi = bs.hedged_capital_bounds(EMPTYING, 0.1, mixture=mixture, grid=grid, empty="inverted")
            assert np.array_equal(ilo[0, :first], lo[0, :first]) and np.array_equal(ihi[0, :first], hi[0, :first])
            assert np.all(ilo[0, first:] == last[1]) and np.all(ihi[0, first:] == last[0] - 1e-9)
            assert np.all(ilo[0, first:] > ihi[0, first:])  # inverted even after a one-point set
    name = "wsr-hedged-cs-port"
    rlo, rhi = bench.get_method(name).sequence(EMPTYING[None, :], 0.1, UNIT)
    assert np.isfinite(rlo).all() and rlo[0, -1] > rhi[0, -1]


def test_confseq_and_the_port_both_report_an_empty_set_inverted():
    pytest.importorskip("confseq")
    for name in ("wsr-hedged-cs", "wsr-hedged-cs-mixture"):
        clo, chi = bench.get_method(name).sequence(EMPTYING[None, :], 0.1, UNIT)
        plo, phi = bench.get_method(name + "-port").sequence(EMPTYING[None, :], 0.1, UNIT)
        assert np.isfinite(clo).all() and np.isfinite(chi).all()
        c_empty, p_empty = clo[0] > chi[0], plo[0] > phi[0]
        assert c_empty.any() and p_empty.any()
        c0, p0 = int(np.argmax(c_empty)), int(np.argmax(p_empty))
        assert c_empty[c0:].all() and p_empty[p0:].all() and p0 <= c0  # the narrower port empties first
        assert np.all(clo[0, :p0] <= plo[0, :p0] + 1e-12) and np.all(phi[0, :p0] <= chi[0, :p0] + 1e-12)


def test_ports_reject_out_of_range_arguments():
    with pytest.raises(ValueError, match="truncation"):
        bs.prpl_eb_bounds(np.full((1, 5), 0.5), 0.1, c=1.0)
    with pytest.raises(ValueError, match="theta"):
        bs.hedged_capital_bounds(np.full((1, 5), 0.5), 0.1, theta=0.0)
    m = bench.get_method("wsr-prpl-eb-cs-port")
    with pytest.raises(ValueError, match="outside the stated support"):
        m.sequence(np.full((1, 5), 1.5), 0.1, UNIT)


# ── confseq: the registrations are the published calls ─────────────────────
@pytest.mark.slow
def test_confseq_registrations_make_the_published_calls():
    pytest.importorskip("confseq")
    from confseq.betting import betting_cs, hedged_cs
    from confseq.betting_strategies import lambda_predmix_eb
    from confseq.conjmix_bounded import (
        conjmix_empbern_lower_cs,
        conjmix_empbern_twosided_cs,
        conjmix_hoeffding_twosided_cs,
    )
    from confseq.predmix import predmix_empbern_twosided_cs, predmix_hoeffding_cs

    a, b, alpha = -1.0, 3.0, 0.1
    x = a + (b - a) * _paths("beta-2-5", 1, 60, 8)[0]
    z = np.clip((x - a) / (b - a), 0.0, 1.0)  # what each registration hands to confseq
    horizon = z.size

    def mixture(y):
        return betting_cs(
            y,
            lambdas_fns_positive=[lambda yy, m: lambda_predmix_eb(yy, alpha=alpha / 2)],
            lambdas_fns_negative=[lambda yy, m: lambda_predmix_eb(yy, alpha=alpha / 2)],
            alpha=alpha, breaks=1000, running_intersection=True, convex_comb=True, theta=0.5, trunc_scale=0.5,
            m_trunc=True,
        )

    def full_alpha(y):
        def side(u):
            return conjmix_empbern_lower_cs(u, v_opt=horizon / 4, alpha=alpha, running_intersection=True)

        return side(y), 1 - side(1 - y)

    calls = {
        "wsr-hedged-cs": lambda y: hedged_cs(y, alpha=alpha),
        "wsr-hedged-cs-mixture": mixture,
        "wsr-prpl-eb-cs": lambda y: predmix_empbern_twosided_cs(y, alpha=alpha, truncation=0.5,
                                                                running_intersection=True),
        "wsr-prpl-hoeffding-cs": lambda y: predmix_hoeffding_cs(y, alpha=alpha, truncation=1, running_intersection=True),
        "conjmix-hoeffding-cs": lambda y: conjmix_hoeffding_twosided_cs(y, t_opt=horizon, alpha=alpha,
                                                                        running_intersection=True),
        "conjmix-empbern-cs": lambda y: conjmix_empbern_twosided_cs(y, v_opt=horizon / 4, alpha=alpha,
                                                                    running_intersection=True),
        "conjmix-empbern-cs-full-alpha": full_alpha,
    }
    assert set(calls) == set(FAMILY) - set(PORTS)
    for name, call in calls.items():
        lo, hi = bench.get_method(name).sequence(x[None, :], alpha, _ctx(horizon, (a, b)))
        plo, phi = call(z)
        assert np.array_equal(lo[0], a + (b - a) * np.asarray(plo)), name
        assert np.array_equal(hi[0], a + (b - a) * np.asarray(phi)), name


# ── confseq against the ports ───────────────────────────────────────────────
@pytest.mark.parametrize("name", ["wsr-hedged-cs", "wsr-hedged-cs-mixture"])
def test_confseq_hedged_contains_the_port_within_both_grids(name):
    pytest.importorskip("confseq")
    published, port = bench.get_method(name), bench.get_method(name + "-port")
    slack = STEP_CONFSEQ + STEP_PORT + 1e-9
    for law_name, alpha in (("beta-2-5", 0.1), ("bernoulli-0.3", 0.05), ("beta-0.5-0.5", 0.2)):
        x = _paths(law_name, 1, 60, 12)
        clo, chi = published.sequence(x, alpha, UNIT)
        plo, phi = port.sequence(x, alpha, UNIT)
        assert not np.isnan(plo).any()
        assert np.all(clo <= plo + 1e-12) and np.all(plo - clo <= slack), law_name
        assert np.all(phi <= chi + 1e-12) and np.all(chi - phi <= slack), law_name


def test_prpl_eb_bets_and_bounds_agree_with_confseq_given_the_source_centering():
    pytest.importorskip("confseq")
    from confseq.betting_strategies import lambda_predmix_eb
    from confseq.predmix import predmix_lower_cs

    def lower(y, v, alpha):
        return predmix_lower_cs(
            y,
            v=v,
            lambdas_fn=lambda yy: lambda_predmix_eb(yy, truncation=0.5, alpha=alpha / 2),
            psi_fn=lambda lam: -np.log(1 - lam) - lam,
            alpha=alpha / 2,
            running_intersection=True,
        )

    for law_name in ("beta-2-5", "bernoulli-0.3", "uniform-0-1"):
        z = _paths(law_name, 1, 300, 21)[0]
        t = np.arange(1, z.size + 1)
        mu = (0.5 + np.cumsum(z)) / (t + 1)
        v = (z - np.append(0.5, mu[:-1])) ** 2  # the source's centering
        for alpha in (0.1, 0.01):
            lam = lambda_predmix_eb(z, truncation=0.5, alpha=alpha / 2)
            assert np.allclose(lam, np.minimum(bs.wsr_bets(z, alpha), 0.5), rtol=1e-12, atol=0)
            lo, hi = bs.prpl_eb_bounds(z, alpha)
            assert np.allclose(lower(z, v, alpha), lo[0], rtol=0, atol=1e-12)
            assert np.allclose(1 - lower(1 - z, v, alpha), hi[0], rtol=0, atol=1e-12)
        # with confseq's own centering (the plain running mean, from 0) the sets differ, both valid
        clo, chi = bench.get_method("wsr-prpl-eb-cs").sequence(z[None, :], 0.1, UNIT)
        assert not np.allclose(clo, bs.prpl_eb_bounds(z, 0.1)[0])


# ── the conjugate mixtures ──────────────────────────────────────────────────
def _empbern_pieces(z):
    t = np.arange(1, z.size + 1)
    mu = np.cumsum(z) / t
    v = np.cumsum((z - np.append(0.5, mu[:-1])) ** 2)
    return t, mu, v


def test_conjmix_empbern_as_shipped_spends_half_its_level():
    pytest.importorskip("confseq")
    from confseq.boundaries import gamma_exponential_log_mixture, gamma_exponential_mixture_bound

    z = _paths("beta-2-5", 1, 200, 4)[0]
    t, mu, v = _empbern_pieces(z)
    v_opt = z.size / 4
    shipped = bench.get_method("conjmix-empbern-cs").sequence(z[None, :], 0.1, _ctx(z.size))
    full = bench.get_method("conjmix-empbern-cs-full-alpha").sequence(z[None, :], 0.1, _ctx(z.size))
    for (lo, hi), level in ((shipped, 0.1 / 4), (full, 0.1 / 2)):
        u = gamma_exponential_mixture_bound(v, alpha=level, v_opt=v_opt, c=1, alpha_opt=level)
        # confseq's compiled boundary and this recomputation agree to rounding (1.1e-16 apart on Linux, 2026-11-07)
        assert np.allclose(lo[0], np.maximum.accumulate(np.maximum(mu - u / t, 0)), rtol=0, atol=1e-12)
        # the boundary at level a is where the one-sided gamma-exponential mixture reaches 1/a
        mix = gamma_exponential_log_mixture(u, v, v_opt=v_opt, c=1, alpha_opt=level)
        assert np.allclose(mix, math.log(1 / level), rtol=0, atol=1e-8)
    assert np.all(full[0] >= shipped[0]) and np.all(full[1] <= shipped[1])
    assert np.any(full[1] - full[0] < shipped[1] - shipped[0])


def test_conjmix_empbern_survives_an_intrinsic_time_of_zero():
    pytest.importorskip("confseq")
    from confseq.conjmix_bounded import conjmix_empbern_lower_cs, conjmix_empbern_twosided_cs

    tail = _paths("beta-2-5", 1, 80, 5)[0]
    z = np.concatenate(([0.5, 0.5], tail))  # V_1 = V_2 = 0: confseq's root finder raises
    with pytest.raises(RuntimeError):
        conjmix_empbern_twosided_cs(z, v_opt=z.size / 4, alpha=0.1, running_intersection=True)
    for name in ("conjmix-empbern-cs", "conjmix-empbern-cs-full-alpha"):
        lo, hi = bench.get_method(name).sequence(z[None, :], 0.1, _ctx(z.size))
        assert np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo <= hi)
    # where confseq runs, the floored composition is confseq's, entry for entry
    for a in (0.1, 0.05):
        assert abs(tail[0] - 0.5) > 1e-3
        assert np.array_equal(
            bs._conjmix_floored_lower(tail, tail.size / 4, a),
            conjmix_empbern_lower_cs(tail, v_opt=tail.size / 4, alpha=a, running_intersection=True),
        )


def test_conjmix_hoeffding_boundary_is_where_the_normal_mixture_reaches_one_over_alpha():
    pytest.importorskip("confseq")
    from confseq.boundaries import normal_log_mixture, normal_mixture_bound

    z = _paths("bernoulli-0.3", 1, 120, 9)[0]
    horizon, alpha = z.size, 0.05
    t = np.arange(1, horizon + 1)
    mu = np.cumsum(z) / t
    u = normal_mixture_bound(t / 4, alpha=alpha, v_opt=horizon / 4, alpha_opt=alpha, is_one_sided=False)
    mix = normal_log_mixture(u, t / 4, v_opt=horizon / 4, alpha_opt=alpha, is_one_sided=False)
    assert np.allclose(mix, math.log(1 / alpha), rtol=0, atol=1e-8)
    lo, hi = bench.get_method("conjmix-hoeffding-cs").sequence(z[None, :], alpha, _ctx(horizon))
    assert np.allclose(lo[0], np.maximum.accumulate(np.maximum(mu - u / t, 0)), rtol=0, atol=1e-14)
    assert np.allclose(hi[0], np.minimum.accumulate(np.minimum(mu + u / t, 1)), rtol=0, atol=1e-14)
    # the sub-Gaussian family's horizon-tuned normal mixture at proxy 1/2 is the same boundary
    other = [m for m in bench.list_methods() if m.name == "confseq-normal-mixture-horizon-cs" and m.available]
    if other:
        ctx = bench.Context(bounds=(0.0, 1.0), proxy=0.5, horizon=horizon)
        nlo, nhi = other[0].sequence(z[None, :], alpha, ctx)
        assert np.allclose(lo, np.maximum.accumulate(np.maximum(nlo, 0), axis=1), rtol=0, atol=1e-14)
        assert np.allclose(hi, np.minimum.accumulate(np.minimum(nhi, 1), axis=1), rtol=0, atol=1e-14)


# ── declared properties, on data ────────────────────────────────────────────
@pytest.mark.slow
def test_running_intersection_order_and_support():
    for name in _available(FAMILY):
        m = bench.get_method(name)
        reps = 1 if name in SLOW else 20
        for law_name in ("beta-2-5",) if name in SLOW else ("beta-2-5", "bernoulli-0.05"):
            law = bench.get_law(law_name)
            x = law.sample(np.random.default_rng(31), reps, 80)
            lo, hi = m.sequence(x, 0.1, law.context(horizon=80))
            assert np.isfinite(lo).all() and np.isfinite(hi).all(), name
            assert np.all(np.diff(lo, axis=1) >= -1e-12) and np.all(np.diff(hi, axis=1) <= 1e-12), name
            assert np.all(lo >= law.bounds[0]) and np.all(hi <= law.bounds[1]), name
            # an empty set has its lower end above its upper end, and stays empty
            empty = lo > hi
            assert np.all(empty[:, 1:] >= empty[:, :-1]), name


@pytest.mark.slow
def test_symmetry_and_scale():
    law = bench.get_law("beta-2-5")
    for name in _available(FAMILY):
        m = bench.get_method(name)
        x = law.sample(np.random.default_rng(6), 1 if name in SLOW else 8, 70)
        lo, hi = m.sequence(x, 0.1, _ctx(70))
        rlo, rhi = m.sequence(-x, 0.1, _ctx(70, (-1.0, 0.0)))
        assert np.allclose(rlo, -hi, rtol=0, atol=1e-9) and np.allclose(rhi, -lo, rtol=0, atol=1e-9), name
        slo, shi = m.sequence(3.0 * x + 2.0, 0.1, _ctx(70, (2.0, 5.0)))
        assert np.allclose(slo, 3.0 * lo + 2.0, rtol=0, atol=1e-9), name
        assert np.allclose(shi, 3.0 * hi + 2.0, rtol=0, atol=1e-9), name


@pytest.mark.slow
def test_sequences_are_causal():
    for name in _available(FAMILY):
        m = bench.get_method(name)
        x = _paths("beta-2-5", 1 if name in SLOW else 5, 60, 14)
        y = x.copy()
        y[:, 40:] = 1.0 - y[:, 40:]
        a, b = m.sequence(x, 0.1, _ctx(60))
        c, d = m.sequence(y, 0.1, _ctx(60))
        assert np.array_equal(a[:, :40], c[:, :40]) and np.array_equal(b[:, :40], d[:, :40]), name


@pytest.mark.slow
def test_sets_nest_in_practice_at_well_separated_levels():
    # not promised (the bets depend on alpha), but true on every path tried
    for name in _available(FAMILY):
        m = bench.get_method(name)
        reps = 1 if name in SLOW else 15
        pairs = ((0.2, 0.02),) if name in SLOW else ((0.2, 0.02), (0.1, 0.05))
        for law_name in ("bernoulli-0.3",) if name in SLOW else ("bernoulli-0.3", "beta-2-5"):
            x = _paths(law_name, reps, 100, 2)
            for wide, narrow in pairs:
                lo1, hi1 = m.sequence(x, wide, _ctx(100))
                lo2, hi2 = m.sequence(x, narrow, _ctx(100))
                assert np.all(lo2 <= lo1 + 1e-12) and np.all(hi2 >= hi1 - 1e-12), (name, law_name, wide)


# ── the runner ──────────────────────────────────────────────────────────────
@pytest.mark.slow
def test_the_runner_scores_the_family():
    fast = [n for n in _available(FAMILY) if n not in SLOW]
    alpha, reps = 0.1, 120
    rows = bench.run(fast, ["bernoulli-0.3", "beta-2-5"], kind="sequence", horizon=150, alpha=[alpha],
                     reps=reps, seed=7, on_error="raise")
    assert len(rows) == 2 * len(fast)
    floor = alpha + 4 * math.sqrt(alpha * (1 - alpha) / reps)
    for r in rows:
        assert r["exit_status"] == "ok" and r["measurements"]["miscoverage"] <= floor, r["cell_id"]
    slow = [n for n in _available(FAMILY) if n in SLOW]
    if slow:  # one tiny cell each: the grid methods run through the runner
        rows = bench.run(slow, ["beta-2-5"], kind="sequence", horizon=20, alpha=[alpha], reps=2, seed=7,
                         on_error="raise")
        assert [r["exit_status"] for r in rows] == ["ok"] * len(slow)
