"""Fast checks of the heavy-tail comparators in ``conf_fiber.bench.methods.heavy_tails``.

The references here are independent transcriptions of the sources' displays,
inverted by plain scalar bisection: Catoni (2012), Proposition 2.4; Wang and
Ramdas (2023), eqs. (46), (49) and (50); Chen, Jin, Li and Xu (2021),
Theorem 2.6 and hypothesis (2.14); Bubeck, Cesa-Bianchi and Lugosi (2013),
Lemma 2. The registered code uses vectorized safeguarded Newton with warm
starts, so agreement checks the root-finding, the warm starts, the chunking
and the outward rounding. Closed forms pin the symmetric cases, the first time
of the sequence, the block counts and the thresholds where a source's
condition fails. The rest check the declared properties, coverage on
heavy-tailed laws, and how the bound on the moment is read from the context.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from conf_fiber import bench
from conf_fiber.bench.methods import heavy_tails as ht
from conf_fiber.bench.runner import compatible

FIXED = ["catoni-ci", "p-catoni-ci-p2", "p-catoni-ci-p1.5", "chen-catoni-ci-p1.5", "median-of-means-ci-p2",
         "median-of-means-ci-p1.5"]
SEQUENCES = ["p-catoni-cs-p2", "p-catoni-cs-p1.5", "p-catoni-cs-p2-ri", "p-catoni-cs-p1.5-ri"]
ORDER = {"catoni-ci": 2.0, "chen-catoni-ci-p1.5": 1.5}


def _order(name: str) -> float:
    return ORDER.get(name, 1.5 if name.split("-ri")[0].endswith("p1.5") else 2.0)


# ── references, transcribed from the sources' displays ──────────────────────
def _phi_ref(z, p):
    # Wang and Ramdas (2023), eq. (46), as displayed
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = np.log(1.0 + z[pos] + z[pos] ** p / p)
    neg = ~pos
    out[neg] = -np.log(1.0 - z[neg] + (-z[neg]) ** p / p)
    return out


def _bisect(fun, level, lo, hi, iters=100):
    # fun decreasing; returns the final bracket [a, b] with fun(a) >= level > fun(b)
    step = 1.0
    while fun(lo) < level:
        lo -= step
        step *= 2.0
    step = 1.0
    while fun(hi) >= level:
        hi += step
        step *= 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fun(mid) >= level:
            lo = mid
        else:
            hi = mid
    return lo, hi


def _level_set_ref(x, lam, p, level):
    def f(m):
        return float(_phi_ref(lam * (x - m), p).sum())

    a = _bisect(f, level, x.min() - 1.0, x.max() + 1.0)
    b = _bisect(f, -level, x.min() - 1.0, x.max() + 1.0)
    return a, b


def _p_catoni_ci_ref(x, alpha, p, v):
    n, big_l = x.size, math.log(2.0 / alpha)
    lam = 0.5 * (2.0 * p * big_l / (n * v)) ** (1.0 / p)
    return _level_set_ref(x, np.full(n, lam), p, n * v * lam**p / p + big_l)


def _p_catoni_cs_ref(x, alpha, p, v, t):
    big_l = math.log(2.0 / alpha)
    i = np.arange(1, t + 1, dtype=np.float64)
    lam = 0.5 * (2.0 * p * big_l / (i * v)) ** (1.0 / p)
    return _level_set_ref(x[:t], lam, p, v * np.sum(lam**p) / p + big_l)


def _m_estimate_ref(x, scale, p):
    return _bisect(lambda m: float(_phi_ref(scale * (x - m), p).sum()), 0.0, x.min() - 1.0, x.max() + 1.0)


def _catoni_ref(x, alpha, v):
    n, big_l = x.size, math.log(2.0 / alpha)
    eta = math.sqrt(2.0 * v * big_l / (n - 2.0 * big_l))
    a = math.sqrt(2.0 * big_l / (n * (v + eta**2)))
    t = _m_estimate_ref(x, a, 2.0)
    return (t[0] - eta, t[1] - eta), (t[0] + eta, t[1] + eta)


def _chen_ref(x, alpha, p, v):
    n, big_l = x.size, math.log(2.0 / alpha)  # log(1/epsilon), epsilon = alpha/2
    beta = 0.5 * (2.0 * p * big_l / (n * v)) ** (1.0 / p)
    r = 2.0 * (2.0 * p * big_l / n) ** ((p - 1.0) / p) * v ** (1.0 / p) / (
        p - (2.0 * p * big_l / (n * v)) ** ((p - 1.0) / p)
    )
    t = _m_estimate_ref(x, beta, p)
    return (t[0] - r, t[1] - r), (t[0] + r, t[1] + r)


def _samples():
    rng = np.random.default_rng(20261106)
    return {
        "student-3": rng.standard_t(3, size=(4, 160)),
        "lognormal": np.exp(rng.standard_normal((4, 160))),
        "bernoulli": (rng.random((4, 160)) < 0.2).astype(float),
        "narrow": 5.0 + 1e-3 * rng.standard_normal((4, 160)),
    }


def _close_and_outward(got_lo, got_hi, ref_lo, ref_hi, scale):
    # ref_lo = (a, b): a bracket of the exact lower end; got_lo must lie at or below it and near it
    tol = 1e-9 * scale
    assert got_lo <= ref_lo[1] + 1e-15 * scale
    assert got_lo >= ref_lo[0] - tol
    assert got_hi >= ref_hi[0] - 1e-15 * scale
    assert got_hi <= ref_hi[1] + tol


# ── the influence function and the moment bound ─────────────────────────────
@pytest.mark.parametrize("p", [1.1, 1.25, 1.5, 1.8, 2.0])
def test_influence_function_is_the_widest_admissible_one(p):
    z = np.linspace(-30.0, 30.0, 4001)
    phi = ht.p_catoni_influence(z, p)
    assert np.allclose(phi, _phi_ref(z, p), rtol=1e-14, atol=1e-15)
    assert np.allclose(phi, -ht.p_catoni_influence(-z, p), rtol=0, atol=0)  # odd
    assert np.all(np.diff(phi) > 0)  # strictly increasing
    # the admissible band of Chen et al. (2.1): -log(1 - z + |z|^p/p) <= phi <= log(1 + z + |z|^p/p)
    assert np.all(phi <= np.log(1.0 + z + np.abs(z) ** p / p) + 1e-15)
    assert np.all(phi >= -np.log(1.0 - z + np.abs(z) ** p / p) - 1e-15)
    _, d = ht._phi_dphi(z, p)
    h = 1e-6
    fd = (ht.p_catoni_influence(z + h, p) - ht.p_catoni_influence(z - h, p)) / (2.0 * h)
    away = np.abs(z) > 1e-3
    assert np.allclose(d[away], fd[away], rtol=1e-6, atol=1e-9)


def test_moment_bound_reads_the_order_or_the_tightest_lyapunov_bound():
    law = bench.get_law("student-5")  # orders 2, 3, 4
    nu = 5.0
    exact = {
        p: nu ** (p / 2.0) * math.gamma((p + 1.0) / 2.0) * math.gamma((nu - p) / 2.0)
        / (math.sqrt(math.pi) * math.gamma(nu / 2.0))
        for p in (1.5, 2.0)
    }
    assert ht.moment_bound(law.moments, 2.0) == law.moments[2.0]
    assert exact[2.0] == pytest.approx(law.moments[2.0], rel=1e-12)
    v15 = ht.moment_bound(law.moments, 1.5)
    assert v15 == pytest.approx(law.moments[2.0] ** 0.75, rel=1e-15)  # from the smallest higher order
    assert exact[1.5] < v15 < law.moments[3.0] ** 0.5  # valid, and tighter than the bound from order 3
    with pytest.raises(ValueError, match="order 2.5"):
        ht.moment_bound({1.0: 0.8, 2.0: 1.0}, 2.5)
    assert ht.moment_bound({"2.0": 3.0}, 2.0) == 3.0  # keys as strings, as a row stores them


def test_methods_read_the_bound_from_the_context():
    x = np.random.default_rng(3).standard_t(4, size=(5, 90))
    m2, m3 = 2.0, 4.7
    ctx = bench.Context(moments={2.0: m2, 3.0: m3})
    lo, hi = bench.get_method("p-catoni-ci-p1.5").interval(x, 0.05, ctx)
    lo2, hi2 = ht.p_catoni_interval(x, 0.05, 1.5, m2**0.75)
    assert np.array_equal(lo, lo2) and np.array_equal(hi, hi2)
    lo, hi = bench.get_method("catoni-ci").interval(x, 0.05, ctx)
    lo2, hi2 = ht.catoni_interval(x, 0.05, m2)
    assert np.array_equal(lo, lo2) and np.array_equal(hi, hi2)
    with pytest.raises(ValueError, match="order 1.5"):
        bench.get_method("median-of-means-ci-p1.5").interval(x, 0.05, bench.Context(moments={1.2: 1.0}))
    with pytest.raises(ValueError, match="moments"):
        bench.get_method("catoni-ci").interval(x, 0.05, bench.Context())


def test_registration_facts():
    for name in FIXED + SEQUENCES:
        m = bench.get_method(name)
        d = m.describe()
        assert d["knowledge"] == "moment" and not m.oracle
        assert m.min_moment_order == _order(name)
        assert m.guarantee_class == ("time-uniform" if m.kind == "sequence" else "fixed-n")
        assert m.implementation.startswith("transcribed:")
        assert m.guarantee_ref and m.guarantee_status == "proved-in-source"
        assert m.translation_equivariant and m.symmetric and not m.nested_in_alpha
    for p in ("2", "1.5"):
        ri = bench.get_method(f"p-catoni-cs-p{p}-ri")
        assert ri.variant_of == f"p-catoni-cs-p{p}" and ri.variant == "favorable" and ri.running_intersection
    assert bench.get_method("chen-catoni-ci-p1.5").scale_equivariant is False


def test_a_law_without_a_high_enough_order_is_incompatible():
    law = bench.Law(name="heavy-test", mean=0.0, sampler=lambda rng, size: rng.standard_t(1.8, size),
                    satisfies=("finite-variance",), moments={1.2: 1.0})
    ok, why = compatible(bench.get_method("p-catoni-ci-p1.5"), law)
    assert not ok and "1.5" in why
    assert compatible(bench.get_method("p-catoni-ci-p1.5"), bench.get_law("lognormal-1"))[0]


# ── agreement with the references ───────────────────────────────────────────
@pytest.mark.parametrize("alpha", [0.1, 0.01])
@pytest.mark.parametrize("n", [25, 160])
def test_fixed_n_intervals_match_the_references(alpha, n):
    for xs in _samples().values():
        x = xs[:, :n]
        scale = float(np.ptp(x)) + 1.0
        for p, v in ((2.0, 1.3), (1.5, 0.9)):
            lo, hi = ht.p_catoni_interval(x, alpha, p, v)
            for i in range(x.shape[0]):
                a, b = _p_catoni_ci_ref(x[i], alpha, p, v)
                _close_and_outward(lo[i], hi[i], a, b, scale)
        lo, hi = ht.catoni_interval(x, alpha, 1.3)
        if n > 2.0 * math.log(2.0 / alpha):
            for i in range(x.shape[0]):
                a, b = _catoni_ref(x[i], alpha, 1.3)
                _close_and_outward(lo[i], hi[i], a, b, scale)
        v = 0.6
        lo, hi = ht.chen_catoni_interval(x, alpha, 1.5, v)
        if ht.chen_catoni_condition(n, alpha, 1.5, v):
            for i in range(x.shape[0]):
                a, b = _chen_ref(x[i], alpha, 1.5, v)
                _close_and_outward(lo[i], hi[i], a, b, scale)
        else:
            assert np.all(np.isneginf(lo)) and np.all(np.isposinf(hi))


@pytest.mark.parametrize(("p", "v"), [(2.0, 1.3), (1.5, 0.9), (1.25, 2.0)])
def test_sequence_matches_a_fresh_solve_at_every_time(p, v):
    # every column is a warm-started Newton solve; the reference solves each time from scratch
    for xs in _samples().values():
        x = xs[:1, :30]
        scale = float(np.ptp(x)) + 1.0
        lo, hi = ht.p_catoni_sequence(x, 0.05, p, v)
        for i in range(x.shape[0]):
            for t in range(1, 31):
                a, b = _p_catoni_cs_ref(x[i], 0.05, p, v, t)
                _close_and_outward(lo[i, t - 1], hi[i, t - 1], a, b, scale * 10.0)


def test_sequence_endpoints_are_certified_on_long_paths():
    # outward rounding: the lower end has f >= A_t and the upper end f <= -A_t, at every t
    x = np.random.default_rng(8).standard_t(2.5, size=(3, 400))
    for p, v in ((2.0, 5.0), (1.5, 2.2)):
        lo, hi = ht.p_catoni_sequence(x, 0.05, p, v)
        t = np.arange(1, 401, dtype=np.float64)
        lam = 0.5 * (2.0 * p * math.log(40.0) / (t * v)) ** (1.0 / p)
        level = v * np.cumsum(lam**p) / p + math.log(40.0)
        for j in (0, 1, 9, 99, 399):
            for i in range(3):
                f_lo = _phi_ref(lam[: j + 1] * (x[i, : j + 1] - lo[i, j]), p).sum()
                f_hi = _phi_ref(lam[: j + 1] * (x[i, : j + 1] - hi[i, j]), p).sum()
                assert f_lo >= level[j] and f_hi <= -level[j]
                width = hi[i, j] - lo[i, j]
                inner = _phi_ref(lam[: j + 1] * (x[i, : j + 1] - lo[i, j] - 1e-8 * width), p).sum()
                assert inner < level[j]  # and within 1e-8 of the width of the exact end
                inner = _phi_ref(lam[: j + 1] * (x[i, : j + 1] - hi[i, j] + 1e-8 * width), p).sum()
                assert inner > -level[j]


@pytest.mark.parametrize("p", [2.0, 1.5])
def test_first_time_of_the_sequence_in_closed_form(p):
    # at t = 1 the set is X_1 -/+ u / lambda_1, with phi_p(u) = A_1 = L (1 + 2^(1 - p))
    alpha, v = 0.05, 1.7
    big_l = math.log(2.0 / alpha)
    lam1 = 0.5 * (2.0 * p * big_l / v) ** (1.0 / p)
    c = math.expm1(big_l * (1.0 + 2.0 ** (1.0 - p)))
    u = math.sqrt(1.0 + 2.0 * c) - 1.0 if p == 2.0 else _bisect(lambda w: c - w - w**p / p, 0.0, 0.0, c)[0]
    x = np.array([[0.3, 1.0, -2.0], [-4.0, 0.0, 0.0]])
    lo, hi = ht.p_catoni_sequence(x, alpha, p, v)
    assert np.allclose(lo[:, 0], x[:, 0] - u / lam1, rtol=0, atol=1e-9)
    assert np.allclose(hi[:, 0], x[:, 0] + u / lam1, rtol=0, atol=1e-9)


def test_running_intersection_variant():
    law = bench.get_law("student-3.5")
    x = law.sample(np.random.default_rng(12), 30, 150)
    ctx = law.context(horizon=150)
    for p in ("2", "1.5"):
        lo, hi = bench.get_method(f"p-catoni-cs-p{p}").sequence(x, 0.1, ctx)
        lo_r, hi_r = bench.get_method(f"p-catoni-cs-p{p}-ri").sequence(x, 0.1, ctx)
        assert np.array_equal(lo_r, np.maximum.accumulate(lo, axis=1))
        assert np.array_equal(hi_r, np.minimum.accumulate(hi, axis=1))
        assert np.all(np.diff(lo_r, axis=1) >= 0) and np.all(np.diff(hi_r, axis=1) <= 0)
        miss = ((lo > law.mean) | (hi < law.mean)).any(axis=1)
        miss_r = ((lo_r > law.mean) | (hi_r < law.mean)).any(axis=1)
        assert np.array_equal(miss, miss_r)  # the same paths miss


def test_chunked_and_unchunked_computations_agree(monkeypatch):
    x = np.random.default_rng(4).standard_t(3, size=(11, 50))
    full = [ht.p_catoni_interval(x, 0.05, 1.5, 1.1), ht.catoni_interval(x, 0.05, 2.0),
            ht.chen_catoni_interval(x, 0.05, 1.5, 0.7), ht.p_catoni_sequence(x, 0.05, 2.0, 2.0)]
    monkeypatch.setattr(ht, "_BLOCK", 300)  # three rows per chunk
    small = [ht.p_catoni_interval(x, 0.05, 1.5, 1.1), ht.catoni_interval(x, 0.05, 2.0),
             ht.chen_catoni_interval(x, 0.05, 1.5, 0.7), ht.p_catoni_sequence(x, 0.05, 2.0, 2.0)]
    for (a, b), (c, d) in zip(full, small, strict=True):
        assert np.allclose(a, c, rtol=0, atol=1e-9) and np.allclose(b, d, rtol=0, atol=1e-9)


# ── closed forms and the conditions of the sources ──────────────────────────
@pytest.mark.parametrize("name", ["catoni-ci", "median-of-means-ci-p2"])
def test_registered_examples(name):
    m = bench.get_method(name)
    assert m.examples
    for ex in m.examples:
        lo, hi = m.interval(np.asarray(ex["x"])[None, :], ex["alpha"], bench.Context(**ex["ctx"]))
        assert abs(lo[0] - ex["lower"]) <= ex["tol"] and abs(hi[0] - ex["upper"]) <= ex["tol"]


def test_symmetric_samples_center_at_their_point_of_symmetry():
    x = 2.0 + np.array([-3.0, -1.5, -0.25, 0.0, 0.25, 1.5, 3.0] * 8)
    n, alpha, v = x.size, 0.05, 2.0
    big_l = math.log(2.0 / alpha)
    lo, hi = ht.catoni_interval(x, alpha, v)
    eta = math.sqrt(2.0 * v * big_l / (n - 2.0 * big_l))
    assert lo[0] == pytest.approx(2.0 - eta, abs=1e-10) and hi[0] == pytest.approx(2.0 + eta, abs=1e-10)
    v15 = 0.4
    assert ht.chen_catoni_condition(n, alpha, 1.5, v15)
    lo, hi = ht.chen_catoni_interval(x, alpha, 1.5, v15)
    s = (3.0 * big_l / (n * v15)) ** (1.0 / 3.0)
    r = 2.0 * (3.0 * big_l / n) ** (1.0 / 3.0) * v15 ** (2.0 / 3.0) / (1.5 - s)
    assert lo[0] == pytest.approx(2.0 - r, abs=1e-10) and hi[0] == pytest.approx(2.0 + r, abs=1e-10)
    lo, hi = ht.p_catoni_interval(x, alpha, 1.5, v15)
    assert (lo[0] + hi[0]) / 2.0 == pytest.approx(2.0, abs=1e-10)


def test_catoni_needs_more_than_two_log_two_over_alpha_observations():
    alpha = 0.01
    edge = 2.0 * math.log(2.0 / alpha)  # 10.6
    x = np.random.default_rng(1).standard_normal((3, 11))
    lo, hi = ht.catoni_interval(x[:, :10], alpha, 1.0)
    assert np.all(np.isneginf(lo)) and np.all(np.isposinf(hi))
    lo, hi = ht.catoni_interval(x, alpha, 1.0)
    assert x.shape[1] > edge and np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))


@pytest.mark.parametrize(("alpha", "first_n", "k"), [(0.1, 48, 24), (0.05, 60, 30), (0.01, 86, 43)])
def test_median_of_means_block_count(alpha, first_n, k):
    delta = alpha / 2.0
    assert ht.median_of_means_blocks(first_n - 1, alpha) == 0
    assert ht.median_of_means_blocks(first_n, alpha) == k
    assert k >= 8.0 * math.log(1.0 / delta)  # exp(-k/8) <= delta, the lemma's last step
    big = ht.median_of_means_blocks(10_000, alpha)
    assert big == math.floor(1.0 + 8.0 * math.log(1.0 / delta))


def test_median_of_means_by_hand():
    rng = np.random.default_rng(5)
    x = rng.standard_t(3, size=(3, 101))
    alpha, p, v = 0.05, 1.5, 1.9
    k = ht.median_of_means_blocks(101, alpha)  # 30 blocks of 3; the last 11 observations unused
    assert k == 30
    lo, hi = ht.median_of_means_interval(x, alpha, p, v)
    for i in range(3):
        centre = np.median([x[i, 3 * j : 3 * j + 3].mean() for j in range(30)])
        r = (12.0 * v) ** (1.0 / p) * (16.0 * (0.125 + math.log(1.0 / 0.025)) / 101) ** ((p - 1.0) / p)
        assert lo[i] == pytest.approx(centre - r, rel=1e-13) and hi[i] == pytest.approx(centre + r, rel=1e-13)


def test_chen_condition_at_its_threshold():
    alpha, p, v = 0.05, 1.5, 0.3
    edge = ((2.0 * v + 1.0) / p) ** (p / (p - 1.0)) * 2.0 * p * math.log(2.0 / alpha) / v
    n = math.ceil(edge)
    assert ht.chen_catoni_condition(n, alpha, p, v) and not ht.chen_catoni_condition(n - 1, alpha, p, v)
    x = np.random.default_rng(6).standard_t(3, size=(2, n))
    assert np.all(np.isinf(ht.chen_catoni_interval(x[:, :-1], alpha, p, v)[0]))
    assert np.all(np.isfinite(ht.chen_catoni_interval(x, alpha, p, v)[0]))
    with pytest.raises(ValueError, match="1 < p < 2"):
        ht.chen_catoni_interval(x, alpha, 2.0, v)


def test_zero_moment_gives_the_first_observation():
    x = np.full((2, 30), 0.7)
    for lo, hi in (ht.catoni_interval(x, 0.1, 0.0), ht.p_catoni_interval(x, 0.1, 1.5, 0.0),
                   ht.chen_catoni_interval(x, 0.1, 1.5, 0.0)):
        assert np.array_equal(lo, x[:, 0]) and np.array_equal(hi, x[:, 0])
    lo, hi = ht.p_catoni_sequence(x, 0.1, 2.0, 0.0)
    assert np.array_equal(lo, x) and np.array_equal(hi, x)


# ── declared properties ─────────────────────────────────────────────────────
def _scaled_ctx(ctx: bench.Context, c: float) -> bench.Context:
    return bench.Context(moments={q: m * c**q for q, m in ctx.moments.items()})


@pytest.mark.parametrize("name", [m for m in FIXED + SEQUENCES if bench.get_method(m).scale_equivariant])
def test_scale_equivariance(name):
    m = bench.get_method(name)
    law = bench.get_law("lognormal-1")
    x = law.sample(np.random.default_rng(9), 3, 120)
    ctx = law.context(horizon=120)
    call = m.interval if m.kind == "interval" else m.sequence
    for c in (0.01, 7.0):
        lo, hi = call(x, 0.05, ctx)
        lo_c, hi_c = call(c * x, 0.05, _scaled_ctx(ctx, c))
        finite = np.isfinite(lo) & np.isfinite(hi)
        assert np.allclose(lo_c[finite], c * lo[finite], rtol=1e-8, atol=0)
        assert np.allclose(hi_c[finite], c * hi[finite], rtol=1e-8, atol=0)


def test_chen_is_not_scale_equivariant():
    x = np.random.default_rng(10).standard_t(3, size=(2, 400))
    lo, hi = ht.chen_catoni_interval(x, 0.05, 1.5, 1.0)
    c = 3.0
    lo_c, hi_c = ht.chen_catoni_interval(c * x, 0.05, 1.5, c**1.5)
    assert not np.allclose(hi_c - lo_c, c * (hi - lo), rtol=1e-6)


@pytest.mark.parametrize("name", FIXED + SEQUENCES)
def test_reflection(name):
    m = bench.get_method(name)
    law = bench.get_law("student-3.5")
    x = law.sample(np.random.default_rng(11), 3, 100)
    ctx = law.context(horizon=100)
    call = m.interval if m.kind == "interval" else m.sequence
    lo, hi = call(x, 0.1, ctx)
    lo_r, hi_r = call(-x, 0.1, ctx)
    assert np.allclose(lo_r, -hi, rtol=0, atol=1e-8) and np.allclose(hi_r, -lo, rtol=0, atol=1e-8)


# ── coverage on heavy-tailed laws ───────────────────────────────────────────
def test_fixed_n_intervals_cover_on_heavy_tails():
    alpha, reps = 0.1, 300
    floor = 1 - alpha - 4 * math.sqrt(alpha * (1 - alpha) / reps)
    rows = bench.run(FIXED, ["lognormal-1", "lomax-4.5", "student-3.5"], n=[100], alpha=[alpha], reps=reps,
                     seed=7, on_error="raise")
    assert len(rows) == len(FIXED) * 3
    for r in rows:
        meas = r["measurements"]
        assert meas["coverage"] >= floor, r["cell_id"]
        law = bench.get_law(r["config"]["law"])
        applies = r["config"]["method"] != "chen-catoni-ci-p1.5" or ht.chen_catoni_condition(
            100, alpha, 1.5, ht.moment_bound(law.moments, 1.5)
        )
        assert meas["frac_infinite"] == (0.0 if applies else 1.0), r["cell_id"]
    # (2.14) is not scale free: it holds on the Lomax law and fails on the wider two at n = 100
    chen = {r["config"]["law"]: r["measurements"]["frac_infinite"] for r in rows
            if r["config"]["method"] == "chen-catoni-ci-p1.5"}
    assert chen == {"lomax-4.5": 0.0, "lognormal-1": 1.0, "student-3.5": 1.0}


def test_sequences_cover_on_heavy_tails():
    alpha, reps = 0.1, 200
    floor = 1 - alpha - 4 * math.sqrt(alpha * (1 - alpha) / reps)
    rows = bench.run(["p-catoni-cs-p2", "p-catoni-cs-p1.5"], ["student-3.5", "lomax-4.5"], kind="sequence",
                     horizon=150, alpha=[alpha], reps=reps, seed=7, on_error="raise")
    assert len(rows) == 4
    for r in rows:
        assert 1 - r["measurements"]["miscoverage"] >= floor, r["cell_id"]


def test_a_cell_below_a_sources_condition_reports_infinite_sets():
    (row,) = bench.run(["median-of-means-ci-p2"], ["student-5"], n=[40], alpha=[0.1], reps=20, seed=0)
    meas = row["measurements"]
    assert row["exit_status"] == "ok"
    assert meas["coverage"] == 1.0 and meas["frac_infinite"] == 1.0 and meas["mean_width"] is None
