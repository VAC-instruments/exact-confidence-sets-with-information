"""Fast checks of the arXiv:2610.42058 comparators in ``conf_fiber.bench.methods.mtr_unbounded``.

The plug-in checks evaluate the radii at plug-in statistics (pilot variance
``sigma^2 (k - 1)/k``, scoring scatter ``sigma^2 (N - 1)``, running scatter
``sigma^2 (n - 1)``). The reference values are an independent transcription
of the same recipes at the same statistics, to three decimals, and the
paper's printed Tables 1 and 2 with the largest gap that transcription found.
The closed-form checks pin the small-n fallbacks, the normal-mixture radius
and the bet grid. The rest check nesting in alpha, the variants against each
other, and that the replication draws the benchmark's own data.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import integrate

from conf_fiber import bench
from conf_fiber.bench.methods import mtr_unbounded as mu
from conf_fiber.bench.replication import mtr_2610_42058 as rep

LEVELS = (0.10, 0.05, 0.01)

# Table 1, mean width over full-sample Chernoff width, s = 1.
# Order: n = 1000 at levels 0.10, 0.05, 0.01, then n = 10000. (sigma, plug-in, printed, largest gap);
# at sigma = 0.5 the printed two-point row comes first, then the Gaussian row.
TABLE1 = [
    (0.25, (0.630, 0.637, 0.654, 0.468, 0.469, 0.476), (0.630, 0.637, 0.654, 0.468, 0.469, 0.476), 0.0),
    (0.5, (0.765, 0.766, 0.775, 0.650, 0.647, 0.645), (0.765, 0.766, 0.775, 0.650, 0.647, 0.645), 0.0),
    (0.5, (0.765, 0.766, 0.775, 0.650, 0.647, 0.645), (0.767, 0.768, 0.776, 0.650, 0.646, 0.644), 0.002),
    (1.0, (1.186, 1.176, 1.167, 1.138, 1.121, 1.100), (1.189, 1.179, 1.169, 1.140, 1.123, 1.102), 0.003),
    (0.6, (0.839, 0.838, 0.842, 0.737, 0.730, 0.724), (0.845, 0.844, 0.849, 0.738, 0.731, 0.725), 0.007),
]

# Table 2, mean half-width over normal-mixture half-width at n = 100, 1000, 10000.
TABLE2 = [
    (0.5, 0.10, (0.976, 0.641, 0.484), (0.976, 0.641, 0.484)),
    (0.5, 0.05, (1.016, 0.667, 0.497), (1.016, 0.667, 0.497)),
    (0.5, 0.01, (1.105, 0.723, 0.526), (1.105, 0.723, 0.526)),
    (1.0, 0.10, (1.220, 0.990, 0.849), (1.220, 0.990, 0.849)),
    (1.0, 0.05, (1.243, 0.996, 0.880), (1.244, 0.996, 0.880)),
    (1.0, 0.01, (1.304, 1.018, 0.950), (1.305, 1.018, 0.950)),
]

HALF_ULP = 5e-4 + 1e-12  # half a unit in the third decimal


def _plugin_ci(n, sigma, alpha, s=1.0, repair="cubic"):
    k = math.isqrt(n)
    big_n = n - k
    r_q, r_h = mu.mtr_ci_branches(sigma**2 * (k - 1) / k, sigma**2 * (big_n - 1), n, s, alpha, repair=repair)
    return float(r_q), float(r_h)


def _chernoff(n, s, alpha):
    return s * math.sqrt(2.0 * math.log(2.0 / alpha) / n)


# ── the deterministic plug-in check ─────────────────────────────────────────
@pytest.mark.parametrize(("sigma", "plugin", "printed", "gap"), TABLE1)
def test_table1_at_plugin_statistics(sigma, plugin, printed, gap):
    got = []
    for n in (1000, 10000):
        for alpha in LEVELS:
            r_q, r_h = _plugin_ci(n, sigma, alpha)
            got.append(min(r_q, r_h) / _chernoff(n, 1.0, alpha))
    got = np.array(got)
    assert np.all(np.abs(got - plugin) <= HALF_ULP), got
    assert np.all(np.abs(got - printed) <= gap + HALF_ULP), got


@pytest.mark.parametrize(("sigma", "alpha", "plugin", "printed"), TABLE2)
def test_table2_at_plugin_statistics(sigma, alpha, plugin, printed):
    n = np.array([100, 1000, 10000])
    got = mu.mtr_cs_radius(sigma**2 * (n - 1), n, 1.0, alpha) / mu.normal_mixture_radius(n, 1.0, alpha)
    assert np.all(np.abs(got - plugin) <= HALF_ULP), got
    assert np.all(np.abs(got - printed) <= 0.001 + HALF_ULP), got


def test_heat_branch_is_not_selected_at_the_table1_sizes():
    for sigma in (0.25, 0.5, 0.6, 1.0):
        for n in rep.TABLE1_SIZES:
            for alpha in LEVELS:
                r_q, r_h = _plugin_ci(n, sigma, alpha)
                assert r_q < r_h, (sigma, n, alpha)
    rng = np.random.default_rng(2026102801)
    for name in rep.TABLE1_LAWS:
        law = bench.get_law(name)
        for n in (100, 1000):
            vhat, _, q_scat = mu.pilot_statistics(law.sample(rng, 100, n))
            for alpha in LEVELS:
                r_q, r_h = mu.mtr_ci_branches(vhat, q_scat, n, 1.0, alpha)
                assert np.all(r_q < r_h), (name, n, alpha)


def test_heat_branch_is_selected_eventually():
    # The minimum selects the Gaussian branch for large n (Theorem 2.12), but the crossover is far out:
    # between n = 1e16 and 1e18 at sigma = s/2, alpha = 0.05.
    r_q, r_h = _plugin_ci(10**16, 0.5, 0.05)
    assert r_q < r_h
    r_q, r_h = _plugin_ci(10**18, 0.5, 0.05)
    assert r_h < r_q


# ── closed forms ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n", [1, 2, 3])
def test_chernoff_and_chebyshev_below_four(n):
    rng = np.random.default_rng(n)
    law = bench.get_law("gaussian-0.5-s1")
    x = law.sample(rng, 5, n)
    ctx = law.context()
    for name in ("mtr-ci", "mtr-ci-logrepair"):
        lo, hi = bench.get_method(name).interval(x, 0.05, ctx)
        r = _chernoff(n, 1.0, 0.05)
        assert np.allclose(lo, x.mean(axis=1) - r, rtol=0, atol=1e-15)
        assert np.allclose(hi, x.mean(axis=1) + r, rtol=0, atol=1e-15)
        lo2, hi2 = bench.get_method("chernoff-subgaussian").interval(x, 0.05, ctx)
        assert np.array_equal(lo, lo2)
        assert np.array_equal(hi, hi2)
    for p in (3.0, 4.0):
        lo, hi = bench.get_method(f"mtr-moment-ci-p{p:g}").interval(x, 0.05, ctx)
        r = math.sqrt(law.moments[p] ** (2.0 / p) / (n * 0.05))
        assert np.allclose(hi - lo, 2.0 * r, rtol=1e-14)
        assert np.allclose((hi + lo) / 2.0, x.mean(axis=1), rtol=0, atol=1e-15)


def test_normal_mixture_radius_closed_form():
    s, alpha, horizon = 0.7, 0.05, 50
    x = np.random.default_rng(0).normal(size=(3, horizon))
    lo, hi = bench.get_method("normal-mixture-cs").sequence(x, alpha, bench.Context(proxy=s))
    t = np.arange(1, horizon + 1)
    r = s / t * np.sqrt((t + 1) * (np.log(t + 1) + 2 * math.log(1 / alpha)))
    assert np.allclose((hi - lo) / 2.0, r, rtol=1e-13)
    assert np.allclose((hi + lo) / 2.0, np.cumsum(x, axis=1) / t, rtol=0, atol=1e-13)


@pytest.mark.parametrize("n", [1, 10, 1000])
def test_normal_mixture_boundary_is_where_the_mixture_reaches_one_over_alpha(n):
    # Mix exp(l S - l^2 s^2 n / 2) over l ~ N(0, 1/s^2), the source's "centered normal prior of
    # precision s^2", by quadrature; at S = n r_n the mixture e-value equals 1/alpha.
    s, alpha = 0.7, 0.05
    big_s = n * float(mu.normal_mixture_radius(n, s, alpha))
    centre, spread = big_s / (s * s * (n + 1)), 1.0 / (s * math.sqrt(n + 1))

    def mix(lam):
        return math.exp(lam * big_s - lam * lam * s * s * (n + 1) / 2.0) * s / math.sqrt(2.0 * math.pi)

    lo, hi = centre - 40 * spread, centre + 40 * spread
    val, _ = integrate.quad(mix, lo, hi, epsabs=0, epsrel=1e-12, limit=200)
    assert val == pytest.approx(1.0 / alpha, rel=1e-9)


@pytest.mark.parametrize("levels", [1, 2, 10, 1000])
def test_grid_masses_sum_to_one_up_to_truncation(levels):
    m, w = mu.lil_grid(np.arange(levels))
    # level j holds m_j bets of mass w_j / m_j; the weights telescope
    total = float(np.sum(m * (w / m)))
    assert total == pytest.approx(1.0 - math.log(2.0) / math.log(levels + 2.0), abs=1e-12)
    assert np.all(w > 0)


def test_grid_spacings_and_selection_round_up():
    m, _ = mu.lil_grid(np.array([0, 1, 2, 4, 5, 17, 18, 51, 52]))
    assert m.tolist() == [1, 2, 2, 2, 3, 3, 4, 4, 5]  # ceil(log(j + e))
    cap = 0.2
    lam_star = cap * np.exp2(-np.random.default_rng(1).uniform(0, 30, 5000))
    lam, pi = mu._grid_point(lam_star, cap)
    q = np.log2(cap / lam)
    j = np.floor(q + 1e-12)
    mj, wj = mu.lil_grid(j)
    kk = (q - j) * mj
    assert np.allclose(kk, np.round(kk), atol=1e-9)  # a grid point
    assert np.all(np.round(kk) < mj)
    assert np.allclose(pi, wj / mj, rtol=1e-12)
    assert np.all(lam >= lam_star * (1 - 1e-12))  # rounded up, by less than one grid step
    assert np.all(lam < lam_star * np.exp2(1.0 / mj) * (1 + 1e-12))


# ── nesting, variants, and the two heat transcriptions ──────────────────────
CI_METHODS = ["mtr-ci", "mtr-ci-logrepair", "mtr-moment-ci-p3", "mtr-moment-ci-p4"]
CS_METHODS = ["mtr-cs", "normal-mixture-cs", "mtr-moment-cs-p3", "mtr-moment-cs-p4"]


@pytest.mark.parametrize("name", CI_METHODS)
def test_intervals_nest_in_alpha(name):
    m = bench.get_method(name)
    alphas = np.geomspace(0.002, 0.4, 25)  # increasing alpha must not widen the interval
    for law_name, n in (("gaussian-0.25-s1", 200), ("shifted-bernoulli-0.1-s1", 1000), ("beta-2-5", 50)):
        law = bench.get_law(law_name)
        x = law.sample(np.random.default_rng(n), 30, n)
        ctx = law.context()
        widths = [np.subtract(*m.interval(x, a, ctx)[::-1]) for a in alphas]
        for wide, narrow in itertools.pairwise(widths):
            assert np.all(narrow <= wide * (1 + 1e-12)), (law_name, n)


@pytest.mark.parametrize("name", CS_METHODS)
def test_sequences_nest_for_levels_a_factor_two_apart(name):
    # The selected grid point depends on alpha, so two very close levels need not nest.
    m = bench.get_method(name)
    for law_name in ("gaussian-0.25-s1", "gaussian-1-s1", "beta-2-5"):
        law = bench.get_law(law_name)
        x = law.sample(np.random.default_rng(7), 10, 1500)
        ctx = law.context(horizon=1500)
        for a in np.geomspace(0.002, 0.3, 10):
            lo1, hi1 = m.sequence(x, a, ctx)
            lo2, hi2 = m.sequence(x, a / 2.0, ctx)
            assert np.all(hi1 - lo1 <= (hi2 - lo2) * (1 + 1e-12)), (law_name, a)


def test_log_repair_interval_is_nested_in_the_boxed_one():
    for law_name, n in (("gaussian-1-s1", 100), ("uniform-sd0.5-s1", 1000), ("bernoulli-0.05", 400)):
        law = bench.get_law(law_name)
        x = law.sample(np.random.default_rng(3), 50, n)
        for a in LEVELS:
            lo, hi = bench.get_method("mtr-ci").interval(x, a, law.context())
            lo2, hi2 = bench.get_method("mtr-ci-logrepair").interval(x, a, law.context())
            assert np.all(lo2 >= lo)
            assert np.all(hi2 <= hi)
            assert np.any(hi2 < hi)


def test_the_two_heat_transcriptions_agree():
    # Section 2.4's sub-Gaussian calibration is Appendix E.2's with q = 3, M_q = 6 gamma s^3, V = s^2.
    vhat = np.array([0.01, 0.2, 1.0, 3.0])
    for n, s, eps in ((100, 1.0, 0.04), (5000, 0.3, 0.01), (10**6, 2.0, 0.2)):
        big_n = n - math.isqrt(n)
        q_scat = vhat * big_n * np.array([0.5, 1.0, 1.01, 2.0])
        a = mu.mtr_heat_radius(vhat, q_scat, n, s, eps)
        b = mu._moment_heat_radius(vhat, q_scat, n, eps, 3.0, 6.0 * mu.GAMMA * s**3, s * s)
        assert np.allclose(a, b, rtol=1e-12)


# ── the moment-bound methods ────────────────────────────────────────────────
def test_moment_methods_name_the_missing_order():
    ctx = bench.Context(moments={2.0: 1.0, 3.0: 2.0})
    x = np.zeros((2, 20))
    for name in ("mtr-moment-ci-p4", "mtr-moment-cs-p4"):
        m = bench.get_method(name)
        call = m.interval if m.kind == "interval" else m.sequence
        with pytest.raises(ValueError, match="order 4"):
            call(x, 0.1, ctx)


def test_moment_methods_cover_on_heavy_tails():
    alpha, reps = 0.1, 300
    floor = 1 - alpha - 4 * math.sqrt(alpha * (1 - alpha) / reps)
    cis = ["mtr-moment-ci-p3", "mtr-moment-ci-p4"]
    rows = bench.run(cis, ["lognormal-1", "lomax-4.5"], n=[100], alpha=[alpha], reps=reps, seed=5,
                     on_error="raise")
    rows += bench.run(["mtr-moment-cs-p3"], ["lognormal-1", "student-3.5"], kind="sequence", horizon=200,
                      alpha=[alpha], reps=reps, seed=5, on_error="raise")
    assert len(rows) == 6
    for r in rows:
        meas = r["measurements"]
        cover = meas["coverage"] if r["config"]["kind"] == "interval" else 1 - meas["miscoverage"]
        assert cover >= floor, r["cell_id"]


# ── the Gaffke-merger interval (Appendix B) ─────────────────────────────────
@pytest.mark.parametrize("n", [1, 2, 7, 300])
def test_gaffke_merger_closed_forms(n):
    rng = np.random.default_rng(n)
    # Every input at least one: {sum e_i D_i <= 1} lies inside the simplex, so K_n = 1 / prod(e_i).
    e = 1.0 + rng.exponential(0.02, n)
    assert mu.gaffke_merger(e) == pytest.approx(1.0 / np.prod(e), rel=1e-12)
    # One positive input a: D_1 ~ Beta(1, n), so K_n = 1 - (1 - 1/a)^n.
    e = np.zeros(n)
    e[-1] = 3.0
    assert mu.gaffke_merger(e) == pytest.approx(1.0 - (1.0 - 1.0 / 3.0) ** n, rel=1e-12)
    assert mu.gaffke_merger(np.full(n, 0.9)) == 1.0


@pytest.mark.parametrize(
    "e", [[0.5, 2.0, 3.5], np.linspace(0.2, 2.0, 8), np.linspace(0.6, 1.6, 25)], ids=["n3", "n8", "n25"]
)
def test_gaffke_merger_against_monte_carlo(e):
    e = np.asarray(e, dtype=np.float64)
    draws = 200_000
    weights = np.random.default_rng(11).exponential(size=(draws, e.size + 1))
    # D = E / sum(E) is uniform Dirichlet, so sum_i e_i D_i <= 1 iff sum_i e_i E_i <= sum_j E_j
    mc = float(np.mean((weights[:, 1:] * e).sum(axis=1) <= weights.sum(axis=1)))
    k = mu.gaffke_merger(e)
    assert 0.1 < k < 0.9
    assert abs(k - mc) <= 4.0 * math.sqrt(mc * (1.0 - mc) / draws)


def test_gaffke_interval_nests_in_alpha():
    m = bench.get_method("mtr-gaffke-ci")
    law = bench.get_law("gaussian-0.5-s1")
    x = law.sample(np.random.default_rng(4), 4, 50)
    widths = [np.subtract(*m.interval(x, a, law.context())[::-1]) for a in (0.01, 0.03, 0.1, 0.3)]
    for wide, narrow in itertools.pairwise(widths):
        assert np.all(narrow <= wide + 1e-7)


@pytest.mark.slow
def test_gaffke_interval_reproduces_table3_at_n100():
    # Table 3, n = 100: mean width over Chernoff width at levels 0.10, 0.05, 0.01
    # (120 data sets, standard errors below 0.004); here 30 data sets.
    printed = {0.5: (0.649, 0.698, 0.804), 1.0: (0.912, 0.962, 1.049)}
    m = bench.get_method("mtr-gaffke-ci")
    for sigma, row in printed.items():
        law = bench.gaussian_law(sigma, proxy=1.0)
        x = law.sample(np.random.default_rng(2026102807), 30, 100)
        for a, value in zip(LEVELS, row, strict=True):
            lo, hi = m.interval(x, a, law.context())
            ratio = (hi - lo) / (2.0 * _chernoff(100, 1.0, a))
            assert abs(ratio.mean() - value) <= 0.03, (sigma, a, ratio.mean())


# ── the replication runs the benchmark's own code on its own data ───────────
def test_replication_table1_cell_matches_bench_run():
    cells = rep.table1(samples=30, sizes=(120,), levels=(0.05,), seed=7, laws=("gaussian-0.5-s1",), block=7)
    (row,) = bench.run(["mtr-ci"], ["gaussian-0.5-s1"], n=[120], alpha=[0.05], reps=30, seed=7)
    assert cells[0]["mean_width"] == pytest.approx(row["measurements"]["mean_width"], rel=1e-12)
    assert cells[0]["covered"] == row["measurements"]["covered"]


def test_replication_table2_cell_matches_bench_run():
    law = bench.get_law("gaussian-1-s1")
    out = rep.table2(paths=20, horizon=150, levels=(0.1,), seed=7, checkpoints=(100,),
                     designs=[("gaussian", 1.0, law)], block=6)
    rows = bench.run(["mtr-cs", "normal-mixture-cs"], [law], kind="sequence", horizon=150, alpha=[0.1],
                     reps=20, seed=7, checkpoints=[100])
    by = {r["config"]["method"]: r["measurements"] for r in rows}
    (cell,) = out["cells"]
    (miss,) = out["misses"]
    assert 2 * cell["mean_halfwidth"] == pytest.approx(by["mtr-cs"]["widths"]["100"]["mean_width"], rel=1e-12)
    assert 2 * cell["normal_mixture_halfwidth"] == pytest.approx(
        by["normal-mixture-cs"]["widths"]["100"]["mean_width"], rel=1e-12
    )
    assert miss["mtr_cs_missed"] == by["mtr-cs"]["paths_missed"]
    assert miss["normal_mixture_missed"] == by["normal-mixture-cs"]["paths_missed"]
