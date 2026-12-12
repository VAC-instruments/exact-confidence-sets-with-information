"""The contract every registered benchmark method meets.

These tests are parametrized over the registry, so a newly registered method is
checked without writing a test for it: complete metadata, the call shapes,
endpoint order, nesting in alpha, translation equivariance where it applies,
determinism, and a fast coverage smoke on one law that satisfies its
assumptions. The coverage tolerance is four binomial standard errors for valid
methods and a loose band for asymptotic ones; a method that misses it is broken
or mis-registered.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from conf_fiber import bench
from conf_fiber.bench.runner import compatible

METHODS = bench.list_methods()
AVAILABLE = [m for m in METHODS if m.available]

# Long-running checks are marked slow, so the default run deselects them and
# ``python -m pytest -m slow`` runs them. A coverage smoke is slow for a method in an
# expensive cost tier, or one named in _SLOW_SMOKE; every call-based check is slow for a
# method named in _SLOW_CALLS. The names follow wall times measured on one core.
_EXPENSIVE_TIERS = {"T2a", "T2b", "T3"}
_SLOW_SMOKE = {
    "binom-test-inversion",
    "bootstrap-basic",
    "bootstrap-bca",
    "bootstrap-percentile",
    "conjmix-empbern-cs",
    "conjmix-empbern-cs-full-alpha",
    "ecs-exact-lattice",
    "mtr-gaffke-ci",
}
_SLOW_CALLS = {
    "conjmix-empbern-cs",
    "ecs-extremal-2pt",
    "wsr-hedged-ci",
    "wsr-hedged-ci-tuned",
    "wsr-hedged-cs",
    "wsr-hedged-cs-mixture",
}


def _params(methods, slow):
    return [pytest.param(m, marks=pytest.mark.slow) if slow(m) else m for m in methods]


def _slow_call(m):
    return m.name in _SLOW_CALLS


def _slow_smoke(m):
    return m.cost_tier in _EXPENSIVE_TIERS or m.name in _SLOW_SMOKE or m.name in _SLOW_CALLS

# One canonical law per assumption: the first a method's assumptions allow.
_CANONICAL = [
    "bernoulli-0.3",
    "beta-2-5",
    "gaussian-0.5-s1",
    "student-5",
    "lognormal-1",
]


def _law_for(m: bench.Method) -> bench.Law:
    for name in _CANONICAL:
        law = bench.get_law(name)
        if compatible(m, law)[0]:
            return law
    for law in bench.list_laws():
        if compatible(m, law)[0]:
            return law
    pytest.skip(f"no registered law satisfies {m.assumes} with {m.needs}")
    raise AssertionError  # unreachable


def _call(m, x, alpha, law, seed=0):
    ctx = law.context(rng=np.random.default_rng(seed) if m.randomized else None,
                      horizon=x.shape[1] if m.kind == "sequence" else None)
    return m.interval(x, alpha, ctx) if m.kind == "interval" else m.sequence(x, alpha, ctx)


def test_registry_is_not_empty_and_names_are_unique():
    names = [m.name for m in METHODS]
    assert len(names) == len(set(names))
    assert len(AVAILABLE) >= 5


@pytest.mark.parametrize("m", METHODS, ids=lambda m: m.name)
def test_metadata_is_complete(m):
    assert m.reference.strip()
    assert m.implementation.startswith(("published:", "transcribed:", "native:"))
    assert m.guarantee in bench.GUARANTEES
    assert set(m.assumes) <= set(bench.ASSUMPTIONS)
    if m.kind == "sequence":
        assert m.guarantee.startswith("time-uniform")
    if m.implementation.startswith("published:"):
        # a published implementation names its package; a closed form around SciPy counts
        assert "." in m.implementation or "scipy" in m.implementation


@pytest.mark.parametrize("m", _params(AVAILABLE, _slow_call), ids=lambda m: m.name)
def test_shapes_and_endpoint_order(m):
    law = _law_for(m)
    rng = np.random.default_rng(7)
    size = 40 if m.kind == "interval" else 60
    x = law.sample(rng, 3, size)
    lo, hi = _call(m, x, 0.1, law)
    expected = (3,) if m.kind == "interval" else (3, size)
    assert lo.shape == expected and hi.shape == expected
    assert not np.isnan(lo).any() and not np.isnan(hi).any()
    assert np.all(lo <= hi + 1e-12)


@pytest.mark.parametrize("m", _params([m for m in AVAILABLE if m.nested_in_alpha], _slow_call), ids=lambda m: m.name)
def test_smaller_alpha_gives_a_wider_set(m):
    law = _law_for(m)
    x = law.sample(np.random.default_rng(11), 4, 50 if m.kind == "interval" else 80)
    lo1, hi1 = _call(m, x, 0.2, law, seed=3)
    lo2, hi2 = _call(m, x, 0.02, law, seed=3)
    tol = 1e-9 + (1e-6 if m.randomized else 0.0)
    if m.randomized:
        pytest.skip("randomized inversion need not nest across levels on one draw")
    assert np.all(lo2 <= lo1 + tol) and np.all(hi2 >= hi1 - tol)


@pytest.mark.parametrize(
    "m",
    _params(
        [m for m in AVAILABLE if "binary" not in m.assumes and m.translation_equivariant is not False],
        _slow_call,
    ),
    ids=lambda m: m.name,
)
def test_translation_equivariance(m):
    law = _law_for(m)
    x = law.sample(np.random.default_rng(5), 3, 40 if m.kind == "interval" else 60)
    c = 0.375
    ctx0 = law.context(rng=np.random.default_rng(1) if m.randomized else None,
                       horizon=x.shape[1] if m.kind == "sequence" else None)
    b = ctx0.bounds
    ctx1 = bench.Context(**{**ctx0.__dict__, "bounds": (b[0] + c, b[1] + c) if b else None,
                            "rng": np.random.default_rng(1) if m.randomized else None})
    call = m.interval if m.kind == "interval" else m.sequence
    lo0, hi0 = call(x, 0.1, ctx0)
    lo1, hi1 = call(x + c, 0.1, ctx1)
    finite = np.isfinite(lo0) & np.isfinite(hi0)
    assert np.allclose(lo1[finite], lo0[finite] + c, atol=1e-6)
    assert np.allclose(hi1[finite], hi0[finite] + c, atol=1e-6)


@pytest.mark.parametrize("m", _params([m for m in AVAILABLE if m.randomized], _slow_call), ids=lambda m: m.name)
def test_randomized_methods_are_reproducible_from_the_rng(m):
    law = _law_for(m)
    x = law.sample(np.random.default_rng(2), 3, 40 if m.kind == "interval" else 60)
    a = _call(m, x, 0.1, law, seed=9)
    b = _call(m, x, 0.1, law, seed=9)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("m", _params(AVAILABLE, _slow_smoke), ids=lambda m: m.name)
def test_coverage_smoke(m):
    law = _law_for(m)
    alpha, reps = 0.1, 400
    kind = m.kind
    rows = bench.run([m], [law], kind=kind, n=[60], alpha=[alpha], reps=reps, seed=20261106,
                     horizon=200 if kind == "sequence" else None, on_error="raise")
    (row,) = rows
    meas = row["measurements"]
    cover = meas["coverage"] if kind == "interval" else 1.0 - meas["miscoverage"]
    se = math.sqrt(alpha * (1 - alpha) / reps)
    floor = 1 - alpha - (4 * se if m.guarantee in ("exact", "conservative", "time-uniform") else 0.06)
    assert cover >= floor, f"{m.name}: coverage {cover:.3f} below {floor:.3f} on {law.name}"


def test_run_rows_follow_the_schema():
    rows = bench.run(["hoeffding", "student-t"], ["beta-2-5"], n=[30, 60], alpha=[0.1, 0.05], reps=50, seed=0)
    assert len(rows) == 2 * 2 * 2
    for r in rows:
        assert r["schema"] == bench.SCHEMA and r["exit_status"] == "ok"
        assert set(r) >= {"cell_id", "config", "method", "law", "measurements", "wall_s"}
    ids = [r["cell_id"] for r in rows]
    assert len(ids) == len(set(ids))


def test_cells_reproduce_in_any_order():
    a = bench.run(["student-t"], ["beta-2-5"], n=[40], alpha=[0.1], reps=100, seed=3)
    b = bench.run(["hoeffding", "student-t"], ["uniform-0-1", "beta-2-5"], n=[40], alpha=[0.1], reps=100, seed=3)
    pick = [r for r in b if r["config"]["method"] == "student-t" and r["config"]["law"] == "beta-2-5"]
    assert a[0]["measurements"] == pick[0]["measurements"]


def test_hoeffding_width_matches_its_closed_form():
    x = np.full((2, 100), 0.5)
    lo, hi = bench.get_method("hoeffding").interval(x, 0.05, bench.Context(bounds=(0.0, 1.0)))
    assert hi[0] - lo[0] == pytest.approx(2 * math.sqrt(math.log(40.0) / 200.0), rel=1e-12)


@pytest.mark.slow
def test_compare_lays_out_every_applicable_interval():
    x = np.random.default_rng(0).beta(2, 5, 80)
    out = bench.compare(x, 0.05, bench.Context(bounds=(0.0, 1.0)), assumes=("bounded", "finite-variance"))
    names = {r["method"] for r in out}
    assert {"hoeffding", "student-t"} <= names
    widths = [r["width"] for r in out if "width" in r]
    assert widths == sorted(widths)
