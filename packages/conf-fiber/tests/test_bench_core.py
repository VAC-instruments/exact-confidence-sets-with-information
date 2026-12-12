"""The benchmark's core: the row schema, the nat-scale prices, paired ratios, refusals, sampling modes and figures.

These tests run in a few seconds. They check the runner's rows against a copy of
the one-row-per-cell persistence rules, the nats arithmetic against values
computed by hand, the refusal of width ratios across guarantee classes and
knowledge tiers, the prefix-paired sampling mode, the keying of randomized
methods' generators, the refusal of an unavailable named method, single-threaded
workers, and that each figure renders.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

from conf_fiber import audit, bench
from conf_fiber.bench import metrics, runner
from conf_fiber.bench.__main__ import main
from conf_fiber.bench.runner import _rng

Z = 1.959963984540054  # the 0.975 normal quantile

# ── a copy of the one-row-per-cell persistence rules ───────────────────────
# Copied rather than imported, so the public package depends on nothing but NumPy and SciPy.
# Required keys first, then their types, then the exit-status vocabulary, then the
# optional keys' types, then the integer schema version the writer stamps (1).
_REQUIRED_KEYS = ("cell_id", "config", "measurements", "wall_s", "exit_status")
_VALID_EXIT_STATUSES = frozenset({"ok", "failed", "skipped"})


def _validate_cell(cell, *, expected_version=1):
    assert isinstance(cell, dict), type(cell)
    for key in _REQUIRED_KEYS:
        assert key in cell, f"missing required key {key!r}"
    assert isinstance(cell["cell_id"], str) and cell["cell_id"], cell["cell_id"]
    assert isinstance(cell["config"], dict)
    assert isinstance(cell["measurements"], dict)
    assert isinstance(cell["wall_s"], (int, float)) and not isinstance(cell["wall_s"], bool)
    assert cell["exit_status"] in _VALID_EXIT_STATUSES, cell["exit_status"]
    if "trajectory" in cell:
        assert isinstance(cell["trajectory"], list)
    if "exit_reason" in cell:
        assert isinstance(cell["exit_reason"], str)
    if expected_version is not None:
        assert cell.get("schema_version") == expected_version
        assert isinstance(cell["schema_version"], int) and not isinstance(cell["schema_version"], bool)
    # the writer stamps the run mode itself and refuses a row that already carries a different one
    assert "run_mode" not in cell


def _wilson(k, n):
    p = k / n
    den = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


@pytest.fixture
def probes():
    """Temporary methods: a failing one, one needing a missing package, probes for the sampling modes, a control."""
    names = []

    def reg(name, **kw):
        names.append(name)
        defaults = {"reference": "test probe", "implementation": "native: test probe", "vectorized": True,
                    "replace_existing": True}
        return bench.register(name, **{**defaults, **kw})

    @reg("core-fails", kind="interval", guarantee="asymptotic", assumes=("finite-variance",))
    def _fails(x, alpha, ctx):
        msg = "deliberate failure"
        raise RuntimeError(msg)

    @reg("core-needs-missing", kind="interval", guarantee="asymptotic", assumes=("finite-variance",),
         requires=("a_package_that_is_not_installed_anywhere",))
    def _missing(x, alpha, ctx):
        m = x.mean(axis=1)
        return m - 1.0, m + 1.0

    @reg("core-mean-pm", kind="interval", guarantee="asymptotic", assumes=("finite-variance",))
    def _mean_pm(x, alpha, ctx):
        m = x.mean(axis=1)
        return m - 0.1, m + 0.1

    @reg("core-running-mean-pm", kind="sequence", guarantee="time-uniform", assumes=("finite-variance",))
    def _running_mean_pm(x, alpha, ctx):
        m = np.cumsum(x, axis=1) / np.arange(1, x.shape[1] + 1)
        return m - 0.1, m + 0.1

    @reg("core-random-width", kind="interval", guarantee="asymptotic", assumes=("finite-variance",),
         randomized=True)
    def _random_width(x, alpha, ctx):
        u = ctx.rng.random(x.shape[0])  # the same draw at every level: the width ignores alpha
        m = x.mean(axis=1)
        return m - u, m + u

    @reg("core-control", kind="interval", guarantee="none", assumes=("finite-variance",))
    def _control(x, alpha, ctx):
        m = x.mean(axis=1)
        return m - 0.01, m + 0.01

    yield
    for name in names:
        bench.unregister(name)


# ── the row schema ─────────────────────────────────────────────────────────
def test_ok_rows_pass_the_per_cell_rules_and_serialize_strictly():
    rows = bench.run(["hoeffding", "student-t"], ["beta-2-5"], n=[30], alpha=[0.05, 0.1], reps=60, seed=0,
                     references=["hoeffding"])
    assert len(rows) == 4
    for r in rows:
        _validate_cell(r)
        bench.check_row(r)
        assert r["exit_status"] == "ok" and "exit_reason" not in r
        json.dumps(r, allow_nan=False)  # every nat-scale value is finite or None, never inf
        assert r["host"]["threads"] == 1 and r["per_call_s"] >= 0
        assert r["versions"]["numpy"] == np.__version__


def test_failed_and_skipped_rows_pass_the_per_cell_rules(probes):
    rows = bench.run(["core-fails"], ["beta-2-5"], n=[20], reps=30)
    (r,) = rows
    _validate_cell(r)
    assert r["exit_status"] == "failed" and r["measurements"] == {}
    assert r["exit_reason"].startswith("RuntimeError: deliberate failure")
    with pytest.raises(RuntimeError, match="deliberate failure"):
        bench.run(["core-fails"], ["beta-2-5"], n=[20], reps=30, on_error="raise")
    rows = bench.run(["core-needs-missing", "student-t"], ["beta-2-5"], n=[20], alpha=[0.05, 0.1], reps=30,
                     unavailable="record")
    assert [(r["config"]["method"], r["exit_status"]) for r in rows] == [
        ("student-t", "ok"), ("student-t", "ok"), ("core-needs-missing", "skipped"), ("core-needs-missing", "skipped")]
    for r in rows:
        _validate_cell(r)
    assert "a_package_that_is_not_installed_anywhere" in rows[-1]["exit_reason"]


def test_schema_id_and_cell_ids_name_no_package_and_no_replicate_count():
    assert bench.SCHEMA == "cs-bench/1" and bench.SCHEMA_VERSION == 1
    a = bench.run(["student-t"], ["beta-2-5"], n=[30], reps=40, seed=5)
    b = bench.run(["student-t"], ["beta-2-5"], n=[30], reps=70, seed=5)
    assert a[0]["cell_id"] == b[0]["cell_id"] == "interval|student-t|beta-2-5|n=30|alpha=0.05|seed=5"
    assert a[0]["config"]["reps"] == 40 and b[0]["config"]["reps"] == 70
    for r in a:
        assert "conf_fiber" not in r["schema"] and "conf_fiber" not in r["cell_id"]


def test_check_row_and_write_rows_refuse_the_old_layout(tmp_path):
    (row,) = bench.run(["student-t"], ["beta-2-5"], n=[30], reps=40)
    bad = {**row, "exit_status": "error: ValueError: x", "measurements": None}
    with pytest.raises(ValueError, match="exit_status"):
        bench.check_row(bad)
    with pytest.raises(ValueError):
        bench.write_rows([row, bad], tmp_path / "rows.jsonl")
    path = bench.write_rows([row], tmp_path / "rows.jsonl")
    assert bench.load_rows(path) == [json.loads(json.dumps(row))]


# ── the nat scale ──────────────────────────────────────────────────────────
def test_nats_against_hand_computed_values():
    d = bench.nats_measurements(99, 100, 0.05)
    assert d["granted_nats"] == pytest.approx(math.log(20.0), abs=1e-12)
    assert d["demanded_nats"] == pytest.approx(math.log(100.0), abs=1e-12)
    assert d["unspent_nats"] == pytest.approx(math.log(5.0), abs=1e-12)
    assert d["over_coverage_factor"] == pytest.approx(5.0, rel=1e-12)
    lo, hi = _wilson(99, 100)
    assert d["demanded_nats_lo95"] == pytest.approx(-math.log(1 - lo), rel=1e-12)
    assert d["demanded_nats_hi95"] == pytest.approx(-math.log(1 - hi), rel=1e-12)
    assert d["unspent_nats_lo95"] == pytest.approx(math.log(0.05 / (1 - lo)), rel=1e-12)
    assert d["unspent_nats_hi95"] == pytest.approx(math.log(0.05 / (1 - hi)), rel=1e-12)
    assert d["over_coverage_factor_lo95"] == pytest.approx(0.05 / (1 - lo), rel=1e-12)
    assert d["nats_bound"] == "two-sided" and "nats_note" not in d
    # the package's audit is the one implementation, so the two must agree exactly
    assert d["unspent_nats"] == audit(0.99, 0.05).unspent_nats


def test_nats_at_nominal_and_under_coverage():
    assert abs(bench.nats_measurements(95, 100, 0.05)["unspent_nats"]) < 1e-12
    d = bench.nats_measurements(90, 100, 0.05)
    assert d["unspent_nats"] == pytest.approx(-math.log(2.0), abs=1e-12)
    assert d["over_coverage_factor"] == pytest.approx(0.5, rel=1e-12)
    assert d["unspent_nats_lo95"] < d["unspent_nats"] < d["unspent_nats_hi95"]


def test_no_observed_miss_gives_a_lower_bound_only():
    n, alpha = 200, 0.05
    d = bench.nats_measurements(n, n, alpha)
    assert d["nats_bound"] == "lower-only"
    assert d["unspent_nats"] is None and d["demanded_nats"] is None and d["over_coverage_factor"] is None
    assert d["unspent_nats_hi95"] is None and d["demanded_nats_hi95"] is None
    # Wilson's lower bound at k = n is n / (n + z^2), so miscoverage is at most z^2 / (n + z^2)
    assert d["unspent_nats_lo95"] == pytest.approx(math.log(alpha * (n + Z * Z) / (Z * Z)), rel=1e-12)
    assert "lower bound" in d["nats_note"]


def test_interval_rows_carry_their_nats():
    (row,) = bench.run(["wald-z"], ["lognormal-1"], n=[15], alpha=[0.1], reps=400, seed=2)
    m = row["measurements"]
    miss = 1.0 - m["coverage"]
    assert miss > 0
    assert m["granted_nats"] == pytest.approx(math.log(10.0), abs=1e-12)
    assert m["unspent_nats"] == pytest.approx(math.log(0.1 / miss), rel=1e-12)


def test_sequence_nats_come_from_time_uniform_miscoverage():
    lo = np.full((4, 5), -1.0)
    hi = np.full((4, 5), 1.0)
    lo[0, 2] = 0.5  # path 0 loses the mean (0) at t = 3 only
    m = bench.sequence_measurements(lo, hi, 0.0, checkpoints=[2, 3, 5], alpha=0.1)
    assert m["miscoverage"] == 0.25
    assert m["unspent_nats"] == pytest.approx(math.log(0.1 / 0.25), abs=1e-12)
    assert m["widths"]["2"]["missed_by_t"] == 0 and m["widths"]["2"]["nats_bound_by_t"] == "lower-only"
    assert m["widths"]["3"]["miscoverage_by_t"] == 0.25
    assert m["widths"]["5"]["unspent_nats_by_t"] == pytest.approx(math.log(0.4), abs=1e-12)


# ── paired width ratios ────────────────────────────────────────────────────
def test_paired_ratio_against_hand_computed_values():
    d = bench.paired_width_ratio(np.array([2.0, 4.0, 6.0]), np.array([1.0, 2.0, 2.0]))
    assert d["pairs"] == 3 and d["frac_excluded"] == 0.0
    assert d["ratio_of_means"] == pytest.approx(2.4, rel=1e-12)
    assert d["mean_of_ratios"] == pytest.approx(7.0 / 3.0, rel=1e-12)
    assert d["mean_of_ratios_se"] == pytest.approx(np.std([2.0, 2.0, 3.0], ddof=1) / math.sqrt(3), rel=1e-12)
    # delta method: sd(w - R v) / (sqrt(k) * mean(v)), with w - 2.4 v = (-0.4, -0.8, 1.2)
    assert d["ratio_of_means_se"] == pytest.approx(math.sqrt(1.12) / (math.sqrt(3) * 5.0 / 3.0), rel=1e-12)
    d = bench.paired_width_ratio(np.array([1.0, np.inf, 3.0, 2.0]), np.array([1.0, 1.0, 0.0, 2.0]))
    assert d["pairs"] == 2 and d["frac_excluded"] == 0.5 and d["ratio_of_means"] == pytest.approx(1.0)


def test_a_both_infinite_replicate_is_an_infinite_width_not_a_dropped_one():
    # hi - lo is nan when both endpoints are the same infinity.
    # sequence_measurements filters its widths by isfinite|isinf, which drops nan,
    # so a pair left as nan would be missing from its infinite fraction. Both signs
    # of the degenerate pair are covered.
    lo = np.array([np.inf, 0.0, -np.inf, -np.inf])
    hi = np.array([np.inf, 1.0, np.inf, -np.inf])
    w = metrics.interval_widths(lo, hi)
    assert w[0] == np.inf and w[1] == 1.0 and w[2] == np.inf and w[3] == np.inf
    # through the sequence caller itself, the pairs count in the infinite fraction:
    seq = metrics.sequence_measurements(lo[:, None], hi[:, None], 0.5, checkpoints=[1])
    assert seq["widths"]["1"]["frac_infinite"] == pytest.approx(0.75)
    assert np.isnan(metrics.interval_widths(np.array([np.nan]), np.array([1.0]))[0])
    assert metrics.interval_widths(np.array([1.0]), np.array([0.5]))[0] == 0.0


def test_ratios_are_paired_on_the_block_data():
    law, n, reps, seed = bench.get_law("beta-2-5"), 40, 200, 11
    rows = bench.run(["student-t", "wald-z"], [law], n=[n], reps=reps, seed=seed, references=["student-t"])
    by = {r["config"]["method"]: r for r in rows}
    x = law.sample(_rng(seed, "data", law.name, n), reps, n)
    w_t = np.subtract(*bench.get_method("student-t").interval(x, 0.05, law.context())[::-1])
    w_w = np.subtract(*bench.get_method("wald-z").interval(x, 0.05, law.context())[::-1])
    got = by["wald-z"]["measurements"]["width_ratio"]["vs:student-t"]
    assert got["ratio_of_means"] == pytest.approx(w_w.mean() / w_t.mean(), rel=1e-12)
    assert got["mean_of_ratios"] == pytest.approx((w_w / w_t).mean(), rel=1e-12)
    assert got["relation"] == "same class and tier"
    assert by["student-t"]["measurements"]["width_ratio"]["vs:student-t"]["ratio_of_means"] == 1.0


# ── refusals across classes and tiers ──────────────────────────────────────
def test_summarize_refuses_ratios_across_classes_and_tiers():
    rows = bench.run(["hoeffding", "chernoff-subgaussian", "student-t", "wald-z"], ["beta-2-5"], n=[40],
                     reps=100, seed=1, references=["hoeffding"])
    table = {e["method"]: e for e in bench.summarize(rows, reference="hoeffding")}
    assert table["hoeffding"]["width_ratio"] == 1.0 and not table["hoeffding"]["width_ratio_note"]
    assert table["chernoff-subgaussian"]["width_ratio"] is None
    assert "cross-tier (proxy vs range)" in table["chernoff-subgaussian"]["width_ratio_note"]
    assert table["student-t"]["width_ratio"] is None
    note = table["student-t"]["width_ratio_note"]
    assert note.startswith("refused") and "cross-class (asymptotic vs fixed-n)" in note and "cross-tier" in note
    labelled = {e["method"]: e for e in bench.summarize(rows, reference="hoeffding", cross_class=True)}
    assert labelled["student-t"]["width_ratio"] is not None and labelled["student-t"]["width_ratio_se"] is not None
    assert labelled["student-t"]["width_ratio_note"].startswith("cross-class")
    same = {e["method"]: e for e in bench.summarize(rows, reference="student-t")}
    assert same["wald-z"]["width_ratio"] is not None and same["wald-z"]["width_ratio_note"] == ""
    assert same["wald-z"]["width_ratio_basis"] == "unpaired: ratio of the two rows' mean widths"


def test_report_ranks_only_within_a_class_and_tier(probes):
    rows = bench.run(["hoeffding", "chernoff-subgaussian", "student-t", "wald-z", "core-control"], ["beta-2-5"],
                     n=[40], reps=100, seed=1, references=["hoeffding", "student-t"])
    groups = bench.tables(rows, reference=["hoeffding", "student-t"])
    keys = list(groups)
    assert ("interval", "fixed-n", "range") in keys and ("interval", "asymptotic", "nothing") in keys
    assert keys.index(("interval", "fixed-n", "range")) < keys.index(("interval", "asymptotic", "nothing"))
    for (_, gclass, _), recs in groups.items():
        ranked = [r["rank"] for r in recs if r["rank"] is not None]
        if gclass == "none":
            assert ranked == [] and "never ranked" in recs[0]["flags"]
        else:
            assert sorted(ranked) == list(range(1, len(recs) + 1))
    asym = {r["method"]: r for r in groups[("interval", "asymptotic", "nothing")]}
    assert asym["wald-z"]["reference"] == "student-t" and asym["wald-z"]["ratio_basis"] == "paired"
    assert groups[("interval", "fixed-n", "proxy")][0]["width_ratio"] is None  # no proxy-tier reference
    text = bench.markdown_report(rows, reference=["hoeffding", "student-t"])
    assert "guarantee class fixed-n, knowledge tier range" in text
    budget = bench.budget_table(rows)
    assert {"granted_nats", "unspent_nats", "unspent_nats_lo95", "nats_bound"} <= set(budget[0])


# ── sampling ───────────────────────────────────────────────────────────────
def test_prefix_mode_pairs_fixed_n_intervals_with_a_sequence_read_at_n(probes):
    law, seed, reps, T = bench.get_law("beta-2-5"), 9, 300, 60
    rows = bench.run(["core-mean-pm"], [law], n=[40, 10], reps=reps, seed=seed, sampling="prefix", path_length=T)
    assert [r["config"]["n"] for r in rows] == [10, 40]
    assert all(r["cell_id"].endswith(f"|prefix={T}") for r in rows)
    (seq,) = bench.run(["core-running-mean-pm"], [law], kind="sequence", horizon=T, reps=reps, seed=seed,
                       checkpoints=[10, 40])
    path = law.sample(_rng(seed, "data", law.name, T), reps, T)
    missed = np.zeros(reps, dtype=bool)
    for r in rows:
        n = r["config"]["n"]
        cover = np.abs(path[:, :n].mean(axis=1) - law.mean) <= 0.1
        assert r["measurements"]["covered"] == int(cover.sum())
        # the same paths as the sequence run, read at n
        assert r["measurements"]["coverage"] == seq["measurements"]["widths"][str(n)]["coverage_at_t"]
        missed |= ~cover
        assert r["measurements"]["peeking"]["missed"] == int(missed.sum())
        assert r["measurements"]["peeking"]["looks"] == [v for v in (10, 40) if v <= n]
    with pytest.raises(ValueError, match="path_length"):
        bench.run(["core-mean-pm"], [law], n=[80], reps=10, sampling="prefix", path_length=T)


def test_randomized_draws_are_keyed_by_method_law_and_n_and_shared_across_levels(probes):
    rows = bench.run(["core-random-width"], ["beta-2-5"], n=[20, 30], alpha=[0.05, 0.1, 0.2], reps=50, seed=4)
    widths = {(r["config"]["n"], r["config"]["alpha"]): r["measurements"]["mean_width"] for r in rows}
    assert widths[(20, 0.05)] == widths[(20, 0.1)] == widths[(20, 0.2)]
    assert widths[(30, 0.05)] == widths[(30, 0.2)] and widths[(20, 0.05)] != widths[(30, 0.05)]
    again = bench.run(["core-random-width"], ["beta-2-5"], n=[30], alpha=[0.2], reps=50, seed=4)
    assert again[0]["measurements"] == rows[-1]["measurements"]


# ── unavailable methods and threads ────────────────────────────────────────
def test_a_named_unavailable_method_refuses_the_run(probes, monkeypatch):
    with pytest.raises(bench.UnavailableMethodError, match="a_package_that_is_not_installed_anywhere"):
        bench.run(["core-needs-missing", "student-t"], ["beta-2-5"], n=[20], reps=10)
    with pytest.raises(bench.UnavailableMethodError):
        bench.run(None, ["beta-2-5"], n=[20], reps=10, references=["core-needs-missing"])
    # with no methods named, the default is every registered method, and an unavailable one is left out
    pair = [bench.get_method("student-t"), bench.get_method("core-needs-missing")]
    monkeypatch.setattr(runner, "list_methods", lambda kind=None, **_: [m for m in pair if m.kind == kind])
    rows = bench.run(None, ["beta-2-5"], n=[20], reps=10)
    assert {r["config"]["method"] for r in rows} == {"student-t"}
    out = bench.compare(np.linspace(0.1, 0.9, 30), 0.05, assumes=("finite-variance",),
                        methods=["student-t", "core-needs-missing"])
    assert [r["method"] for r in out] == ["student-t"]


def test_thread_limit_sets_and_restores_the_environment():
    before = os.environ.get("OMP_NUM_THREADS")
    with bench.thread_limit(1) as how:
        assert os.environ["OMP_NUM_THREADS"] == "1" and os.environ["OPENBLAS_NUM_THREADS"] == "1"
        assert how["requested"] == 1
    assert os.environ.get("OMP_NUM_THREADS") == before


@pytest.mark.slow
def test_worker_processes_reproduce_the_serial_rows():
    kw = {"n": [20, 40], "reps": 60, "seed": 4, "references": ["hoeffding"]}
    serial = bench.run(["student-t", "hoeffding"], ["beta-2-5"], **kw)
    pooled = bench.run(["student-t", "hoeffding"], ["beta-2-5"], jobs=2, **kw)
    assert [r["cell_id"] for r in pooled] == [r["cell_id"] for r in serial]
    assert [r["measurements"] for r in pooled] == [r["measurements"] for r in serial]
    assert pooled[0]["host"]["jobs"] == 2 and pooled[0]["host"]["threads"] == 1


# ── figures ────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def figure_rows():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    rows = bench.run(["hoeffding", "chernoff-subgaussian", "student-t", "wald-z", "wilson-cc"],
                     ["bernoulli-0.05", "bernoulli-0.3", "beta-2-5"], n=[25, 100], reps=150, seed=3,
                     references=["hoeffding", "student-t"])
    seq = bench.run(["mtr-cs", "normal-mixture-cs"], ["gaussian-0.5-s1"], kind="sequence", horizon=300, reps=60,
                    seed=3, references=["normal-mixture-cs"])
    return rows, seq


@pytest.mark.parametrize("figure", ["information-plane", "width-vs-n", "binary-coverage"])
def test_interval_figures_render(figure_rows, tmp_path, figure):
    rows, _ = figure_rows
    out = tmp_path / f"{figure}.png"
    fig = bench.plots.draw(rows, figure, out=out)
    assert out.stat().st_size > 10_000
    texts = [t.get_text() for t in fig.findobj(lambda a: hasattr(a, "get_text"))]
    assert all(t.get_fontsize() >= 8 for t in fig.findobj(lambda a: hasattr(a, "get_fontsize") and
                                                           hasattr(a, "get_text") and a.get_text()))
    assert any(texts)


def test_sequence_figures_render(figure_rows, tmp_path):
    _, seq = figure_rows
    bench.plots.sequence_widths(seq, out=tmp_path / "widths.pdf")
    bench.plots.information_plane(seq, out=tmp_path / "plane.pdf")
    assert (tmp_path / "widths.pdf").stat().st_size > 5_000 and (tmp_path / "plane.pdf").stat().st_size > 5_000


def test_a_registered_method_lands_on_the_information_plane_with_no_other_step(tmp_path):
    pytest.importorskip("matplotlib")

    @bench.register("core-user-interval", kind="interval", guarantee="conservative", assumes=("bounded",),
                    needs=("bounds",), reference="test", implementation="native: test", label="my interval",
                    vectorized=True, replace_existing=True)
    def _user(x, alpha, ctx):
        a, b = ctx.bounds
        r = 1.1 * (b - a) * np.sqrt(np.log(2 / alpha) / (2 * x.shape[1]))
        m = x.mean(axis=1)
        return m - r, m + r

    try:
        rows = bench.run(["core-user-interval", "hoeffding", "student-t"], ["beta-2-5"], n=[50], reps=100,
                         references=["hoeffding"])
        fig = bench.plots.information_plane(rows, out=tmp_path / "plane.png")
        labels = [t.get_text() for lg in fig.legends for t in lg.get_texts()]
        assert any(t.endswith("my interval") for t in labels)
    finally:
        bench.unregister("core-user-interval")


def test_the_command_line_runs_a_law_that_a_plugin_registers(tmp_path, monkeypatch):
    import sys

    from conf_fiber.bench import laws as bench_laws

    name = "cli-plugin-uniform"
    (tmp_path / "cli_law_plugin.py").write_text(
        "from conf_fiber.bench import Law, register_law\n"
        f"register_law(Law(name={name!r}, mean=0.5, sampler=lambda rng, size: rng.uniform(size=size),\n"
        "                  satisfies=('bounded',), bounds=(0.0, 1.0)))\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    rows_path = tmp_path / "rows.jsonl"
    try:
        assert main(["run", "--methods", "hoeffding", "--laws", name, "--n", "20", "--reps", "10",
                     "--plugin", "cli_law_plugin", "--out", str(rows_path)]) == 0
        assert [r["law"]["name"] for r in bench.load_rows(rows_path)] == [name]
    finally:
        bench_laws._LAWS.pop(name, None)
        sys.modules.pop("cli_law_plugin", None)


def test_the_command_line_writes_rows_report_and_plot(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    rows_path = tmp_path / "rows.jsonl"
    assert main(["run", "--methods", "hoeffding", "student-t", "--laws", "beta-2-5", "--n", "30", "--reps", "50",
                 "--references", "hoeffding", "--out", str(rows_path)]) == 0
    assert main(["report", str(rows_path), "--reference", "hoeffding"]) == 0
    assert "knowledge tier range" in capsys.readouterr().out
    out = tmp_path / "plane.png"
    assert main(["plot", str(rows_path), "--figure", "information-plane", "--out", str(out)]) == 0
    assert out.stat().st_size > 10_000
