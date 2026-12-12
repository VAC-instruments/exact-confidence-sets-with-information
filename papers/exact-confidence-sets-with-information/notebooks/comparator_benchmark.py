# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The comparator benchmark: every registered interval and sequence for a mean beside the paper's members
#
# This notebook draws the figures, writes the results tables and records the numbers of the
# comparator benchmark: every registered confidence interval and confidence sequence for a mean,
# from the literature and from this paper, run on one grid of laws, sizes and levels. It reads only
# the stored rows in `../results/comparator_benchmark/`; it runs no experiment and needs no GPU. It
# finishes in well under a minute on a CPU.
#
# The stored rows come from four runs: the fixed-sample run (panel A1, exact binary coverage by
# enumeration; panels A2, B, D1 and E, coverage, width and unspent nats by Monte Carlo), the
# sequential run (panels C and D2, paths to a horizon of 1,600 or 10,000), the real-column run (eight real
# columns, fixed-sample and sequential) and the fourfold re-run of the eleven cells whose coverage
# interval fell wholly on the wrong side of the level. A fifth file holds the re-run of this
# paper's three members built on its constructions (the exact lattice threshold, the
# Krichevsky-Trofimov ball with the Markov threshold, and the monitored ball) with the repaired
# package, on the draws of the rows of record it replaces. Its rows replace those members' rows
# everywhere below, and the four files of record are read unchanged. A row of the re-run whose
# coverage interval falls wholly on the wrong side of the level is re-run at four times its
# replicates on other draws. So, whatever its first reading, is the monitored ball's row on the
# two-point law: the fourfold re-run had repeated that cell on the old code, and the repeat runs on
# the paths drawn for the cell by that re-run. Those repeats, in a sixth file, join the fourfold re-run in
# place of its row of any cell replaced by the re-run. A re-run cell replaces its original
# everywhere below. A seventh file holds the range tier's re-run: this paper's two ledger
# sequences, each end of each set refined inside its last grid step, and hedged capital in both
# its forms, on the same paths. The range-tier comparisons of the sequences read it, and on the
# paths the sequential run also drew it reproduces that run's stored ledger rows (checked below).
#
# Every member is checked against its registered guarantee in the same way, and a member that fails
# it anywhere is excluded from every comparison; the section "This paper's re-run members" gives
# the checks of the three. Every comparison of this paper's members with the published ones
# reports one ratio: this paper's width over the narrowest valid published member's width, so a
# value below one means this paper's member is the narrower.
#
# Figures go to `../figures/comparator_benchmark/`, saved without a timestamp, so a rerun with the
# versions pinned in `../requirements.txt` writes the same bytes. Each table goes to
# `../tables/comparator_benchmark/` as its `tabular` alone; the real-column table is written whole
# and as two tables, one per knowledge tier. The full per-member catalogue goes to
# `../results/comparator_benchmark/catalogue.csv`. Every number a paragraph on these outputs would
# print is written to `../results/numbers_comparator_benchmark.json` at full precision, with the
# words printed just before it (`at`, a list where it prints in more than one place); each group is
# scoped (`_in`) to the supplement fragment that prints it, `comparator-benchmark`. For the numbers
# that fragment prints, the words are its own (`TEXT_AT` below). Two counts and four median ratios
# that the main text also prints name the main text's file as well (`in`).

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import csv
import gzip
import io
import json
import math
import statistics
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
from scipy import stats  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
TOPIC = "comparator_benchmark"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load_run(name: str) -> dict:
    """One stored run (gzipped JSON) from ../results/comparator_benchmark/, by its file name."""
    with gzip.open(RES / name, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def save_pdf(fig, name: str) -> None:
    fig.savefig(FIG / name, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote figures/{TOPIC}/{name}")


def write_table(name: str, tabular: str) -> None:
    """A table's tabular environment alone; the caption and label stay in the paper."""
    assert tabular.lstrip().startswith("\\begin{tabular") and tabular.rstrip().endswith("\\end{tabular}")
    (TAB / name).write_text(tabular.rstrip() + "\n", encoding="utf-8")
    print(f"wrote tables/{TOPIC}/{name}")


NUMBERS: dict[str, dict] = {}
SCOPE = "comparator-benchmark"  # the stem of the supplement fragment that prints these numbers
MAIN_TEXT = "confidence_with_information_submission"  # the stem of the main text, which points to it

# The words that the supplement section prints just before each number it prints, by record. They
# replace the anchor that the record's `put` names, which is kept for the numbers the section does
# not print. A list holds one entry per wording, where a number prints in more than one place. Two
# records that share an anchor are a pair printed together ("from x to y"): the second number is
# read under the first one's anchor. Every entry is used once (checked before the numbers are
# written).
#
# Four of these numbers print in the main text as well: the sub-Gaussian proxy tier's median ratio
# at n = 25 and n = 1,600 (in the body and in Appendix B) and at t = 100 and t = 10,000 (in Appendix
# B). Their lists hold the main text's words beside the supplement's, and their records name both
# files. The anchor of the supplement's sentence on the sequences takes in the end of the sentence
# before, so that the words "its median ratio grows from" in the main text's sentence on the
# intervals do not reach the sequences' values.
PROXY_FIXED_MEDIAN_AT = ["median ratio grows with $n$, from $", "and its median ratio grows from $",
                         "at a median ratio that grows from $"]
PROXY_SEQUENCE_MEDIAN_AT = ["laws. Its median ratio grows from $", "proxy-tier median ratio grows from $",
                            "median ratio to that sequence grows from $"]
TEXT_AT: dict[tuple[str, str], str | list[str]] = {
    ("comparator-unspent-nats-n100", "randomized_median_unspent_nats"): "have a median unspent budget of $-",
    ("comparator-unspent-nats-n100", "randomized_points"): "nats over their $",
    ("comparator-unspent-nats-n100", "this_paper_extremal_bet_median_unspent_nats"):
        "two-point bet alone the median is $-",
    ("comparator-unspent-nats-n100", "proxy_median_unspent_nats"): "points with a miss, the median is $",
    ("comparator-unspent-nats-n100", "moment_median_unspent_nats"): "in the sub-Gaussian proxy tier, $",
    ("comparator-unspent-nats-n100", "variance_median_unspent_nats"): "in the central-moment tier and $",
    ("comparator-unspent-nats-n100", "range_median_unspent_nats"): "over the points with a miss is $",
    ("comparator-unspent-nats-n100", "range_points_without_a_miss"): "nats, and $",
    ("comparator-unspent-nats-n100", "range_points"): "$ of its $",
    ("comparator-fixed-n-by-tier", "range_n100_median_ratio"): "Its median ratio is $",
    ("comparator-fixed-n-by-tier", "range_n400_median_ratio"): "at $n = 100$, and $",
    ("comparator-fixed-n-by-tier", "range_n1600_ratio_range"): "of the eight laws, at ratios $",
    ("comparator-fixed-n-by-tier", "proxy_n25_median_ratio"): PROXY_FIXED_MEDIAN_AT,
    ("comparator-fixed-n-by-tier", "proxy_n1600_median_ratio"): PROXY_FIXED_MEDIAN_AT,
    ("comparator-sequences-by-tier", "ledger_grid_points"): "grid of $",
    ("comparator-sequences-by-tier", "range_rerun_paths_bernoulli_0_08"):
        ["to $t = 1{,}600$, on $", "ledger sequences and hedged capital on $"],
    ("comparator-sequences-by-tier", "range_rerun_paths_beta_laws"): "paths from Bernoulli$(0.08)$ and $",
    ("comparator-sequences-by-tier", "ledger_refined_step"): "inside its last grid step to within $",
    ("comparator-sequences-by-tier", "range_t100_bernoulli_0_08_paired_standard_errors"):
        "the band's end nearer one differ by $",
    ("comparator-sequences-by-tier", "proxy_t100_median_ratio"): PROXY_SEQUENCE_MEDIAN_AT,
    ("comparator-sequences-by-tier", "proxy_t10000_median_ratio"): PROXY_SEQUENCE_MEDIAN_AT,
    ("comparator-real-columns", "range_tier_median_ratio"): "narrowest published interval is $",
    ("comparator-real-columns", "range_tier_cells_this_paper_narrower"): "It is the narrower in $",
    ("comparator-real-columns", "range_tier_cells"): "$ of these $",
    ("comparator-real-columns", "range_tier_cells_within_two_standard_errors_of_one"): "comparisons. In $",
    ("comparator-real-columns", "proxy_tier_median_ratio"): "at a median ratio of $",
    ("comparator-real-columns", "proxy_tier_ratio_range"): "and ratios from $",
    ("comparator-real-columns", "proxy_tier_median_ratio_n25"): "the synthetic laws, the ratio is $",
    ("comparator-real-columns", "proxy_tier_median_ratio_n1600"): "grows with $n$, to a median of $",
    ("comparator-guarantee-checks", "binom_test_inversion_a1_cells_failed"):
        [r"falls below $1 - \alpha$ at $", "falls below the level at $"],
    ("comparator-guarantee-checks", "binom_test_inversion_a1_cells"): "$ of the $",
    ("comparator-guarantee-checks", "binom_test_inversion_a1_worst_deficit"): "the largest deficit is $",
    ("comparator-guarantee-checks", "binom_test_inversion_a1_worst_cell_n"): ", at $n = ",
    ("comparator-guarantee-checks", "sterne_transcribed_cells_at_level"): "meets the level at all $",
    ("comparator-guarantee-checks", "cells_rerun"): ["Of the Monte Carlo runs, $", "On its repeat, each of the $"],
    ("comparator-table2-replication", "paths"): "of its own Table~2, on $",
    ("comparator-table2-replication", "max_abs_difference_gaussian"): "the largest difference is $",
    ("comparator-table2-replication", "max_deviation_beyond_rounding_in_standard_errors"): ", within $",
    ("comparator-table2-replication", "printed_rounding_unit"): "lies within $",
    ("comparator-catalogue", "published_members"): "the evaluation code groups them: $",
    ("comparator-fixed-n-by-tier", "range_comparisons_at_most_400_within_two_standard_errors_of_one"):
        "the eight laws. In $",
    ("comparator-fixed-n-by-tier", "range_comparisons_at_most_400"): "of these $",
    ("comparator-sequences-by-tier", "hedged_capital_paths"):
        ["definition and run on $", "hedged capital among them, on $"],
    ("comparator-sequences-by-tier", "range_decision_standard_errors"): ["differ by more than ", "upper end exceeds "],
    ("comparator-sequences-by-tier", "range_t100_laws_decided_narrower"):
        ["the ledger is narrower on the ", "sequence is narrower on "],
    ("comparator-sequences-by-tier", "range_t1600_laws_decided_narrower"): ["it is narrower on all ", "and on all "],
    ("comparator-sequences-by-tier", "range_t400_bernoulli_0_08_paired_standard_errors"):
        "wider on Bernoulli$(0.08)$, by $",
    ("comparator-sequences-by-tier", "ledger_refined_candidates_per_end"): "from the statistic at $",
    ("comparator-fixed-n-by-tier", "range_n1600_without_the_bet_ratio_range"):
        "narrowest published interval, at ratios from $",
    ("comparator-real-columns", "range_tier_n1600_without_the_bet_ratio_range"):
        "narrowest published interval, with ratios from $",
    ("comparator-sequences-by-tier", "range_cells_without_ledger_sequences"):
        "Where no ledger sequence was measured, at $",
    ("comparator-sequences-by-tier", "range_monitored_ball_ratio_range_without_ledger_sequences"):
        "narrowest published sequence there runs from $",
    ("comparator-guarantee-checks", "ecs_exact_lattice_a1_cells_at_level"): "the hull meets the level at all $",
    ("comparator-unspent-nats-n100", "other_tiers_smallest_interval_lower_end_nats"): "range tier and lies above $",
    ("comparator-fixed-n-by-tier", "range_standard_error_bound_largest"): "two widths, is at most $",
    ("comparator-fixed-n-by-tier", "proxy_standard_error_bound_largest"): "in the range tier and $",
}
TEXT_AT_USED: set[tuple[str, str]] = set()


def anchor(stem: str, key: str, at):
    """The section's own words before the number, where it prints the number; else ``at``."""
    if (stem, key) in TEXT_AT:
        TEXT_AT_USED.add((stem, key))
        return TEXT_AT[(stem, key)]
    return at


def put(stem: str, key: str, value, at, within: tuple[str, ...] = ()) -> None:
    """One reported number, with the words printed just before it; ``within`` names the other
    files that print it, beside the supplement fragment."""
    v = float(value)
    assert math.isfinite(v), (stem, key, value)
    group = NUMBERS.setdefault(stem, {"_in": SCOPE})
    assert key not in group, f"duplicate key {stem}.{key}"
    group[key] = {"value": v, "at": anchor(stem, key, at)}
    if within:
        group[key]["in"] = [SCOPE, *within]


def put_group(stem: str, key: str, values: dict, at) -> None:
    """Several reported numbers under one anchor (a range, a pair, a list)."""
    group = NUMBERS.setdefault(stem, {"_in": SCOPE})
    assert key not in group, f"duplicate key {stem}.{key}"
    rec = {"at": anchor(stem, key, at)}
    for k, v in values.items():
        v = float(v)
        assert math.isfinite(v), (stem, key, k, v)
        rec[k] = v
    group[key] = rec


def fmt(v: float, d: int) -> str:
    """``v`` printed at ``d`` decimals, rounded half up on its shortest decimal spelling."""
    q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    s = format(q, "f")
    return s.lstrip("-") if set(s) <= set("-0.") else s


def slug(s: str) -> str:
    """A law or column name as part of a numbers key."""
    return s.removeprefix("real-").replace("-", "_").replace(".", "_")


# %% [markdown]
# ## The stored rows
#
# Each row is one member (a registered interval or sequence) on one law, at one sample size or
# horizon and one level. A row names the member's guarantee (exact, conservative, asymptotic or
# time-uniform), its guarantee class (the class its widths may be ranked in: exact and conservative
# intervals share the fixed-n class), its knowledge tier (what it must be told about the law:
# nothing, the range, a sub-Gaussian proxy, a central moment, or the variance), whether it is
# randomized or tuned to the horizon, and whether it is one of this paper's members.

# %%
FIXED = load_run("fixed_sample_run.json.gz")
SEQ = load_run("sequential_run.json.gz")
REAL = load_run("real_column_run.json.gz")
RERUN = load_run("fourfold_rerun.json.gz")
# The re-run of this paper's three members with the repaired package, and the fourfold repeats of
# its rows. The repeat set was fixed before the re-run ran: every row that fails first and, whatever
# its reading, the monitored ball's row on the two-point law in panel C, which the fourfold re-run
# repeated on the old code, so that its repeat replaces that fourfold row like for like. The second
# file is opened, not looked up, so a record of this run names it even when it is not there.
REPAIRED = load_run("repaired_members_run.json.gz")
REPEAT_FILE = "repaired_members_fourfold_rerun.json.gz"
try:
    REPEAT = load_run(REPEAT_FILE)
except FileNotFoundError:
    REPEAT = None
PRINTED = json.loads((RES / "table2_printed_ratios.json").read_text(encoding="utf-8"))
RUNS = {"fixed-sample run": FIXED, "sequential run": SEQ, "real-column run": REAL}
for run, d in [*RUNS.items(), ("fourfold re-run", RERUN), (REPAIRED["run"], REPAIRED),
               *([(REPEAT["run"], REPEAT)] if REPEAT else [])]:
    assert d["row_count"] == len(d["rows"])
    print(f"{run}: {len(d['rows'])} rows, panels {sorted({r['panel'] for r in d['rows']})}")
print(f"{REPEAT_FILE}: {'present' if REPEAT else 'absent'}")

FS = 8
TIERS = ("nothing", "range", "proxy", "moment", "variance", "law")
TIER_LABEL = {"nothing": "nothing", "range": "range", "proxy": "sub-Gaussian proxy", "moment": "central moment",
              "variance": "variance", "law": "the law"}
TIER_COLOR = {"nothing": "#7F7F7F", "range": "#0072B2", "proxy": "#E69F00", "moment": "#009E73",
              "variance": "#CC79A7", "law": "#D55E00"}
CLASS_ORDER = ("fixed-n", "asymptotic", "time-uniform")
CLASS_LABEL = {"fixed-n": "fixed-$n$", "asymptotic": "asymptotic", "time-uniform": "time-uniform"}
# A minimum coverage below the level by less than this is a floating-point tie: the minimum is
# attained at an endpoint's one-sided limit, where the coverage equals the level.
TIE_TOL = 1e-12


def wilson_quantile(rows: list[dict]) -> float:
    """The quantile of the stored coverage intervals, read back from their own endpoints.

    Every stored interval is the Wilson score interval of its counts at one level, and its
    midpoint fixes the quantile: with ``p = k / n`` and midpoint ``m``,
    ``m (1 + z^2 / n) = p + z^2 / (2 n)``, so ``z^2 = n (p - m) / (m - 1/2)``. A row whose
    endpoint is clipped at 0 or 1 carries no quantile, and at ``p = 1/2`` the midpoint is
    1/2 whatever the quantile; the median over the rows that are left is taken, so no one
    row's rounding decides it. The level is then ``2 Phi(z) - 1``.
    """
    zs = []
    for r in rows:
        if r["status"] != "ok" or r["kind"] == "exact":
            continue
        m = r["measurements"]
        k, n = (m["covered"], m["reps"]) if r["kind"] == "interval" else (m["paths_missed"], m["reps"])
        lo, hi = ((m["coverage_lo95"], m["coverage_hi95"]) if r["kind"] == "interval"
                  else (m["miscoverage_lo95"], m["miscoverage_hi95"]))
        if not (lo > 0.0 and hi < 1.0):
            continue
        mid = 0.5 * (lo + hi)
        if abs(mid - 0.5) < 1e-6:
            continue
        u = n * (k / n - mid) / (mid - 0.5)
        if u > 0:
            zs.append(math.sqrt(u))
    assert len(zs) > 100, len(zs)
    return statistics.median(zs)


Z95 = wilson_quantile([r for d in RUNS.values() for r in d["rows"]])
WILSON_LEVEL = 2.0 * float(stats.norm.cdf(Z95)) - 1.0  # read from the rows, not typed
assert abs(WILSON_LEVEL - 0.95) < 1e-9, WILSON_LEVEL  # the level the section prints as 95%
print(f"the stored coverage intervals are at level {WILSON_LEVEL:.10g} (quantile {Z95:.12g})")


def size_of(r: dict) -> int:
    return r["horizon"] if r["kind"] == "sequence" else r["n"]


def wilson(k: int, n: int) -> tuple[float, float]:
    """The 95% Wilson score interval for a proportion k / n."""
    p = k / n
    den = 1.0 + Z95 * Z95 / n
    centre = (p + Z95 * Z95 / (2.0 * n)) / den
    half = Z95 * math.sqrt(p * (1.0 - p) / n + Z95 * Z95 / (4.0 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


ORIG: dict[tuple, dict] = {}
for run, d in RUNS.items():
    for r in d["rows"]:
        k = (run, r["panel"], r["member"], r["law"]["name"], size_of(r), r["alpha"])
        assert k not in ORIG, k
        ORIG[k] = r
# The re-run replaces each row of record of this paper's three members by its row on the same draws,
# under the key of the row it replaces. The repair changes how a member computes its sets, not what
# it is registered as: guarantee, class, tier and flags stay; the label and the reference may change.
REPAIRED_MEMBERS = ("ecs-exact-lattice", "ecs-markov-mixture", "ecs-monitored")
REGISTERED = ("kind", "guarantee", "guarantee_class", "knowledge", "horizon_tuned", "randomized", "oracle",
              "this_paper", "law")
FIRST = dict(ORIG)  # the first row of each cell: the row of record, or its re-run for the three members
REPLACED: set[tuple] = set()
for rr in REPAIRED["rows"]:
    o = rr["replaces"]
    k = (o["run"], o["panel"], o["member"], o["law"], o.get("n", o.get("horizon")), o["alpha"])
    assert k in ORIG and k not in REPLACED, k  # one new row per row of record
    old, new = ORIG[k], {f: v for f, v in rr.items() if f != "replaces"}
    assert set(new) - {"failure"} == set(old) - {"failure"}, (k, sorted(set(new) ^ set(old)))  # the stored schema
    assert (new["panel"], new["member"], new["law"]["name"], size_of(new), new["alpha"]) == k[1:], k  # the same cell
    # The same replicates and checkpoints. The stored rows carry no seed: the seed of each new row was
    # checked against that of its row of record before the row went into the cut.
    assert new["reps"] == old["reps"] and new.get("checkpoints") == old.get("checkpoints"), k
    assert all(new[f] == old[f] for f in REGISTERED), \
        f"the re-run changes what a member is registered as: {k}, {[f for f in REGISTERED if new[f] != old[f]]}"
    FIRST[k] = new
    REPLACED.add(k)
assert REPLACED == {k for k in ORIG if k[2] in REPAIRED_MEMBERS}, sorted({k for k in ORIG if k[2] in REPAIRED_MEMBERS}
                                                                         - REPLACED)[:3]
print(f"rows of record replaced by the re-run: {len(REPLACED)}")


def record_key(o: dict) -> tuple:
    """The key of the row of record that a fourfold row re-runs (its ``rerun_of``)."""
    (k,) = [k for k in ORIG if k[0] == o["run"] and k[2] == o["member"] and k[3] == o["law"]
            and k[4] == o.get("n", o.get("horizon")) and k[5] == o["alpha"]]
    return k


RERUN_OF: dict[tuple, dict] = {}
SUPERSEDED_RERUN: dict[tuple, dict] = {}  # fourfold rows of rows of record that the re-run replaced
for rr in RERUN["rows"]:
    k = record_key(rr["rerun_of"])
    assert rr["reps"] == rr["reps_factor"] * ORIG[k]["reps"]
    (SUPERSEDED_RERUN if k in REPLACED else RERUN_OF)[k] = rr
# One of the eleven re-ran a row the re-run replaces: the monitored ball's, panel C, two-point law.
assert len(RERUN_OF) == 10 and len(RERUN["rows"]) == 11
assert set(SUPERSEDED_RERUN) == {("sequential run", "C", "ecs-monitored", "two-point-0.4-0.6", 10000, 0.05)}, \
    sorted(SUPERSEDED_RERUN)
for rr in (REPEAT["rows"] if REPEAT else []):
    # A repeat re-runs a row of the re-run at four times its replicates, and replaces the fourfold row
    # of the same cell where the fourfold re-run repeated it.
    k = record_key(rr["rerun_of"])
    assert k in REPLACED and k not in RERUN_OF, k
    assert rr["reps"] == rr["reps_factor"] * FIRST[k]["reps"], k
    p = rr["replaces"]
    assert (p is not None) == (k in SUPERSEDED_RERUN), k
    if p is not None:
        s = SUPERSEDED_RERUN[k]
        assert (p["run"], p["member"], p["law"], p.get("n", p.get("horizon")), p["alpha"]) == (
            "fourfold re-run", s["member"], s["law"]["name"], size_of(s), s["alpha"]), k
    RERUN_OF[k] = {f: v for f, v in rr.items() if f != "replaces"}
assert {rr["reps_factor"] for rr in RERUN_OF.values()} == {RERUN["rows"][0]["reps_factor"]}
ROWS = dict(FIRST)  # each re-run cell replaced by its re-run
for k, rr in RERUN_OF.items():
    ROWS[k] = {**rr, "panel": FIRST[k]["panel"]}
print("fourfold rows set aside with the rows of record they re-ran:",
      sorted((k[2], k[1], k[3], k[4], k[5]) for k in SUPERSEDED_RERUN))
print(f"fourfold repeats of rows of the re-run: {len(REPEAT['rows']) if REPEAT else 0}")

# The stored coverage intervals are 95% Wilson intervals on the replicate counts: the rows of record,
# the re-run's rows and the fourfold repeats of the re-run's rows.
for r in [*ORIG.values(), *(FIRST[k] for k in sorted(REPLACED)), *(REPEAT["rows"] if REPEAT else [])]:
    if r["status"] != "ok" or r["kind"] == "exact":
        continue
    m = r["measurements"]
    k_, n_ = (m["covered"], m["reps"]) if r["kind"] == "interval" else (m["paths_missed"], m["reps"])
    lo, hi = wilson(k_, n_)
    if r["kind"] == "interval":
        assert abs(lo - m["coverage_lo95"]) < 1e-12 and abs(hi - m["coverage_hi95"]) < 1e-12, r["member"]
    else:
        assert abs(lo - m["miscoverage_lo95"]) < 1e-12 and abs(hi - m["miscoverage_hi95"]) < 1e-12, r["member"]
print("every stored coverage interval is the 95% Wilson interval of its counts")

# %% [markdown]
# ## Guarantee checks
#
# A member fails its registered guarantee in a cell when the exact binary enumeration (panel A1)
# finds a minimum coverage below 1 - alpha, or when the 95% Wilson interval of a Monte Carlo cell
# lies wholly on the wrong side of the level: below 1 - alpha for an exact or conservative
# interval, above 1 - alpha as well for an exact one, and a time-uniform miscoverage above alpha
# for a sequence. An asymptotic member registers no finite-sample guarantee and cannot fail one.
# The Monte Carlo verdict is read after the re-run; for this paper's three re-run members the first
# row of a cell is its row in the re-run. A member that fails anywhere is not counted as valid
# anywhere: a guarantee is a statement about every law it covers.

# %%
def a1_deficit(r: dict) -> float:
    return (1.0 - r["alpha"]) - r["measurements"]["min_coverage"]


def mc_fails(r: dict) -> bool:
    if r["status"] != "ok" or r["kind"] == "exact":
        return False
    m, a = r["measurements"], r["alpha"]
    if r["kind"] == "interval":
        if r["guarantee"] in ("exact", "conservative") and m["coverage_hi95"] < 1.0 - a:
            return True
        return r["guarantee"] == "exact" and m["coverage_lo95"] > 1.0 - a
    return r["guarantee"].startswith("time-uniform") and m["miscoverage_lo95"] > a


# Whether the Wilson interval of a Monte Carlo row lies wholly below the level (mc_fails also holds for
# an exact member wholly above it).
def mc_below(r: dict) -> bool:
    m, a = r["measurements"], r["alpha"]
    if r["kind"] == "interval":
        return m["coverage_hi95"] < 1.0 - a
    return m["miscoverage_lo95"] > a


A1 = [r for k, r in ROWS.items() if r["panel"] == "A1"]
A1_FAIL = defaultdict(list)
for r in A1:
    assert r["status"] == "ok"
    if r["guarantee"] == "asymptotic":
        continue
    # Endpoints monotone in the count: the minimum over the grid is the exact infimum.
    assert r["measurements"]["min_coverage_exact"], r["member"]
    if a1_deficit(r) > TIE_TOL:
        A1_FAIL[r["member"]].append(r)
A1_CELLS = defaultdict(int)
for r in A1:
    A1_CELLS[r["member"]] += 1
FIRST_FAIL = [k for k, r in FIRST.items() if mc_fails(r)]
MC_FAIL = defaultdict(list)
for k, r in ROWS.items():
    if mc_fails(r):
        MC_FAIL[r["member"]].append(k)
# A row of the re-run that fails first needs its fourfold repeat, which only the sixth file holds.
missing_repeat = sorted(k for k in FIRST_FAIL if k not in RERUN_OF)
assert not missing_repeat, f"cells that fail first and were not re-run (their repeat goes in {REPEAT_FILE}): " \
    f"{missing_repeat}"
# The cells re-run at four times their replicates: every cell that failed first, and the cell whose
# fourfold row the re-run set aside, which the repeat set holds whatever its reading.
assert set(SUPERSEDED_RERUN) <= set(RERUN_OF), "the repeat of the set-aside fourfold cell is missing"
assert set(RERUN_OF) == set(FIRST_FAIL) | set(SUPERSEDED_RERUN), \
    "the re-run covers exactly the cells that failed first and the set-aside cell"
REFUTED = set(A1_FAIL) | set(MC_FAIL)
print("members failing their guarantee:", sorted(REFUTED))
for mem, rs in sorted(A1_FAIL.items()):
    print(f"  A1 {mem}: {len(rs)} of {A1_CELLS[mem]} cells, deficits "
          f"{sorted('%.3g' % a1_deficit(r) for r in rs)}")
for mem, ks in sorted(MC_FAIL.items()):
    for k in ks:
        m0, m1 = FIRST[k]["measurements"], ROWS[k]["measurements"]
        print(f"  Monte Carlo {mem} {k[1]} {k[3]} size {k[4]} alpha {k[5]}: first "
              f"{m0.get('paths_missed', m0.get('covered'))} of {m0['reps']}, re-run "
              f"{m1.get('paths_missed', m1.get('covered'))} of {m1['reps']}")

# %% [markdown]
# ## This paper's re-run members
#
# Three of this paper's members are built on its constructions: the exact lattice threshold, the
# Krichevsky-Trofimov ball with the Markov threshold, and the monitored ball. The runs of record
# computed them with an earlier version of the package, whose lattice threshold scanned 257
# candidate means and could miss an acceptance island, and whose Markov threshold charged
# log(1/alpha) + (1/2) log n (with t in place of n for the monitored ball) in place of the realized
# Krichevsky-Trofimov regret. Their rows here are the re-run with the repaired package, on the
# draws of the rows they replace, and the checks above apply to them as to every member: a member
# that fails its guarantee in any cell is excluded from every comparison, and the catalogue gives
# the cells.
#
# The realized regret exceeds (1/2) log n at every count, at every size these runs use, so on the
# same draws each new Krichevsky-Trofimov set contains the old one. The cell below checks the
# consequence in every cell of the two members built on that ball: the new rows cover no less, miss
# on no more paths and are no narrower than the rows they replace. The exact lattice threshold's new
# sets need not contain the old ones, so its rows are checked only as every member's are.

# %%
assert all(FIRST[k]["this_paper"] for k in REPLACED)
assert A1_CELLS["ecs-exact-lattice"] == 18
KT_MEMBERS = ("ecs-markov-mixture", "ecs-monitored")
WIDTH_REL = 1e-12  # a mean width that equals the old one may differ from it by rounding
KT_MSG = "a re-run row of a Krichevsky-Trofimov member is narrower than, or covers less than, the row it replaces"
kt_checked = 0
for k in sorted(REPLACED):
    old, new = ORIG[k], FIRST[k]
    if k[2] not in KT_MEMBERS or old["status"] != "ok" or new["status"] != "ok":
        continue
    m0, m1 = old["measurements"], new["measurements"]
    if new["kind"] == "exact":
        assert m1["min_coverage"] >= m0["min_coverage"] - TIE_TOL, (KT_MSG, k)
        assert m1["mean_coverage"] >= m0["mean_coverage"] - TIE_TOL, (KT_MSG, k)
        assert m1["mean_expected_width"] >= m0["mean_expected_width"] * (1.0 - WIDTH_REL), (KT_MSG, k)
    elif new["kind"] == "interval":
        assert m1["covered"] >= m0["covered"], (KT_MSG, k)
        assert m1["frac_nan"] == m0["frac_nan"] == 0 and m1["frac_infinite"] == m0["frac_infinite"] == 0, k
        assert m1["mean_width"] >= m0["mean_width"] * (1.0 - WIDTH_REL), (KT_MSG, k)
    else:
        assert m1["paths_missed"] <= m0["paths_missed"], (KT_MSG, k)
        for t, w0 in m0["widths"].items():
            w1 = m1["widths"][t]
            assert w1["mean_width"] >= w0["mean_width"] * (1.0 - WIDTH_REL), (KT_MSG, k, t)
    kt_checked += 1
assert kt_checked == sum(k[2] in KT_MEMBERS for k in REPLACED), "a row of the two members did not run in both runs"
print(f"rows of the Krichevsky-Trofimov members that cover no less and are no narrower than the rows they "
      f"replace: {kt_checked} of {sum(k[2] in KT_MEMBERS for k in REPLACED)}")
# Before the repair this member failed no cell, and its sets only grew.
assert "ecs-markov-mixture" not in REFUTED and "ecs-markov-mixture" not in MC_FAIL


def exclusion_reason(mem: str) -> str:
    """The cells in which a member fails its guarantee, read from the rows (after the re-run)."""
    parts = []
    if mem in A1_FAIL:
        rs = sorted(A1_FAIL[mem], key=lambda r: (r["n"], r["alpha"]))
        parts.append(f"exact minimum coverage below 1 - alpha in {len(rs)} of {A1_CELLS[mem]} pairs: "
                     + "; ".join(f"{fmt(r['measurements']['min_coverage'], 7)} at n = {r['n']}, "
                                 f"alpha = {fmt(r['alpha'], 2)}" for r in rs))
    for k in sorted(MC_FAIL.get(mem, [])):
        m1 = ROWS[k]["measurements"]
        what = (f"covered {m1['covered']:,} of {m1['reps']:,} replicates at n = {k[4]:,}"
                if ROWS[k]["kind"] == "interval" else
                f"missed on {m1['paths_missed']:,} of {m1['reps']:,} paths through t = {k[4]:,}")
        parts.append(f"{what} on {k[3]}, alpha = {fmt(k[5], 2)} ({k[0]}, panel {k[1]})"
                     + (", after the fourfold re-run" if k in RERUN_OF else ""))
    return "fails its guarantee: " + "; ".join(parts)


EXCLUDED = set(REFUTED)  # a member that fails its guarantee anywhere is never valid
EXCLUDED_REASON = {mem: exclusion_reason(mem) for mem in sorted(EXCLUDED)}
# Which way the re-run came out is read from its rows: a row that fails first, or an A1 deficit.
REPAIRED_FIRST_FAIL = sorted(k for k in FIRST_FAIL if k in REPLACED)
REPAIRED_FAILING = sorted(m for m in REPAIRED_MEMBERS if m in REFUTED)
print("rows of the re-run that fail first (re-run at four times their replicates):",
      [(k[2], k[1], k[3], k[4], k[5]) for k in REPAIRED_FIRST_FAIL])
print("re-run members that fail their guarantee:", REPAIRED_FAILING)
for mem in REPAIRED_MEMBERS:
    print(f"  {mem}: {EXCLUDED_REASON.get(mem, 'meets its guarantee in every cell')}")
if not REPAIRED_FIRST_FAIL and not REPAIRED_FAILING:
    # Every re-run member passes: nothing of the three is excluded, and the only repeat is the
    # pre-registered one of the set-aside cell.
    assert {record_key(rr["rerun_of"]) for rr in (REPEAT["rows"] if REPEAT else [])} == set(SUPERSEDED_RERUN)
    assert not (EXCLUDED & set(REPAIRED_MEMBERS))
else:
    # A row that fails first has its repeat; a member that fails after it is excluded with its cells.
    assert set(REPAIRED_FIRST_FAIL) <= set(RERUN_OF) and all(m in EXCLUDED_REASON for m in REPAIRED_FAILING)

# %% [markdown]
# ## Validity and empty sets
#
# A member is valid in a cell when its guarantee is exact or conservative (time-uniform for a
# sequence), it ran, every set it returned there was finite, the cell's Wilson interval is not
# wholly on the wrong side of the level after the re-run, and it keeps its guarantee everywhere.
#
# An empty set is not a reason to exclude a member: it is a legitimate event for an exact or
# e-process inversion, and it counts against the level. This paper's ledger members return an
# empty set as NaN endpoints (`../reproduce/bench_members.py`), and the runner counts it as a miss.
# Every mean width below takes an empty set at width zero. For an interval the stored mean width is
# over the defined sets, so the mean with empty sets at zero is that mean times one minus the
# fraction empty. For a sequence the stored mean width at a checkpoint is over the paths whose set
# is defined there; the fraction empty at the checkpoint is the share of paths that the paired
# ratio against the normal-mixture reference leaves out, since the reference's sets are never empty
# or infinite. A published sequence that reports an empty running intersection with its lower end
# above its upper end enters the stored mean at a negative width; the paired ratio counts that set
# at zero, and the reference's width does not depend on the data, so the ratio times the
# reference's width is the mean with the set at zero. Infinite sets still exclude a member.

# %%
# The members whose empty sets are NaN endpoints (documented in ../reproduce/bench_members.py).
EMPTY_AS_NAN = {"ecs-ledger-flat", "ecs-ledger-up", "ecs-ledger-flat-cs", "ecs-ledger-up-cs"}
REF_SEQ = "normal-mixture-cs"


def interval_width(r: dict) -> float:
    """The mean width with empty sets at width zero (the stored mean is over the defined sets)."""
    m = r["measurements"]
    return m["mean_width"] * (1.0 - m["frac_nan"])


def valid_interval(r: dict) -> bool:
    """An exact or conservative interval that ran cleanly in the cell and keeps its guarantee everywhere."""
    if r["status"] != "ok" or r["kind"] != "interval" or r["guarantee"] not in ("exact", "conservative"):
        return False
    m = r["measurements"]
    if r["member"] in EXCLUDED or mc_fails(r) or m["frac_infinite"] != 0 or m["mean_width"] is None:
        return False
    assert m["frac_nan"] == 0 or r["member"] in EMPTY_AS_NAN, r["member"]
    return True


NM_WIDTH: dict[tuple, float] = {}  # the reference's width does not depend on the data
for k, r in ROWS.items():
    if r["member"] == REF_SEQ and r["status"] == "ok":
        for t, w in r["measurements"]["widths"].items():
            assert abs(w["mean_width"] - w["median_width"]) <= 1e-12 * w["mean_width"] and w["frac_infinite"] == 0
            # Its width is the same on every path, so its ratio to itself has standard error 0.
            self_ratio = w.get("width_ratio", {}).get(REF_SEQ)
            assert self_ratio is None or (self_ratio["ratio_of_means"] == 1.0
                                          and self_ratio["ratio_of_means_se"] == 0.0), (k, t)
            NM_WIDTH[(k[0], k[1], k[3], k[4], k[5], int(t))] = w["mean_width"]

SEQ_EMPTY = []  # (run, panel, member, law, horizon, alpha, t, empty paths, paths)
SEQ_INVERTED = []  # (run, panel, member, law, horizon, alpha, t, stored mean, mean with the set at zero)
for k, r in ROWS.items():
    if r["kind"] != "sequence" or r["status"] != "ok":
        continue
    w0, w0se = {}, {}
    for t, w in r["measurements"]["widths"].items():
        if w["mean_width"] is None or w["frac_infinite"] != 0 or REF_SEQ not in w.get("width_ratio", {}):
            continue
        ratio = w["width_ratio"][REF_SEQ]
        empty = round(ratio["frac_excluded"] * r["reps"])
        assert abs(empty - ratio["frac_excluded"] * r["reps"]) < 1e-9 and ratio["pairs"] == r["reps"] - empty
        # The other reference, the transcribed PrPl-EB sequence, can itself be empty, so it leaves out at least as many.
        other = w["width_ratio"].get("wsr-prpl-eb-cs-port")
        assert other is None or other["frac_excluded"] >= ratio["frac_excluded"] - 1e-12
        assert empty == 0 or r["member"] in EMPTY_AS_NAN, (k, t)
        stored = w["mean_width"]
        at_zero = ratio["ratio_of_means"] * NM_WIDTH[(k[0], k[1], k[3], k[4], k[5], int(t))]
        assert at_zero >= stored * (1.0 - 1e-12), (k, t)
        if at_zero - stored > 1e-12 * stored:
            SEQ_INVERTED.append((*k[:2], k[2], k[3], k[4], k[5], int(t), stored, at_zero))
            defined = at_zero
        else:
            defined = stored
        if empty:
            SEQ_EMPTY.append((*k[:2], k[2], k[3], k[4], k[5], int(t), empty, r["reps"]))
        w0[int(t)] = defined * (1.0 - empty / r["reps"])
        # The reference's width is the same on every path, so the paired ratio's standard error
        # times that width is the standard error of this member's mean width over its own paths.
        w0se[int(t)] = ratio["ratio_of_means_se"] * NM_WIDTH[(k[0], k[1], k[3], k[4], k[5], int(t))]
    r["w0"], r["w0se"] = w0, w0se


def seq_width(r: dict, t: int) -> float | None:
    """The mean width at checkpoint t with empty sets at width zero, or None (no width, or infinite sets)."""
    return r.get("w0", {}).get(t)


def seq_width_se(r: dict, t: int) -> float | None:
    """The standard error of that mean width, over the member's own paths."""
    return r.get("w0se", {}).get(t)


def valid_sequence(r: dict, t: int) -> bool:
    if r["status"] != "ok" or r["kind"] != "sequence" or r["guarantee"] != "time-uniform":
        return False
    return r["member"] not in EXCLUDED and not mc_fails(r) and seq_width(r, t) is not None


print("empty sets among the exact-or-conservative intervals (NaN endpoints):")
for k, r in sorted(ROWS.items()):
    if (r["kind"] == "interval" and r["status"] == "ok" and r["guarantee"] in ("exact", "conservative")
            and r["measurements"]["frac_nan"]):
        assert r["member"] in EMPTY_AS_NAN
        m = r["measurements"]
        print(f"  {k[0]} {k[1]} {k[2]} {k[3]} n={k[4]} alpha={k[5]}: {round(m['frac_nan'] * m['reps'])} "
              f"of {m['reps']} replicates")
print("empty sets among the sequences (NaN endpoints), by checkpoint:")
for e in SEQ_EMPTY:
    print(f"  {e[0]} {e[1]} {e[2]} {e[3]} horizon={e[4]} alpha={e[5]} t={e[6]}: {e[7]} of {e[8]} paths")
print("published sequences whose stored mean counts an empty running intersection at a negative width:")
for e in SEQ_INVERTED:
    print(f"  {e[0]} {e[1]} {e[2]} {e[3]} horizon={e[4]} alpha={e[5]} t={e[6]}: stored {e[7]:.6g}, "
          f"with the set at zero {e[8]:.6g}")

# %% [markdown]
# ## The catalogue
#
# A family is one construction from one source, with its implementations (a packaged one and a
# transcription), its tunings and its parameter choices (a moment order, a bet constant) counted as
# its members. The full per-member catalogue is written as a CSV, with the cells in which each
# excluded member fails its guarantee and a note after the reference where a member's code departs
# from the definition its reference gives; the table counts families and marks with a dagger a
# family whose every member is excluded.

# %%
FAMILY = {
    # fixed-n intervals that need nothing beyond the data (exact binary members)
    "binom-test-inversion": "Sterne (binomial-test inversion)", "sterne": "Sterne (binomial-test inversion)",
    "blaker": "Blaker", "clopper-pearson": "Clopper--Pearson", "clopper-pearson-scipy": "Clopper--Pearson",
    "ecs-exact-lattice": "exact lattice threshold (this paper)",
    # asymptotic intervals
    "agresti-coull": "Agresti--Coull", "jeffreys": "Jeffreys", "student-t": "Student $t$",
    "wald-binomial": "Wald", "wald-z": "Wald", "wilson": "Wilson score", "wilson-scipy": "Wilson score",
    "wilson-cc": "Wilson score", "bootstrap-basic": "bootstrap (Efron)", "bootstrap-bca": "bootstrap (Efron)",
    "bootstrap-percentile": "bootstrap (Efron)",
    # range tier, fixed n
    "anderson": "Anderson (DKW band)", "bentkus": "Bentkus", "chernoff-kl": "Chernoff, relative entropy (Hoeffding)",
    "hoeffding": "Hoeffding", "maurer-pontil": "Maurer--Pontil empirical Bernstein",
    "ecs-extremal-2pt": "extremal two-point bet (this paper)", "ecs-ledger-flat": "ledger (this paper)",
    "ecs-ledger-up": "ledger (this paper)", "ecs-markov-mixture": "Krichevsky--Trofimov ball, Markov threshold (this paper)",
    "ge-betting": "Gaussian-efficient betting (Martinez-Taboada and Ramdas)",
    "ge-betting-randomized": "Gaussian-efficient betting (Martinez-Taboada and Ramdas)",
    "orabona-jun-ci": "universal portfolio (Orabona and Jun)", "ryu-bhatt-ci": "universal gambling (Ryu and Bhatt)",
    "shekhar-ramdas-ci": "truncated bet (Shekhar and Ramdas)", "star-bets": "STaR-Bets (Voracek and Orabona)",
    "star-bets-randomized": "STaR-Bets (Voracek and Orabona)",
    "wsr-agrapa-ci": "aGRAPA (Waudby-Smith and Ramdas)", "wsr-agrapa-ci-c0.75": "aGRAPA (Waudby-Smith and Ramdas)",
    "wsr-lbow-ci": "LBOW (Waudby-Smith and Ramdas)", "wsr-lbow-ci-c0.75": "LBOW (Waudby-Smith and Ramdas)",
    "wsr-hedged-ci": "hedged capital (Waudby-Smith and Ramdas)",
    "wsr-hedged-ci-port": "hedged capital (Waudby-Smith and Ramdas)",
    "wsr-hedged-ci-tuned": "hedged capital (Waudby-Smith and Ramdas)",
    "wsr-product-bet-ci": "fixed-horizon product bet (Waudby-Smith and Ramdas)",
    "wsr-prpl-eb-ci": "PrPl-EB (Waudby-Smith and Ramdas)", "wsr-prpl-eb-ci-port": "PrPl-EB (Waudby-Smith and Ramdas)",
    "wsr-prpl-eb-ci-tuned": "PrPl-EB (Waudby-Smith and Ramdas)",
    "wsr-prpl-hoeffding-ci": "PrPl-Hoeffding (Waudby-Smith and Ramdas)",
    # sub-Gaussian proxy tier, fixed n
    "chernoff-subgaussian": "Chernoff, sub-Gaussian", "ecs-markov-proxy": "Markov threshold, proxy (this paper)",
    "mtr-ci": "variance-adaptive Chernoff (Ramdas and Martinez-Taboada)",
    "mtr-ci-logrepair": "variance-adaptive Chernoff (Ramdas and Martinez-Taboada)",
    "mtr-gaffke-ci": "Gaffke merger (Ramdas and Martinez-Taboada)",
    # central-moment tier, fixed n
    "catoni-ci": "Catoni", "chen-catoni-ci-p1.5": "generalized Catoni (Chen, Jin, Li and Xu)",
    "median-of-means-ci-p1.5": "median of means (Bubeck, Cesa-Bianchi and Lugosi)",
    "median-of-means-ci-p2": "median of means (Bubeck, Cesa-Bianchi and Lugosi)",
    "mtr-moment-ci-p3": "moment Chernoff (Ramdas and Martinez-Taboada)",
    "mtr-moment-ci-p4": "moment Chernoff (Ramdas and Martinez-Taboada)",
    "p-catoni-ci-p1.5": "$p$-Catoni (Wang and Ramdas)", "p-catoni-ci-p2": "$p$-Catoni (Wang and Ramdas)",
    # variance tier (the true variance is read), fixed n
    "bernstein-known-variance": "Bernstein, true variance", "z-known-sigma": "$z$, known $\\sigma$",
    "ecs-gaussian-markov": "Markov threshold, known $\\sigma$ (this paper)",
    "ecs-gaussian-calibrated": "calibrated threshold, known $\\sigma$ (this paper)",
    # sequences
    "mtr-moment-cs-p3": "moment Chernoff (Ramdas and Martinez-Taboada)",
    "mtr-moment-cs-p4": "moment Chernoff (Ramdas and Martinez-Taboada)",
    "p-catoni-cs-p1.5": "$p$-Catoni (Wang and Ramdas)", "p-catoni-cs-p1.5-ri": "$p$-Catoni (Wang and Ramdas)",
    "p-catoni-cs-p2": "$p$-Catoni (Wang and Ramdas)", "p-catoni-cs-p2-ri": "$p$-Catoni (Wang and Ramdas)",
    "normal-mixture-cs": "normal mixture (Robbins)", "confseq-normal-mixture-cs": "normal mixture (Robbins)",
    "confseq-normal-mixture-horizon-cs": "normal mixture (Robbins)",
    "confseq-poly-stitching-cs": "polynomial stitching (Howard et al.)",
    "ecs-conjugate-mixture-cs": "Gaussian-conjugate mixture (this paper)",
    "mtr-cs": "LIL sequence (Ramdas and Martinez-Taboada)",
    "conjmix-empbern-cs": "conjugate-mixture empirical Bernstein (Howard et al.)",
    "conjmix-empbern-cs-full-alpha": "conjugate-mixture empirical Bernstein (Howard et al.)",
    "conjmix-hoeffding-cs": "conjugate-mixture Hoeffding (Howard et al.)",
    "ecs-ledger-flat-cs": "ledger (this paper)", "ecs-ledger-up-cs": "ledger (this paper)",
    "ecs-monitored": "monitored ball (this paper)",
    "wsr-hedged-cs": "hedged capital (Waudby-Smith and Ramdas)",
    "wsr-hedged-cs-port": "hedged capital (Waudby-Smith and Ramdas)",
    "wsr-hedged-cs-mixture": "hedged capital (Waudby-Smith and Ramdas)",
    "wsr-hedged-cs-mixture-port": "hedged capital (Waudby-Smith and Ramdas)",
    "wsr-prpl-eb-cs": "PrPl-EB (Waudby-Smith and Ramdas)", "wsr-prpl-eb-cs-port": "PrPl-EB (Waudby-Smith and Ramdas)",
    "wsr-prpl-hoeffding-cs": "PrPl-Hoeffding (Waudby-Smith and Ramdas)",
}
# The difference, in plain words, between members of one family that appear side by side in a table
# or figure; every member a table or figure names is checked against this map.
VARIANT_WORDS = {
    "wsr-hedged-ci": "as packaged in confseq, at its defaults",
    "wsr-hedged-ci-tuned": "as packaged in confseq, tuned as in the paper",
    "wsr-hedged-ci-port": "transcribed from the paper",
    "wsr-prpl-eb-ci": "as packaged in confseq, at its defaults",
    "wsr-prpl-eb-ci-tuned": "as packaged in confseq, with the running intersection",
    "wsr-prpl-eb-ci-port": "transcribed from the paper",
    "wsr-hedged-cs": "the larger one-sided capital, as packaged in confseq",
    "wsr-hedged-cs-port": "the larger one-sided capital, transcribed from the paper",
    "wsr-hedged-cs-mixture": "the mean of the one-sided capitals, as packaged in confseq",
    "wsr-hedged-cs-mixture-port": "the mean of the one-sided capitals, transcribed from the paper",
    "ecs-ledger-flat-cs": "flattened leader", "ecs-ledger-up-cs": "universal portfolio",
    "ecs-ledger-flat": "flattened leader", "ecs-ledger-up": "universal portfolio",
}

META: dict[str, dict] = {}
USE: dict[str, dict] = defaultdict(lambda: {"runs": set(), "panels": set(), "cells": 0, "ok": 0})
for (run, panel, mem, *_), r in FIRST.items():  # the re-run's rows carry the three members' labels
    meta = {k: r[k] for k in ("label", "kind", "guarantee", "guarantee_class", "knowledge", "horizon_tuned",
                              "randomized", "oracle", "this_paper", "reference")}
    meta["kind"] = "sequence" if r["kind"] == "sequence" else "interval"
    assert META.setdefault(mem, meta) == meta, mem
    u = USE[mem]
    u["runs"].add(run)
    u["panels"].add(panel)
    u["cells"] += 1
    u["ok"] += r["status"] == "ok"
assert set(META) == set(FAMILY), sorted(set(META) ^ set(FAMILY))
assert all(META[m]["this_paper"] == m.startswith("ecs-") for m in META)
assert all(META[m]["this_paper"] for m in REPAIRED_MEMBERS)
# So a re-run member that fails its guarantee takes its family out of every comparison, and the
# family table marks it.
assert all(sum(FAMILY[x] == FAMILY[m] for x in META) == 1 for m in REPAIRED_MEMBERS), \
    "each re-run member is its family's only member"
RUN_ORDER = ("fixed-sample run", "sequential run", "real-column run")
PANEL_ORDER = ("A1", "A2", "B", "D1", "E", "C", "D2", "B-real", "C-real")


def plain(name: str) -> str:
    """A family name without its TeX markup, for sorting."""
    return name.replace("$", "").replace("\\", "").replace("{", "").replace("}", "").lower()


def member_name(mem: str) -> str:
    """The member's literature name: its family, with 'randomized' or 'tuned to the horizon' where it applies."""
    extra = [w for w, flag in (("randomized", META[mem]["randomized"]),
                               ("tuned to the horizon", META[mem]["horizon_tuned"])) if flag]
    return ", ".join([FAMILY[mem], *extra])


def member_names(mems) -> dict[str, str]:
    """Names for members shown together; two members of one family are told apart in plain words."""
    mems = sorted(set(mems))
    out = {}
    for m in mems:
        name = member_name(m)
        if any(member_name(x) == name for x in mems if x != m):
            assert m in VARIANT_WORDS, f"no plain-words difference recorded for {m}"
            name = f"{name}, {VARIANT_WORDS[m]}"
        out[m] = name
    assert len(set(out.values())) == len(out), out
    return out


# Where a member's code departs from the definition its reference gives, the catalogue says so after
# the reference, as the binomial-test inversion's stored reference already does.
REFERENCE_NOTE = {
    "jeffreys": ("; implemented as statsmodels' equal-tailed posterior interval, without that paper's boundary "
                 "values (lower end 0 at the count 0, upper end 1 at the count n)"),
}
assert set(REFERENCE_NOTE) <= set(META)

buf = io.StringIO()
w = csv.writer(buf, lineterminator="\n")
w.writerow(["member", "label", "family", "kind", "guarantee", "guarantee_class", "knowledge_tier", "oracle",
            "horizon_tuned", "randomized", "this_paper", "runs", "panels", "cells", "cells_failed_to_run",
            "fails_its_guarantee", "excluded", "reference"])
for mem in sorted(META, key=lambda m: (CLASS_ORDER.index(META[m]["guarantee_class"]),
                                       TIERS.index(META[m]["knowledge"]), FAMILY[m], m)):
    mt, u = META[mem], USE[mem]
    w.writerow([mem, mt["label"], FAMILY[mem].replace("--", "-").replace("$", "").replace("\\sigma", "sigma"),
                mt["kind"], mt["guarantee"], mt["guarantee_class"], mt["knowledge"], int(mt["oracle"]),
                int(mt["horizon_tuned"]), int(mt["randomized"]), int(mt["this_paper"]),
                "; ".join(x for x in RUN_ORDER if x in u["runs"]),
                " ".join(p for p in PANEL_ORDER if p in u["panels"]), u["cells"], u["cells"] - u["ok"],
                int(mem in REFUTED), EXCLUDED_REASON.get(mem, ""), mt["reference"] + REFERENCE_NOTE.get(mem, "")])
(RES / "catalogue.csv").write_text(buf.getvalue(), encoding="utf-8")
print(f"wrote results/{TOPIC}/catalogue.csv: {len(META)} members, {len(EXCLUDED)} excluded")

# %%
CAT_RUNS = ("fixed-sample run", "sequential run")
fam_rows: dict[tuple, dict] = {}
for mem, mt in META.items():
    if not (USE[mem]["runs"] & set(CAT_RUNS)):
        continue
    ran = any(r["status"] == "ok" for k, r in FIRST.items() if k[2] == mem and k[0] in CAT_RUNS)
    key = (mt["guarantee_class"], mt["knowledge"], FAMILY[mem])
    f = fam_rows.setdefault(key, {"members": 0, "ran": 0, "tuned": False, "rnd": False, "excluded": 0})
    f["members"] += 1
    f["ran"] += ran
    f["tuned"] |= mt["horizon_tuned"]
    f["rnd"] |= mt["randomized"]
    f["excluded"] += mem in EXCLUDED
assert all(f["members"] == f["ran"] for f in fam_rows.values())
# A family is marked when every member of it is excluded; a family with one excluded member among
# valid ones (the binomial-test inversion beside the transcribed Sterne interval) is not. A family
# name can head two rows (hedged capital, as intervals and as sequences), so a row is its whole key.
DAGGER_ROWS = {key for key, f in fam_rows.items() if f["excluded"] == f["members"]}
print("families excluded from every comparison:", sorted(DAGGER_ROWS))
lines = [r"\begin{tabular}{lllrcc}", r"\toprule",
         r"Family & Guarantee class & Knowledge & Members run & Horizon-tuned & Randomized \\", r"\midrule"]
prev = None
for key in sorted(fam_rows, key=lambda k: (CLASS_ORDER.index(k[0]), TIERS.index(k[1]), plain(k[2]))):
    cls, tier, fam = key
    f = fam_rows[key]
    if prev is not None and cls != prev:
        lines.append(r"\midrule")
    prev = cls
    dag = r"$^\dagger$" if key in DAGGER_ROWS else ""
    lines.append(f"{fam}{dag} & {CLASS_LABEL[cls]} & {TIER_LABEL[tier]} & {f['members']} & "
                 f"{'yes' if f['tuned'] else ''} & {'yes' if f['rnd'] else ''} \\\\")
lines.append(r"\bottomrule")
if DAGGER_ROWS:
    lines.append(r"\multicolumn{6}{l}{\footnotesize $^\dagger$\,Listed, and excluded from every comparison: "
                 r"every member of the family fails its guarantee.} \\")
lines.append(r"\end{tabular}")
write_table("catalogue.tex", "\n".join(lines))

S = "comparator-catalogue"
members_fs = sorted(m for m in META if "fixed-sample run" in USE[m]["runs"])
members_seq = sorted(m for m in META if "sequential run" in USE[m]["runs"])
ours_cat = {m for m in set(members_fs) | set(members_seq) if META[m]["this_paper"]}
put(S, "members_fixed_sample_run", len(members_fs), "the fixed-sample run carries")
put(S, "members_sequential_run", len(members_seq), "the sequential run carries")
put(S, "families", len(fam_rows), "members fall into")
put(S, "members_this_paper", len(ours_cat), "of them are this paper's")
put(S, "members_this_paper_excluded", len(ours_cat & EXCLUDED), "excluded from every comparison:")
put(S, "members_this_paper_compared", len(ours_cat - EXCLUDED), "this paper's members compared:")
by_ct = defaultdict(int)
for m in set(members_fs) | set(members_seq):
    by_ct[(META[m]["guarantee_class"], META[m]["knowledge"])] += 1
for (cls, tier), c in sorted(by_ct.items(), key=lambda kv: (CLASS_ORDER.index(kv[0][0]), TIERS.index(kv[0][1]))):
    put(S, f"members_{cls}_{tier}".replace("-", "_"), c, f"{CLASS_LABEL[cls].replace('$', '')} members of the {tier} tier")
failed_cells = [k for k, r in FIRST.items() if r["status"] != "ok"]
put(S, "cells_failed_to_run", len(failed_cells), "cells failed to run")
# The counts that open the section, two of them printed again where the main text points to it:
# the published families of fixed-sample intervals and of confidence sequences, a family counted
# once in each run it appears in, and the published members, counting variants. Published means
# not this paper's.
pub_members = {m for m in META if not META[m]["this_paper"] and USE[m]["runs"] & set(CAT_RUNS)}
pub_families = {run: {FAMILY[m] for m in pub_members if run in USE[m]["runs"]} for run in CAT_RUNS}
assert all(META[m]["kind"] == "interval" for m in pub_members if "fixed-sample run" in USE[m]["runs"])
assert all(META[m]["kind"] == "sequence" for m in pub_members if "sequential run" in USE[m]["runs"])
assert (len(pub_families["fixed-sample run"]), len(pub_families["sequential run"]), len(pub_members)) == (35, 10, 75)
put(S, "published_families_fixed_sample", len(pub_families["fixed-sample run"]),
    ["in one common harness, beside $", "In the supplementary material, $"], within=(MAIN_TEXT,))
put(S, "published_families_sequences", len(pub_families["sequential run"]), "of fixed-sample intervals and $",
    within=(MAIN_TEXT,))
put(S, "published_members", len(pub_members), "confidence sequences for a mean, $")
print("published families: fixed-sample", len(pub_families["fixed-sample run"]), "| sequences",
      len(pub_families["sequential run"]), "| published members", len(pub_members))
print("families:", len(fam_rows), "| members by class and tier:", sorted(by_ct.items()))
print("cells that failed to run:", [(k[2], k[3], k[4]) for k in failed_cells])
print("their reason:", sorted({FIRST[k]["failure"] for k in failed_cells}))

# %% [markdown]
# ## Width against unspent budget at n = 100
#
# Panel B (eight bounded laws on [0, 1]), alpha = 0.05, n = 100. One point per member and law, for
# every exact or conservative member that is not excluded: x is the member's mean width over the
# mean width of the narrowest valid member in that cell, y its unspent nats, log(alpha / m) for a
# realized miscoverage m. A cell with no miss gives only a 95% lower bound, drawn hollow with an
# arrow; that bound grows with the cell's replicates, so the arrows sit in bands, one per replicate
# count (printed below). The colour is the knowledge tier and the marker tells a randomized member
# (diamond) from a deterministic one (circle); every member drawn is conservative, so the guarantee
# needs no marker. This paper's members carry a black edge. A member with an infinite set in the
# cell is left out and counted. The narrowest valid member of a cell may come from any tier; the
# cell below prints it for each law.

# %%
F1_N, F1_A = 100, 0.05  # which cell the section reports; the level's value is read below
B_LAWS = sorted({k[3] for k in ROWS if k[0] == "fixed-sample run" and k[1] == "B"})
assert len(B_LAWS) == 8
RANDOM_MARK = {False: "o", True: "D"}


def cell_rows(run: str, panel: str, law: str, size: int, alpha: float) -> list[dict]:
    return [r for k, r in ROWS.items() if k[0] == run and k[1] == panel and k[3] == law and k[4] == size
            and k[5] == alpha]


def narrowest(rows: list[dict], pred) -> dict | None:
    ok = [r for r in rows if pred(r)]
    return min(ok, key=lambda r: (interval_width(r), r["member"])) if ok else None


pts = []
skipped_infinite = []
for law in B_LAWS:
    rs = cell_rows("fixed-sample run", "B", law, F1_N, F1_A)
    best = narrowest(rs, valid_interval)
    for r in rs:
        if r["status"] != "ok" or r["guarantee"] not in ("exact", "conservative") or r["member"] in EXCLUDED:
            continue
        m = r["measurements"]
        if m["mean_width"] is None or m["frac_infinite"] != 0:
            skipped_infinite.append((r["member"], law))
            continue
        assert r["member"] not in REFUTED and not mc_fails(r)
        lower_only = m["nats_bound"] == "lower-only"
        y = m["unspent_nats_lo95"] if lower_only else m["unspent_nats"]
        pts.append({"member": r["member"], "law": law, "tier": r["knowledge"], "guarantee": r["guarantee"],
                    "randomized": bool(r["randomized"]), "paper": r["this_paper"],
                    "x": interval_width(r) / interval_width(best), "y": y, "lower_only": lower_only,
                    "reps": m["reps"]})
print(f"{len(pts)} points; left out (an infinite set): {sorted(set(m for m, _ in skipped_infinite))}")
for law in B_LAWS:
    b = narrowest(cell_rows("fixed-sample run", "B", law, F1_N, F1_A), valid_interval)
    print(f"  narrowest valid member, {law}: {b['member']} ({b['knowledge']} tier), mean width {interval_width(b):.5f}")
guarantees_here = sorted({p["guarantee"] for p in pts})
print("guarantees among the points:", guarantees_here)
assert guarantees_here == ["conservative"], "the marker carries randomization only while the guarantee is uniform"
bands = sorted({(p["reps"], round(p["y"], 3)) for p in pts if p["lower_only"]})
print("no-miss lower bounds (replicates, nats):", bands)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for p in sorted(pts, key=lambda p: p["paper"]):
    col = TIER_COLOR[p["tier"]]
    mk = RANDOM_MARK[p["randomized"]]
    edge, size, z = ("black", 6.0, 4) if p["paper"] else (col, 4.0, 3)
    if p["lower_only"]:
        ax.errorbar([p["x"]], [p["y"]], yerr=[[0.0], [0.45]], lolims=True, fmt="none", ecolor=col,
                    elinewidth=0.7, capsize=2.2, zorder=z - 1, alpha=0.8)
        ax.plot([p["x"]], [p["y"]], ls="none", marker=mk, ms=size, mfc="white", mec=edge if p["paper"] else col,
                mew=0.9, zorder=z)
    else:
        ax.plot([p["x"]], [p["y"]], ls="none", marker=mk, ms=size, mfc=col, mec=edge, mew=0.9 if p["paper"] else 0.4,
                zorder=z, alpha=0.95)
ax.axhline(0.0, color="0.35", lw=0.8, ls="--", zorder=0)
ax.set_xscale("log")
xt = [v for v in (1, 1.5, 2, 3, 5, 10, 20, 40) if v <= max(p["x"] for p in pts) * 1.05]
ax.set_xticks(xt)
ax.set_xticklabels([f"{v:g}" for v in xt])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("mean width / narrowest valid member's mean width", fontsize=FS)
ax.set_ylabel("unspent budget (nats)", fontsize=FS)
ax.tick_params(labelsize=FS)
tiers_here = [t for t in TIERS if any(p["tier"] == t for p in pts)]
handles = [Line2D([], [], ls="none", marker="o", ms=5, mfc=TIER_COLOR[t], mec=TIER_COLOR[t]) for t in tiers_here]
labels = [TIER_LABEL[t] for t in tiers_here]
handles += [Line2D([], [], ls="none", marker=RANDOM_MARK[False], ms=5, mfc="0.6", mec="0.6"),
            Line2D([], [], ls="none", marker=RANDOM_MARK[True], ms=5, mfc="0.6", mec="0.6"),
            Line2D([], [], ls="none", marker="o", ms=6, mfc="0.75", mec="black", mew=0.9),
            Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec="0.35", mew=0.9)]
labels += ["deterministic", "randomized", "this paper's member", "no miss: 95% lower bound"]
ax.legend(handles, labels, fontsize=FS, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2))
fig.tight_layout()
save_pdf(fig, "information_plane.pdf")

# %%
S = "comparator-unspent-nats-n100"
for t in tiers_here:
    tp = [p for p in pts if p["tier"] == t]
    two = [p["y"] for p in tp if not p["lower_only"]]
    low = [p["y"] for p in tp if p["lower_only"]]
    put(S, f"{t}_points", len(tp), f"the {t} tier contributes")
    put(S, f"{t}_points_without_a_miss", len(low), f"{t} tier, cells without a miss:")
    if two:
        put(S, f"{t}_median_unspent_nats", statistics.median(two), f"median unspent budget of the {t} tier is")
        put_group(S, f"{t}_unspent_nats_range", {"low": min(two), "high": max(two)}, f"{t} tier ranges from")
    if low:
        put(S, f"{t}_smallest_lower_bound_nats", min(low), f"{t} tier leaves at least")
    print(f"tier {t}: {len(tp)} points, {len(two)} with a miss (median "
          f"{statistics.median(two) if two else float('nan'):.3f} nats), {len(low)} without "
          f"(lower bounds {min(low) if low else float('nan'):.3f} to {max(low) if low else float('nan'):.3f})")
rnd = [p for p in pts if p["randomized"] and not p["lower_only"]]
put(S, "randomized_median_unspent_nats", statistics.median(p["y"] for p in rnd),
    "the randomized members leave a median of")
put(S, "randomized_points", len([p for p in pts if p["randomized"]]), "randomized members give")
put(S, "this_paper_extremal_bet_median_unspent_nats",
    statistics.median(p["y"] for p in pts if p["member"] == "ecs-extremal-2pt"),
    "extremal two-point bet leaves a median of")
assert not any(p["lower_only"] for p in pts if p["member"] == "ecs-extremal-2pt")
put(S, "points", len(pts), "the figure carries")
# The level of the comparison, as the rows of the cell carry it.
(LEVEL_B,) = {r["alpha"] for law in B_LAWS for r in cell_rows("fixed-sample run", "B", law, F1_N, F1_A)}
put(S, "level", LEVEL_B, r"$\alpha =")
# The section says that the 95% Wilson interval of each randomized member's point contains 1 - alpha.
for p in pts:
    if p["randomized"]:
        (r,) = [r for r in cell_rows("fixed-sample run", "B", p["law"], F1_N, F1_A) if r["member"] == p["member"]]
        assert r["measurements"]["coverage_lo95"] <= 1.0 - F1_A <= r["measurements"]["coverage_hi95"], p
put(S, "nominal_coverage", 1.0 - LEVEL_B, "of each point contains $")
put(S, "wilson_interval_level", WILSON_LEVEL,
    ["throughout the benchmark, and a $", "points. The $", "at the lower end of its $", "with an arrow. The $"])
print("randomized members drawn:", sorted({p["member"] for p in pts if p["randomized"]}))
# The caption reads the 95% interval of each point's unspent budget, from the Wilson interval of its
# coverage (the stored unspent_nats_lo95 and unspent_nats_hi95, rebuilt here from the counts; a point
# with no miss has a one-sided interval). It contains zero at every point of a randomized member of the
# range tier, and it lies above the printed bound at every point of the other tiers.


def unspent_interval(p: dict) -> tuple[float, float]:
    (r,) = [r for r in cell_rows("fixed-sample run", "B", p["law"], F1_N, F1_A) if r["member"] == p["member"]]
    m, a = r["measurements"], r["alpha"]
    lo_c, hi_c = wilson(m["covered"], m["reps"])
    lo = math.log(a / (1.0 - lo_c))
    assert abs(lo - m["unspent_nats_lo95"]) < 1e-9, p
    if p["lower_only"]:  # no miss: the interval is one-sided
        assert m["covered"] == m["reps"] and m["unspent_nats_hi95"] is None, p
        return lo, math.inf
    hi = math.log(a / (1.0 - hi_c))
    assert abs(hi - m["unspent_nats_hi95"]) < 1e-9, p
    return lo, hi


PT_INTERVAL = {(p["member"], p["law"]): unspent_interval(p) for p in pts}
RANDOMIZED_RANGE_PTS = [p for p in pts if p["randomized"] and p["tier"] == "range"]
assert RANDOMIZED_RANGE_PTS
assert all(PT_INTERVAL[(p["member"], p["law"])][0] <= 0.0 <= PT_INTERVAL[(p["member"], p["law"])][1]
           for p in RANDOMIZED_RANGE_PTS)
put(S, "randomized_range_points_interval_containing_zero", len(RANDOMIZED_RANGE_PTS),
    "the 95% interval of the unspent budget contains zero at")
OTHER_TIERS_LO = min(PT_INTERVAL[(p["member"], p["law"])][0] for p in pts if p["tier"] != "range")
assert float(fmt(OTHER_TIERS_LO, 2)) <= OTHER_TIERS_LO, OTHER_TIERS_LO  # "lies above" at the printed decimals
put(S, "other_tiers_smallest_interval_lower_end_nats", OTHER_TIERS_LO,
    "the 95% interval of the unspent budget lies above, at every point of the other tiers,")
print(f"95% intervals of the unspent budget: {len(RANDOMIZED_RANGE_PTS)} randomized range-tier points, every one "
      f"containing zero; lowest end over the other tiers {OTHER_TIERS_LO:.4f} nats")
# The section counts the laws by their narrowest valid member, of any tier: a randomized member of the
# range tier on six of the eight laws, and Catoni's interval (central-moment tier) on the other two.
B_NARROWEST = {law: narrowest(cell_rows("fixed-sample run", "B", law, F1_N, F1_A), valid_interval) for law in B_LAWS}
NARROWEST_RANDOMIZED_RANGE = [law for law, b in B_NARROWEST.items() if b["randomized"] and b["knowledge"] == "range"]
NARROWEST_CATONI = [law for law, b in B_NARROWEST.items() if b["member"] == "catoni-ci"]
put(S, "laws_narrowest_randomized_range_tier", len(NARROWEST_RANDOMIZED_RANGE), "by width and unspent budget. On")
put(S, "laws_narrowest_catoni", len(NARROWEST_CATONI), "On the other")
print("laws whose narrowest valid member is randomized and in the range tier:", len(NARROWEST_RANDOMIZED_RANGE),
      "| those members:", sorted({B_NARROWEST[law]["member"] for law in NARROWEST_RANDOMIZED_RANGE}))
print("laws whose narrowest valid member is Catoni's interval:", NARROWEST_CATONI,
      "| the laws not in the first group:", sorted(set(B_LAWS) - set(NARROWEST_RANDOMIZED_RANGE)))
# The protocol says that at n = 100 the two outward moves onto the grid of candidate means on which the
# ledger members are inverted add at most about two percent to their mean width. The member
# (../reproduce/bench_members.py: ledger_interval and
# its constants _FLOOR, _COARSE, _FINE) scans 129 coarse candidates over [1e-4, 1 - 1e-4], then 129 fine
# ones over the outermost accepted coarse candidates widened by one coarse step s, and moves each end out
# to the adjacent rejected fine candidate. So a set is rounded by at most two fine steps, and a fine step
# is at most (W + 2 s) / 128 for a set of width W. The bound is linear in W, so it holds for the mean
# width. The member inverts on its unit scale: it rescales the data by the law's declared support, so W
# is the stored mean width over the length of that support.
LEDGER_FLOOR, LEDGER_COARSE, LEDGER_FINE = 1e-4, 129, 129
LEDGER_COARSE_STEP = (1.0 - 2.0 * LEDGER_FLOOR) / (LEDGER_COARSE - 1)
LEDGER_ROUNDING = {}
for law in B_LAWS:
    for r in cell_rows("fixed-sample run", "B", law, F1_N, F1_A):
        if r["member"] in ("ecs-ledger-up", "ecs-ledger-flat"):
            assert r["measurements"]["frac_nan"] == 0 and r["measurements"]["frac_infinite"] == 0, (law, r["member"])
            lo_b, hi_b = r["law"]["bounds"]
            w_unit = interval_width(r) / (hi_b - lo_b)
            LEDGER_ROUNDING[(law, r["member"])] = (
                2.0 * (w_unit + 2.0 * LEDGER_COARSE_STEP) / ((LEDGER_FINE - 1) * w_unit))
assert len(LEDGER_ROUNDING) == 2 * len(B_LAWS), sorted(LEDGER_ROUNDING)
assert all((law, m) in {(p["law"], p["member"]) for p in pts} for law, m in LEDGER_ROUNDING)
assert 0.015 <= max(LEDGER_ROUNDING.values()) < 0.025, max(LEDGER_ROUNDING.values())  # "about two percent"
put(S, "ledger_rounding_bound_largest_over_mean_width", max(LEDGER_ROUNDING.values()),
    "at $n = 100$ the two moves add at most about")
for (law, mem), v in sorted(LEDGER_ROUNDING.items()):
    print(f"ledger rounding bound, {law}, {mem}: {v:.5f} of the mean width")

# %% [markdown]
# ## Width by knowledge tier against n
#
# Panel B, alpha = 0.05, n in {25, 100, 400, 1600}. In each tier this paper's member is set against
# the narrowest valid published member of the same tier, and the ratio is this paper's mean width
# over the published one's, so a value below one means this paper's member is the narrower. In the
# range tier this paper's member is the extremal two-point bet, compared only at the (law, n) where
# it ran: it is this paper's narrowest range member wherever it ran (checked below), and at
# n = 1,600 it ran on two of the eight laws. In the sub-Gaussian proxy tier it is the Markov
# threshold with the proxy, at every (law, n). One panel per law.

# %%
F2_NS = (25, 100, 400, 1600)
COMPARED = {"range": "ecs-extremal-2pt", "proxy": "ecs-markov-proxy"}  # this paper's member set against each tier


def tier_compare(rows: list[dict], tier: str) -> tuple[dict, dict] | None:
    """This paper's compared member of the tier and the narrowest valid published member of the tier."""
    ours = [r for r in rows if r["member"] == COMPARED[tier] and valid_interval(r)]
    theirs = narrowest(rows, lambda r: r["knowledge"] == tier and not r["this_paper"] and valid_interval(r))
    if not ours or theirs is None:
        return None
    best_ours = narrowest(rows, lambda r: r["knowledge"] == tier and r["this_paper"] and valid_interval(r))
    assert best_ours["member"] == COMPARED[tier], (tier, best_ours["member"])
    return ours[0], theirs


def pair_ratio_se(ours: dict, theirs: dict) -> tuple[float, float, str]:
    """The width ratio and its standard error. Where the published member is one of the run's
    paired references, the stored paired ratio and its standard error; elsewhere the rows hold
    each member's width standard deviation but not the pair's covariance, so the entry is the
    bound ``(s_a / sqrt(k_a) + r s_b / sqrt(k_b)) / mean_b``, which holds for any correlation
    between the two widths."""
    mo, mt = ours["measurements"], theirs["measurements"]
    assert mo["frac_nan"] == 0 and mt["frac_nan"] == 0  # no empty sets: the stored s.d. is over every replicate
    ratio = interval_width(ours) / interval_width(theirs)
    stored = (mo.get("width_ratio") or {}).get(theirs["member"])
    if stored is not None:
        assert abs(stored["ratio_of_means"] - ratio) < 0.01 * ratio
        return stored["ratio_of_means"], stored["ratio_of_means_se"], "paired"
    se = (mo["sd_width"] / math.sqrt(mo["reps"]) + ratio * mt["sd_width"] / math.sqrt(mt["reps"])) / mt["mean_width"]
    return ratio, se, "bound"


F2 = {}
for law in B_LAWS:
    for t in COMPARED:
        for n in F2_NS:
            pair = tier_compare(cell_rows("fixed-sample run", "B", law, n, 0.05), t)
            if pair:
                F2[(law, t, n)] = pair
LAW_TITLE = {"beta-0.5-0.5": "Beta(1/2, 1/2)", "beta-0.5-5": "Beta(1/2, 5)", "beta-0.5-50": "Beta(1/2, 50)",
             "beta-1-1": "uniform", "beta-10-30": "Beta(10, 30)", "beta-2-5": "Beta(2, 5)",
             "three-point-0-0.5-1": "three points {0, 1/2, 1}", "two-point-0.4-0.6": "two points {0.4, 0.6}",
             "bernoulli-0.08": "Bernoulli(0.08)"}


def law_tex(law: str) -> str:
    return LAW_TITLE.get(law, law).replace("{", r"\{").replace("}", r"\}")


def f2_ratio(key: tuple) -> float:
    o, th = F2[key]
    return interval_width(o) / interval_width(th)


F2_MARK = {"range": "o", "proxy": "s"}
fig, axes = plt.subplots(2, 4, figsize=(6.5, 4.3), sharex=True, sharey=True)
for ax, law in zip(axes.flat, B_LAWS, strict=True):
    for j, t in enumerate(COMPARED):
        ns = [n for n in F2_NS if (law, t, n) in F2]
        ys = [f2_ratio((law, t, n)) for n in ns]
        xs = [n * 10 ** ((j - 0.5) * 0.03) for n in ns]
        ax.plot(xs, ys, lw=1.0, color=TIER_COLOR[t], marker=F2_MARK[t], ms=3.8, mfc=TIER_COLOR[t],
                mec=TIER_COLOR[t], zorder=2)
    ax.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(LAW_TITLE[law], fontsize=FS)
    ax.tick_params(labelsize=FS)
for ax in axes[1]:
    ax.set_xticks(F2_NS)
    ax.set_xticklabels([str(n) for n in F2_NS])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel(r"$n$", fontsize=FS)
all_y = [f2_ratio(k) for k in F2]
y_lo, y_hi = min(all_y) / 1.1, max(all_y) * 1.1
# No 0.9 tick: on this log axis its label would touch the label of 1.
yt = [v for v in (0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0) if y_lo <= v <= y_hi]
axes[0][0].set_yticks(yt)
axes[0][0].set_yticklabels([f"{v:g}" for v in yt])
axes[0][0].yaxis.set_minor_formatter(NullFormatter())
axes[0][0].tick_params(axis="y", which="minor", length=0)
axes[0][0].set_ylim(y_lo, y_hi)
fig.supylabel("this paper's width over the narrowest published width", fontsize=FS)
handles = [Line2D([], [], color=TIER_COLOR[t], lw=1.0, marker=F2_MARK[t], ms=3.8, mfc=TIER_COLOR[t])
           for t in COMPARED]
labels = [f"{TIER_LABEL[t]} tier: {member_name(COMPARED[t])}" for t in COMPARED]
fig.legend(handles, labels, loc="lower center", ncol=1, fontsize=FS, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1))
save_pdf(fig, "width_by_tier.pdf")
for (law, t, n), (o, th) in sorted(F2.items()):
    print(f"F2 {law} {t} n={n}: this paper {o['member']} {interval_width(o):.5f}, published "
          f"{th['member']} {interval_width(th):.5f}, ratio {f2_ratio((law, t, n)):.4f}")

# %% [markdown]
# ## The fixed-sample comparison by tier
#
# Panel B, alpha = 0.05: per tier and n, the laws compared, the median over them of the ratio of
# this paper's member's mean width to the narrowest valid published member's, the range over the
# laws, and the number of laws where this paper's member is the narrower.
#
# Each range-tier ratio also carries the standard error the real-column section uses
# (`pair_ratio_se`): the stored paired one where the published member is a paired reference, else
# the bound that holds for any correlation between the two widths. The cell counts the
# comparisons whose ratio lies within twice that standard error of one.

# %%
def tier_summary(ratios: list[float]) -> dict:
    return {"median": statistics.median(ratios), "low": min(ratios), "high": max(ratios),
            "ours_narrower": sum(x < 1.0 for x in ratios), "laws": len(ratios), "ties": sum(x == 1.0 for x in ratios)}


T2 = {}
for t in COMPARED:
    for n in F2_NS:
        T2[(t, n)] = tier_summary([f2_ratio((law, t, n)) for law in B_LAWS if (law, t, n) in F2])
S = "comparator-fixed-n-by-tier"
# The main text prints the proxy tier's median ratio over the eight laws at the smallest and largest
# n, in the body and in Appendix B: "its median ratio grows from $1.005$ at $n = 25$ to $2.683$ at
# $n = 1{,}600$". Those two records name the main text as well; each value is pinned at its printed
# precision.
assert (T2[("proxy", 25)]["laws"], fmt(T2[("proxy", 25)]["median"], 3)) == (8, "1.005"), T2[("proxy", 25)]
assert (T2[("proxy", 1600)]["laws"], fmt(T2[("proxy", 1600)]["median"], 3)) == (8, "2.683"), T2[("proxy", 1600)]
MAIN_TEXT_MEDIANS_N = {("proxy", 25), ("proxy", 1600)}
for (t, n), s in T2.items():
    put(S, f"{t}_n{n}_median_ratio", s["median"], f"{t} tier at $n = {n}$, a median of",
        within=(MAIN_TEXT,) if (t, n) in MAIN_TEXT_MEDIANS_N else ())
    put_group(S, f"{t}_n{n}_ratio_range", {"low": s["low"], "high": s["high"]}, f"{t} tier at $n = {n}$, from")
    put(S, f"{t}_n{n}_laws_this_paper_narrower", s["ours_narrower"], f"narrower at $n = {n}$ on")
    put(S, f"{t}_n{n}_laws", s["laws"], f"at $n = {n}$ over")
    print(f"T2 {t} n={n}: median {s['median']:.4f}, range {s['low']:.4f}-{s['high']:.4f}, "
          f"narrower on {s['ours_narrower']} of {s['laws']}, exact ties {s['ties']}")
# The section prints the range tier's median ratio as one $0.990$ at both $n = 25$ and
# $n = 100$ and as $0.998$ at $n = 400$. At three decimals the medians at $n = 25$ and
# $n = 100$ spell the same number, so the printed $0.990$ cannot tell them apart and the
# record that claims it stands for one of the two: the sentence rests on all three
# spellings, and a median that drifts off its own breaks it here.
RANGE_MEDIAN_PRINTED = {25: "0.990", 100: "0.990", 400: "0.998"}
assert {n: fmt(T2[("range", n)]["median"], 3) for n in RANGE_MEDIAN_PRINTED} == RANGE_MEDIAN_PRINTED, \
    {n: fmt(T2[("range", n)]["median"], 3) for n in RANGE_MEDIAN_PRINTED}
print("narrowest published members in T2:", sorted({th["member"] for (o, th) in F2.values()}))
# The range-tier ratios against their standard error: the section reports how many lie within
# twice it of one, at n <= 400 and at n = 1,600.
RANGE_SE: dict[tuple[str, int], tuple[float, float]] = {}
for (law_, t_, n_), (o_, th_) in F2.items():
    if t_ != "range":
        continue
    ratio_, se_, kind_ = pair_ratio_se(o_, th_)
    assert kind_ == "bound", (law_, n_, kind_)  # the section calls every one of them a bound
    assert abs(ratio_ - f2_ratio((law_, t_, n_))) <= 1e-12 * ratio_
    RANGE_SE[(law_, n_)] = (ratio_, se_)
RANGE_SMALL = sorted(k for k in RANGE_SE if k[1] <= 400)
RANGE_LARGE = sorted(k for k in RANGE_SE if k[1] > 400)
within_two_se = [k for k in RANGE_SMALL if abs(RANGE_SE[k][0] - 1.0) <= 2.0 * RANGE_SE[k][1]]
assert len(RANGE_SMALL) == 24 and len(within_two_se) == 20, (len(RANGE_SMALL), len(within_two_se))
assert len(RANGE_LARGE) == 2 and all(abs(RANGE_SE[k][0] - 1.0) <= 2.0 * RANGE_SE[k][1] for k in RANGE_LARGE)
put(S, "range_comparisons_at_most_400", len(RANGE_SMALL), "range-tier comparisons at $n \\le 400$:")
put(S, "range_comparisons_at_most_400_within_two_standard_errors_of_one", len(within_two_se),
    "of them within twice its standard-error bound of one:")
put(S, "range_comparisons_at_1600", len(RANGE_LARGE), "range-tier comparisons at $n = 1{,}600$:")
for k in RANGE_SMALL + RANGE_LARGE:
    ratio_, se_ = RANGE_SE[k]
    print(f"  range s.e. {k[0]} n={k[1]}: ratio {ratio_:.6f}, s.e. bound {se_:.6f}, "
          f"|ratio - 1| / s.e. = {abs(ratio_ - 1.0) / se_:.2f}")
print(f"range tier: {len(within_two_se)} of {len(RANGE_SMALL)} comparisons at n <= 400 within two standard "
      f"errors of one; {sum(1 for k in RANGE_LARGE if abs(RANGE_SE[k][0] - 1.0) <= 2.0 * RANGE_SE[k][1])} "
      f"of {len(RANGE_LARGE)} at n = 1,600")
put(S, "level", LEVEL_B, r"panel B at $\alpha =")
# The figure's caption names the standard error of the ratios it draws and prints its largest value in
# each tier. No published member drawn is a paired reference of this paper's member, so each one is
# the bound that holds for any correlation between the two widths (pair_ratio_se). Printed at three
# decimals, each value must stay a bound.
F2_SE = {k: pair_ratio_se(*F2[k]) for k in F2}
assert all(kind_ == "bound" for _, _, kind_ in F2_SE.values()), sorted(k for k, v in F2_SE.items() if v[2] != "bound")
assert all(abs(F2_SE[k][0] - f2_ratio(k)) <= 1e-12 * f2_ratio(k) for k in F2)
F2_SE_LARGEST = {t: max(v[1] for k, v in F2_SE.items() if k[1] == t) for t in COMPARED}
assert all(float(fmt(v, 3)) >= v for v in F2_SE_LARGEST.values()), F2_SE_LARGEST
put(S, "range_standard_error_bound_largest", F2_SE_LARGEST["range"],
    "largest standard-error bound of a range-tier ratio in the figure:")
put(S, "proxy_standard_error_bound_largest", F2_SE_LARGEST["proxy"],
    "largest standard-error bound of a proxy-tier ratio in the figure:")
print("largest standard-error bound of a ratio drawn, by tier:", {t: round(v, 6) for t, v in F2_SE_LARGEST.items()})
# The support of the two-point law, as the protocol prints it (panel B and panel C run the same law).
(two_point,) = [lw for lw in B_LAWS if lw.startswith("two-point")]
two_point_bounds = {tuple(r["law"]["bounds"]) for k, r in ORIG.items() if k[3] == two_point}
assert len(two_point_bounds) == 1
((tp_lo, tp_hi),) = two_point_bounds
put_group(S, "two_point_law_support", {"low": tp_lo, "high": tp_hi}, r"the two-point law on $\{")
# The section says that the extremal two-point bet stays within five percent of the narrowest published
# interval on every law, and that the range-tier medians at sizes up to 400 lie within one percent of
# one: the largest distance from one of the ratios (every range-tier comparison, the figure's points)
# and of the medians at n <= 400.
RANGE_ALL_KEYS = [k for k in F2 if k[1] == "range"]
put(S, "range_largest_deviation_from_one", max(abs(f2_ratio(k) - 1.0) for k in RANGE_ALL_KEYS),
    "In the range tier the extremal two-point bet stays within")
put(S, "range_at_most_400_median_largest_deviation_from_one",
    max(abs(T2[("range", n)]["median"] - 1.0) for n in F2_NS if n <= 400), "the range-tier medians lie within")
print(f"range tier: largest |ratio - 1| over {len(RANGE_ALL_KEYS)} comparisons "
      f"{max(abs(f2_ratio(k) - 1.0) for k in RANGE_ALL_KEYS):.4f} (n <= 400: "
      f"{max(abs(f2_ratio(k) - 1.0) for k in RANGE_ALL_KEYS if k[2] <= 400):.4f}); largest |median - 1| at "
      f"n <= 400 {max(abs(T2[('range', n)]['median'] - 1.0) for n in F2_NS if n <= 400):.4f}")


# The range-tier comparisons above take only the laws and sizes with a run of the extremal two-point
# bet. The section also reads the laws at n = 1,600 without one: there it sets this paper's
# narrowest valid range-tier member against the narrowest valid published member of the range tier,
# with the same validity rule and the same ratio (the first mean width over the second, at
# alpha = 0.05), and gives the range of those ratios. The real-column section reads its columns the
# same way.
def range_without_bet(run: str, panel: str, places: list[str], n: int) -> list[dict]:
    """Each law or column of a panel at size n where the extremal two-point bet did not run, with this
    paper's narrowest valid range-tier member, the narrowest valid published one and their ratio."""
    out = []
    for place in places:
        rows = cell_rows(run, panel, place, n, 0.05)
        if any(r["member"] == COMPARED["range"] and r["status"] == "ok" for r in rows):
            continue
        ours = narrowest(rows, lambda r: r["knowledge"] == "range" and r["this_paper"] and valid_interval(r))
        theirs = narrowest(rows, lambda r: r["knowledge"] == "range" and not r["this_paper"] and valid_interval(r))
        e = {"place": place, "n": n, "ours": ours, "theirs": theirs, "ratio": None}
        if ours is not None and theirs is not None:
            assert ours["guarantee_class"] == theirs["guarantee_class"] == "fixed-n", (run, place, n)
            _, se, se_kind = pair_ratio_se(ours, theirs)
            e |= {"ratio": interval_width(ours) / interval_width(theirs), "se": se, "se_kind": se_kind}
        out.append(e)
    return out


def show_without_bet(what: str, es: list[dict]) -> None:
    for e in es:
        if e["ratio"] is None:
            print(f"  {what} {e['place']} n={e['n']}: not compared (this paper's member "
                  f"{e['ours'] and e['ours']['member']}, published {e['theirs'] and e['theirs']['member']})")
            continue
        o, th = e["ours"], e["theirs"]
        print(f"  {what} {e['place']} n={e['n']}: this paper {o['member']} {interval_width(o):.6f}, published "
              f"{th['member']} {interval_width(th):.6f}, ratio {e['ratio']:.6f} (printed {fmt(e['ratio'], 3)}), "
              f"s.e. {e['se']:.6f} ({e['se_kind']}), |ratio - 1| / s.e. = {abs(e['ratio'] - 1.0) / e['se']:.1f}")


RANGE_NO_BET = {n: range_without_bet("fixed-sample run", "B", B_LAWS, n) for n in F2_NS}
print("laws of panel B without the extremal two-point bet, by n:",
      {n: [e["place"] for e in es] for n, es in RANGE_NO_BET.items()})
# The bet ran on every law at n <= 400, so the laws it leaves out are those at n = 1,600.
assert all(not RANGE_NO_BET[n] for n in F2_NS if n != 1600), {n: len(es) for n, es in RANGE_NO_BET.items()}
NO_BET_1600 = [e for e in RANGE_NO_BET[1600] if e["ratio"] is not None]
show_without_bet("range tier without the bet,", RANGE_NO_BET[1600])
S = "comparator-fixed-n-by-tier"
put(S, "range_n1600_laws_without_the_bet", len(RANGE_NO_BET[1600]),
    "laws of panel B at $n = 1{,}600$ on which the bet did not run:")
put(S, "range_n1600_laws_without_the_bet_compared", len(NO_BET_1600),
    "of them compared in the range tier without the bet:")
put_group(S, "range_n1600_without_the_bet_ratio_range",
          {"low": min(e["ratio"] for e in NO_BET_1600), "high": max(e["ratio"] for e in NO_BET_1600)},
          "range tier without the bet at $n = 1{,}600$, from")
put(S, "range_n1600_without_the_bet_laws_this_paper_narrower", sum(e["ratio"] < 1.0 for e in NO_BET_1600),
    "narrower without the bet at $n = 1{,}600$ on")
# The section's sentence: six laws, on each of which this paper's member is the wider.
assert len(RANGE_NO_BET[1600]) == len(NO_BET_1600) == 6 and all(e["ratio"] > 1.0 for e in NO_BET_1600), \
    [(e["place"], e["ratio"]) for e in RANGE_NO_BET[1600]]
print(f"range tier without the bet at n = 1,600: {len(NO_BET_1600)} of {len(RANGE_NO_BET[1600])} laws compared, "
      f"ratios {fmt(min(e['ratio'] for e in NO_BET_1600), 3)} to {fmt(max(e['ratio'] for e in NO_BET_1600), 3)}, "
      f"this paper's member narrower on {sum(e['ratio'] < 1.0 for e in NO_BET_1600)}; "
      f"this paper's members {sorted({e['ours']['member'] for e in NO_BET_1600})}, "
      f"published {sorted({e['theirs']['member'] for e in NO_BET_1600})}")

# %% [markdown]
# ## The sequences
#
# Panel C (bounded laws), alpha = 0.05. A member's row is its path set to the horizon 10,000 when it
# has one, else its path set to 1,600. The figure draws the mean width at the checkpoints of the
# sequences of the sub-Gaussian proxy tier, this paper's and the published ones, on the three laws on
# which this paper's ledger sequences ran. The range-tier comparison at the same checkpoints is the
# content of the range-tier rows of the sequences table below, so the figure leaves that comparison out. Each
# published family is drawn by its narrowest member at t = 1600, the checkpoint reached by every row; a
# member tuned to the horizon is drawn dashed. The Gaussian-conjugate mixture of this paper coincides
# with the untuned normal mixture.
#
# The ledger sequences invert their statistic on one grid of 513 candidate means spanning
# [1e-4, 1 - 1e-4], and each end of a set is moved out to the next grid point, or to 0 or 1 at the end
# of the grid, which adds at most two grid steps, 2 delta with delta = (1 - 2e-4) / 512, to its width.
# Where the accepted means do not form an interval (the flattened leader's need not; the universal
# portfolio's do), or include no grid point, a stored set can also leave out accepted means; the
# interval below allows only for the widening. Every ratio of a ledger sequence's width is reported
# as the interval [(w - 2 delta) / w_pub, w / w_pub], with the published width w_pub as stored. The published
# hedged-capital sequences are inverted on grids as well: the packaged ones on 0, 0.001, ..., 1,
# each end moved out by one step, and the transcribed ones on 4001 points of [1e-6, 1 - 1e-6], each
# end moved in by less than one step (2.5e-4).
#
# The two blocks ran on different paths (the ledger sequences on 128 paths to 1,600, hedged capital
# on 300 to 10,000), so a difference of their mean widths has the standard error of a difference of
# independent means. A member's mean-width standard error at a checkpoint is the stored paired
# ratio-of-means standard error against the normal-mixture reference times that reference's width,
# since the reference's width is the same on every path.

# %%
def seq_rows(run: str, panel: str, alpha: float) -> dict[tuple, dict]:
    """One row per (member, law): the one with the longest horizon."""
    out: dict[tuple, dict] = {}
    for k, r in ROWS.items():
        if k[0] != run or k[1] != panel or k[5] != alpha:
            continue
        cur = out.get((k[2], k[3]))
        if cur is None or r["horizon"] > cur["horizon"]:
            out[(k[2], k[3])] = r
    return out


C05 = seq_rows("sequential run", "C", 0.05)
C_LAWS = sorted({law for _, law in C05})
CHECKS = (25, 100, 400, 1000, 1600, 10000)
LEDGER_SEQ = ("ecs-ledger-flat-cs", "ecs-ledger-up-cs")
GRID_STEP = (1.0 - 2e-4) / 512  # delta: the spacing of the ledger sequences' 513 candidate means
# The transcribed hedged-capital sequences invert on 4001 points of [1e-6, 1 - 1e-6] and round
# each end inward by less than one step, so their stored width understates the inverted one by
# less than two steps (the module conf_fiber.bench.methods.bounded_sequences: HEDGED_GRID, _EDGE, and
# the registrations' grid_resolution = (1 - 2 _EDGE) / (HEDGED_GRID - 1), rounding "inward").
HEDGED_GRID, HEDGED_EDGE = 4001, 1e-6
HEDGED_STEP = (1.0 - 2.0 * HEDGED_EDGE) / (HEDGED_GRID - 1)
SE_FACTOR = 3.0  # the section's threshold: three standard errors of a difference of means
# The section spells the threshold, so the table's footnote spells it too, from the same constant.
SE_FACTOR_WORD = {1.0: "one", 2.0: "two", 3.0: "three", 4.0: "four"}[SE_FACTOR]
PAPER_TIERS_C = [t for t in TIERS if any(r["knowledge"] == t and r["this_paper"] and r["member"] not in EXCLUDED
                                         for r in C05.values())]
print("tiers with a sequence of this paper in panel C:", PAPER_TIERS_C)
print("this paper's sequences in panel C, not excluded:",
      sorted({m for (m, _), r in C05.items() if r["this_paper"] and m not in EXCLUDED}))
# The three laws on which this paper's ledger sequences ran.
F3_LAWS = ("bernoulli-0.08", "beta-0.5-5", "beta-2-5")
assert set(F3_LAWS) <= set(C_LAWS)
assert all({lw for (m, lw) in C05 if m == s} == set(F3_LAWS) for s in LEDGER_SEQ)
assert all(C05[(s, lw)]["horizon"] == 1600 for s in LEDGER_SEQ for lw in F3_LAWS)
# On the two-point law a normal-mixture sequence is the narrowest published sequence of the
# proxy tier at every checkpoint but t = 1,000, where the sequence built on the law of the
# iterated logarithm is narrower.
TWO_POINT_C, LIL_SEQ = "two-point-0.4-0.6", "mtr-cs"
narrowest_two_point = {}
for ck_ in CHECKS:
    ok_ = [r for (m, lw), r in C05.items() if lw == TWO_POINT_C and r["knowledge"] == "proxy"
           and not r["this_paper"] and valid_sequence(r, ck_)]
    narrowest_two_point[ck_] = min(ok_, key=lambda r: (seq_width(r, ck_), r["member"]))["member"]
assert narrowest_two_point[1000] == LIL_SEQ, narrowest_two_point
assert all(FAMILY[m] == "normal mixture (Robbins)" for ck_, m in narrowest_two_point.items() if ck_ != 1000), \
    narrowest_two_point
print("narrowest published proxy-tier sequence on the two-point law:", narrowest_two_point)
# The Gaussian-conjugate mixture of this paper has the widths of the normal mixture that is not
# tuned to the horizon, at every law and checkpoint.
UNTUNED_NM = sorted(m for m in FAMILY if FAMILY[m] == "normal mixture (Robbins)" and not META[m]["horizon_tuned"])
for (m_, lw_), r_ in C05.items():
    if m_ != "ecs-conjugate-mixture-cs":
        continue
    for ck_ in CHECKS:
        w_ = seq_width(r_, ck_)
        if w_ is None:
            continue
        assert any(abs(w_ - seq_width(C05[(x_, lw_)], ck_)) <= 1e-12 * w_
                   for x_ in UNTUNED_NM if (x_, lw_) in C05), (lw_, ck_)
print("the Gaussian-conjugate mixture matches an untuned normal mixture at every law and checkpoint")
# In the range tier both ledger sequences are narrower than hedged capital on the two Beta laws at
# t = 100.
for lw_ in ("beta-0.5-5", "beta-2-5"):
    pub_ = min((r for (m, lw), r in C05.items() if lw == lw_ and r["knowledge"] == "range"
                and not r["this_paper"] and valid_sequence(r, 100)), key=lambda r: seq_width(r, 100))
    assert all(seq_width(C05[(s, lw_)], 100) < seq_width(pub_, 100) for s in LEDGER_SEQ), lw_
SEQ_STYLE = {  # one colour and marker per published family (this paper's member takes its tier's colour)
    "PrPl-EB (Waudby-Smith and Ramdas)": ("#000000", "v"),
    "PrPl-Hoeffding (Waudby-Smith and Ramdas)": ("#56B4E9", "D"),
    "hedged capital (Waudby-Smith and Ramdas)": ("#0072B2", "P"),
    "conjugate-mixture empirical Bernstein (Howard et al.)": ("#009E73", "X"),
    "conjugate-mixture Hoeffding (Howard et al.)": ("#CC79A7", "*"),
    "LIL sequence (Ramdas and Martinez-Taboada)": ("#7F7F7F", "<"),
    "normal mixture (Robbins)": ("#8C510A", "D"),
    "polynomial stitching (Howard et al.)": ("#999933", "P"),
}
# The figure draws the sub-Gaussian proxy tier alone; this paper's sequence of that tier is the Gaussian-conjugate
# mixture.
F3_TIER = "proxy"
assert F3_TIER in PAPER_TIERS_C
OUR_STYLE = {"ecs-conjugate-mixture-cs": ("o", "-")}


def family_narrowest(rows: list[dict], t: int) -> list[dict]:
    """The narrowest member of each published family at checkpoint t, which every row reaches."""
    best: dict[str, dict] = {}
    for r in rows:
        w_ = seq_width(r, t)
        if w_ is None:
            continue
        f = FAMILY[r["member"]]
        if f not in best or w_ < seq_width(best[f], t):
            best[f] = r
    return list(best.values())


# This paper's member is drawn in its tier's colour, as in the figures above (TIER_COLOR).
OUR_COLOUR = TIER_COLOR[F3_TIER]
assert OUR_COLOUR not in {c for c, _ in SEQ_STYLE.values()}
F3_SHOWN: dict[str, set[str]] = defaultdict(set)  # family -> members drawn for it
fig, axes = plt.subplots(1, len(F3_LAWS), figsize=(6.5, 3.0), sharex=True)
seen_pub: list[str] = []
for ax, law in zip(axes, F3_LAWS, strict=True):
    rows_t = [r for (m, lw), r in C05.items() if lw == law and r["knowledge"] == F3_TIER and m not in EXCLUDED]
    published = family_narrowest([r for r in rows_t if not r["this_paper"] and valid_sequence(r, 1600)], 1600)
    ours = [r for r in rows_t if r["this_paper"]]
    for r in sorted(published, key=lambda r: FAMILY[r["member"]]):
        f = FAMILY[r["member"]]
        F3_SHOWN[f].add(r["member"])
        col, mk = SEQ_STYLE[f]
        if f not in seen_pub:
            seen_pub.append(f)
        ts = [t for t in CHECKS if seq_width(r, t) is not None]
        ax.plot(ts, [seq_width(r, t) for t in ts], color=col, lw=0.9, marker=mk, ms=3.2, zorder=2,
                ls="--" if r["horizon_tuned"] else "-")
    for r in sorted(ours, key=lambda r: r["member"]):
        assert valid_sequence(r, 1600), r["member"]
        ts = [t for t in CHECKS if seq_width(r, t) is not None]
        mk, ls = OUR_STYLE[r["member"]]
        ax.plot(ts, [seq_width(r, t) for t in ts], color=OUR_COLOUR, lw=1.6, marker=mk, ms=4.2, ls=ls,
                mfc=OUR_COLOUR, zorder=3)
    # The caption's title: of the sequences drawn, the one built on the law of the iterated logarithm is the
    # narrowest at every checkpoint from t = 400 on. Printed beside it: the same reading over every valid
    # sequence of the tier.
    for ck_ in CHECKS:
        drawn_ = {r["member"]: seq_width(r, ck_) for r in published + ours if seq_width(r, ck_) is not None}
        if ck_ >= 400:
            assert min(drawn_, key=drawn_.get) == LIL_SEQ, (law, ck_, drawn_)
        valid_ = {r["member"]: seq_width(r, ck_) for r in rows_t if valid_sequence(r, ck_)}
        print(f"F3 {law} t={ck_}: narrowest drawn {min(drawn_, key=drawn_.get)}, narrowest valid sequence of the "
              f"tier {min(valid_, key=valid_.get) if valid_ else None}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.tick_params(labelsize=FS)
    ax.set_title(LAW_TITLE[law], fontsize=FS)
    ax.set_xticks([25, 100, 400, 1600, 10000])
    ax.set_xticklabels(["25", "100", "400", "1600", "10000"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel(r"$t$", fontsize=FS)
axes[0].set_ylabel(f"{TIER_LABEL[F3_TIER]} tier\nmean width", fontsize=FS)
OUR_LABEL = {"ecs-conjugate-mixture-cs": member_name("ecs-conjugate-mixture-cs")}


def family_label(f: str) -> str:
    """A published family in the legend, named for the members drawn for it."""
    mems = F3_SHOWN[f]
    if all(META[m]["horizon_tuned"] for m in mems):
        return f"{f}, tuned to the horizon"
    return f


assert all(all(META[m]["horizon_tuned"] for m in ms) or not any(META[m]["horizon_tuned"] for m in ms)
           for ms in F3_SHOWN.values()), "a family drawn by a tuned member on one law and an untuned one on another"
h, lab = [], []
for mem in sorted({r["member"] for r in C05.values() if r["this_paper"] and r["knowledge"] == F3_TIER
                   and r["member"] not in EXCLUDED}):
    mk, ls = OUR_STYLE[mem]
    h.append(Line2D([], [], color=OUR_COLOUR, lw=1.6, marker=mk, ms=4.2, ls=ls))
    lab.append(OUR_LABEL[mem])
for f in seen_pub:
    col, mk = SEQ_STYLE[f]
    h.append(Line2D([], [], color=col, lw=0.9, marker=mk, ms=3.2,
                    ls="--" if all(META[m]["horizon_tuned"] for m in F3_SHOWN[f]) else "-"))
    lab.append(family_label(f).replace(" (Howard et al.), tuned", " (Howard et al.),\ntuned"))
fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=FS, frameon=False,
           handlelength=2.2, title=f"{TIER_LABEL[F3_TIER]} tier", title_fontsize=FS, alignment="left")
fig.tight_layout(rect=(0, 0.17, 1, 1))
save_pdf(fig, "sequence_widths.pdf")
print("F3 published members drawn (each family's narrowest at t = 1600):",
      {f: sorted(ms) for f, ms in sorted(F3_SHOWN.items())})

# %% [markdown]
# Panel C, alpha = 0.05, at t in {100, 400, 1600, 10000}: per tier, the median over the laws of the
# ratio of this paper's narrowest valid sequence's mean width to the narrowest valid published
# sequence's, the range over the laws, and the number of laws where this paper's sequence is the
# narrower. The range tier is compared at t <= 1,600 on the three laws where the ledger sequences
# ran, from the range tier's re-run (`range_rerun.json.gz`): the two ledger sequences and hedged
# capital in both its forms, on the same paths, 256 from Bernoulli(0.08) and 128 from each Beta law
# (the first 128 of each law are the sequential run's). Each end of each ledger set is refined to
# delta/32 inside its last grid step from the same statistic. Each range-tier ratio is an interval,
# from the ledger's mean width between its refined accepted ends to its mean width between the
# rejected candidates one refined step beyond them, over hedged capital's mean width on the same
# paths. The median and the range are taken of each end.
#
# A range-tier comparison is decided when the band lies on one side of one and the two mean widths,
# at the band's end nearer one, differ by more than three standard errors of a paired difference;
# otherwise it is open. The table's count is the laws decided narrower. The published member is
# rounded inward by less than two of its own grid steps, so a comparison is decided only when its
# verdict holds with every width of hedged capital raised by any amount up to that bound. The
# proxy tier is compared at all four checkpoints.

# %%
RANGE_RERUN = load_run("range_rerun.json.gz")
RR_SETS = RANGE_RERUN["sets"]
REFINE = RANGE_RERUN["refine"]
assert RANGE_RERUN["grid_points"] == 513 and RANGE_RERUN["grid_step"] == GRID_STEP, RANGE_RERUN["grid_step"]
assert RANGE_RERUN["alpha"] == 0.05 and RANGE_RERUN["horizon"] == 1600 and set(RR_SETS) == set(F3_LAWS)
REFINED_STEP = GRID_STEP / REFINE  # the refined ends lie one refined step apart
HEDGED_MIX, HEDGED_MAX = "wsr-hedged-cs-mixture-port", "wsr-hedged-cs-port"
RR_PATHS = {lw: RANGE_RERUN["laws"][lw]["paths"] for lw in F3_LAWS}
RR_OF_RECORD = {lw: RANGE_RERUN["laws"][lw]["paths_of_record"] for lw in F3_LAWS}
RR_CHECKS = tuple(RANGE_RERUN["checkpoints"])


def rr_widths(law: str, member: str, t: int, kind: str = "grid") -> list[float]:
    """Per-path widths of the re-run at checkpoint t, an empty set at width zero: the rounded set
    ("grid"), the refined accepted ends ("inner"), or the rejected candidates one refined step
    beyond them ("outer")."""
    c = RR_SETS[law][member]["checkpoints"][str(t)]
    if kind == "grid":
        return [0.0 if (math.isnan(lo) or math.isnan(hi) or hi < lo) else hi - lo
                for lo, hi in zip(c["lower"], c["upper"], strict=True)]
    a, b = (1, 2) if kind == "inner" else (0, 3)
    return [0.0 if e is None else e[b] - e[a] for e in c["refined"]]


# The re-run's instrument checks. On the sequential run's paths, the first of each law, the
# 513-point sets of both ledger sequences reproduce their stored rows: the mean width to a relative
# 1e-12, the median width, the empty sets and the misses. Every refined end lies inside its rounded
# set, so every refined width lies inside the two-step allowance.
for lw in F3_LAWS:
    for s_ in LEDGER_SEQ:
        m_ = C05[(s_, lw)]["measurements"]
        n_ = RR_OF_RECORD[lw]
        assert n_ == C05[(s_, lw)]["reps"] == 128, (lw, s_)
        fm_ = RR_SETS[lw][s_]["first_miss"][:n_]
        assert sum(v > 0 for v in fm_) == m_["paths_missed"], (lw, s_)
        for ck in RR_CHECKS:
            c_ = RR_SETS[lw][s_]["checkpoints"][str(ck)]
            w_ = [hi - lo for lo, hi in zip(c_["lower"][:n_], c_["upper"][:n_], strict=True)
                  if not (math.isnan(lo) or math.isnan(hi))]
            st_ = m_["widths"][str(ck)]
            assert abs(statistics.fmean(w_) - st_["mean_width"]) <= 1e-12 * st_["mean_width"], (lw, s_, ck)
            assert abs(statistics.median(w_) - st_["median_width"]) <= 1e-12, (lw, s_, ck)
            assert n_ - len(w_) == round(st_["width_ratio"]["normal-mixture-cs"]["frac_excluded"] * n_), (lw, s_, ck)
            assert sum(1 <= v <= ck for v in fm_) == st_["missed_by_t"], (lw, s_, ck)
REFINED_SETS_CHECKED = 0
for lw in F3_LAWS:
    for s_ in LEDGER_SEQ:
        for ck in RR_CHECKS:
            c_ = RR_SETS[lw][s_]["checkpoints"][str(ck)]
            for lo, hi, e in zip(c_["lower"], c_["upper"], c_["refined"], strict=True):
                if e is None:
                    assert math.isnan(lo) and math.isnan(hi), (lw, s_, ck)
                    continue
                assert lo <= e[0] < e[1] <= e[2] < e[3] <= hi, (lw, s_, ck, e)
                assert hi - lo - 2.0 * GRID_STEP - 1e-12 <= e[2] - e[1] <= e[3] - e[0] <= hi - lo + 1e-12
                REFINED_SETS_CHECKED += 1
print(f"re-run: the sequential run's paths reproduce the stored ledger rows; {REFINED_SETS_CHECKED} refined sets "
      "lie inside their rounded sets")


def wilson_lower(k: int, n: int, z: float = 1.959963984540054) -> float:
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


# Every sequence of the re-run holds its time-uniform level on the re-run's paths.
for lw in F3_LAWS:
    for m_ in (*LEDGER_SEQ, HEDGED_MIX, HEDGED_MAX):
        fm_ = RR_SETS[lw][m_]["first_miss"]
        assert wilson_lower(sum(v > 0 for v in fm_), len(fm_)) <= 0.05, (lw, m_)


def decide_paired(inner: list[float], outer: list[float], pub: list[float], raise_by: float = 0.0):
    """("narrower" | "wider" | "open", z) for a range-tier comparison on shared paths.

    The band runs from the mean inner width to the mean outer width, over the published mean width
    raised by ``raise_by``. Decided when the band lies on one side of one and the two mean widths,
    at the band's end nearer one, differ by more than ``SE_FACTOR`` standard errors of their paired
    difference; z is that difference over its standard error (None when the band reaches one).
    """
    pub_r = [h + raise_by for h in pub]
    if statistics.fmean(outer) < statistics.fmean(pub_r):
        d, side = [h - o for h, o in zip(pub_r, outer, strict=True)], "narrower"
    elif statistics.fmean(inner) > statistics.fmean(pub_r):
        d, side = [i - h for i, h in zip(inner, pub_r, strict=True)], "wider"
    else:
        return "open", None
    z = statistics.fmean(d) / (statistics.stdev(d) / math.sqrt(len(d)))
    return (side if z > SE_FACTOR else "open"), z


RANGE_PAIRS: dict[tuple[str, int], dict] = {}
for lw in F3_LAWS:
    for ck in (100, 400, 1600):
        # The narrowest valid published range-tier sequence of the stored rows is hedged capital.
        th = min((r for (m, l2), r in C05.items() if l2 == lw and r["knowledge"] == "range" and not r["this_paper"]
                  and valid_sequence(r, ck)), key=lambda r: (seq_width(r, ck), r["member"]))
        assert th["member"] in (HEDGED_MIX, HEDGED_MAX), (lw, ck, th["member"])
        assert seq_width(C05[(HEDGED_MIX, lw)], ck) == seq_width(th, ck), (lw, ck)
        s_ = min(LEDGER_SEQ, key=lambda m: (statistics.fmean(rr_widths(lw, m, ck, "outer")), m))
        inner, outer = rr_widths(lw, s_, ck, "inner"), rr_widths(lw, s_, ck, "outer")
        pub = rr_widths(lw, HEDGED_MIX, ck)
        runs = [decide_paired(inner, outer, pub, 2.0 * HEDGED_STEP * i_ / 400.0) for i_ in range(401)]
        w_pub = statistics.fmean(pub)
        RANGE_PAIRS[(lw, ck)] = {
            "law": lw, "ours": C05[(s_, lw)], "theirs": C05[(HEDGED_MIX, lw)], "paths": len(pub),
            "low": statistics.fmean(inner) / w_pub, "high": statistics.fmean(outer) / w_pub,
            "w": statistics.fmean(outer), "w_in": statistics.fmean(inner), "w_pub": w_pub,
            "w_grid": statistics.fmean(rr_widths(lw, s_, ck)), "z": runs[0][1], "z_rounding": runs[-1][1],
            "verdict": runs[0][0] if len({v for v, _ in runs}) == 1 else "open",
            "verdict_varies_with_rounding": len({v for v, _ in runs}) > 1,
            "max_form_same_width": statistics.fmean(rr_widths(lw, HEDGED_MAX, ck)) == w_pub,
        }


T3_TS = (100, 400, 1600, 10000)
T3: dict[tuple, dict] = {}
T3_PAIRS: dict[tuple, list] = {}
for t_ in PAPER_TIERS_C:
    for ck in T3_TS:
        if t_ == "range" and ck > 1600:
            continue
        laws = F3_LAWS if t_ == "range" else C_LAWS
        pairs = []
        for law in laws:
            ok = [r for (m, lw), r in C05.items() if lw == law and r["knowledge"] == t_ and valid_sequence(r, ck)]
            ours = [r for r in ok if r["this_paper"]]
            theirs = [r for r in ok if not r["this_paper"]]
            if ours and theirs:
                o = min(ours, key=lambda r: (seq_width(r, ck), r["member"]))
                th = min(theirs, key=lambda r: (seq_width(r, ck), r["member"]))
                band = o["member"] in LEDGER_SEQ
                assert band == (t_ == "range")
                if band:
                    # The range tier reads the re-run: the narrower ledger sequence with refined ends
                    # and hedged capital, on the same paths.
                    p_ = dict(RANGE_PAIRS[(law, ck)])
                else:
                    w, wp = seq_width(o, ck), seq_width(th, ck)
                    p_ = {"law": law, "ours": o, "theirs": th, "low": w / wp, "high": w / wp, "w": w, "w_pub": wp}
                pairs.append(p_)
        assert len(pairs) == len(laws), (t_, ck)
        T3_PAIRS[(t_, ck)] = pairs
        lows, highs = [p["low"] for p in pairs], [p["high"] for p in pairs]
        T3[(t_, ck)] = {"laws": len(pairs), "median_low": statistics.median(lows),
                        "median_high": statistics.median(highs), "min_low": min(lows), "max_high": max(highs),
                        "narrower_sure": sum(x < 1.0 for x in highs), "narrower_maybe": sum(x < 1.0 for x in lows),
                        "ties": sum(x == 1.0 for x in highs), "tuned": sum(p["theirs"]["horizon_tuned"] for p in pairs),
                        "decided_narrower": sum(p.get("verdict") == "narrower" for p in pairs),
                        "decided_wider": sum(p.get("verdict") == "wider" for p in pairs),
                        "open": sum(p.get("verdict") == "open" for p in pairs)}


def ratio_cell(lo: float, hi: float) -> str:
    return f"${fmt(lo, 3)}$" if lo == hi else f"$[{fmt(lo, 3)}, {fmt(hi, 3)}]$"


def verdicts(ck: int) -> dict[str, str]:
    return {p["law"]: p["verdict"] for p in T3_PAIRS[("range", ck)]}


def stacked(*parts: str) -> str:
    """A column header set on one line per part, right-aligned, on the header row's baseline (a shortstack, so the
    table holds no nested tabular)."""
    return r"\shortstack[r]{" + r"\\".join(parts) + "}"


lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Tier & $t$ & Laws & Median ratio & Range over laws & " + stacked("This paper", "narrower") + " & "
         + stacked("Narrowest published", "tuned to the horizon") + r" \\", r"\midrule"]
for t_ in PAPER_TIERS_C:
    cks = [ck for ck in T3_TS if (t_, ck) in T3]
    for i, ck in enumerate(cks):
        s = T3[(t_, ck)]
        # In the range tier the column counts the laws decided narrower (the caption states the
        # rule); in the proxy tier every ratio is a point, so the two band counts agree.
        narrower = (str(s["decided_narrower"]) if t_ == "range"
                    else str(s["narrower_sure"]) if s["narrower_sure"] == s["narrower_maybe"]
                    else f"{s['narrower_sure']} to {s['narrower_maybe']}")
        lines.append(f"{TIER_LABEL[t_] if i == 0 else ''} & {ck} & {s['laws']} & "
                     f"{ratio_cell(s['median_low'], s['median_high'])} & "
                     f"${fmt(s['min_low'], 3)}$--${fmt(s['max_high'], 3)}$ & {narrower} & {s['tuned']} \\\\")
    if t_ != PAPER_TIERS_C[-1]:
        lines.append(r"\addlinespace")
lines += [r"\bottomrule",
          r"\multicolumn{7}{l}{\footnotesize Range tier: each ratio is an interval, from the ledger's mean width "
          r"between its accepted ends, each located} \\",
          r"\multicolumn{7}{l}{\footnotesize to a " + {32: "32nd"}[REFINE] + r" of a grid step, to its mean width "
          r"between the rejected candidates that far beyond them, over} \\",
          r"\multicolumn{7}{l}{\footnotesize hedged capital's mean width on the same paths; the median and the "
          r"range are taken of each end. A law counts as} \\",
          r"\multicolumn{7}{l}{\footnotesize narrower when the whole band lies below one and the two mean widths, "
          r"at the band's end nearer one, differ} \\",
          r"\multicolumn{7}{l}{\footnotesize by more than " + SE_FACTOR_WORD + r" standard errors of a "
          r"paired difference.} \\",
          r"\end{tabular}"]
# The supplement reads the table as sequence_widths_by_tier; both names hold the same table.
write_table("sequences_by_tier.tex", "\n".join(lines))
write_table("sequence_widths_by_tier.tex", "\n".join(lines))
S = "comparator-sequences-by-tier"
put(S, "ledger_grid_step", GRID_STEP, r"grid step $\delta =")
put(S, "ledger_two_grid_steps", 2.0 * GRID_STEP, r"two grid steps, $2\delta =")
put(S, "ledger_grid_points", 513, "a grid of")
ledger_empty = [e for e in SEQ_EMPTY if e[:2] == ("sequential run", "C") and e[2] in LEDGER_SEQ and e[5] == 0.05]
assert {e[6] for e in ledger_empty} <= {1600} and {e[8] for e in ledger_empty} == {128}
put(S, "ledger_sequence_paths", 128, "paths of the sequential run's ledger rows:")
# The range tier's re-run: its paths (the first 128 of each law are the sequential run's) and its refinement.
assert RR_PATHS == {"bernoulli-0.08": 256, "beta-2-5": 128, "beta-0.5-5": 128}, RR_PATHS
put(S, "range_rerun_paths_bernoulli_0_08", RR_PATHS["bernoulli-0.08"], "re-run paths from Bernoulli$(0.08)$:")
put(S, "range_rerun_paths_beta_laws", RR_PATHS["beta-2-5"], "re-run paths from each Beta law:")
put(S, "ledger_refinement_factor", REFINE, "each end located to a grid step over")
put(S, "ledger_refined_step", REFINED_STEP, "each end located to within")
put(S, "ledger_refined_candidates_per_end", REFINE - 1, "candidate means inside the last grid step of each end:")
put(S, "ledger_refined_sets_checked", REFINED_SETS_CHECKED, "refined sets inside their rounded sets:")
# The decided classification of the nine range-tier comparisons, and the rule's threshold. No verdict
# changes with hedged capital's rounding allowed for.
assert verdicts(100) == {"beta-0.5-5": "narrower", "beta-2-5": "narrower", "bernoulli-0.08": "wider"}, verdicts(100)
assert verdicts(400) == {"beta-0.5-5": "narrower", "beta-2-5": "narrower", "bernoulli-0.08": "wider"}, verdicts(400)
assert set(verdicts(1600).values()) == {"narrower"}, verdicts(1600)
assert not any(p["verdict_varies_with_rounding"] for p in RANGE_PAIRS.values())
RANGE_OPEN = sum(T3[("range", ck)]["open"] for ck in T3_TS if ("range", ck) in T3)
assert RANGE_OPEN == 0, RANGE_OPEN
put(S, "range_comparisons_open", RANGE_OPEN, "range-tier comparisons open:")
put(S, "range_comparisons_decided", sum(p["verdict"] != "open" for p in RANGE_PAIRS.values()),
    "range-tier comparisons decided:")
put(S, "range_decision_standard_errors", SE_FACTOR, "standard errors of a paired difference:")
put_group(S, "range_paired_standard_errors_decided",
          {"low": min(p["z"] for p in RANGE_PAIRS.values()), "high": max(p["z"] for p in RANGE_PAIRS.values())},
          "range-tier comparisons, the paired differences at the band's end nearer one, from")
put(S, "range_paired_standard_errors_least_with_rounding_allowed", min(p["z_rounding"] for p in RANGE_PAIRS.values()),
    "range-tier comparisons, with hedged capital's rounding allowed for, at least")
(HEDGED_PATHS,) = {C05[(HEDGED_MIX, lw)]["reps"] for lw in F3_LAWS}
put(S, "hedged_capital_paths", HEDGED_PATHS, "definition and run on $")
put(S, "hedged_capital_grid_step", HEDGED_STEP, "inverted on a grid of step $")
# The form that takes the larger of the two one-sided capitals has the same width, on the re-run's paths, at some
# of these checkpoints.
same_width = [(p["law"], ck) for (lw, ck), p in RANGE_PAIRS.items() if p["max_form_same_width"]]
assert same_width, "no checkpoint where the max form has the same width"
put(S, "range_cells_where_the_max_form_has_the_same_width", len(same_width),
    "the larger of the two capitals, implemented the same way, has the same width")
print("range-tier comparisons where the max form has the same width:", same_width)
put(S, "ledger_sequence_empty_paths_most", max(e[7] for e in ledger_empty), "returned an empty set on at most")
put(S, "ledger_sequence_cells_with_an_empty_set", len(ledger_empty), "empty sets in")
(bern_law,) = {r["law"]["name"]: r["law"] for k, r in ORIG.items()
               if k[:2] == ("sequential run", "C") and k[3].startswith("bernoulli")}.values()
put(S, "bernoulli_law_mean", bern_law["mean"], "Bernoulli$(")
# Appendix B of the main text prints the proxy tier's median ratio over the five bounded laws at the
# first and last checkpoints: "its median ratio to that sequence grows from $1.029$ at $t = 100$ to
# $2.488$ at $t = 10{,}000$". Each proxy-tier ratio is a point, so each median is one value. Those
# two records name the main text as well; each value is pinned at its printed precision.
assert (T3[("proxy", 100)]["laws"], fmt(T3[("proxy", 100)]["median_high"], 3)) == (5, "1.029"), T3[("proxy", 100)]
assert T3[("proxy", 100)]["median_low"] == T3[("proxy", 100)]["median_high"]
assert (T3[("proxy", 10000)]["laws"], fmt(T3[("proxy", 10000)]["median_high"], 3)) == (5, "2.488"), \
    T3[("proxy", 10000)]
assert T3[("proxy", 10000)]["median_low"] == T3[("proxy", 10000)]["median_high"]
MAIN_TEXT_MEDIANS_T = {("proxy", 100), ("proxy", 10000)}
for (t_, ck), s in T3.items():
    if s["median_low"] == s["median_high"]:
        put(S, f"{t_}_t{ck}_median_ratio", s["median_high"], f"{t_} tier at $t = {ck}$, a median of",
            within=(MAIN_TEXT,) if (t_, ck) in MAIN_TEXT_MEDIANS_T else ())
    else:
        put_group(S, f"{t_}_t{ck}_median_ratio", {"low": s["median_low"], "high": s["median_high"]},
                  f"{t_} tier at $t = {ck}$, a median of")
    put_group(S, f"{t_}_t{ck}_ratio_range", {"low": s["min_low"], "high": s["max_high"]},
              f"{t_} tier at $t = {ck}$, from")
    if s["narrower_sure"] == s["narrower_maybe"]:
        put(S, f"{t_}_t{ck}_laws_this_paper_narrower", s["narrower_sure"], f"narrower at $t = {ck}$ on")
    else:
        put_group(S, f"{t_}_t{ck}_laws_this_paper_narrower", {"low": s["narrower_sure"], "high": s["narrower_maybe"]},
                  f"narrower at $t = {ck}$ on")
    put(S, f"{t_}_t{ck}_laws", s["laws"], f"at $t = {ck}$ over")
    if t_ == "range":
        put(S, f"range_t{ck}_laws_decided_narrower", s["decided_narrower"],
            f"decided narrower at $t = {ck}$ on")
        put(S, f"range_t{ck}_laws_decided_wider", s["decided_wider"], f"decided wider at $t = {ck}$ on")
    for p in T3_PAIRS[(t_, ck)]:
        if t_ == "range":
            put_group(S, f"range_t{ck}_{slug(p['law'])}_ratio", {"low": p["low"], "high": p["high"]},
                      f"{LAW_TITLE[p['law']]} at $t = {ck}$, from")
            put(S, f"range_t{ck}_{slug(p['law'])}_two_grid_steps_over_ledger_width", 2.0 * GRID_STEP / p["w_grid"],
                f"two grid steps are a share of the ledger's width at $t = {ck}$ of")
            if p["z"] is not None:
                put(S, f"range_t{ck}_{slug(p['law'])}_paired_standard_errors", p["z"],
                    f"{LAW_TITLE[p['law']]} at $t = {ck}$, the mean widths at the band's end nearer one differ by")
    print(f"T3 {t_} t={ck}: median [{s['median_low']:.4f}, {s['median_high']:.4f}], range {s['min_low']:.4f}-"
          f"{s['max_high']:.4f}, narrower on {s['narrower_sure']}-{s['narrower_maybe']} of {s['laws']}, ties "
          f"{s['ties']}, narrowest published tuned to the horizon in {s['tuned']}")
    for p in T3_PAIRS[(t_, ck)]:
        extra = ("" if "verdict" not in p else
                 f"  on {p['paths']} shared paths, paired difference at the end nearer one "
                 f"{'n/a' if p['z'] is None else format(p['z'], '.2f')} standard errors "
                 f"({'n/a' if p['z_rounding'] is None else format(p['z_rounding'], '.2f')} with hedged capital's "
                 f"rounding allowed for) -> {p['verdict']}")
        print(f"    {p['law']}: {p['ours']['member']} {p['w']:.5f} / {p['theirs']['member']} {p['w_pub']:.5f}"
              f" = [{p['low']:.4f}, {p['high']:.4f}]{extra}")
shares = [2.0 * GRID_STEP / statistics.fmean(rr_widths(lw, s_, ck)) for s_ in LEDGER_SEQ for lw in F3_LAWS
          for ck in (100, 400, 1600)]
print(f"two grid steps over a ledger sequence's mean width: {min(shares):.4f} to {max(shares):.4f}")
for ck in (25, 100, 400, 1600):
    sh = [2.0 * GRID_STEP / statistics.fmean(rr_widths(lw, s_, ck)) for s_ in LEDGER_SEQ for lw in F3_LAWS]
    put_group(S, f"two_grid_steps_over_ledger_width_t{ck}", {"low": min(sh), "high": max(sh)},
              f"of the ledger sequences' mean width at $t = {ck}$,")
    sh_r = [2.0 * REFINED_STEP / statistics.fmean(rr_widths(lw, s_, ck, "outer")) for s_ in LEDGER_SEQ
            for lw in F3_LAWS]
    put_group(S, f"two_refined_steps_over_ledger_width_t{ck}", {"low": min(sh_r), "high": max(sh_r)},
              f"of the ledger sequences' mean refined width at $t = {ck}$,")
    print(f"  t={ck}: {min(sh):.4f} to {max(sh):.4f}; two refined steps {min(sh_r):.5f} to {max(sh_r):.5f}")


# The section says that the sequence built on the law of the iterated logarithm is narrower than this
# paper's mixture on the three Beta laws from t = 100: the laws on which it is narrower at every
# checkpoint from t = 100 on.
def lil_narrower_than_ours(law: str, start: int) -> bool:
    lil, ours = C05[(LIL_SEQ, law)], C05[("ecs-conjugate-mixture-cs", law)]
    return all(valid_sequence(lil, ck) and valid_sequence(ours, ck) and seq_width(lil, ck) < seq_width(ours, ck)
               for ck in CHECKS if ck >= start)


LIL_LAWS = [lw for lw in C_LAWS if lil_narrower_than_ours(lw, 100)]
put(S, "proxy_laws_lil_narrower_than_this_paper_from_t100", len(LIL_LAWS),
    "built on the law of the iterated logarithm is narrower on the")
print("laws on which the LIL sequence is narrower than this paper's mixture from t = 100:", LIL_LAWS,
      "| from t = 400:", [lw for lw in C_LAWS if lil_narrower_than_ours(lw, 400)])
# Both ledger sequences are narrower than hedged capital on the two Beta laws at t = 100: the laws of
# the range tier on which every ledger sequence is narrower than the narrowest valid published
# sequence there.
BOTH_LEDGERS_NARROWER = []
for lw in F3_LAWS:
    hc_row = min((r for (m, lw2), r in C05.items() if lw2 == lw and r["knowledge"] == "range"
                  and not r["this_paper"] and valid_sequence(r, 100)), key=lambda r: seq_width(r, 100))
    if all(seq_width(C05[(s_, lw)], 100) < seq_width(hc_row, 100) for s_ in LEDGER_SEQ):
        BOTH_LEDGERS_NARROWER.append((lw, hc_row["member"]))
put(S, "range_t100_laws_both_ledgers_narrower", len(BOTH_LEDGERS_NARROWER), "are narrower than hedged capital on the")
print("laws on which both ledger sequences are narrower than the narrowest published sequence at t = 100:",
      BOTH_LEDGERS_NARROWER)

# The range-tier comparisons above take the three laws on which the ledger sequences ran, at t = 100,
# 400 and 1,600. The cell below reads every other law and checkpoint of panel C at alpha = 0.05: whether
# a ledger sequence was measured there, and the monitored ball's mean width over that of the narrowest
# valid published range-tier sequence. Each of this paper's range-tier sequences is listed with its cells.
# Where no ledger sequence was measured, the monitored ball is this paper's only range-tier sequence (checked
# below). It is the wider there at every checkpoint of the table above (t = 100, 400, 1,600 and
# 10,000), but not at all six checkpoints of the runs; the printout lists and counts the cells where
# it is the narrower.
RANGE_SEQ_RAN: dict[str, set[tuple[str, int]]] = defaultdict(set)
for (m_, lw_), r_ in C05.items():
    if r_["this_paper"] and r_["knowledge"] == "range" and r_["status"] == "ok":
        RANGE_SEQ_RAN[m_] |= {(lw_, int(t_)) for t_ in r_["measurements"]["widths"]}
for m_, cells_ in sorted(RANGE_SEQ_RAN.items()):
    print(f"this paper's range-tier sequence {m_} ran at {len(cells_)} cells: "
          + "; ".join(f"{lw_} t = {sorted(ck_ for l2_, ck_ in cells_ if l2_ == lw_)}"
                      for lw_ in sorted({l2_ for l2_, _ in cells_})))
assert set(RANGE_SEQ_RAN) == {*LEDGER_SEQ, "ecs-monitored"}, sorted(RANGE_SEQ_RAN)
SEQ_COMPARED = {(p["law"], ck_) for ck_ in T3_TS if ("range", ck_) in T3 for p in T3_PAIRS[("range", ck_)]}
assert SEQ_COMPARED == {(lw_, ck_) for lw_ in F3_LAWS for ck_ in (100, 400, 1600)}, sorted(SEQ_COMPARED)
SEQ_OUTSIDE = [(lw_, ck_) for lw_ in C_LAWS for ck_ in CHECKS if (lw_, ck_) not in SEQ_COMPARED]
SEQ_NO_LEDGER = [c_ for c_ in SEQ_OUTSIDE if not any(c_ in RANGE_SEQ_RAN[s_] for s_ in LEDGER_SEQ)]
# The transcribed hedged-capital sequences round each end inward by less than one step of their grid,
# on the unit scale, so their stored width understates the inverted one by less than two steps.
HEDGED_PORT = {m_ for m_ in FAMILY if FAMILY[m_] == "hedged capital (Waudby-Smith and Ramdas)"
               and m_.endswith("-port") and META[m_]["kind"] == "sequence"}
BALL_CELLS = []
for lw_, ck_ in SEQ_OUTSIDE:
    ours_ = sorted(m_ for m_, cells_ in RANGE_SEQ_RAN.items() if (lw_, ck_) in cells_)
    ball_ = C05[("ecs-monitored", lw_)]
    assert valid_sequence(ball_, ck_), (lw_, ck_)
    pub_ = [r_ for (m_, l2_), r_ in C05.items() if l2_ == lw_ and r_["knowledge"] == "range"
            and not r_["this_paper"] and valid_sequence(r_, ck_)]
    th_ = min(pub_, key=lambda r: (seq_width(r, ck_), r["member"]))
    valid_ours_ = [C05[(m_, lw_)] for m_ in ours_ if valid_sequence(C05[(m_, lw_)], ck_)]
    best_ = min(valid_ours_, key=lambda r: (seq_width(r, ck_), r["member"]))
    w_, wp_ = seq_width(ball_, ck_), seq_width(th_, ck_)
    lo_b, hi_b = th_["law"]["bounds"]
    allow_ = 2.0 * HEDGED_STEP * (hi_b - lo_b) if th_["member"] in HEDGED_PORT else 0.0
    BALL_CELLS.append({"law": lw_, "t": ck_, "ours": ours_, "best": best_["member"], "theirs": th_["member"],
                       "w": w_, "w_pub": wp_, "ratio": w_ / wp_, "ratio_rounding_allowed": w_ / (wp_ + allow_),
                       "se_diff": math.hypot(seq_width_se(ball_, ck_), seq_width_se(th_, ck_)),
                       "paths": (ball_["reps"], th_["reps"]), "no_ledger": (lw_, ck_) in SEQ_NO_LEDGER})
for c_ in BALL_CELLS:
    print(f"  range tier outside the comparison, {c_['law']} t={c_['t']}: this paper's sequences there {c_['ours']} "
          f"(narrowest {c_['best']}); monitored ball {c_['w']:.6f} on {c_['paths'][0]} paths / {c_['theirs']} "
          f"{c_['w_pub']:.6f} on {c_['paths'][1]} paths = {c_['ratio']:.6f} (printed {fmt(c_['ratio'], 3)}; with "
          f"hedged capital's rounding allowed for {c_['ratio_rounding_allowed']:.6f}); difference over the "
          f"standard error of a difference of independent means {(c_['w'] - c_['w_pub']) / c_['se_diff']:.1f}")
NO_LEDGER_CELLS = [c_ for c_ in BALL_CELLS if c_["no_ledger"]]
put(S, "range_cells_outside_comparison", len(BALL_CELLS), "range-tier cells of panel C outside the comparison:")
put(S, "range_cells_outside_comparison_with_ledger_sequences", len(BALL_CELLS) - len(NO_LEDGER_CELLS),
    "of the range-tier cells outside the comparison, with a ledger sequence:")
put_group(S, "range_monitored_ball_ratio_range_outside_comparison",
          {"low": min(c_["ratio"] for c_ in BALL_CELLS), "high": max(c_["ratio"] for c_ in BALL_CELLS)},
          "the monitored ball in the range-tier cells outside the comparison, from")
put(S, "range_cells_without_ledger_sequences", len(NO_LEDGER_CELLS), "range-tier cells of panel C without a ledger:")
put_group(S, "range_monitored_ball_ratio_range_without_ledger_sequences",
          {"low": min(c_["ratio"] for c_ in NO_LEDGER_CELLS), "high": max(c_["ratio"] for c_ in NO_LEDGER_CELLS)},
          "the monitored ball in the range-tier cells without a ledger, from")
put(S, "range_cells_without_ledger_sequences_monitored_ball_narrower",
    sum(c_["ratio"] < 1.0 for c_ in NO_LEDGER_CELLS), "the monitored ball is narrower in the cells without a ledger in")
# The same reading at the checkpoints of the table above alone.
TABLE_NO_LEDGER_CELLS = [c_ for c_ in NO_LEDGER_CELLS if c_["t"] in T3_TS]
put(S, "range_cells_without_ledger_sequences_at_table_checkpoints", len(TABLE_NO_LEDGER_CELLS),
    "range-tier cells of panel C without a ledger, at the table's checkpoints:")
put_group(S, "range_monitored_ball_ratio_range_without_ledger_sequences_at_table_checkpoints",
          {"low": min(c_["ratio"] for c_ in TABLE_NO_LEDGER_CELLS),
           "high": max(c_["ratio"] for c_ in TABLE_NO_LEDGER_CELLS)},
          "the monitored ball in the range-tier cells without a ledger, at the table's checkpoints, from")
put(S, "range_cells_without_ledger_sequences_at_table_checkpoints_monitored_ball_narrower",
    sum(c_["ratio"] < 1.0 for c_ in TABLE_NO_LEDGER_CELLS),
    "the monitored ball is narrower in the cells without a ledger, at the table's checkpoints, in")
# Where no ledger sequence ran, the monitored ball is this paper's only range-tier sequence, and at the
# table's checkpoints it is the wider in every such cell.
assert all(c_["ours"] == ["ecs-monitored"] for c_ in NO_LEDGER_CELLS), \
    [(c_["law"], c_["t"], c_["ours"]) for c_ in NO_LEDGER_CELLS]
assert all(c_["ratio"] > 1.0 for c_ in TABLE_NO_LEDGER_CELLS), \
    [(c_["law"], c_["t"], c_["ratio"]) for c_ in TABLE_NO_LEDGER_CELLS]
BALL_NARROWER = [(c_["law"], c_["t"], c_["theirs"], c_["ratio"]) for c_ in BALL_CELLS if c_["ratio"] < 1.0]
print(f"range tier outside the comparison: {len(BALL_CELLS)} cells, {len(NO_LEDGER_CELLS)} without a ledger sequence "
      f"({sorted({c_['law'] for c_ in NO_LEDGER_CELLS})}); there the monitored ball is this paper's only range-tier "
      f"sequence: {all(c_['ours'] == ['ecs-monitored'] for c_ in NO_LEDGER_CELLS)}; ratios "
      f"{fmt(min(c_['ratio'] for c_ in NO_LEDGER_CELLS), 3)} to {fmt(max(c_['ratio'] for c_ in NO_LEDGER_CELLS), 3)}, "
      f"narrower in {sum(c_['ratio'] < 1.0 for c_ in NO_LEDGER_CELLS)}; at the table's checkpoints "
      f"{len(TABLE_NO_LEDGER_CELLS)} cells, ratios {fmt(min(c_['ratio'] for c_ in TABLE_NO_LEDGER_CELLS), 3)} to "
      f"{fmt(max(c_['ratio'] for c_ in TABLE_NO_LEDGER_CELLS), 3)}, narrower in "
      f"{sum(c_['ratio'] < 1.0 for c_ in TABLE_NO_LEDGER_CELLS)}; over all {len(BALL_CELLS)} cells ratios "
      f"{fmt(min(c_['ratio'] for c_ in BALL_CELLS), 3)} to {fmt(max(c_['ratio'] for c_ in BALL_CELLS), 3)}; "
      f"cells where the monitored ball is the narrower: {BALL_NARROWER}")
# The section's sentences on the cells without a ledger sequence: there are 18, and the monitored ball's
# ratio lies below one in one of them alone, the two-point law at t = 1,000.
assert len(NO_LEDGER_CELLS) == 18, len(NO_LEDGER_CELLS)
assert [(c_["law"], c_["t"]) for c_ in NO_LEDGER_CELLS if c_["ratio"] < 1.0] == [("two-point-0.4-0.6", 1000)], \
    [(c_["law"], c_["t"], c_["ratio"]) for c_ in NO_LEDGER_CELLS if c_["ratio"] < 1.0]

# %% [markdown]
# ## The real columns
#
# The real-column run, fixed-sample (panel B-real), alpha = 0.05, in two blocks. In the range tier
# this paper's extremal two-point bet is set against the narrowest valid published range member at
# every (column, n) where the bet ran; in the sub-Gaussian proxy tier this paper's Markov threshold
# with the proxy is set against the narrowest valid published proxy member at every (column, n).
# The ratio is this paper's mean width over the published one's. Where the published member is one
# of the run's two paired references (Hoeffding and the transcribed PrPl-EB), the standard error is
# the stored paired one. Elsewhere the rows hold each member's width standard deviation but not the
# pair's covariance, so the entry is the bound (s_a / sqrt(k_a) + r s_b / sqrt(k_b)) / mean_b, which
# holds for any correlation between the two widths.

# %%
REAL_COLS = sorted({k[3] for k in ROWS if k[0] == "real-column run" and k[1] == "B-real"})
COL_LABEL = {"real-bc_mean_area": "breast-cancer mean area", "real-ca_aveoccup": "average occupancy",
             "real-ca_houseage": "house age", "real-ca_medinc": "median income",
             "real-ca_population": "block population", "real-covtype_pool1": "high elevation (binary)",
             "real-diabetes_target": "diabetes target", "real-wine_malic_acid": "malic acid"}
assert set(REAL_COLS) == set(COL_LABEL)
T4: dict[str, list] = {t: [] for t in COMPARED}
for t in COMPARED:
    for col in REAL_COLS:
        for n in F2_NS:
            pair = tier_compare(cell_rows("real-column run", "B-real", col, n, 0.05), t)
            if pair is None:
                continue
            ours, theirs = pair
            ratio, se, kind = pair_ratio_se(ours, theirs)
            T4[t].append({"col": col, "n": n, "ours": ours, "theirs": theirs, "ratio": ratio, "se": se, "se_kind": kind})
assert sum(1 for e in T4["proxy"]) == len(REAL_COLS) * len(F2_NS), "the proxy member is compared at every (column, n)"
T4_NAMES = member_names({e["theirs"]["member"] for t in COMPARED for e in T4[t]})


def short_family(fam: str) -> str:
    """A family name without the parenthesis that ends it (its authors or its source)."""
    return fam.rsplit(" (", 1)[0] if fam.endswith(")") else fam


def note_rows(ncol: int, items: list[str], width: int = 100) -> list[str]:
    """Footnote rows under a table: the items joined by semicolons, broken between items into lines
    of at most ``width`` characters, so that no line is wider than the table."""
    rows: list[str] = []
    for it in items:
        if rows and len(rows[-1]) + 2 + len(it) <= width:
            rows[-1] = f"{rows[-1]}; {it}"
        else:
            if rows:
                rows[-1] += ";"
            rows.append(it)
    rows[-1] += "."
    return [rf"\multicolumn{{{ncol}}}{{l}}{{\footnotesize {r}}} \\" for r in rows]


# The table names each published member by its family without that parenthesis, so the long family
# names do not repeat on every row; a note under the table names each such family in full, once.
T4_LABEL = {}
for m, name in T4_NAMES.items():
    assert name.startswith(FAMILY[m]), (m, name)
    T4_LABEL[m] = short_family(FAMILY[m]) + name[len(FAMILY[m]):]
assert len(set(T4_LABEL.values())) == len(T4_LABEL), T4_LABEL
T4_FAMILIES: list[str] = []  # in the order they first appear in the table
for e in (e for t in COMPARED for e in T4[t]):
    f = FAMILY[e["theirs"]["member"]]
    if f != short_family(f) and f not in T4_FAMILIES:
        T4_FAMILIES.append(f)
all_bound = all(e["se_kind"] == "bound" for t in COMPARED for e in T4[t])
se_head = "s.e., at most" if all_bound else "s.e."
BLOCK_HEAD = {"range": "Range tier: the extremal two-point bet (this paper), randomized",
              "proxy": "Sub-Gaussian proxy tier: the Markov threshold, proxy (this paper)"}


def t4_header(head: str) -> list[str]:
    return [r"\begin{tabular}{lrlrr}", r"\toprule",
            rf"Column & $n$ & Narrowest valid published member, same tier & Ratio & {head} \\", r"\midrule"]


def t4_block(t: str, mark_bounds: bool) -> list[str]:
    """One tier's block: its heading row, then one row per (column, n), the columns set apart."""
    out = [rf"\multicolumn{{5}}{{l}}{{\emph{{{BLOCK_HEAD[t]}}}}} \\"]
    prev = None
    for e in T4[t]:
        if prev is not None and e["col"] != prev:
            out.append(r"\addlinespace")
        lab = COL_LABEL[e["col"]] if e["col"] != prev else ""
        prev = e["col"]
        dag = r"$^\dagger$" if e["se_kind"] == "bound" and mark_bounds else ""
        out.append(f"{lab} & {e['n']} & {T4_LABEL[e['theirs']['member']]} & "
                   f"${fmt(e['ratio'], 3)}$ & ${fmt(e['se'], 3)}${dag} \\\\")
    return out


def t4_families(tiers) -> list[str]:
    """The families named short in the blocks of these tiers, in full, in the order they first appear."""
    out: list[str] = []
    for e in (e for t in tiers for e in T4[t]):
        f = FAMILY[e["theirs"]["member"]]
        if f != short_family(f) and f not in out:
            out.append(f)
    return out


assert t4_families(COMPARED) == T4_FAMILIES
lines = t4_header(se_head)
for bi, t in enumerate(COMPARED):
    if bi:
        lines.append(r"\midrule")
    lines += t4_block(t, mark_bounds=not all_bound)
lines.append(r"\bottomrule")
if T4_FAMILIES:
    lines += note_rows(5, [f"Family names in full: {T4_FAMILIES[0]}", *T4_FAMILIES[1:]])
lines.append(r"\end{tabular}")
write_table("real_columns.tex", "\n".join(lines))

# The supplement sets the two blocks as two tables, one per tier, each under its own caption: the
# same rows under the same header, and a note naming in full only the families that table names.
# Each caption calls the last column a bound on the standard error; the range-tier caption says
# that the bet stays within six percent of the narrowest published interval, and the proxy-tier
# caption that this paper's member is the wider at every sample size.
assert all(e["se_kind"] == "bound" for t in COMPARED for e in T4[t])
assert all(abs(e["ratio"] - 1.0) < 0.06 for e in T4["range"])
assert all(e["ratio"] > 1.0 for e in T4["proxy"])
for t, name in (("range", "real_columns_range.tex"), ("proxy", "real_columns_proxy.tex")):
    fams = t4_families([t])
    part = t4_header("s.e., at most") + t4_block(t, mark_bounds=False) + [r"\bottomrule"]
    if fams:
        part += note_rows(5, [f"Family names in full: {fams[0]}", *fams[1:]])
    part.append(r"\end{tabular}")
    write_table(name, "\n".join(part))
S = "comparator-real-columns"
for t in COMPARED:
    es = T4[t]
    rs = [e["ratio"] for e in es]
    put(S, f"{t}_tier_cells", len(es), f"{t} tier in")
    put(S, f"{t}_tier_median_ratio", statistics.median(rs), f"{t} tier, a median of")
    put_group(S, f"{t}_tier_ratio_range", {"low": min(rs), "high": max(rs)}, f"{t} tier, from")
    put(S, f"{t}_tier_cells_this_paper_narrower", sum(x < 1.0 for x in rs), f"{t}-tier cells, narrower in")
    put(S, f"{t}_tier_cells_within_two_standard_errors_of_one", sum(abs(e["ratio"] - 1.0) <= 2.0 * e["se"] for e in es),
        "within two standard errors of one in")
    put(S, f"{t}_tier_largest_standard_error", max(e["se"] for e in es), "standard error is at most")
    for n in F2_NS:
        rn = [e["ratio"] for e in es if e["n"] == n]
        if rn:
            put(S, f"{t}_tier_median_ratio_n{n}", statistics.median(rn), f"{t} tier at $n = {n}$, a median of")
            put(S, f"{t}_tier_columns_n{n}", len(rn), f"{t} tier at $n = {n}$ on")
    print(f"T4 {t}: {len(es)} cells, median {statistics.median(rs):.4f}, range {min(rs):.4f}-{max(rs):.4f}, "
          f"narrower in {sum(x < 1.0 for x in rs)}, published members {sorted({e['theirs']['member'] for e in es})}")
put(S, "cells_with_paired_standard_error", sum(e["se_kind"] == "paired" for t in COMPARED for e in T4[t]),
    "paired standard error in")
put(S, "columns", len(REAL_COLS), "the real columns,")
# The section says that every range-tier ratio on the real columns lies within six percent of one, and
# that the narrowest published interval there is the randomized Gaussian-efficient betting interval in
# all but one comparison: the largest distance from one, and the comparisons with another narrowest.
put(S, "range_tier_largest_deviation_from_one", max(abs(e["ratio"] - 1.0) for e in T4["range"]),
    ["with every ratio within", "On the real columns the extremal two-point bet stays within"])
REAL_NOT_GE = [e for e in T4["range"] if e["theirs"]["member"] != "ge-betting-randomized"]
put(S, "range_tier_cells_narrowest_published_not_ge_betting", len(REAL_NOT_GE),
    "Gaussian-efficient betting interval in all but")
print(f"real columns, range tier: largest |ratio - 1| {max(abs(e['ratio'] - 1.0) for e in T4['range']):.4f}; "
      "narrowest published member other than the randomized GE-betting interval:",
      [(e["col"], e["n"], e["theirs"]["member"]) for e in REAL_NOT_GE])
for e in (e for t in COMPARED for e in T4[t]):
    print(f"T4 {e['col']} n={e['n']}: {e['ours']['member']} / {e['theirs']['member']} = "
          f"{e['ratio']:.4f} (s.e. {e['se']:.4f}, {e['se_kind']})")
# The columns at n = 1,600 without a run of the bet, read with range_without_bet as the laws of panel
# B: this paper's narrowest valid range-tier member against the narrowest valid published member of
# the range tier, and the range of those ratios.
REAL_NO_BET = {n: range_without_bet("real-column run", "B-real", REAL_COLS, n) for n in F2_NS}
print("real columns without the extremal two-point bet, by n:",
      {n: [e["place"] for e in es] for n, es in REAL_NO_BET.items()})
assert all(not REAL_NO_BET[n] for n in F2_NS if n != 1600), {n: len(es) for n, es in REAL_NO_BET.items()}
REAL_NO_BET_1600 = [e for e in REAL_NO_BET[1600] if e["ratio"] is not None]
show_without_bet("real columns, range tier without the bet,", REAL_NO_BET[1600])
put(S, "range_tier_n1600_columns_without_the_bet", len(REAL_NO_BET[1600]),
    "columns at $n = 1{,}600$ on which the bet did not run:")
put(S, "range_tier_n1600_columns_without_the_bet_compared", len(REAL_NO_BET_1600),
    "of them compared in the range tier without the bet:")
put_group(S, "range_tier_n1600_without_the_bet_ratio_range",
          {"low": min(e["ratio"] for e in REAL_NO_BET_1600), "high": max(e["ratio"] for e in REAL_NO_BET_1600)},
          "range tier on the columns without the bet at $n = 1{,}600$, from")
put(S, "range_tier_n1600_without_the_bet_columns_this_paper_narrower",
    sum(e["ratio"] < 1.0 for e in REAL_NO_BET_1600), "narrower on the columns without the bet at $n = 1{,}600$:")
# The section's sentence: six columns, on each of which this paper's member is the wider.
assert len(REAL_NO_BET[1600]) == len(REAL_NO_BET_1600) == 6 and all(e["ratio"] > 1.0 for e in REAL_NO_BET_1600), \
    [(e["place"], e["ratio"]) for e in REAL_NO_BET[1600]]
print(f"real columns, range tier without the bet at n = 1,600: {len(REAL_NO_BET_1600)} of {len(REAL_NO_BET[1600])} "
      f"columns compared, ratios {fmt(min(e['ratio'] for e in REAL_NO_BET_1600), 3)} to "
      f"{fmt(max(e['ratio'] for e in REAL_NO_BET_1600), 3)}, this paper's member narrower on "
      f"{sum(e['ratio'] < 1.0 for e in REAL_NO_BET_1600)}; this paper's members "
      f"{sorted({e['ours']['member'] for e in REAL_NO_BET_1600})}, published "
      f"{sorted({e['theirs']['member'] for e in REAL_NO_BET_1600})}")

# %% [markdown]
# ## A published member that fails its guarantee
#
# Every published member that fails its registered guarantee anywhere in the runs, with its cells
# and values: the exact binary enumeration's minimum coverage below 1 - alpha (panel A1, all n and
# alpha), and the Monte Carlo cells whose 95% Wilson interval lies wholly on the wrong side of the
# level after the re-run. Only Sterne's interval as packaged in statsmodels (its binomial-test
# inversion) fails; the transcribed Sterne interval meets the level in every cell. This paper's
# members are checked in the section on its re-run members, and the catalogue gives the cells of any
# that fails.

# %%
T5_ROWS = []
for mem, rs in sorted(A1_FAIL.items()):
    if META[mem]["this_paper"]:
        continue
    rs = sorted(rs, key=lambda r: (r["n"], r["alpha"]))
    worst = max(rs, key=a1_deficit)
    T5_ROWS.append({"member": mem, "where": "A1", "cells": rs, "worst": worst, "of": A1_CELLS[mem]})
for mem, ks in sorted(MC_FAIL.items()):
    if not META[mem]["this_paper"]:
        T5_ROWS.append({"member": mem, "where": "MC", "keys": ks})
assert [e["member"] for e in T5_ROWS] == ["binom-test-inversion"], [e["member"] for e in T5_ROWS]
assert "statsmodels" in META["binom-test-inversion"]["reference"]
sterne = [r for r in A1 if r["member"] == "sterne"]
sterne_at_level = sum(a1_deficit(r) <= TIE_TOL for r in sterne)
assert sterne_at_level == len(sterne) == A1_CELLS["binom-test-inversion"] == 18
# The supplement's sentence on this member prints the count of failing cells, the largest
# deficit, and the cell it falls in: its minimum coverage "falls below $1 - \alpha$ at $11$ of
# the $18$ pairs of $n$ and $\alpha$ enumerated exactly; the largest deficit is $0.0036$, at
# $n = 250$ and $\alpha = 0.10$". Each of those is pinned here, at the precision it prints.
(T5_BTI,) = [e for e in T5_ROWS if e["member"] == "binom-test-inversion"]
assert (len(T5_BTI["cells"]), T5_BTI["of"]) == (11, 18), (len(T5_BTI["cells"]), T5_BTI["of"])
assert T5_BTI["worst"] is max(T5_BTI["cells"], key=a1_deficit)
assert fmt(a1_deficit(T5_BTI["worst"]), 4) == "0.0036", fmt(a1_deficit(T5_BTI["worst"]), 4)
assert (T5_BTI["worst"]["n"], fmt(T5_BTI["worst"]["alpha"], 2)) == (250, "0.10"), \
    (T5_BTI["worst"]["n"], T5_BTI["worst"]["alpha"])
# One row per pair of n and alpha at which the member falls below the level, with its exact minimum
# coverage; the caption names the member. The footnote is a ragged-right paragraph set inside the
# width of the three columns (their natural width in the supplement's \small type is 141.9 pt), so
# it does not widen them. The cell's text opens with \raggedright, with no array-package >{...}: the
# frozen NeurIPS variant reads this table and does not load array.
T5_NOTE_WIDTH = "4.5cm"
lines = [r"\begin{tabular}{rrr}", r"\toprule", r"$n$ & $\alpha$ & Minimum coverage \\", r"\midrule"]
for r in T5_BTI["cells"]:
    lines.append(f"${r['n']}$ & ${fmt(r['alpha'], 2)}$ & ${fmt(r['measurements']['min_coverage'], 6)}$ \\\\")
lines += [r"\bottomrule",
          rf"\multicolumn{{3}}{{p{{{T5_NOTE_WIDTH}}}}}{{\raggedright\footnotesize The transcribed "
          rf"Sterne interval meets the level in all {sterne_at_level} pairs.}} \\",
          r"\end{tabular}"]
write_table("guarantee_checks.tex", "\n".join(lines))

S = "comparator-guarantee-checks"
for e in T5_ROWS:
    mem = e["member"]
    stem = mem.replace("-", "_")
    put(S, f"{stem}_a1_cells_failed", len(e["cells"]), "falls below the level in")
    put(S, f"{stem}_a1_cells", e["of"], "cells of")
    put(S, f"{stem}_a1_worst_cell_nominal_coverage", 1.0 - e["worst"]["alpha"], "against a nominal")
    put(S, f"{stem}_a1_worst_cell_n", e["worst"]["n"], "worst at $n =")
    put(S, f"{stem}_a1_worst_cell_alpha", e["worst"]["alpha"], rf"$n = {e['worst']['n']}$ and $\alpha =")
    put(S, f"{stem}_a1_worst_minimum_coverage", e["worst"]["measurements"]["min_coverage"],
        "reaches a minimum coverage of")
    put(S, f"{stem}_a1_worst_deficit", a1_deficit(e["worst"]), "falls short by")
    for r in e["cells"]:
        put(S, f"{stem}_a1_min_coverage_n{r['n']}_alpha{fmt(r['alpha'], 2)}", r["measurements"]["min_coverage"],
            f"$n = {r['n']}$, $\\alpha = {fmt(r['alpha'], 2)}$:")
put(S, "sterne_transcribed_cells_at_level", sterne_at_level, "the transcribed Sterne interval meets the level in")
# What this paper's binary member did as the runs of record computed it, before the re-run replaced
# its rows: its minimum coverage fell below 1 - alpha at 2 of the 18 pairs of n and alpha, while the
# hull meets the level at all 18. The benchmark's README (../results/comparator_benchmark/README.md)
# states both counts; the supplement prints only the second, "the hull meets the level at all $18$
# pairs". The first count reads the replaced rows of record of this panel; the second reads the
# member's re-run rows, the ones in every comparison.
EARLIER_LATTICE_A1 = [ORIG[k] for k in REPLACED if k[1] == "A1" and k[2] == "ecs-exact-lattice"]
EARLIER_LATTICE_A1_FAILED = [r for r in EARLIER_LATTICE_A1 if a1_deficit(r) > TIE_TOL]
assert len(EARLIER_LATTICE_A1) == A1_CELLS["ecs-exact-lattice"] == 18, len(EARLIER_LATTICE_A1)
assert all(r["measurements"]["min_coverage_exact"] for r in EARLIER_LATTICE_A1)
assert len(EARLIER_LATTICE_A1_FAILED) == 2, sorted((r["n"], r["alpha"]) for r in EARLIER_LATTICE_A1_FAILED)
LATTICE_A1 = [r for r in A1 if r["member"] == "ecs-exact-lattice"]
LATTICE_A1_AT_LEVEL = [r for r in LATTICE_A1 if a1_deficit(r) <= TIE_TOL]
assert all(r is FIRST[k] for k, r in ROWS.items() if r["panel"] == "A1" and r["member"] == "ecs-exact-lattice")
assert all(FIRST[k] is not ORIG[k] for k in REPLACED if k[1] == "A1" and k[2] == "ecs-exact-lattice")
assert len(LATTICE_A1) == len(LATTICE_A1_AT_LEVEL) == 18, (len(LATTICE_A1), len(LATTICE_A1_AT_LEVEL))
assert "ecs-exact-lattice" not in A1_FAIL
put(S, "ecs_exact_lattice_earlier_version_a1_cells_failed", len(EARLIER_LATTICE_A1_FAILED),
    "the binary member as the runs of record computed it falls below the level in")
put(S, "ecs_exact_lattice_a1_cells_at_level", len(LATTICE_A1_AT_LEVEL),
    "the binary member, the hull of the accepted means, meets the level in")
print("binary member as the runs of record computed it, A1 cells below the level:",
      sorted((r["n"], r["alpha"], r["measurements"]["min_coverage"]) for r in EARLIER_LATTICE_A1_FAILED))
# No member is left out by hand, so every re-run cell counts: a member whose cell still fails after its
# re-run is excluded by its checks, and the last count below says how many such cells there are. The
# re-run cells are the cells whose first row fails and the monitored ball's cell on the two-point law,
# repeated whatever its first reading (the repeat set above). The supplement prints the count of
# re-run cells; the benchmark's README gives how many of them failed first and the reason for
# repeating the monitored ball's cell.
rerun_in = list(RERUN_OF)
put(S, "cells_rerun", len(RERUN_OF), "re-ran the")
put(S, "rerun_replicate_factor", RERUN["rows"][0]["reps_factor"], "cells at")
FIRST_FAIL_RERUN = set(FIRST_FAIL) & set(RERUN_OF)
assert all(mc_below(FIRST[k]) for k in FIRST_FAIL_RERUN), [k for k in FIRST_FAIL_RERUN if not mc_below(FIRST[k])]
put(S, "cells_rerun_first_row_failing", len(FIRST_FAIL_RERUN), "of them because the first row fails:")
put(S, "cells_rerun_whatever_first_reading", len(set(RERUN_OF) - set(FIRST_FAIL)), "and whatever its first reading:")
put(S, "cells_failing_after_rerun", sum(mc_fails(ROWS[k]) for k in rerun_in), "after the re-run,")
A1_LEVELS = sorted({r["alpha"] for r in A1})
put_group(S, "a1_levels", dict(zip(("low", "middle", "high"), A1_LEVELS, strict=True)), r"and $\alpha \in \{")
# The section says that one of the published implementations fails its guarantee.
PUBLISHED_FAILING = sorted(m for m in REFUTED if not META[m]["this_paper"])
put(S, "published_members_failing_their_guarantee", len(PUBLISHED_FAILING), "Among the published implementations,")
print("published members that fail their guarantee:", PUBLISHED_FAILING)
print("re-run cells:", sorted((k[2], k[3], k[4], k[5]) for k in rerun_in))
print("re-run cells that still fail:", sorted((k[2], k[3], k[4], k[5]) for k in rerun_in if mc_fails(ROWS[k])))
print("fourfold rows set aside with the rows the re-run replaced, and whether a repeat of the re-run replaced each:",
      sorted(((k[2], k[3], k[4], k[5]), k in RERUN_OF) for k in SUPERSEDED_RERUN))
for e in T5_ROWS:
    print("T5", e["member"], e["where"])

# %% [markdown]
# ## Table 2 of Ramdas and Martinez-Taboada (2026), replicated
#
# The sequential run's panel D2 carries the four designs of Table 2 of arXiv:2610.42058: N(0,
# sigma^2) and the two-point law on {-sigma, sigma}, sigma in {1/2, 1}, proxy s = 1, 2,000 paths to
# 10,000. The ratio is the mean half-width of the source's sequence over the normal-mixture
# sequence's, paired on the same paths, at t in {100, 1000, 10000}, beside the ratios the source
# prints. The source prints the Gaussian designs; its caption states that the two-point ratios
# differ from them by at most 0.001 after rounding.

# %%
T6_TS = (100, 1000, 10000)
D2 = {k: r for k, r in ROWS.items() if k[0] == "sequential run" and k[1] == "D2" and k[4] == 10000}
DESIGNS = (("gaussian-0.5-s1", "Gaussian", 0.5), ("two-point-pm0.5-s1", "two-point", 0.5),
           ("gaussian-1-s1", "Gaussian", 1.0), ("two-point-pm1-s1", "two-point", 1.0))
printed = {(row["sigma_over_s"], round(1.0 - row["confidence"], 2)): [float(x) for x in row["printed"]]
           for row in PRINTED["rows"]}
assert PRINTED["times"] == list(T6_TS)
T6 = []
for law, fam, sig in DESIGNS:
    for a in (0.10, 0.05, 0.01):
        (k,) = [k for k in D2 if k[2] == "mtr-cs" and k[3] == law and k[5] == a]
        r = D2[k]
        assert r["reps"] == 2000
        vals = []
        for i, t in enumerate(T6_TS):
            wr = r["measurements"]["widths"][str(t)]["width_ratio"]["normal-mixture-cs"]
            assert wr["pairs"] == 2000 and wr["frac_excluded"] == 0.0
            vals.append((wr["ratio_of_means"], wr["ratio_of_means_se"], printed[(sig, a)][i]))
        T6.append({"law": law, "family": fam, "sigma": sig, "alpha": a, "vals": vals})
lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r" & & & \multicolumn{2}{c}{$t = 100$} & \multicolumn{2}{c}{$t = 1{,}000$} & \multicolumn{2}{c}{$t = 10{,}000$} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Design & $\sigma/s$ & $1-\alpha$ & here & printed & here & printed & here & printed \\", r"\midrule"]
for e in T6:
    cells = []
    for v, se, p in e["vals"]:
        cells += [f"${fmt(v, 3)}$", f"${p:.3f}$"]
    lines.append(f"{e['family']} & {'1/2' if e['sigma'] == 0.5 else '1'} & {fmt(1 - e['alpha'], 2)} & "
                 + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write_table("table2_replication.tex", "\n".join(lines))

S = "comparator-table2-replication"
gauss = [(v, se, p) for e in T6 if e["family"] == "Gaussian" for v, se, p in e["vals"]]
twop = [(v, se, p) for e in T6 if e["family"] == "two-point" for v, se, p in e["vals"]]
dev = [abs(v - p) / se for v, se, p in gauss]
# The printed rounding: one unit in the last decimal the source prints, read from the printed
# strings in ../results/comparator_benchmark/table2_printed_ratios.json.
(PRINTED_DECIMALS,) = {len(x.split(".", 1)[1]) for row in PRINTED["rows"] for x in row["printed"]}
PRINTED_UNIT = 10.0 ** -PRINTED_DECIMALS
HALF_UNIT = 0.5 * PRINTED_UNIT
dev_round = [max(0.0, abs(v - p) - HALF_UNIT) / se for v, se, p in gauss]
# Every stored ratio lies within one printed unit of its printed value; the two-point rows are
# set beside the printed Gaussian value.
MAX_ABS_DIFFERENCE = max(abs(v - p) for e in T6 for v, se, p in e["vals"])
assert MAX_ABS_DIFFERENCE < PRINTED_UNIT, MAX_ABS_DIFFERENCE
put(S, "printed_rounding_unit", PRINTED_UNIT, "lies within $")
put(S, "max_abs_difference", MAX_ABS_DIFFERENCE, "every printed ratio by at most")
put(S, "max_deviation_in_standard_errors", max(dev), "printed ratios by at most")
put(S, "max_deviation_beyond_rounding_in_standard_errors", max(dev_round), "beyond the printed rounding, by at most")
put(S, "max_abs_difference_gaussian", max(abs(v - p) for v, se, p in gauss), "Gaussian designs differ by at most")
put(S, "largest_paired_standard_error", max(se for e in T6 for _, se, _ in e["vals"]), "paired standard error below")
# Rounded here to the printed three decimals, the two-point ratios against the printed Gaussian ones.
put(S, "max_rounded_difference_two_point",
    max(abs(Decimal(fmt(v, 3)) - Decimal(f"{p:.3f}")) for v, se, p in twop),
    "two-point ratios differ from the printed ones by at most")
put(S, "source_stated_largest_standard_error", float(PRINTED["standard_error_bound"]), "the source states below")
put(S, "paths", 2000, "on")
put(S, "printed_rounding_half_unit", HALF_UNIT, "the printed rounding of $")
put(S, "source_stated_two_point_max_difference", float(PRINTED["two_point_max_difference"]),
    "the source states they match to $")
for e in T6:
    for t, (v, se, p) in zip(T6_TS, e["vals"], strict=True):
        put(S, f"{e['family'].replace('-', '_').lower()}_sigma{fmt(e['sigma'], 1)}_alpha{fmt(e['alpha'], 2)}_t{t}", v,
            f"{e['family']}, $\\sigma = {fmt(e['sigma'], 1)}$, $t = {t}$:")
print(f"T6: max |here - printed| / s.e. over the Gaussian designs {max(dev):.3f}; beyond rounding {max(dev_round):.3f}")
for e in T6:
    print("T6", e["family"], e["sigma"], e["alpha"], [f"{v:.4f}+-{se:.4f} vs {p:.3f}" for v, se, p in e["vals"]])

# %% [markdown]
# ## The numbers

# %%
assert all(g.get("_in") == SCOPE for g in NUMBERS.values())
assert set(TEXT_AT) == TEXT_AT_USED, sorted(set(TEXT_AT) - TEXT_AT_USED)
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:",
      sum(sum(1 for k in g if not k.startswith("_")) for g in NUMBERS.values()), "records")
