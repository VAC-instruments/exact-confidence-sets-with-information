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
# # The information-budget ledger on eight real columns, and the budget identity on empirical cumulant generating functions
#
# This notebook draws the figures, writes the results tables and records the numbers of the
# paper's sections "The information-budget ledger on eight real columns" and "Real-data closure
# of the budget identity, empirical cumulant generating functions on image-classifier
# representations and a tabular regression target". It reads only the stored results in
# `../results/real_parent_ledger/`; it runs no experiment and needs no GPU. It finishes in a few
# seconds on a CPU.
#
# Figures go to `../figures/real_parent_ledger/`, saved without a timestamp, so a rerun with the
# versions pinned in `../requirements.txt` writes the same bytes. Each table goes to
# `../tables/real_parent_ledger/` as its `tabular` alone. Every number the paper prints in these
# sections is written to `../results/numbers_real_parent_ledger.json` at full precision, with the
# words printed just before it (`at`) and the part of the paper that prints it (`_in`), so a value
# counts only where the paper reports it.
#
# The stored inputs:
#
# - `ledger_retention_rows.jsonl.gz`: the 72 rows of the real-column run. 45 "ledger" rows, one per
#   column (eight real columns and a discretized Gaussian control) and sample size
#   n in {20, 50, 100, 200, 500}. Each holds, at alpha in {0.1, 0.05, 0.01}: the exact or Monte
#   Carlo non-coverage, margin log(alpha/q) and width of every construction (`ledger`); the same
#   fixed-radius sets scored on Monte Carlo replicates, pinned, unpinned and without replacement
#   (`mc_checks`); the leading-term radius in its symmetric and one-sided roles
#   (`leading_term_radius`); and the relaxation cost of five one-sided radii on each tail
#   (`relaxation_cost`). 27 "retention" rows, one per column, side and shift delta, hold the exact
#   retention probabilities of a false value under the tilted alternative and under the
#   population, the fitted slopes, the rates C, I and D and the exit-time summaries.
# - `columns_and_run_summary.json`: each column's size, moments, range and largest deviations on
#   its lattice, the lattice pin, and the run's settings.
# - `finer_lattice_occupancy_calibrated.json`: the calibrated-threshold fiber on average occupancy
#   computed on a lattice of 32,768 points, at the same sample sizes and levels.
# - `empirical_cgf_radius_cells.jsonl`: the 20 cells of the empirical-CGF radius sweep on the two
#   real substrates (a CIFAR-10 ResNet-56 penultimate-feature projection and the diabetes
#   regression target), each with the exact radius, the Gaussian surrogate radius and the 24-point
#   tilt grid of the empirical cumulant generating function.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
TOPIC = "real_parent_ledger"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/<topic>/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_rows(name: str) -> list[dict]:
    """Stored per-cell rows (JSON lines), in the order the run wrote them."""
    text = (RES / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_rows_gz(name: str) -> list[dict]:
    """Stored per-cell rows (gzipped JSON lines), in the order the run wrote them."""
    with gzip.open(RES / name, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh.read().splitlines() if line.strip()]


def save_pdf(fig, name: str, **kw) -> None:
    fig.savefig(FIG / name, metadata={"CreationDate": None}, **kw)
    plt.close(fig)
    print(f"wrote figures/{TOPIC}/{name}")


# An opaque white box behind a figure label: no line shows through its glyphs, and the label stays text.
TEXT_BOX = {"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none"}


def write_table(name: str, tabular: str) -> None:
    """A table's tabular environment alone; the caption and label stay in the paper."""
    assert tabular.lstrip().startswith("\\begin{tabular") and tabular.rstrip().endswith("\\end{tabular}")
    (TAB / name).write_text(tabular.rstrip() + "\n", encoding="utf-8")
    print(f"wrote tables/{TOPIC}/{name}")


NUMBERS: dict[str, dict] = {}


def put(stem: str, key: str, value, at) -> None:
    """One reported number, scoped to its fragment and to the words printed before it."""
    v = float(value)
    assert math.isfinite(v), (stem, key, value)
    group = NUMBERS.setdefault(stem, {"_in": stem})
    assert key not in group, f"duplicate key {stem}.{key}"
    group[key] = {"value": v, "at": at}


def put_group(stem: str, key: str, values: dict, at) -> None:
    """Several reported numbers under one anchor (a range, a pair, a list)."""
    group = NUMBERS.setdefault(stem, {"_in": stem})
    assert key not in group, f"duplicate key {stem}.{key}"
    rec = {"at": at}
    for k, v in values.items():
        v = float(v)
        assert math.isfinite(v), (stem, key, k, v)
        rec[k] = v
    group[key] = rec


def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'at least' or 'exceeds'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'within', 'at most' or 'up to'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def put_bound(stem: str, key: str, x: float, d: int, upper: bool, at) -> None:
    """A printed bound: the stored extremum rounded at d decimals in the direction that keeps it true."""
    put_group(stem, key, {"value": ceil_to(x, d) if upper else floor_to(x, d), "extremum": x}, at)


def fx(x: float, d: int) -> str:
    """``x`` at ``d`` decimals, with a rounded zero printed without its sign."""
    s = f"{x:.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0.0 else s


def fsigned(x: float, d: int) -> str:
    """``x`` at ``d`` decimals with an explicit sign."""
    s = fx(x, d)
    return s if s.startswith("-") else "+" + s


# %% [markdown]
# ## The stored rows

# %%
ROWS = load_rows_gz("ledger_retention_rows.jsonl.gz")
SUMMARY = load("columns_and_run_summary.json")
FINER = load("finer_lattice_occupancy_calibrated.json")
SWEEP = load_rows("empirical_cgf_radius_cells.jsonl")
assert all(r["exit_status"] == "ok" for r in ROWS) and len(ROWS) == 72
assert all(r["exit_status"] == "ok" for r in SWEEP) and len(SWEEP) == 20

PARENTS = SUMMARY["parents"]
LEDGER = {(r["config"]["parent"], r["config"]["n"]): r for r in ROWS if r["config"]["kind"] == "ledger"}
RETENTION = [r for r in ROWS if r["config"]["kind"] == "retention"]

# The eight real columns in the paper's order, and the discretized Gaussian control.
COLUMNS = (
    "ca_houseage",
    "ca_medinc",
    "ca_population",
    "ca_aveoccup",
    "diabetes_target",
    "bc_mean_area",
    "wine_malic_acid",
    "sp500_logret",
)
CONTROL = "control_gauss"
LABEL = {
    "ca_houseage": "Dwelling age",
    "ca_medinc": "Median income",
    "ca_population": "Block population",
    "ca_aveoccup": "Average occupancy",
    "diabetes_target": "Diabetes target",
    "bc_mean_area": "Mean nucleus area",
    "wine_malic_acid": "Malic acid",
    "sp500_logret": r"S\&P~500 returns",
}
NS = sorted({n for _, n in LEDGER})
LEVELS = [f"{a:g}" for a in LEDGER[(COLUMNS[0], NS[0])]["config"]["alphas"]]
assert set(PARENTS) == set(COLUMNS) | {CONTROL}
assert {p for p, _ in LEDGER} == set(COLUMNS) | {CONTROL} and NS == [20, 50, 100, 200, 500]
assert LEVELS == ["0.1", "0.05", "0.01"]
print("ledger rows:", len(LEDGER), "retention rows:", len(RETENTION), "levels:", LEVELS, "sample sizes:", NS)


def ledger(c: str, n: int, a: str) -> dict:
    return LEDGER[(c, n)]["measurements"]["alphas"][a]["ledger"]


def checks(c: str, n: int, a: str) -> dict:
    return LEDGER[(c, n)]["measurements"]["alphas"][a]["mc_checks"]


def lead(c: str, n: int, a: str) -> dict:
    return LEDGER[(c, n)]["measurements"]["alphas"][a]["leading_term_radius"]


def relax(c: str, n: int, a: str) -> list[dict]:
    return LEDGER[(c, n)]["measurements"]["alphas"][a]["relaxation_cost"]


def cells(cols, ns=None, levels=None):
    """Every (column, n, level) of the ledger over the given columns."""
    return [(c, n, a) for c in cols for n in (ns or NS) for a in (levels or LEVELS)]


# Column groups the paper names.
SKEW_CUT = 1.5  # "the four columns with skewness above 1.5": a selection threshold of the paper
KURTOSIS_CUT = 20.0  # "the six columns with excess kurtosis below 20"
LONG_TAIL_CUT = 5.0  # "the five columns whose largest value lies at least 5 standard deviations above the mean"
OCCUPANCY = "ca_aveoccup"
SEVEN = [c for c in COLUMNS if c != OCCUPANCY]
LOW_KURTOSIS = [c for c in COLUMNS if PARENTS[c]["excess_kurtosis"] < KURTOSIS_CUT]
SKEWED = [c for c in COLUMNS if PARENTS[c]["skewness"] > SKEW_CUT]
LONG_UPPER = [c for c in COLUMNS if PARENTS[c]["b_up_sigma"] >= LONG_TAIL_CUT]
assert len(SEVEN) == 7 and len(LOW_KURTOSIS) == 6 and len(SKEWED) == 4 and len(LONG_UPPER) == 5
assert OCCUPANCY not in LOW_KURTOSIS and "ca_population" not in LOW_KURTOSIS
print("skewness above 1.5:", SKEWED)
print("long upper tails:", LONG_UPPER)

LEDGER_STEM = "real-parent-ledger"
SWEEP_STEM = "real-data-closure-budget-identity"

# The levels and shifts the paper prints as decimals, from the stored configurations.
put_group(
    LEDGER_STEM,
    "levels",
    {f"level_{a}": float(a) for a in LEVELS} | {"retention_level": RETENTION[0]["config"]["alpha"]},
    at=["\\alpha =", "\\alpha \\in"],
)
assert {r["config"]["alpha"] for r in RETENTION} == {0.05}
put_group(
    LEDGER_STEM,
    "retention_shifts",
    {f"delta_{d:g}": d for d in sorted({r["config"]["delta"] for r in RETENTION})},
    at="\\delta \\in",
)

# %% [markdown]
# ## The eight columns
#
# Each column's size, skewness, excess kurtosis, range and largest deviations above and below the
# mean, in units of its standard deviation, as computed on its lattice. The decimals follow the
# paper's table.

# %%
# Decimals the paper prints for skewness, excess kurtosis, range, above and below ("e" = 1.06 x 10^4).
COLUMN_DECIMALS = {
    "ca_houseage": (2, 2, 2, 2, 2),
    "ca_medinc": (2, 2, 2, 2, 2),
    "ca_population": (2, 1, 1, 1, 2),
    "ca_aveoccup": (1, "e", 1, 1, 2),
    "diabetes_target": (2, 2, 2, 2, 2),
    "bc_mean_area": (2, 2, 2, 2, 2),
    "wine_malic_acid": (2, 2, 2, 2, 2),
    "sp500_logret": (2, 1, 1, 2, 2),
}


def tex_int(k: int) -> str:
    """An integer with the paper's thousands separator, 20{,}640."""
    s = f"{k:,}"
    return s.replace(",", "{,}")


def tex_num(x: float, d) -> str:
    if d == "e":
        mant, exp = f"{x:.2e}".split("e")
        return f"{mant}\\times10^{int(exp)}"
    return fx(x, d)


lines = [
    "\\begin{tabular}{lrrrrrr}",
    "\\toprule",
    "Column & $N$ & skewness & excess kurtosis & range & above & below \\\\",
    "\\midrule",
]
for c in COLUMNS:
    p = PARENTS[c]
    vals = (p["skewness"], p["excess_kurtosis"], p["range_sigma"], p["b_up_sigma"], p["b_dn_sigma"])
    cells_tex = [f"${tex_int(p['N'])}$"] + [f"${tex_num(v, d)}$" for v, d in zip(vals, COLUMN_DECIMALS[c], strict=True)]
    lines.append(f"{LABEL[c]:<19} & " + " & ".join(cells_tex) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("real_parent_columns.tex", "\n".join(lines))
print("\n".join(lines))

# %% [markdown]
# ## Substrate and instrument
#
# The pin of each column to its lattice, the sample-to-population ratios, the control's tails, the
# exact non-coverages against Monte Carlo, and sampling without replacement.

# %%
rounding = {c: PARENTS[c]["pin"]["max_rounding_sigma"] for c in COLUMNS if PARENTS[c]["pin"]}
worst = max(rounding, key=rounding.get)
assert worst == OCCUPANCY
put(LEDGER_STEM, "largest_pin_rounding_sd", rounding[worst], at="the largest rounding is")
print(f"largest rounding {rounding[worst]:.6f} sd, on {LABEL[worst]}")

ledger_ratio = max((LEDGER[(c, n)]["config"]["n_over_N"], c, n) for c in COLUMNS for n in NS)
retention_ratio = max(
    (p["n_over_N"], r["config"]["parent"]) for r in RETENTION if not r["config"]["is_control"] for p in r["measurements"]["per_n"]
)
assert ledger_ratio[1:] == ("wine_malic_acid", 500) and retention_ratio[1] == "diabetes_target"
put_group(
    LEDGER_STEM,
    "sample_to_population_ratio_largest",
    {"ledger": ledger_ratio[0], "retention": retention_ratio[0]},
    at="n/n$ reaches",
)
print(f"n/N reaches {ledger_ratio[0]:.4f} in the ledger (malic acid, N = {PARENTS['wine_malic_acid']['N']}) "
      f"and {retention_ratio[0]:.4f} for the retention rates (diabetes target)")

# The Monte Carlo constructions carry Wilson score intervals at the 95% level (z = 1.95996...): checked
# here on every stored Monte Carlo entry, so the printed level is the run's setting.
WILSON_LEVEL = 0.95


def wilson(k: int, m: int, level: float = WILSON_LEVEL) -> tuple[float, float]:
    z = stats.norm.ppf(0.5 + level / 2.0)
    p = k / m
    den = 1.0 + z * z / m
    centre = p + z * z / (2.0 * m)
    half = z * math.sqrt(p * (1.0 - p) / m + z * z / (4.0 * m * m))
    return max(0.0, (centre - half) / den), min(1.0, (centre + half) / den)


dev = 0.0
for c, n, a in cells(COLUMNS + (CONTROL,)):
    for e in ledger(c, n, a).values():
        if e["q_source"] == "mc":
            lo, hi = wilson(e["misses"], e["reps"])
            dev = max(dev, abs(lo - e["q_ci"][0]), abs(hi - e["q_ci"][1]))
assert dev < 1e-12, dev
put(LEDGER_STEM, "wilson_interval_level", WILSON_LEVEL, at="with wilson")
print(f"Wilson intervals reproduced at the 95% level, largest deviation {dev:.1e}")

spacing = PARENTS[CONTROL]["lattice_spacing_sigma"]
put(LEDGER_STEM, "control_lattice_spacing_sd", spacing, at="with lattice spacing")

# The control's exact non-coverages against the Gaussian tail at the continuity-corrected lattice
# boundary. The paper prints "to within 2.2 x 10^-5": the largest stored relative error (2.108 x 10^-5)
# rounded up at the printed two significant digits, with the extremum beside it.
control_errors = [
    (v, n, a, k)
    for n in NS
    for a, ins in LEDGER[(CONTROL, n)]["measurements"]["instrument"].items()
    for k, v in ins["control_continuity_corrected_rel_err"].items()
]
largest_control = max(control_errors)
assert len(control_errors) == 105  # "in all 105 checks"
put_bound(LEDGER_STEM, "control_tail_relative_error_largest", largest_control[0], 6, True, at="lattice boundary to within")
print(f"control checks: {len(control_errors)}, largest relative error {largest_control[0]:.4e} at {largest_control[1:]}")

z_pinned, z_unpinned = [], []
for c, n, a in cells(COLUMNS + (CONTROL,)):
    for name, ck in checks(c, n, a).items():
        if ck.get("z_mc") is not None:
            z_pinned.append((abs(ck["z_mc"]), c, n, a, name, ck["q_exact"]))
        if ck.get("z_unpinned") is not None:
            z_unpinned.append((abs(ck["z_unpinned"]), c, n, a, name))
flagged = [z for z in z_pinned if z[0] > 4]
print(f"exact against Monte Carlo: {len(z_pinned) - len(flagged)} of {len(z_pinned)} within four standard errors "
      f"(control: {sum(z[1] == CONTROL for z in z_pinned)} checks); unpinned: "
      f"{sum(z[0] <= 4 for z in z_unpinned)} of {len(z_unpinned)}")
assert len(flagged) == 1
z_flag, *_where, q_flag = flagged[0]
put(LEDGER_STEM, "flagged_check_exact_q", q_flag, at="at an exact $q$ of")
put(LEDGER_STEM, "flagged_check_standard_errors", z_flag, at="a single miss reads as")
print(f"the exception: {flagged[0][1:5]}, exact q {q_flag:.4e}, {z_flag:.3f} standard errors")

# Sampling without replacement. The paper's cut n/N <= 0.025 selects the configurations it counts.
WOR_SMALL = 0.025
inside = total = 0
for c, n, a in cells(COLUMNS):
    if LEDGER[(c, n)]["config"]["n_over_N"] > WOR_SMALL:
        continue
    for ck in checks(c, n, a).values():
        if "q_without_replacement_ci" in ck and "q_exact" in ck:
            total += 1
            lo, hi = ck["q_without_replacement_ci"]
            inside += lo <= ck["q_exact"] <= hi
put(LEDGER_STEM, "without_replacement_small_fraction", WOR_SMALL, at="without replacement at $n/n \\le")
print(f"without replacement at n/N <= {WOR_SMALL}: exact q inside the Wilson interval in {inside} of {total}")

# At n = 200 on the diabetes target (n/N = 0.45), the without-replacement q against the exact q, for
# the sets whose exact q is at least 0.005 (a cut of the paper's).
Q_FLOOR = 0.005
diab = LEDGER[("diabetes_target", 200)]
ratios = [
    (ck["q_without_replacement"] / ck["q_exact"], a, name)
    for a in LEVELS
    for name, ck in checks("diabetes_target", 200, a).items()
    if "q_without_replacement" in ck and "q_exact" in ck and ck["q_exact"] >= Q_FLOOR
]
put(LEDGER_STEM, "diabetes_fraction_at_n200", diab["config"]["n_over_N"], at="at $n/n =")
put_group(
    LEDGER_STEM,
    "without_replacement_q_ratio",
    {"smallest": min(ratios)[0], "largest": max(ratios)[0]},
    at="it falls to between",
)
put(LEDGER_STEM, "without_replacement_q_floor", Q_FLOOR, at="whose exact $q$ is at least")
print(f"n/N = {diab['config']['n_over_N']:.4f}: q without replacement over q with replacement from "
      f"{min(ratios)[0]:.4f} to {max(ratios)[0]:.4f} ({len(ratios)} sets)")

# %% [markdown]
# ## The ledger
#
# The margin log(alpha/q) of every construction at every column, n and level, the order it
# imposes, and the widths behind it.

# %%
GUARANTEED = ("fiber_markov", "fiber_calibrated", "chernoff_half", "hoeffding", "bernstein", "chebyshev", "catoni")
nonnegative = 0
for c, n, a in cells(COLUMNS):
    for name in GUARANTEED:
        e = ledger(c, n, a)[name]
        if name == "catoni":
            nonnegative += e["q_ci"][0] <= float(a)  # the lower end of the Wilson interval for its q
        else:
            nonnegative += e["margin_nats"] is None or e["margin_nats"] >= -1e-9
print(f"guaranteed constructions with a nonnegative margin: {nonnegative} of {len(cells(COLUMNS)) * len(GUARANTEED)}")


def margin(c: str, n: int, a: str, name: str) -> float:
    return ledger(c, n, a)[name]["margin_nats"]


hoeffding_over_bernstein = sum(margin(*k, "hoeffding") > margin(*k, "bernstein") for k in cells(SEVEN))
bernstein_over_markov = sum(margin(*k, "bernstein") > margin(*k, "fiber_markov") for k in cells(SEVEN))
print(f"seven columns: Hoeffding above Bernstein in {hoeffding_over_bernstein}, "
      f"Bernstein above the Markov fiber in {bernstein_over_markov} of {len(cells(SEVEN))}")
gap_500 = min(margin(*k, "bernstein") - margin(*k, "fiber_markov") for k in cells(SEVEN, ns=[500]))
put_bound(LEDGER_STEM, "bernstein_over_markov_at_500_at_least", gap_500, 1, upper=False, at="by at least")
smallest_envelope = min((margin(*k, nm), k, nm) for k in cells(COLUMNS, ns=[500]) for nm in ("hoeffding", "bernstein"))
assert smallest_envelope[2] == "bernstein"
put(LEDGER_STEM, "smallest_envelope_margin_at_500", smallest_envelope[0], at="the smallest margin being bernstein's")
print(f"Bernstein minus Markov at n = 500: at least {gap_500:.4f}; smallest envelope margin {smallest_envelope}")

calibrated_smallest = 0
for k in cells(COLUMNS):
    lg = ledger(*k)
    mc = lg["fiber_calibrated"]["margin_nats"]
    others = [lg[nm]["margin_nats"] for nm in GUARANTEED if nm != "fiber_calibrated"]
    calibrated_smallest += all(o is None or mc <= o + 1e-12 for o in others)
calibrated_seven = max(margin(*k, "fiber_calibrated") for k in cells(SEVEN))
put_bound(LEDGER_STEM, "calibrated_margin_seven_columns_at_most", calibrated_seven, 3, upper=True, at="configurations, at most")
print(f"calibrated fiber smallest guaranteed margin in {calibrated_smallest} of {len(cells(COLUMNS))}; "
      f"largest on the seven columns {calibrated_seven:.5f}")

put(LEDGER_STEM, "skewness_cut", SKEW_CUT, at="columns with skewness above")
over = {}
for name in ("wald_t", "bootstrap_percentile"):
    q_over = [ledger(*k)[name]["q"] / float(k[2]) for k in cells(SKEWED, ns=[20, 50])]
    beyond = sum(ledger(*k)[name]["q_ci"][0] > float(k[2]) for k in cells(SKEWED, ns=[20, 50]))
    over[name] = (min(q_over), max(q_over))
    print(f"{name}: q/alpha from {min(q_over):.3f} to {max(q_over):.3f}; beyond the Wilson interval in {beyond} of {len(q_over)}")
put_group(LEDGER_STEM, "student_t_q_over_alpha", dict(zip(("smallest", "largest"), over["wald_t"], strict=True)),
          at="their non-coverage runs from")
put_group(LEDGER_STEM, "bootstrap_q_over_alpha", dict(zip(("smallest", "largest"), over["bootstrap_percentile"], strict=True)),
          at="interval and from")

# Average occupancy: the fixed-tilt fibers, the Markov fiber's margin and the Chernoff interval.
occ = cells([OCCUPANCY])
fixed_tilt_widths = [ledger(*k)[nm]["width"] for k in occ for nm in ("fiber_markov", "fiber_calibrated")]
markov_margins = [margin(*k, "fiber_markov") for k in occ]
above_envelopes = sum(margin(*k, "fiber_markov") > max(margin(*k, "hoeffding"), margin(*k, "bernstein")) for k in occ)
chernoff_widths = [ledger(*k)["chernoff_half"]["width"] for k in occ]
print(f"average occupancy: fixed-tilt fibers {min(fixed_tilt_widths):.2f} to {max(fixed_tilt_widths):.2f} sd wide; "
      f"Markov margin {min(markov_margins):.2f} to {max(markov_margins):.2f} nats, above both envelopes in "
      f"{above_envelopes} of {len(occ)}; occupied lattice points {PARENTS[OCCUPANCY]['pin']['occupied_atoms']}")
put_group(LEDGER_STEM, "occupancy_chernoff_width_sd", {"narrowest": min(chernoff_widths), "widest": max(chernoff_widths)},
          at="chernoff interval is")
calibrated_occ = max(margin(*k, "fiber_calibrated") for k in occ)
put_bound(LEDGER_STEM, "occupancy_calibrated_margin_up_to", calibrated_occ, 2, upper=True, at="leaves a margin of up to")

# The same configurations on the lattice of 32,768 points.
finer = {(cl["n"], f"{cl['alpha']:g}"): cl for cl in FINER["cells"]}
assert FINER["lattice_points"] == 32768
finer_margin = max(finer[(n, a)]["margin_nats"] for _, n, a in occ)
put_bound(LEDGER_STEM, "occupancy_calibrated_margin_finer_lattice_at_most", finer_margin, 4, upper=True,
          at="the margin is at most")
print(f"calibrated margin on average occupancy: up to {calibrated_occ:.4f} nats; on the finer lattice at most {finer_margin:.6f}")

# Block population at n = 20 and alpha = 0.05.
pop = ledger("ca_population", 20, "0.05")
pop_width = pop["fiber_calibrated"]["width"]
put(LEDGER_STEM, "block_population_calibrated_width_sd", pop_width, at="its calibrated fiber is")
put(LEDGER_STEM, "block_population_calibrated_over_chebyshev", pop_width / pop["chebyshev"]["width"],
    at="standard deviations wide,")

# The other six columns: the calibrated fiber against the Wald interval xbar +/- z_{alpha/2} sigma/sqrt(n)
# (sigma = 1 on the standardized lattice), and the Markov fiber against the calibrated one.
SIX = [c for c in SEVEN if c != "ca_population"]
assert all(abs(LEDGER[(c, 20)]["measurements"]["alphas"]["0.05"]["ledger"]["chebyshev"]["width"]
               - 2.0 * math.sqrt(1.0 / (20 * 0.05))) < 1e-12 for c in SIX)  # unit variance on every lattice
wald = [ledger(c, n, a)["fiber_calibrated"]["width"] / (2.0 * stats.norm.ppf(1.0 - float(a) / 2.0) / math.sqrt(n))
        for c, n, a in cells(SIX)]
markov_over_calibrated = [ledger(*k)["fiber_markov"]["width_over_calibrated"] for k in cells(SIX)]
put_group(LEDGER_STEM, "calibrated_over_wald_six_columns", {"smallest": min(wald), "largest": max(wald)},
          at="the calibrated fiber is")
put_group(LEDGER_STEM, "markov_over_calibrated_six_columns",
          {"smallest": min(markov_over_calibrated), "largest": max(markov_over_calibrated)},
          at="the markov-threshold fiber is")
print(f"block population n = 20: calibrated width {pop_width:.4f} sd, {pop_width / pop['chebyshev']['width']:.4f} x Chebyshev; "
      f"six columns: calibrated / Wald {min(wald):.4f} to {max(wald):.4f}, Markov / calibrated "
      f"{min(markov_over_calibrated):.4f} to {max(markov_over_calibrated):.4f}")

# %% [markdown]
# ### The margins at n = 50 and alpha = 0.05

# %%
MARGIN_ROWS = (
    ("hoeffding", "Hoeffding", 2),
    ("chebyshev", "Chebyshev", 2),
    ("bernstein", "Bernstein", 2),
    ("catoni", "Catoni$^\\dagger$", 2),
    ("fiber_markov", "Markov-threshold fiber", 2),
    ("chernoff_half", "Chernoff interval", 2),
    ("fiber_calibrated", "calibrated-threshold fiber", 4),
    None,
    ("gauss_zstar", "$z_\\ast$ interval", 2),
    ("lead_term", "leading-term interval", 2),
    ("plugin_lead_term", "plug-in leading term$^\\dagger$", 2),
    ("wald_t", "Student-$t^\\dagger$", 2),
    ("bootstrap_percentile", "percentile bootstrap$^\\dagger$", 2),
)
lines = [
    "\\begin{tabular}{lrrrrrrrr}",
    "\\toprule",
    "Construction & age & income & pop. & occup. & diab. & area & malic & S\\&P \\\\",
    "\\midrule",
]
for spec in MARGIN_ROWS:
    if spec is None:
        lines.append("\\midrule")
        continue
    name, label, d = spec
    row = []
    for c in COLUMNS:
        e = ledger(c, 50, "0.05")[name]
        if e["margin_nats"] is None:  # no miss in any replicate: the lower end of the Wilson interval for the margin
            row.append(f"$\\ge {fx(floor_to(e['margin_ci'][0], d), d)}$")
        else:
            row.append(f"${fx(e['margin_nats'], d)}$")
    lines.append(f"{label:<26} & " + " & ".join(row) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("real_parent_margins.tex", "\n".join(lines))
print("\n".join(lines))

budget = math.log(1.0 / 0.05)
put(LEDGER_STEM, "budget_nats_at_005", budget, at="where the budget is")

# The Monte Carlo rows near zero: half-widths of their margins' Wilson intervals in the table.
half_widths = []
for c in COLUMNS:
    for name in ("plugin_lead_term", "wald_t", "bootstrap_percentile"):
        e = ledger(c, 50, "0.05")[name]
        if e["margin_nats"] is not None and abs(e["margin_nats"]) < 0.25:
            half_widths.append((e["margin_ci"][1] - e["margin_ci"][0]) / 2.0)
put(LEDGER_STEM, "near_zero_margin_wilson_half_width", float(np.median(half_widths)), at="wilson intervals of about $\\pm")
print(f"near-zero Monte Carlo margins: {len(half_widths)} rows, Wilson half-widths {min(half_widths):.3f} to "
      f"{max(half_widths):.3f} nats, median {np.median(half_widths):.3f}")

# %% [markdown]
# ## The leading-term radius
#
# The interval xbar +/- z~ sigma/sqrt(n), z~ = sqrt(2 log(1/alpha)): its non-coverage, its coverage
# loss against the z* interval, its one-sided role against the exact convex-conjugate radius, and
# the plug-in version with the sample standard deviation.

# %%
keeps = sum(lead(*k)["q_lead"] <= float(k[2]) for k in cells(COLUMNS))
q_over_seven = max(lead(*k)["q_lead_over_alpha"] for k in cells(SEVEN))
put_bound(LEDGER_STEM, "leading_term_q_over_alpha_seven_at_most", q_over_seven, 2, upper=True, at="with $q$ at most")
occ_miss = [lead(OCCUPANCY, n, "0.01")["q_lead"] for n in (100, 200, 500)]
assert all(lead(OCCUPANCY, n, "0.01")["one_sided"]["dn"]["q_at_w_asymp"] == 0.0 for n in (100, 200, 500))
put_group(LEDGER_STEM, "occupancy_leading_term_q_at_001",
          {"smallest": min(occ_miss), "largest": max(occ_miss)}, at="misses with probability between")
print(f"keeps its level in {keeps} of {len(cells(COLUMNS))}; largest q/alpha on the seven columns {q_over_seven:.4f}; "
      f"average occupancy at alpha = 0.01, n = 100, 200, 500: q = {', '.join(f'{v:.5f}' for v in occ_miss)} (all upper tail)")

loss_500 = max(abs(lead(c, 500, a)["coverage_loss_ratio"] - 1.0) for c in LOW_KURTOSIS for a in LEVELS)
put_bound(LEDGER_STEM, "coverage_loss_vs_gaussian_percent_within", 100.0 * loss_500, 1, upper=True,
          at="that loss lies within")
print(f"coverage loss at n = 500 within {100.0 * loss_500:.3f} percent of its Gaussian value on the six columns")

sign_agree = sign_total = 0
for c, n, a in cells(LOW_KURTOSIS, ns=[100, 200, 500]):
    for e in lead(c, n, a)["one_sided"].values():
        sign_total += 1
        sign_agree += (e["ratio_exact_over_asymp"] > 1.0) == (e["cumulant_prediction_at_w_asymp"] < 0.0)
shrinks = sum(
    abs(lead(c, 500, a)["one_sided"][t]["ratio_exact_over_asymp"] - 1.0)
    < abs(lead(c, 20, a)["one_sided"][t]["ratio_exact_over_asymp"] - 1.0)
    for c in COLUMNS for a in LEVELS for t in ("up", "dn")
)
ratio_six = max(abs(lead(c, 500, a)["one_sided"][t]["ratio_exact_over_asymp"] - 1.0)
                for c in LOW_KURTOSIS for a in LEVELS for t in ("up", "dn"))
ratio_occ = [lead(OCCUPANCY, 500, a)["one_sided"][t]["ratio_exact_over_asymp"] for a in LEVELS for t in ("up", "dn")]
put_group(LEDGER_STEM, "occupancy_exact_over_leading_radius_at_500",
          {"smallest": min(ratio_occ), "largest": max(ratio_occ)}, at="six columns and between")
print(f"sign rule in {sign_agree} of {sign_total}; closer to one at n = 500 in {shrinks} of {len(COLUMNS) * 6}; "
      f"six columns within {100.0 * ratio_six:.2f} percent; average occupancy {min(ratio_occ):.4f} to {max(ratio_occ):.4f}")

# The plug-in leading-term interval (sample standard deviation) against the oracle one, n <= 50.
plugin_ratio = [ledger(c, n, a)["plugin_lead_term"]["q"] / lead(c, n, a)["q_lead"]
                for c, n, a in cells(["ca_population", OCCUPANCY], ns=[20, 50])]
put_group(LEDGER_STEM, "plugin_over_oracle_heavy_columns", {"smallest": min(plugin_ratio), "largest": max(plugin_ratio)},
          at="$n \\le 50$, by factors of")
sp_less = sp_beyond = 0
lower_tail = []
for c, n, a in cells(["sp500_logret"], ns=[20, 50]):
    p = ledger(c, n, a)["plugin_lead_term"]
    o = lead(c, n, a)
    sp_less += p["q"] < o["q_lead"]
    sp_beyond += p["q_ci"][1] < o["q_lead"]
    lower_tail.append(o["one_sided"]["dn"]["plugin_q"] / o["one_sided"]["dn"]["q_at_w_asymp"])
put_group(LEDGER_STEM, "sp500_plugin_lower_tail_over_oracle", {"smallest": min(lower_tail), "largest": max(lower_tail)},
          at="lower tail fall to between")
print(f"plug-in over oracle on block population and average occupancy: {min(plugin_ratio):.3f} to {max(plugin_ratio):.2f}; "
      f"S&P 500 returns: fewer misses in {sp_less} of 6, beyond the Wilson interval in {sp_beyond}; lower-tail ratio "
      f"{min(lower_tail):.4f} to {max(lower_tail):.4f}")

# %% [markdown]
# ### The leading-term interval at n = 500, and its largest non-coverage at alpha = 0.01

# %%
a1, a2, a3 = LEVELS
lines = [
    "\\begin{tabular}{lrrrrrrr}",
    "\\toprule",
    f" & \\multicolumn{{3}}{{c}}{{$q/\\alpha$ at $n = {NS[-1]}$}} & largest $q/\\alpha$ & "
    f"\\multicolumn{{3}}{{c}}{{$m/m_G$ at $n = {NS[-1]}$}} \\\\",
    "\\cmidrule(lr){2-4} \\cmidrule(lr){6-8}",
    f"Column & $\\alpha = {a1}$ & ${a2}$ & ${a3}$ & at $\\alpha = {a3}$ & $\\alpha = {a1}$ & ${a2}$ & ${a3}$ \\\\",
    "\\midrule",
]
for c in COLUMNS:
    row = [lead(c, 500, a)["q_lead_over_alpha"] for a in LEVELS]
    row.append(max(lead(c, n, "0.01")["q_lead_over_alpha"] for n in NS))
    row += [lead(c, 500, a)["coverage_loss_ratio"] for a in LEVELS]
    lines.append(f"{LABEL[c]:<18} & " + " & ".join(f"${fx(v, 3)}$" for v in row) + " \\\\")
# The Gaussian values 2 Phi(-z~)/alpha, in closed form (checked against the stored ones).
gauss = []
for a in LEVELS:
    zt = math.sqrt(2.0 * math.log(1.0 / float(a)))
    g = 2.0 * stats.norm.sf(zt) / float(a)
    assert abs(g - lead(COLUMNS[0], 500, a)["q_lead_gauss"] / float(a)) < 1e-12
    gauss.append(g)
gauss.append(gauss[-1])  # the largest over n at alpha = 0.01 is the same closed form
lines.append("\\midrule")
lines.append(f"{'Gaussian':<18} & " + " & ".join(f"${fx(v, 3)}$" for v in gauss) + " & $1$ & $1$ & $1$ \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("real_parent_leading_term.tex", "\n".join(lines))
print("\n".join(lines))

# %% [markdown]
# ## The relaxation cost
#
# For a one-sided radius w, d_relax = n [Lambda*(w) - w^2 / (2 sigma_proxy^2)], on each tail, for five
# radii: Hoeffding's (range), the central-limit radius, the solution of Bernstein's inequality, a
# simplified form of Bernstein's radius and Cantelli's.

# %%
RADII = (
    ("hoeffding_one_sided", "Hoeffding, range", 1),
    ("wald_clt", "central limit", 2),
    ("bernstein_exact", "Bernstein, solution", 2),
    ("bernstein_simplified_form", "Bernstein, simplified form", 2),
    ("cantelli", "Cantelli", 2),
)
REL = [(c, n, a, row) for c, n, a in cells(COLUMNS) for row in relax(c, n, a)]
assert not any(row.get("eta_cap_binding") for *_, row in REL)  # no conjugate reaches the solver's tilt cap
IN_DOMAIN = [(c, n, a, row) for c, n, a, row in REL if row["in_domain"]]


def is_long_upper(c: str, row: dict) -> bool:
    return c in LONG_UPPER and row["tail"] == "up"


hoeff = [row for c, n, a, row in IN_DOMAIN if row["method"] == "hoeffding_one_sided"]
assert all(row["d_relax"] > 0 for row in hoeff)
put_group(LEDGER_STEM, "hoeffding_cost_nats", {"smallest": min(r["d_relax"] for r in hoeff),
                                               "largest": max(r["d_relax"] for r in hoeff)},
          at="inside the tail, from")
print(f"Hoeffding: positive in {len(hoeff)} in-domain configurations, {min(r['d_relax'] for r in hoeff):.4f} to "
      f"{max(r['d_relax'] for r in hoeff):.2f} nats; radius at least {min(r['w'] / r['w_exact'] for r in hoeff):.3f} x exact")

for group, cols in (("six columns", LOW_KURTOSIS), ("block population", ["ca_population"])):
    agree = [((row["d_relax"] > 0) == (row["cumulant_prediction"] > 0), c, n, a, row["tail"], row["method"])
             for c, n, a, row in IN_DOMAIN if c in cols and row["method"] != "hoeffding_one_sided"]
    print(f"{group}: sign of the cumulant expansion in {sum(x[0] for x in agree)} of {len(agree)}; exceptions "
          f"{[x[1:] for x in agree if not x[0]]}")
for method, label, _ in RADII[1:]:
    vals = [row["d_relax"] for c, n, a, row in IN_DOMAIN if is_long_upper(c, row) and row["method"] == method]
    print(f"{label}: negative in {sum(v < 0 for v in vals)} of {len(vals)} long-upper-tail configurations")

malic = {row["method"]: row for row in relax("wine_malic_acid", 20, "0.01") if row["tail"] == "dn"}
put(LEDGER_STEM, "malic_lower_bernstein_solution_cost", malic["bernstein_exact"]["d_relax"],
    at="bernstein's inequality reaches")
put(LEDGER_STEM, "malic_lower_bernstein_solution_reach",
    malic["bernstein_exact"]["w"] / malic["bernstein_exact"]["tail_max_deviation"],
    at="short lower tail of the malic acid column, where its radius covers")
put(LEDGER_STEM, "malic_lower_bernstein_simplified_cost", malic["bernstein_simplified_form"]["d_relax"],
    at="its cost reaches")
put(LEDGER_STEM, "malic_lower_bernstein_simplified_reach",
    malic["bernstein_simplified_form"]["w"] / malic["bernstein_simplified_form"]["tail_max_deviation"],
    at="on the lower tail of the malic acid column, where its radius covers")
cantelli_age = [row["d_relax"] for c, n, a, row in IN_DOMAIN if c == "ca_houseage" and row["method"] == "cantelli"]
print(f"malic acid lower tail, n = 20, alpha = 0.01: Bernstein solution {malic['bernstein_exact']['d_relax']:.4f} nats "
      f"(reach {malic['bernstein_exact']['w'] / malic['bernstein_exact']['tail_max_deviation']:.4f}), simplified form "
      f"{malic['bernstein_simplified_form']['d_relax']:.4f} nats (reach "
      f"{malic['bernstein_simplified_form']['w'] / malic['bernstein_simplified_form']['tail_max_deviation']:.4f}); "
      f"Cantelli positive on dwelling age in {sum(v > 0 for v in cantelli_age)} of {len(cantelli_age)}")

guaranteed_rows = [row for c, n, a, row in IN_DOMAIN if row["guaranteed"]]
one_sided_exact = [(lead(c, n, a)["one_sided"][t], float(a)) for c, n, a in cells(COLUMNS) for t in ("up", "dn")]
kept = sum(row["valid"] for row in guaranteed_rows) + sum(e["q_at_w_exact"] <= a * (1.0 + 1e-9) for e, a in one_sided_exact)
chernoff_ok = sum(row["chernoff_gap"] >= -1e-9 for c, n, a, row in IN_DOMAIN)
clt_long = [row["q"] / float(a) for c, n, a, row in REL if row["method"] == "wald_clt" and is_long_upper(c, row)]
put_bound(LEDGER_STEM, "central_limit_long_upper_q_over_alpha_up_to", max(clt_long), 1, upper=True,
          at="long upper tails, up to")
print(f"guaranteed one-sided radii keep their level in {kept} of {len(guaranteed_rows) + len(one_sided_exact)}; "
      f"Chernoff bound in {chernoff_ok} of {len(IN_DOMAIN)}; central limit above alpha in "
      f"{sum(v > 1 for v in clt_long)} of {len(clt_long)} long-upper-tail configurations, up to {max(clt_long):.4f} alpha")

# %% [markdown]
# ### The sign and the median of each radius's cost by tail group

# %%
long_count = {m: sum(1 for c, n, a, row in IN_DOMAIN if is_long_upper(c, row) and row["method"] == m) for m, *_ in RADII}
assert len(set(long_count.values())) == 1
lines = [
    "\\begin{tabular}{lrrrrrr}",
    "\\toprule",
    f" & \\multicolumn{{2}}{{c}}{{long upper tails (${long_count['wald_clt']}$)}} & \\multicolumn{{3}}{{c}}{{other tails}} & \\\\",
    "\\cmidrule(lr){2-3} \\cmidrule(lr){4-6}",
    "Radius & positive & median & configurations & positive & median & largest $q/\\alpha$ \\\\",
    "\\midrule",
]
for method, label, d in RADII:
    longs = [row["d_relax"] for c, n, a, row in IN_DOMAIN if is_long_upper(c, row) and row["method"] == method]
    others = [row["d_relax"] for c, n, a, row in IN_DOMAIN if not is_long_upper(c, row) and row["method"] == method]
    q_max = max(row["q"] / float(a) for c, n, a, row in REL if row["method"] == method)
    q_tex = "$<0.001$" if q_max < 0.001 else f"${fx(q_max, 2)}$"
    cols_tex = [
        f"${fx(sum(v > 0 for v in longs) / len(longs), 2)}$",
        f"${fsigned(float(np.median(longs)), d)}$",
        f"${len(others)}$",
        f"${fx(sum(v > 0 for v in others) / len(others), 2)}$",
        f"${fsigned(float(np.median(others)), d)}$",
        q_tex,
    ]
    lines.append(f"{label:<29} & " + " & ".join(cols_tex) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("real_parent_relaxation.tex", "\n".join(lines))
print("\n".join(lines))

# %% [markdown]
# ## The retention rate
#
# A false value theta_0 = mu +/- delta sigma is tested by the likelihood ratio of its exponential tilt
# with mean mu. Its retention probability at alpha = 0.05 is exact for n = 16 2^k / delta^2,
# k = 0..5, under the tilted alternative and under the population. The fitted slope of
# -log P - (1/2) log n against n is set against the Chernoff information C of the tilted pair and
# against the population's own rate I at the retention boundary.

# %%
real_ret = [r for r in RETENTION if not r["config"]["is_control"]]
control_ret = [r for r in RETENTION if r["config"]["is_control"]]
assert len(real_ret) == 24 and len(control_ret) == 3
mr = [r["measurements"] for r in real_ret]
tilted_err = max(abs(m["rel_err_tilted_corrected_vs_C"]) for m in mr)
shift_err = max(abs(m["rel_err_shift_corrected_vs_I"]) for m in mr)
put_bound(LEDGER_STEM, "tilted_slope_vs_chernoff_percent_within", 100.0 * tilted_err, 1, upper=True,
          at="p_{\\theta_0})$, to within")
put_bound(LEDGER_STEM, "population_slope_vs_rate_percent_within", 100.0 * shift_err, 2, upper=True,
          at="ratio vanishes, to within")
c_over_d = [m["C_over_D"] for m in mr]
i_over_c = [m["I_shift_over_C"] for m in mr]
put_group(LEDGER_STEM, "chernoff_over_relative_entropy", {"smallest": min(c_over_d), "largest": max(c_over_d)},
          at="$c/d$ runs from")
put_group(LEDGER_STEM, "rate_over_chernoff", {"smallest": min(i_over_c), "largest": max(i_over_c)}, at="$i/c$ from")
put_group(LEDGER_STEM, "rate_over_chernoff_figure", {"smallest": min(i_over_c), "largest": max(i_over_c)},
          at="the factor $i/c$, between")
medinc = {r["config"]["side"]: r["measurements"]["I_shift_over_C"] for r in real_ret
          if r["config"]["parent"] == "ca_medinc" and r["config"]["delta"] == 1.0}
put_group(LEDGER_STEM, "median_income_one_sd_rate_over_chernoff", {"above": medinc["plus"], "below": medinc["minus"]},
          at="median income, $i$ is")
exit_ratio = [m[arm]["mean_tau_over_bound"] for m in mr for arm in ("exit_tilted", "exit_shift")]
put_group(LEDGER_STEM, "mean_exit_time_over_bound", {"smallest": min(exit_ratio), "largest": max(exit_ratio)},
          at="under both laws, by factors of")
overshoot = sum(abs(m[arm]["wald_residual_mean"]) <= 3.0 * m[arm]["wald_residual_se"] for m in mr
                for arm in ("exit_tilted", "exit_shift"))
censored = sum(m[arm]["censored"] for m in mr for arm in ("exit_tilted", "exit_shift"))
print(f"slopes: tilted within {100 * tilted_err:.3f} percent of C, population within {100 * shift_err:.3f} percent of I; "
      f"C/D {min(c_over_d):.4f} to {max(c_over_d):.4f}; I/C {min(i_over_c):.4f} to {max(i_over_c):.4f}; "
      f"median income at one sd: I/C {medinc['plus']:.4f} above, {medinc['minus']:.4f} below")
print(f"mean exit time over the bound {min(exit_ratio):.4f} to {max(exit_ratio):.4f}; overshoot identity within three "
      f"standard errors in {overshoot} of {len(exit_ratio)}; censored paths {censored}")

ctrl_dev = max(max(abs(m["C"] / (m["D"] / 4.0) - 1.0), abs(m["I_shift"] / (m["D"] / 4.0) - 1.0))
               for m in (r["measurements"] for r in control_ret))
ctrl_slope = next(r["measurements"]["fit_tilted"]["corrected"] for r in control_ret if r["config"]["delta"] == 1.0)
put(LEDGER_STEM, "control_slope_at_delta_1", ctrl_slope, at="its slope at $\\delta = 1$ is")
# On a unit-variance Gaussian at delta = 1, D = delta^2 / 2 and C = I = D / 4 = 1/8.
put(LEDGER_STEM, "gaussian_rate_at_delta_1", 1.0**2 / 2.0 / 4.0, at="against the gaussian value")
print(f"control: C, I and D/4 agree to {ctrl_dev:.1e}; slope at delta = 1 is {ctrl_slope:.6f} against 0.125")

# %% [markdown]
# ### Figure: the retention rate under the two data laws

# %%
FS = 8
BLUE, VERM, GREY = "#0072B2", "#D55E00", "0.55"
RET_ROWS = {r["cell_id"]: r for r in RETENTION}
PANELS = (
    ("retention:ca_medinc:plus:1", "(a) median income"),
    ("retention:sp500_logret:plus:1", "(b) S&P 500 returns"),
)


def curve_panel(ax, row: dict, title: str) -> None:
    m = row["measurements"]
    ns = np.asarray(m["ns"], dtype=float)
    arms = (
        ("tilted", "log_p_retain_tilted", m["C"], "C", BLUE, "o"),
        ("population", "log_p_retain_shift", m["I_shift"], "I", VERM, "s"),
    )
    top = max(arms, key=lambda a: a[2])[0]
    for arm, key, rate, rate_name, col, mk in arms:
        y = -np.asarray([p[key] for p in m["per_n"]]) - 0.5 * np.log(ns)
        icpt = float(np.mean(y - rate * ns))
        ax.plot(
            ns,
            y,
            mk,
            ms=4.2,
            color=col,
            mfc=col if mk == "o" else "white",
            mew=1.2,
            label=r"from $P^\ast$" if arm == "tilted" else "from the population",
        )
        xx = np.array([0.0, ns[-1] * 1.05])
        ax.plot(xx, icpt + rate * xx, "--", lw=0.9, color=col)
        # Both labels sit inside the panel, right-aligned and above their own line.
        above = arm == top
        x_lab = (0.75 if above else 0.97) * ns[-1]
        ax.annotate(
            f"slope ${rate_name} = {rate:.3f}$",
            (x_lab, icpt + rate * x_lab),
            xytext=(-7, 4) if above else (-4, 6),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=FS,
            color=col,
            bbox=TEXT_BOX,
        )
        print(
            f"{row['cell_id']} {arm}: rate {rate_name} = {rate:.6f}, fitted corrected slope "
            f"{m['fit_tilted' if arm == 'tilted' else 'fit_shift']['corrected']:.6f}, intercept {icpt:.3f}"
        )
    ax.set_xlim(0, ns[-1] * 1.08)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"sample size $n$", fontsize=FS)
    ax.set_ylabel(r"$-\log P(\mathrm{retain}) - \frac{1}{2}\log n$", fontsize=FS)
    ax.set_title(title, fontsize=FS + 0.5, loc="left")


fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6))
for ax, (cid, title) in zip(axes[:2], PANELS, strict=True):
    curve_panel(ax, RET_ROWS[cid], title)
leg = axes[0].legend(fontsize=FS, frameon=False, loc="upper left", handlelength=1.0, borderaxespad=0.1)
for txt in leg.get_texts():
    txt.set_bbox(TEXT_BOX)

ax = axes[2]
real = [r for r in RET_ROWS.values() if not r["config"]["is_control"]]
ctrl = [r for r in RET_ROWS.values() if r["config"]["is_control"]]
c = np.array([r["measurements"]["C"] for r in real])
i_ = np.array([r["measurements"]["I_shift"] for r in real])
st = np.array([r["measurements"]["fit_tilted"]["corrected"] for r in real])
ss = np.array([r["measurements"]["fit_shift"]["corrected"] for r in real])
ax.plot(c, ss, "s", ms=3.6, color=GREY, mfc="white", mew=0.9, label="population vs $C$")
ax.plot(i_, ss, "s", ms=3.8, color=VERM, mfc="white", mew=1.2, label="population vs $I$")
ax.plot(c, st, "o", ms=2.8, color=BLUE, label=r"$P^\ast$ vs $C$", zorder=3)
cc = np.array([r["measurements"]["C"] for r in ctrl])
ax.plot(
    np.r_[cc, cc],
    np.r_[
        [r["measurements"]["fit_tilted"]["corrected"] for r in ctrl],
        [r["measurements"]["fit_shift"]["corrected"] for r in ctrl],
    ],
    "x",
    ms=4.5,
    color="black",
    mew=1.0,
    label="control",
    zorder=4,
)
ax.plot([3e-3, 0.6], [3e-3, 0.6], "--", lw=0.8, color="0.3")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(3e-3, 2.0)
ax.set_ylim(3e-4, 0.6)
ax.set_xlabel("predicted rate", fontsize=FS)
ax.set_ylabel("fitted slope", fontsize=FS)
ax.set_title("(c) slope against rate", fontsize=FS + 0.5, loc="left")
ax.legend(fontsize=FS, frameon=False, loc="lower right", handlelength=0.9, borderaxespad=0.1, handletextpad=0.3,
          labelspacing=0.25)
print(f"panel (c): max |slope/C - 1| tilted {np.max(np.abs(st / c - 1)):.4f}; max |slope/I - 1| population "
      f"{np.max(np.abs(ss / i_ - 1)):.4f}; I/C from {np.min(i_ / c):.3f} to {np.max(i_ / c):.3f}")
for a_ in axes:
    a_.tick_params(which="both", labelsize=FS)
    for s in ("top", "right"):
        a_.spines[s].set_visible(False)
fig.subplots_adjust(left=0.085, right=0.985, top=0.89, bottom=0.18, wspace=0.45)
# Panels (a) and (b): the lower limit sits just low enough that every marker shows whole, its edge 1 pt
# above the x axis; the upper limit is kept.
for a_ in axes[:2]:
    top = a_.get_ylim()[1]
    h_pt = a_.get_position().height * fig.get_figheight() * 72.0
    bottom = 0.0
    for ln in a_.get_lines():
        if ln.get_marker() in ("None", "", None):
            continue
        s = ((ln.get_markersize() + ln.get_markeredgewidth()) / 2.0 + 1.0) / h_pt
        bottom = min(bottom, min((float(y) - s * top) / (1.0 - s) for y in ln.get_ydata()))
    a_.set_ylim(bottom=bottom)
    print(f"{a_.get_title(loc='left')}: y axis from {bottom:.3f} to {top:.3f}")
save_pdf(fig, "real_parent_retention.pdf", dpi=220)

# %% [markdown]
# ## The budget identity on empirical cumulant generating functions
#
# On two real substrates (a scalar projection of CIFAR-10 penultimate-layer features from a
# pretrained ResNet-56, and the diabetes regression target), the exact radius w_exact solves
# n Lambda*_hat(w) = log(1/alpha) on the regularized empirical cumulant generating function, and the
# Gaussian surrogate is w~ = sigma_hat sqrt(2 log(1/alpha) / n). Each cell stores
# delta_w_relative = (w~ - w_exact) / w_exact.

# %%
SWEEP_ALPHAS = (0.001, 0.01, 0.05, 0.1, 0.2)
SWEEP_KEYS = (("cifar10_resnet56", 10000), ("cifar10_resnet56", 1000), ("tabular_diabetes", 442), ("tabular_diabetes", 200))
GAP: dict[tuple[str, int], dict[float, float]] = {}
for r in SWEEP:
    cf, m = r["config"], r["measurements"]
    a = float(cf["alpha"])
    rel = (float(m["tilde_w"]) - float(m["w_exact"])) / float(m["w_exact"])
    assert math.isclose(rel, float(m["delta_w_relative"]), rel_tol=1e-9, abs_tol=0.0), r["cell_id"]
    assert math.isclose(float(m["log_inv_alpha"]), math.log(1.0 / a), rel_tol=1e-9), r["cell_id"]
    GAP.setdefault((cf["substrate"], int(cf["n"])), {})[a] = 100.0 * float(m["delta_w_relative"])  # percent
assert set(GAP) == set(SWEEP_KEYS) and all(sorted(v) == list(SWEEP_ALPHAS) for v in GAP.values())
print(f"root found in {len(SWEEP)} of {len(SWEEP)} configurations; largest |empirical identity residual| "
      f"{max(abs(r['measurements']['identity_residual_emp']) for r in SWEEP):.2e}")

put_group(SWEEP_STEM, "levels", {f"level_{a:g}": a for a in SWEEP_ALPHAS}, at=["\\alpha \\in", "\\alpha ="])
narrowing = [-v for g in GAP.values() for v in g.values()]
assert min(narrowing) > 0  # the surrogate is narrower in every configuration
# The paper prints the range that covers the 20 cells, rounded outward at two decimals of a percent;
# the extremes are recorded beside it.
put_group(SWEEP_STEM, "surrogate_narrower_percent_covering_range",
          {"low": floor_to(min(narrowing), 2), "high": ceil_to(max(narrowing), 2),
           "low_extremum": min(narrowing), "high_extremum": max(narrowing)},
          at="radius by between")
growth = [GAP[k][0.001] / GAP[k][0.05] for k in SWEEP_KEYS]
put_group(SWEEP_STEM, "gap_at_0001_over_gap_at_005", {"smallest": min(growth), "largest": max(growth)}, at="is between")
put(SWEEP_STEM, "third_cumulant_growth_closed_form", math.sqrt(math.log(1000.0) / math.log(20.0)),
    at="at a fixed sample size")
# The figure plots the width shortfall, minus the relative gap, in percent. Its caption prints the
# shortfall at alpha = 0.001 on three curves, and at alpha = 0.2, the largest level, on all four.
SHORTFALL = {k: {a: -v for a, v in g.items()} for k, g in GAP.items()}
assert max(SWEEP_ALPHAS) == 0.2
put(SWEEP_STEM, "cifar_n10000_shortfall_at_0001_percent", SHORTFALL[("cifar10_resnet56", 10000)][0.001],
    at="n = 10000, \\alpha = 0.001)$ on cifar-10 is")
put(SWEEP_STEM, "diabetes_n200_shortfall_at_0001_percent", SHORTFALL[("tabular_diabetes", 200)][0.001],
    at="on diabetes is")
put(SWEEP_STEM, "cifar_n1000_shortfall_at_0001_percent", SHORTFALL[("cifar10_resnet56", 1000)][0.001],
    at="n = 1000, \\alpha = 0.001)$ on cifar-10 is")
put_group(SWEEP_STEM, "cifar_shortfall_at_02_percent",
          {"n10000": SHORTFALL[("cifar10_resnet56", 10000)][0.2], "n1000": SHORTFALL[("cifar10_resnet56", 1000)][0.2]},
          at="the shortfall is")
put_group(SWEEP_STEM, "diabetes_shortfall_at_02_percent",
          {"n442": SHORTFALL[("tabular_diabetes", 442)][0.2], "n200": SHORTFALL[("tabular_diabetes", 200)][0.2]},
          at="n = 1000$, and")
worst = min((v, k, a) for k, g in GAP.items() for a, v in g.items())
print(f"narrower by {min(narrowing):.4f} to {max(narrowing):.4f} percent; worst cell {worst}; "
      f"gap at 0.001 over gap at 0.05: {', '.join(f'{g:.4f}' for g in growth)}")

# %% [markdown]
# ### Figures: the width shortfall, and the empirical cumulant generating function against its parabola
#
# Both figures are drawn at the width they print at, in the paper's figure style (Okabe-Ito colours,
# 8- and 9-point text, no gridlines, embedded TrueType fonts).

# %%
OKABE_ITO = {"orange": "#E69F00", "green": "#009E73", "blue": "#0072B2", "vermillion": "#D55E00"}
REF = "#555555"
TEXT_WIDTH_IN = 6.5
STYLE = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,
    "axes.grid": False,
    "savefig.dpi": 200,
    "savefig.bbox": None,
    "pdf.fonttype": 42,
}
CURVES = (
    ("cifar10_resnet56", 10000, "CIFAR-10 feature, $n = 10000$", OKABE_ITO["blue"], "-", "o"),
    ("cifar10_resnet56", 1000, "CIFAR-10 feature, $n = 1000$", OKABE_ITO["vermillion"], (0, (4, 2)), "s"),
    ("tabular_diabetes", 442, "diabetes target, $n = 442$", OKABE_ITO["green"], "-", "^"),
    ("tabular_diabetes", 200, "diabetes target, $n = 200$", OKABE_ITO["orange"], (0, (4, 2)), "D"),
)
with plt.rc_context(STYLE):
    fig, ax = plt.subplots(figsize=(0.72 * TEXT_WIDTH_IN, 3.2), layout="constrained")
    x_alpha = sorted(SWEEP_ALPHAS, reverse=True)
    x = np.array([math.log(1.0 / a) for a in x_alpha])
    # The marks at alpha = 0.05 and 0.001 carry their values: right of the mark at 0.001, above it at
    # 0.05, and below it on the lowest curve at 0.05. On the steep CIFAR-10 n = 1000 curve the label sits
    # 7 pt above its mark, so that its box clears the segment rising to the right of the mark.
    lowest_at_005 = min(CURVES, key=lambda c: SHORTFALL[(c[0], c[1])][0.05])[:2]
    above_pt = {("cifar10_resnet56", 1000): 7.0}
    for sub, n, label, col, ls, mk in CURVES:
        y = np.array([SHORTFALL[(sub, n)][a] for a in x_alpha])
        mono = bool(np.all(np.diff(y) > 0))
        print(f"[shortfall] {sub} n={n}: shortfall % at alpha 0.2..0.001 = " + ", ".join(f"{v:.3f}" for v in y)
              + f"; rises monotonically: {mono}")
        ax.plot(x, y, color=col, ls=ls, marker=mk, ms=3.5, lw=1.3, label=label, zorder=3)
        below = (sub, n) == lowest_at_005
        at_005 = (0, -4) if below else (0, above_pt.get((sub, n), 4))
        for a, xytext, ha, va in ((0.001, (5, 0), "left", "center"),
                                  (0.05, at_005, "center", "top" if below else "bottom")):
            v = SHORTFALL[(sub, n)][a]
            ax.annotate(f"{v:.2f}%", (math.log(1.0 / a), v), xytext=xytext, textcoords="offset points", ha=ha, va=va,
                        fontsize=8, color=col, bbox=TEXT_BOX, zorder=4)
    ax.axhline(0.0, color=REF, lw=0.9, ls=(0, (2, 2)), zorder=1)
    ax.set_xlabel(r"$\log(1/\alpha)$")
    ax.set_ylabel("width shortfall (%)")
    ax.set_xlim(1.3, 7.95)
    fig.legend(loc="outside lower center", ncol=2, frameon=False, handlelength=2.4, columnspacing=1.6)
    save_pdf(fig, "surrogate_width_shortfall_vs_alpha.pdf")

# The empirical cumulant generating function over its Gaussian parabola. The five alpha cells of one
# (substrate, n) share the 24-point tilt grid; the thick segment of each curve is the union of the
# grid brackets that contain, by convexity, the tilt attaining the Legendre dual at the exact and at
# the surrogate radius, over the five levels.
SUBSTRATES = {"cifar10_resnet56": (1000, 10000), "tabular_diabetes": (200, 442)}
TITLE = {"cifar10_resnet56": "CIFAR-10 ResNet-56 feature", "tabular_diabetes": "sklearn diabetes target"}
groups: dict[tuple[str, int], list[dict]] = {}
for r in SWEEP:
    groups.setdefault((r["config"]["substrate"], int(r["config"]["n"])), []).append(r)
CGF = {}
for key, rs in groups.items():
    trajs = {json.dumps(r["trajectory"], sort_keys=True) for r in rs}
    assert len(trajs) == 1, key  # identical tilt grids across the five levels
    t = rs[0]["trajectory"]
    eta = np.array([p["eta"] for p in t])
    lam = np.array([p["hat_Lambda"] for p in t], dtype=float)
    par = np.array([p["subgaussian_ref"] for p in t])
    gap = np.array([p["kl_gap_at_eta"] for p in t], dtype=float)
    sig = float(rs[0]["measurements"]["sigma_hat"])
    assert np.allclose(par, sig**2 * eta**2 / 2, rtol=1e-12, atol=0), key
    assert np.allclose(gap, lam - par, rtol=1e-12, atol=1e-18), key
    radii = [float(r["measurements"][k]) for r in rs for k in ("w_exact", "tilde_w")]
    CGF[key] = {"eta": eta, "lam": lam, "par": par, "radii": radii}


def bracket(eta: np.ndarray, lam: np.ndarray, w: float) -> tuple[int, int]:
    """Grid indices (lo, hi) with eta[lo] < eta*(w) < eta[hi], from the convexity of Lambda_hat."""
    s = np.diff(lam) / np.diff(eta)
    below = np.flatnonzero(s < w)
    above = np.flatnonzero(s > w)
    assert below.size and above.size, w
    return int(below.max()), int(above.min()) + 1


with plt.rc_context(STYLE):
    fig, axes = plt.subplots(2, 2, figsize=(0.98 * TEXT_WIDTH_IN, 4.7), layout="constrained",
                             gridspec_kw={"height_ratios": [1.0, 0.9]})
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.06, hspace=0.06)
    # Each (substrate, n) curve keeps the colour, line style and marker it has in the shortfall figure.
    CURVE_STYLE = {(s, n): (c, ls, mk) for s, n, _label, c, ls, mk in CURVES}
    for col_i, (sub, ns) in enumerate(SUBSTRATES.items()):
        top, zoom = axes[0, col_i], axes[1, col_i]
        handles, spans, in_zoom = [], [], []
        for n in sorted(ns, reverse=True):
            d = CGF[(sub, n)]
            col, ls, mk = CURVE_STYLE[(sub, n)]
            ratio = d["lam"] / d["par"]
            lo = min(bracket(d["eta"], d["lam"], w)[0] for w in d["radii"])
            hi = max(bracket(d["eta"], d["lam"], w)[1] for w in d["radii"])
            spans.append((d["eta"][lo], d["eta"][hi]))
            for ax in (top, zoom):
                ax.plot(d["eta"][lo:hi + 1], ratio[lo:hi + 1], color=col, lw=6.0, alpha=0.3,
                        solid_capstyle="butt", zorder=2)
                ax.plot(d["eta"], ratio, color=col, lw=1.2, ls=ls, marker=mk, ms=2.8, zorder=3)
            in_zoom.append((d["eta"], ratio))
            handles.append(Line2D([], [], color=col, lw=1.2, ls=ls, marker=mk, ms=2.8, label=rf"$n = {n}$"))
            print(f"[overlay] {sub} n={n}: thick tilts {d['eta'][lo]:.4g}..{d['eta'][hi]:.4g}, "
                  f"ratio there {ratio[lo]:.4f}..{ratio[hi]:.4f}")
        # Bottom row: the tilts that set the radii, with a factor-1.5 margin on either side.
        x0 = min(a for a, _ in spans) / 1.5
        x1 = max(b for _, b in spans) * 1.5
        ys = np.concatenate([r[(e >= x0) & (e <= x1)] for e, r in in_zoom] + [np.array([1.0])])
        pad = 0.06 * (ys.max() - ys.min())
        zoom.set_xlim(x0, x1)
        zoom.set_ylim(ys.min() - pad, ys.max() + pad)
        for ax in (top, zoom):
            ax.axhline(1.0, color=REF, lw=0.9, ls=(0, (2, 2)), zorder=1)
            ax.set_xscale("log")
        zoom.set_xlabel(r"tilt $\eta$")
        top.set_title(TITLE[sub])
        top.legend(handles=handles, loc="upper left", frameon=False, handlelength=2.2)
    for r_ in range(2):
        axes[r_, 0].set_ylabel(r"$\hat\Lambda(\eta)\,/\,(\hat\sigma^2\eta^2/2)$")
    # The key's swatch for the shaded segments is drawn in the four curves' tints, as the segments are.
    key_handles = [
        Line2D([], [], color=REF, lw=0.9, ls=(0, (2, 2))),
        tuple(Line2D([], [], color=c, lw=6.0, alpha=0.3, solid_capstyle="butt") for _s, _n, _label, c, _ls, _mk in CURVES),
    ]
    fig.legend(handles=key_handles, labels=[r"Gaussian parabola $\hat\sigma^2\eta^2/2$", "tilts that set the radii"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)}, loc="outside lower center", ncol=2,
               frameon=False, columnspacing=2.0)
    save_pdf(fig, "empirical_cgf_overlay.pdf")

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
