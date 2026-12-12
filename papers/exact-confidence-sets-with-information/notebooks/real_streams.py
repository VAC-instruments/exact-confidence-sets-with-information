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
# # Sequential constructions on real streams
#
# This notebook draws the figure, writes the results tables and records the numbers of the paper's subsection
# "Sequential constructions on real streams": the retempering drift, exponential weights on real losses,
# accuracy-driven stopping with an estimated variance, coverage at stopping rules, index policies on real reward
# pools, the exact per-arm index and the joint ellipsoid, and fibers under dependence. It reads only the stored
# results in `../results/real_streams/`; it runs no experiment and needs no GPU. It finishes in a few seconds on a
# CPU.
#
# The figure goes to `../figures/real_streams/`, saved without a timestamp, so a rerun with the versions pinned in
# `../requirements.txt` writes the same bytes. Each table goes to `../tables/real_streams/` as its `tabular` alone.
# Every number the paper prints in this subsection is written to `../results/numbers_real_streams.json` at full
# precision, with the words printed just before it (`at`) and the part of the paper that prints it (`_in`), so a
# value counts only where the paper reports it.
#
# The stored results are the per-cell rows of one production run (drift, exponential weights, stopping, stopping
# rules, bandit regret, the joint ellipsoid and the dependent series), the per-cell rows of the repaired re-run of
# the exact per-arm index, a 200,000-replication run of one exponential-weights configuration, and the average
# occupancy column of the California-housing data.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
import numpy as np
from scipy import special, stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
TOPIC = "real_streams"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/real_streams/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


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
S = "real-stream-sequential"  # the paper's file that prints every number below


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


# Where the text states a bound ("at most", "stays above", "within"), the recorded value is the measured
# extremum rounded toward the bound at the printed precision, with the extremum itself beside it as
# `extremum`.
def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'exceeds' or 'at least'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'within' or 'at most'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def m(v: float, d: int) -> str:
    """A table cell: the value at d decimals, in math mode."""
    return f"${v:.{d}f}$"


def with_interval(point: float, interval: list[float], rendered_point: str, decimals: int) -> str:
    """Print the reported point and its stored interval on two lines in the same cell."""
    low, high = interval
    assert low <= point + 1e-15 and point <= high + 1e-15
    return r"\shortstack[c]{" + rendered_point + rf"\\$[{low:.{decimals}f}, {high:.{decimals}f}]$" + "}"


def coverage_interval(row: dict, decimals: int) -> str:
    return with_interval(row["coverage"], row["wilson95"], m(row["coverage"], decimals), 4)


def thousands(v: float) -> str:
    """A table cell for a large value: no decimals, a TeX thousands separator."""
    return "$" + f"{v:,.0f}".replace(",", "{,}") + "$"


# %% [markdown]
# ## The stored results

# %%
drift = {(r["cell"][1], r["cell"][2]): r for r in load("drift_cells.json")}
online = {(r["cell"][1], r["cell"][2], r["cell"][3]): r for r in load("online_cells.json")}
stop = {(r["cell"][1], r["cell"][2]): r for r in load("stopping_cells.json")}
rules = {r["cell"][1]: r for r in load("stopping_rule_cells.json")}
bandit_rows = load("bandit_regret_cells.json")
exact = {(r["cell"][1], r["cell"][2]): r for r in load("exact_index_cells.json")}
dep = {(r["cell"][1], int(r["cell"][2]), int(r["cell"][3])): r for r in load("dependence_cells.json")}
joint = {r["cell"][1]: r for r in load("joint_ellipsoid_cells.json")}
long_run = load("online_drift_median_large_sample.json")
occupancy = np.asarray(load("average_occupancy_column.json")["values"], dtype=np.float64)

STREAMS = ("ca_medinc", "ca_houseage", "ca_aveoccup", "diabetes_target", "sp500_logret", "control_gauss")
STREAM_LABEL = {"ca_medinc": "Median income", "ca_houseage": "Dwelling age", "ca_aveoccup": "Average occupancy",
                "diabetes_target": "Diabetes target", "sp500_logret": "S\\&P~500 returns",
                "control_gauss": "Gaussian control"}
FOUR = ("ca_medinc", "ca_houseage", "diabetes_target", "sp500_logret")  # the real columns other than occupancy
POOLS = ("digits_ink_bin", "digits_ink_cont", "covtype_elev_bin", "covtype_elev_cont")
POOL_LABEL = {"digits_ink_bin": "Digits ink, binary", "digits_ink_cont": "Digits ink, continuous",
              "covtype_elev_bin": "Cover-type elevation, binary",
              "covtype_elev_cont": "Cover-type elevation, continuous"}
print(len(drift), len(online), len(stop), len(rules), len(bandit_rows), len(exact), len(dep), len(joint))

# %% [markdown]
# ## Substrate
#
# The tie masses of the two integer-valued columns, and the share of the average-occupancy variance carried by its
# five largest rows, computed from the column standardized by its own mean and standard deviation.

# %%
meta = {s: drift[(s, 100)]["config"]["parent_meta"] for s in STREAMS}
put_group(S, "tie_mass", {"dwelling_age": meta["ca_houseage"]["tie_mass_sum_p2"],
                          "diabetes_target": meta["diabetes_target"]["tie_mass_sum_p2"]}, "with tie masses")
z = (occupancy - occupancy.mean()) / occupancy.std()
zc = z - z.mean()
top5_share = np.sort(zc**2)[-5:].sum() / np.sum(zc**2)
assert abs(z.max() - meta["ca_aveoccup"]["max_z"]) < 1e-9
put(S, "occupancy_top5_variance_share_percent", 100 * top5_share, "the five largest rows account for")
print(f"five largest rows carry {100 * top5_share:.2f} percent of the variance; largest z {z.max():.3f}")

# %% [markdown]
# ## The retempering drift

# %%
A_KEYS = ("0.00", "0.25", "0.50", "0.75", "1.00")
HORIZONS = (100, 1000, 10000)


def sched(s: str, T: int, a: str) -> dict:
    return drift[(s, T)]["measurements"]["schedules"][a]


rows = []
for s in STREAMS:
    summaries = [sched(s, T, "1.00") for T in HORIZONS]
    fneg = summaries[0]["frac_negative"]
    cells = []
    for summary in summaries:
        median = summary["median"]
        point = thousands(median) if median > 100 else m(median, 2)
        cells.append(with_interval(median, summary["median_ci95"], point, 3))
    cells.append("$0$" if fneg == 0 else m(fneg, 3))
    rows.append(f"{STREAM_LABEL[s]:<17} & " + " & ".join(cells) + " \\\\")
write_table("drift_medians.tex", "\n".join([
    "\\begin{tabular}{lrrrr}",
    "\\toprule",
    "& \\multicolumn{3}{c}{median $D_T$ at $a = 1$ (nats)} & share with \\\\",
    "\\cmidrule(lr){2-4}",
    "Stream & $T = 100$ & $T = 1{,}000$ & $T = 10{,}000$ & $D_T < 0$ \\\\",
    "\\midrule",
    *rows,
    "\\bottomrule",
    "\\end{tabular}",
]))

# Settings of the drift experiment. The variance schedule's three constants are set in the harness and are not
# stored in the rows; the constant temperature and the aggressiveness grid are read from the rows.
put_group(S, "variance_schedule_constants", {"base": 0.5, "amplitude": 0.5, "ramp": 0.1}, "the variance schedule")
put(S, "temperature_constant", drift[("ca_medinc", 100)]["config"]["eta_const"], "the temperature is")
grid = [float(a) for a in drift[("ca_medinc", 100)]["measurements"]["schedules"] if float(a) not in (0.0, 1.0)]
put_group(S, "aggressiveness", {f"a{i}": a for i, a in enumerate(grid)},
          ["aggressiveness", "the schedule with $a =", "nats at $a ="])

zmax = max(abs(sched(s, T, a)["z_mean_vs_expected"]) for s in STREAMS for T in HORIZONS for a in A_KEYS[1:])
put(S, "mean_drift_vs_expectation_max_abs_z", zmax, "the mean drift lies within")
put_group(S, "median_a1_four_columns", {"t100_largest": max(sched(s, 100, "1.00")["median"] for s in FOUR),
                                        "t10000_smallest": min(sched(s, 10000, "1.00")["median"] for s in FOUR)},
          "grows from at most")
occ = meta["ca_aveoccup"]
put(S, "occupancy_largest_row_z", occ["max_z"], "the column's largest row lies")
put(S, "occupancy_dominance_tilt", math.log(occ["N"]) / occ["max_z"], "above a tilt of")
late = drift[("ca_aveoccup", 10000)]["measurements"]["schedules"]
put(S, "final_temperature_a050", late["0.50"]["eta_first_last"][1], "ends at temperature")
put(S, "final_temperature_a075", late["0.75"]["eta_first_last"][1], "ends at")
assert drift[("ca_aveoccup", 10000)]["measurements"]["paired_monotone_frac"]["0.50->0.75"] == 0.0
print("occupancy medians at T = 10,000:", round(late["0.50"]["median"], 1), round(late["0.75"]["median"], 1),
      "exact expectations:", round(late["0.50"]["expected_D"], 1), round(late["0.75"]["expected_D"], 1))

# %% [markdown]
# ## Exponential weights on real losses

# %%
ADAPTIVE = [(p, K, sch) for p in ("digits", "covtype") for K in (4, 10, 16) for sch in ("sqrt", "doubling")]
SCHED_LABEL = {"sqrt": "$1/\\sqrt t$", "doubling": "doubling"}
rows = []
for i, (p, K, sch) in enumerate(ADAPTIVE):
    if i == 6:
        rows.append("\\midrule")
    hz = online[(p, K, sch)]["measurements"]["horizons"]
    label = {0: "Digits", 6: "Cover type"}.get(i, "")
    medians = [with_interval(hz[t]["D"]["median"], hz[t]["D"]["median_ci95"],
                             m(hz[t]["D"]["median"], 3), 3) for t in ("50", "1000")]
    cells = [f"${K}$", SCHED_LABEL[sch], *medians,
             m(hz["1000"]["D"]["mean"], 3), m(hz["1000"]["mechanism"]["mean_weight_on_istar"], 2)]
    rows.append(f"{label:<10} & " + " & ".join(cells) + " \\\\")
write_table("exponential_weights_drift.tex", "\n".join([
    "\\begin{tabular}{lrlrrrr}",
    "\\toprule",
    "& & & \\multicolumn{2}{c}{median $D_T$} & mean $D_T$ & weight on \\\\",
    "\\cmidrule(lr){4-5}",
    "Table & $K$ & Schedule & $T = 50$ & $T = 1{,}000$ & $T = 1{,}000$ & predictor 1 \\\\",
    "\\midrule",
    *rows,
    "\\bottomrule",
    "\\end{tabular}",
]))


def losses(p: str, K: int) -> tuple[float, float]:
    st = online[(p, K, "constant")]["measurements"]["setup"]
    i = st["istar"]
    return st["losses"][i], min(v for j, v in enumerate(st["losses"]) if j != i)


assert losses("digits", 10)[1] == losses("digits", 16)[1] and losses("covtype", 10)[1] == losses("covtype", 16)[1]
put_group(S, "best_predictor_loss", {"digits": losses("digits", 4)[0], "cover_type": losses("covtype", 4)[0]},
          "smallest population loss on both tables")
put_group(S, "next_loss_four_experts", {"digits": losses("digits", 4)[1], "cover_type": losses("covtype", 4)[1]},
          "the next smallest loss is")
put_group(S, "next_loss_ten_experts", {"digits": losses("digits", 10)[1], "cover_type": losses("covtype", 10)[1]},
          "$k \\ge 10$ it is")
# The constant schedule's temperature, set in the harness (eta_t = 0.5 at every round); not stored in the rows.
put(S, "constant_temperature", 0.5, "a constant temperature of")
med_all = [online[c]["measurements"]["horizons"][T]["D"]["median"] for c in ADAPTIVE for T in ("50", "200", "1000")]
mean_all = [online[c]["measurements"]["horizons"][T]["D"]["mean"] for c in ADAPTIVE for T in ("50", "200", "1000")]
put_group(S, "adaptive_median_range", {"low": min(med_all), "high": max(med_all)}, "its median lies between")
put_group(S, "adaptive_mean_range", {"low": min(mean_all), "high": max(mean_all)}, "in every configuration, between")

hz = online[("digits", 4, "sqrt")]["measurements"]["horizons"]
meds = [hz[T]["D"]["median"] for T in ("50", "200", "1000")]
put_group(S, "digits_four_sqrt_median_range", {"low": min(meds), "high": max(meds)}, "replications. it lies between")
# The level of the order-statistic median intervals and of the Wilson intervals (a setting).
put(S, "interval_level", 0.95, ["each of its", ". every", "bars are wilson"])
put_group(S, "gibbs_weight_on_predictor_1", {"round_50": hz["50"]["mechanism"]["mean_weight_on_istar"],
                                             "round_1000": hz["1000"]["mechanism"]["mean_weight_on_istar"]},
          "the gibbs weight on predictor 1 reaches")
put_group(S, "compensator", {f"t{T}": hz[T]["mechanism"]["mean_compensator_nats"] for T in ("50", "200", "1000")},
          "the compensator stays near")
# Single-path spread: the standard error of the mean times the square root of the 200 replications.
n_rep = online[("digits", 4, "sqrt")]["measurements"]["setup"]["reps"]
put_group(S, "path_standard_deviation", {"t50": hz["50"]["D"]["mean_se"] * math.sqrt(n_rep),
                                         "t1000": hz["1000"]["D"]["mean_se"] * math.sqrt(n_rep)},
          "single paths spread with a standard deviation of")

# The 200,000-replication run of the same configuration: its instrument check reproduces the 200-replication medians
# exactly, its means estimate the mean drift E[D_T], and its medians settle the median's sign.
lr = long_run["horizons"]
assert long_run["instrument_ok"] and all(long_run["instrument_harness_200"][T]["abs_diff"] == 0.0 for T in lr)
put_group(S, "mean_drift_large_sample", {f"t{T}": lr[T]["mean"] for T in ("50", "200", "1000")}, "nats, so")
for T in ("50", "200", "1000"):
    assert hz[T]["D"]["mean"] < lr[T]["mean"] and lr[T]["mean"] - hz[T]["D"]["mean"] < hz[T]["D"]["mean_se"]
put_group(S, "median_large_sample", {"t50": lr["50"]["median"], "t1000": lr["1000"]["median"]}, "it rises from")
put(S, "median_large_sample_lowest_interval_end", min(lr[T]["median_ci95"][0] for T in lr), "interval lies above")

# %% [markdown]
# ## Accuracy-driven stopping with an estimated variance

# %%
EPS = tuple(sorted({e for (_s, e) in stop}))
ALPHAS = tuple(stop[("ca_medinc", EPS[0])]["measurements"]["alphas"])


def blk(s: str, e: float, a: str) -> dict:
    return stop[(s, e)]["measurements"]["alphas"][a]


rows = []
for s in STREAMS:
    b = {e: blk(s, e, "0.05") for e in EPS}
    cells = [m(b[0.05]["tau"]["mean"] / b[0.05]["tau_det"], 3), m(b[0.4]["tau"]["mean"] / b[0.4]["tau_det"], 3),
             m(min(b[e]["fiber_population_sigma"]["coverage"] for e in EPS), 4),
             coverage_interval(b[0.05]["naive_wald"], 3), coverage_interval(b[0.4]["naive_wald"], 3),
             coverage_interval(b[0.4]["fixed_n_at_tau_det"]["naive_wald"], 3)]
    rows.append(f"{STREAM_LABEL[s]:<17} & " + " & ".join(cells) + " \\\\")
write_table("stopping_coverage.tex", "\n".join([
    "\\begin{tabular}{lrrrrrr}",
    "\\toprule",
    "& \\multicolumn{2}{c}{$\\E[\\tau]/\\tau_{\\det}$} & fiber & \\multicolumn{2}{c}{naive Wald at $\\tau$} "
    "& naive Wald \\\\",
    "\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}",
    "Stream & $\\varepsilon = 0.05$ & $\\varepsilon = 0.4$ & at $\\tau$ & $\\varepsilon = 0.05$ "
    "& $\\varepsilon = 0.4$ & at $\\tau_{\\det}$ \\\\",
    "\\midrule",
    *rows,
    "\\bottomrule",
    "\\end{tabular}",
]))

put_group(S, "target_widths", {f"w{i}": e for i, e in enumerate(EPS)}, "the target widths are")
put_group(S, "stopping_levels", {f"a{i}": float(a) for i, a in enumerate(ALPHAS)}, "and the levels")
ALPHA = 0.05
assert str(ALPHA) in ALPHAS
put(S, "alpha", ALPHA, "$\\alpha =")
put(S, "table_width", max(EPS), "$\\varepsilon =")
ALL = [(s, e, a) for s in STREAMS for e in EPS for a in ALPHAS]
# Shares the text prints in percent are recorded in percent.
put(S, "censored_share_max_percent", 100 * max(blk(*c)["censored_frac"] for c in ALL), "which happened on at most")
put(S, "stop_at_two_max_abs_z", max(abs(blk(*c)["stop_at_2"]["z_vs_exact"]) for c in ALL),
    "exact finite-population probability, within")
assert all(blk(*c)["tau"]["mean"] < blk(*c)["tau_det"] for c in ALL)
g = [blk(s, e, a)["gap_over_sqrt_tau_det"] for s in ("ca_medinc", "sp500_logret") for e in EPS for a in ALPHAS]
put_group(S, "gap_over_root_tau_income_returns", {"low": min(g), "high": max(g)}, "returns the gap")
g = [blk("control_gauss", e, a)["gap_over_sqrt_tau_det"] for e in EPS for a in ALPHAS]
put_group(S, "gap_over_root_tau_control", {"low": min(g), "high": max(g)}, "on the gaussian control it is")
put(S, "dwelling_age_tie_mass_percent", 100 * meta["ca_houseage"]["tie_mass_sum_p2"], "on dwelling age the tie mass is")
# In percent: the gap as a share of tau_det at the three finer widths and the two smaller levels.
g = [100 * blk("ca_houseage", e, a)["gap_over_tau_det"] for e in EPS[:3] for a in ("0.05", "0.01")]
put_group(S, "dwelling_age_gap_percent", {"low": min(g), "high": max(g)}, "the gap there is")
# "there the mean stopping time is at most 2.3 percent of tau_det": an upper bound over the widths and levels.
occupancy_stop_max = 100 * max(blk("ca_aveoccup", e, a)["tau"]["mean"] / blk("ca_aveoccup", e, a)["tau_det"]
                               for e in EPS for a in ALPHAS)
put_group(S, "occupancy_mean_stop_over_tau_det_percent_upper_bound",
          {"value": ceil_to(occupancy_stop_max, 1), "extremum": occupancy_stop_max},
          "there the mean stopping time is at most")
assert all(blk(*c)["fiber_population_sigma"]["coverage"] >= 1 - float(c[2]) for c in ALL)
put(S, "fiber_stop_vs_fixed_size_max",
    max(abs(blk(s, e, a)["fiber_population_sigma"]["coverage"] - blk(s, e, a)["fixed_n_at_tau_det"]["fiber"]["coverage"])
        for s in FOUR for e in EPS for a in ALPHAS),
    "its coverage at the stopping time is within")
assert all(blk(*c)["naive_wald"]["wilson95"][1] < 1 - float(c[2]) for c in ALL)
# In points: (1 - alpha) minus the coverage, times 100.
short = [100 * (1 - float(a) - blk(s, e, a)["naive_wald"]["coverage"]) for s in FOUR for e in EPS for a in ALPHAS]
put_group(S, "naive_wald_shortfall_points", {"low": min(short), "high": max(short)}, "it falls short of the level by")
dev = [100 * abs(blk(s, e, a)["fixed_n_at_tau_det"]["naive_wald"]["coverage"] - (1 - float(a)))
       for s in FOUR for e in EPS for a in ALPHAS]
put(S, "fixed_size_naive_wald_max_deviation_points", max(dev), "it covers within")
assert all(blk(*c)["fixed_tilt_eprocess"]["coverage"] >= 1 - float(c[2]) for c in ALL)

# %% [markdown]
# ## Coverage at stopping rules

# %%
OTHER = ("i_fixed100", "ii_fixed500", "iv_geometric", "v_external")


def rule_record(s: str, a: str, construction: str, rule: str) -> dict:
    return rules[s]["measurements"]["alphas"][a][construction][rule]


def rcov(s: str, a: str, construction: str, rule: str) -> float:
    return rule_record(s, a, construction, rule)["coverage"]


rows = []
for s in STREAMS:
    cells = [coverage_interval(rule_record(s, "0.05", "per_t_one_shot", "iii_first_crossing"), 3),
             m(min(rcov(s, "0.05", "per_t_one_shot", k) for k in OTHER), 3),
             coverage_interval(rule_record(s, "0.05", "fixed_tilt", "iii_first_crossing"), 3),
             m(min(rcov(s, "0.05", "fixed_tilt", k) for k in OTHER), 3)]
    rows.append(f"{STREAM_LABEL[s]:<17} & " + " & ".join(cells) + " \\\\")
write_table("stopping_rule_coverage.tex", "\n".join([
    "\\begin{tabular}{lrrrr}",
    "\\toprule",
    "& \\multicolumn{2}{c}{one-shot, re-tuned at every $n$} & \\multicolumn{2}{c}{fixed tilt} \\\\",
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
    "Stream & first crossing & other rules & first crossing & other rules \\\\",
    "\\midrule",
    *rows,
    "\\bottomrule",
    "\\end{tabular}",
]))

RULE_ALPHAS = tuple(rules["ca_medinc"]["measurements"]["alphas"])
assert all(rcov(s, a, c, "iii_first_crossing") == rcov(s, a, c, "vi_path_sup")
           for s in STREAMS for a in RULE_ALPHAS for c in ("per_t_one_shot", "fixed_tilt"))
# The external trigger's firing probability, set in the harness; not stored in the rows.
put(S, "external_trigger_probability", 0.01, "an independent bernoulli")
put_group(S, "rule_levels", {f"a{i}": float(a) for i, a in enumerate(RULE_ALPHAS)}, "shared by the levels")
fc = [rcov(s, "0.05", "per_t_one_shot", "iii_first_crossing") for s in FOUR]
put_group(S, "one_shot_first_crossing", {"low": min(fc), "high": max(fc)}, "the one-shot construction covers between")
# "at the four other rules its coverage stays above 0.992": a lower bound over the four columns and four rules.
one_shot_other_min = min(rcov(s, "0.05", "per_t_one_shot", k) for s in FOUR for k in OTHER)
put_group(S, "one_shot_other_rules_coverage_lower_bound",
          {"value": floor_to(one_shot_other_min, 3), "extremum": one_shot_other_min}, "its coverage stays above")

# %% [markdown]
# ## Index policies on real reward pools

# %%
per_algo: dict[tuple[str, str], list[dict]] = {}
pool_meta: dict[str, dict] = {}
sampler_dev = []
for r in bandit_rows:
    pool = r["cell"][1]
    pool_meta[pool] = r["config"]["pool_meta"]
    sampler_dev.append(r["measurements"]["sampler_check"]["max_abs_dev_of_mean_reward"])
    for algo, lst in r["measurements"]["per_algo"].items():
        per_algo.setdefault((pool, algo), []).extend(lst)
ALGOS = ("ucb1", "kl_ucb", "bellman_ucb", "wsr_ucb")
regret = {(p, a): float(np.mean([x["final_regret"] for x in per_algo[(p, a)]])) for p in POOLS for a in ALGOS}
assert all(len(per_algo[(p, a)]) == (50 if a == "wsr_ucb" else 200) for p in POOLS for a in ALGOS)
rows = []
for p in POOLS:
    best = min(ALGOS, key=lambda a: regret[(p, a)])
    cells = [f"$\\mathbf{{{regret[(p, a)]:.1f}}}$" if a == best else m(regret[(p, a)], 1) for a in ALGOS]
    rows.append(f"{POOL_LABEL[p]:<33} & " + " & ".join(cells) + " \\\\")
write_table("bandit_regret.tex", "\n".join([
    "\\begin{tabular}{lrrrr}",
    "\\toprule",
    "Pool & UCB1 & KL-UCB & Bellman-UCB & WSR-UCB \\\\",
    "\\midrule",
    *rows,
    "\\bottomrule",
    "\\end{tabular}",
]))

ratio = [regret[(p, "bellman_ucb")] / regret[(p, "ucb1")] for p in POOLS]
put_group(S, "bellman_over_ucb1", {"low": min(ratio), "high": max(ratio)}, "bellman-ucb incurs")
T_bandit = bandit_rows[0]["measurements"]["setup"]["T"]
bonus = (2 * math.log(T_bandit) + math.log(1 / ALPHA) + math.log(2)) / math.log(T_bandit)
assert max(ratio) < bonus
put(S, "bonus_ratio_leading_order", bonus, "that ratio stays below")
pooled = []
for p in POOLS:
    cov = np.array([x["coverage"] for x in per_algo[(p, "bellman_ucb")]], dtype=float)
    play = np.array([x["play"] for x in per_algo[(p, "bellman_ucb")]], dtype=float)
    pc = np.nansum(np.nan_to_num(cov) * play, axis=0) / np.maximum(play.sum(axis=0), 1)
    pooled.append(float(pc[play.sum(axis=0) > 0].min()))
put(S, "bellman_per_arm_coverage_min", min(pooled), "pulls after the second, is")
put(S, "time_uniform_level", 1 - ALPHA * math.pi**2 / 6, "the time-uniform level is")
mc = pool_meta["digits_ink_cont"]
gaps = max(mc["means"]) - np.asarray(mc["means"])
put_group(S, "digits_continuous_arm_sd", {"low": min(mc["sds"]), "high": max(mc["sds"])},
          "the arms' standard deviations are")
put(S, "digits_continuous_smallest_gap", gaps[gaps > 0].min(), "the smallest gap there is")

# The paired comparison on the 50 trajectories that all four policies ran: the per-trajectory regret of UCB1 minus
# that of WSR-UCB, with a seeded percentile bootstrap (10,000 resamples; the seed words of the original analysis).
reg = {a: {x["j"]: x["final_regret"] for x in per_algo[("digits_ink_cont", a)]} for a in ("ucb1", "wsr_ucb")}
shared = sorted(reg["wsr_ucb"])
diff = np.array([reg["ucb1"][j] - reg["wsr_ucb"][j] for j in shared])
rng = np.random.default_rng(np.random.SeedSequence([60821, 777]))
boot = diff[rng.integers(0, diff.size, size=(10_000, diff.size))].mean(axis=1)
assert len(shared) == 50 and int((diff > 0).sum()) == 49
put(S, "ucb1_minus_wsr_paired_mean", diff.mean(), "four policies wsr-ucb incurs")
put_group(S, "ucb1_minus_wsr_bootstrap_interval",
          {"low": np.quantile(boot, 0.025), "high": np.quantile(boot, 0.975)}, "with bootstrap interval")
print(f"UCB1 - WSR-UCB on the shared trajectories: {diff.mean():.3f} "
      f"[{np.quantile(boot, 0.025):.3f}, {np.quantile(boot, 0.975):.3f}]")

block_value = {}
for p in POOLS:
    mu = np.asarray(pool_meta[p]["means"])
    block_value[p] = 201 * float((mu.max() - mu).sum())
    share = np.mean([abs(x["final_regret"] - block_value[p]) < 1e-9 for x in per_algo[(p, "wsr_ucb")]])
    print(f"{p}: block value {block_value[p]:.2f}, WSR-UCB at it on {share:.2f} of its trajectories")
put_group(S, "wsr_block_value", {"cover_type_binary": block_value["covtype_elev_bin"],
                                 "cover_type_continuous": block_value["covtype_elev_cont"]},
          "it equals that value on all")
put(S, "sampler_max_deviation", max(sampler_dev), "the mean drawn reward of every arm lies within")

# %% [markdown]
# ## The exact per-arm index and the joint ellipsoid
#
# The exact-index cells come from the re-run with the index's scan repaired; UCB1, KL-UCB and UCB-V in those cells
# are the same as in the first run.

# %%
def ex(p: str, T: int) -> dict:
    return exact[(p, T)]["measurements"]


over_kl = {(p, T): ex(p, T)["exact_vs_klucb"]["ratio_of_means"] for p in POOLS for T in (1000, 10000)}
for (p, T), v in over_kl.items():
    st = ex(p, T)["stats"]
    assert abs(v - st["bellman_ucb_exact"]["regret_mean"] / st["kl_ucb"]["regret_mean"]) < 1e-12
rows = []
for p in POOLS:
    cells = [m(over_kl[(p, 1000)], 2), m(over_kl[(p, 10000)], 2),
             m(ex(p, 10000)["exact_vs_ucb1"]["ratio_of_means"], 2)]
    rows.append(f"{POOL_LABEL[p]:<32} & " + " & ".join(cells) + " \\\\")
write_table("exact_index_ratios.tex", "\n".join([
    "\\begin{tabular}{lrrr}",
    "\\toprule",
    "& \\multicolumn{2}{c}{exact index over KL-UCB} & exact index over UCB1 \\\\",
    "\\cmidrule(lr){2-3}",
    "Pool & $T = 1{,}000$ & $T = 10{,}000$ & $T = 10{,}000$ \\\\",
    "\\midrule",
    *rows,
    "\\bottomrule",
    "\\end{tabular}",
]))

others = [over_kl[(p, T)] for p in POOLS if p != "covtype_elev_bin" for T in (1000, 10000)]
put_group(S, "exact_over_klucb", {"other_pools_low": min(others), "other_pools_high": max(others),
                                  "binary_cover_type_t1000": over_kl[("covtype_elev_bin", 1000)],
                                  "binary_cover_type_t10000": over_kl[("covtype_elev_bin", 10000)]},
          ["the exact per-arm index incurs", "on the binary cover-type pool it incurs", "the ratio is"])
over_u1 = [ex(p, T)["exact_vs_ucb1"]["ratio_of_means"] for p in POOLS for T in (1000, 10000)]
put_group(S, "exact_over_ucb1_range", {"low": min(over_u1), "high": max(over_u1)}, "paired seeds. its regret is")
assert all(ex("covtype_elev_bin", T)["exact_vs_klucb"]["diff_ci"][0] > 0 for T in (1000, 10000))
mb = np.sort(np.asarray(exact[("covtype_elev_bin", 1000)]["config"]["pool_meta"]["means"]))
put_group(S, "binary_cover_type_arm_means", {"best": mb[-1], "second": mb[-2]},
          ["whose best arm has mean", "the best arm of that pool has mean", "an arm with sample mean",
           "second-best, stays above", "the same arm stays above"])
cd = ex("digits_ink_cont", 10000)["stats"]
put(S, "ucbv_over_klucb_digits_continuous", cd["ucb_v"]["regret_mean"] / cd["kl_ucb"]["regret_mean"],
    "which also adapts to the variance, incurs")


def volume_ratio(K: int, alpha: float = ALPHA) -> float:
    """Volume of the chi^2_K ellipsoid over the Bonferroni box, for Gaussian arms with the same per-arm scales."""
    r = math.sqrt(stats.chi2.ppf(1 - alpha, K))
    zb = stats.norm.ppf(1 - alpha / (2 * K))
    return math.exp(K / 2 * math.log(math.pi) - special.gammaln(K / 2 + 1) + K * math.log(r) - K * math.log(2 * zb))


configs = [v for p in joint for v in joint[p]["measurements"]["configs"].values()]
for v in configs:
    assert abs(volume_ratio(v["K"]) - v["vol_ratio_chi2_over_box"]) < 1e-12
rows = []
for K in (2, 5, 7, 10):
    dg = joint["digits_ink_cont"]["measurements"]["configs"].get(f"K{K}_n50")
    cv = joint["covtype_elev_cont"]["measurements"]["configs"].get(f"K{K}_n50")
    cells = [coverage_interval(dg["oracle_scale"]["ellipsoid_chi2"], 4) if dg else "--",
             coverage_interval(cv["oracle_scale"]["ellipsoid_chi2"], 4) if cv else "--", m(volume_ratio(K), 3)]
    rows.append(f"${K}$".ljust(5) + "& " + " & ".join(cells) + " \\\\")
write_table("joint_ellipsoid.tex", "\n".join([
    "\\begin{tabular}{lrrr}",
    "\\toprule",
    "& \\multicolumn{2}{c}{oracle coverage at $n = 50$} & ellipsoid volume \\\\",
    "\\cmidrule(lr){2-3}",
    "$K$ & digits ink & cover-type elevation & over box \\\\",
    "\\midrule",
    *rows,
    "\\bottomrule",
    "\\end{tabular}",
]))


def jcov(sel, scale: str, region: str) -> list[float]:
    return [v[scale][region]["coverage"] for v in configs if sel(v)]


o = jcov(lambda v: v["n"] >= 50, "oracle_scale", "ellipsoid_chi2")
put_group(S, "ellipsoid_oracle_coverage", {"low": min(o), "high": max(o)}, "ellipsoid covers the arm-mean vector at")
zs = [abs(v["oracle_scale"]["ellipsoid_chi2"]["coverage"] - (1 - ALPHA))
      / math.sqrt(ALPHA * (1 - ALPHA) / v["oracle_scale"]["ellipsoid_chi2"]["n"]) for v in configs if v["n"] >= 50]
assert max(zs) < 3
put(S, "nominal_level", 1 - ALPHA, "monte carlo standard errors of")
o = jcov(lambda v: v["n"] >= 50, "oracle_scale", "bonferroni_box")
put_group(S, "box_oracle_coverage", {"low": min(o), "high": max(o)}, "the bonferroni box covers")
put_group(S, "volume_ratio", {"k2": volume_ratio(2), "k10": volume_ratio(10)}, "to the box falls from")
o = jcov(lambda v: v["K"] >= 5, "oracle_scale", "ellipsoid_paper_radius")
put_group(S, "per_coordinate_radius_coverage", {"low": min(o), "high": max(o)}, "covers only")
o = jcov(lambda v: v["n"] == 20, "plugin_scale", "ellipsoid_chi2")
put_group(S, "ellipsoid_plugin_coverage_n20", {"low": min(o), "high": max(o)},
          "estimated, the $\\chi^2_k$ ellipsoid covers")
o = jcov(lambda v: v["n"] == 100, "plugin_scale", "ellipsoid_chi2")
put_group(S, "ellipsoid_plugin_coverage_n100", {"low": min(o), "high": max(o)}, "at $n = 100$ it covers")

# %% [markdown]
# ## Fibers under dependence
#
# Coverage of five intervals for the series mean against the mean block length L, for the S&P 500 returns r, their
# absolute values |r| and their squares r^2, at n = 200, 1,000 and 5,000 draws per path. The figure is drawn at the
# width it prints at (6.5 in), so its 8-point labels print at 8 points. Okabe-Ito colours.

# %%
FS = 8
SERIES = (("sp500_r", r"returns $r$"), ("sp500_abs", r"absolute returns $|r|$"), ("sp500_sq", r"squared returns $r^2$"))
NS = (200, 1000, 5000)
LS = (1, 10, 100)
METHODS = (
    ("marginal", "marginal-$\\sigma$ fiber", "#0072B2", "o"),
    ("oracle_lr", "long-run-$\\sigma$ fiber", "#D55E00", "s"),
    ("newey_west", "Newey–West fiber", "#009E73", "^"),
    ("block_bootstrap", "moving-block bootstrap", "#E69F00", "D"),
    ("batch_means", "batch means", "#CC79A7", "v"),
)
cells = {k: v["measurements"] for k, v in dep.items()}

plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "mathtext.fontset": "cm"})
fig, axes = plt.subplots(3, 3, figsize=(6.5, 6.4), sharex=True)
xs = np.log10(LS)
for j, (s, title) in enumerate(SERIES):
    for i, n in enumerate(NS):
        ax = axes[i, j]
        ax.axhline(0.95, color="0.3", lw=0.7, ls=":")
        pred = [cells[(s, n, L)]["predicted_under_normality"]["marginal"] for L in LS]
        ax.plot(xs, pred, ls="--", color="0.55", lw=1.0, zorder=1)
        for k, (key, _label, col, mk) in enumerate(METHODS):
            cov = np.array([cells[(s, n, L)]["coverage"][key]["coverage"] for L in LS])
            lo = np.array([cells[(s, n, L)]["coverage"][key]["wilson95"][0] for L in LS])
            hi = np.array([cells[(s, n, L)]["coverage"][key]["wilson95"][1] for L in LS])
            off = (k - 2) * 0.035
            ax.errorbar(xs + off, cov, yerr=[cov - lo, hi - cov], color=col, marker=mk, ms=3.6, lw=1.0,
                        elinewidth=0.8, capsize=1.5, mfc=col if mk in "osD" else "white", mew=0.9, zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(L) for L in LS])
        ax.set_xlim(-0.25, 2.25)
        if j == 0:
            ax.set_ylim(0.92, 1.003)
            ax.set_ylabel(f"$n = {n:,}$\ncoverage".replace(",", "{,}"))
        else:
            ax.set_ylim(0.3, 1.02)
        if i == 0:
            ax.set_title(title)
        if i == 2:
            ax.set_xlabel("mean block length $L$")
        ax.tick_params(length=2.5, pad=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
handles = [plt.Line2D([], [], color=col, marker=mk, ms=4, lw=1.0, mfc=col if mk in "osD" else "white", mew=0.9)
           for _, _, col, mk in METHODS]
labels = [lab for _, lab, _, _ in METHODS]
handles.append(plt.Line2D([], [], color="0.55", ls="--", lw=1.0))
labels.append("marginal fiber if $\\bar X_n$ were Gaussian")
handles.append(plt.Line2D([], [], color="0.3", ls=":", lw=0.7))
labels.append("level $0.95$")
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0),
           handlelength=2.2, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=0.8, w_pad=0.6)
save_pdf(fig, "real_stream_dependence.pdf")

# %% [markdown]
# The numbers the subsection prints about the dependent series.

# %%
def dm(s: str, n: int, L: int) -> dict:
    return cells[(s, n, L)]


# "agrees with its exact value within 2.3 standard errors everywhere": an upper bound over the 27 cells.
sampler_z_max = max(abs(dm(s, n, L)["sampler_check"]["z"]) for s, _ in SERIES for n in NS for L in LS)
put_group(S, "sampler_variance_abs_z_upper_bound", {"value": ceil_to(sampler_z_max, 1), "extremum": sampler_z_max},
          "agrees with its exact value within")
iid = [dm(s, n, 1)["coverage"][k]["coverage"] for s, _ in SERIES for n in NS for k in ("marginal", "oracle_lr")]
assert all(dm(s, n, 1)["coverage"]["marginal"] == dm(s, n, 1)["coverage"]["oracle_lr"] for s, _ in SERIES for n in NS)
put_group(S, "iid_resampling_coverage", {"low": min(iid), "high": max(iid)}, "fibers coincide and cover")
DEPENDENT = (10, 100)
ABS_SQ = ("sp500_abs", "sp500_sq")
v = [dm("sp500_r", n, L)["truth"]["lr_ratio"] for n in NS for L in DEPENDENT]
put_group(S, "returns_long_run_ratio", {"low": min(v), "high": max(v)}, "returns themselves the long-run variance is")
vr = [dm("sp500_r", n, L)["coverage"]["marginal"]["coverage"] for n in NS for L in DEPENDENT]
va = [dm(s, n, L)["coverage"]["marginal"]["coverage"] for s in ABS_SQ for n in NS for L in DEPENDENT]
put_group(S, "marginal_fiber_dependent", {"returns_low": min(vr), "returns_high": max(vr), "abs_sq_low": min(va),
                                          "abs_sq_high": max(va)}, "there the marginal fiber covers")
below = [(n, L) for n in NS for L in DEPENDENT if dm("sp500_r", n, L)["coverage"]["marginal"]["coverage"] < 0.99]
assert below == [(200, 100)]
# 0.99 is the reference level the sentence compares the marginal fiber's coverage with (a setting).
put_group(S, "returns_value_below_reference", {"reference": 0.99,
                                               "coverage": dm("sp500_r", 200, 100)["coverage"]["marginal"]["coverage"],
                                               "gaussian": dm("sp500_r", 200, 100)["predicted_under_normality"]["marginal"]},
          "its one value below")
v = [dm(s, n, L)["truth"]["lr_ratio"] for s in ABS_SQ for n in NS for L in DEPENDENT]
put_group(S, "abs_sq_long_run_ratio", {"low": min(v), "high": max(v)}, "$r^2$ the long-run variance is")
v = [abs(dm(s, n, L)["coverage"]["marginal"]["coverage"] - dm(s, n, L)["predicted_under_normality"]["marginal"])
     for s in ABS_SQ for n in (1000, 5000) for L in DEPENDENT]
put(S, "abs_sq_marginal_vs_gaussian_max", max(v), "its coverage lies within")
v = [dm(s, n, L)["coverage"]["oracle_lr"]["coverage"] for s in ABS_SQ for n in NS for L in DEPENDENT]
put_group(S, "abs_sq_long_run_fiber", {"low": min(v), "high": max(v)}, "the long-run fiber covers")
v = [dm(s, 1000, L)["coverage"]["oracle_lr"]["coverage"] for s in ABS_SQ for L in DEPENDENT]
put_group(S, "abs_sq_long_run_fiber_n1000", {"low": min(v), "high": max(v)}, "at $n = 1{,}000$ it covers")
v = [dm(s, 1000, L)["predicted_under_normality"]["oracle_lr"] for s in ABS_SQ for L in DEPENDENT]
put_group(S, "abs_sq_gaussian_long_run_n1000", {"low": min(v), "high": max(v)}, "there, against")
gap = {n: dm("sp500_abs", n, 100)["predicted_under_normality"]["oracle_lr"]
       - dm("sp500_abs", n, 100)["coverage"]["oracle_lr"]["coverage"] for n in NS}
assert gap[200] > gap[1000] > gap[5000]
put_group(S, "abs_long_run_gap_L100", {"n200": gap[200], "n5000": gap[5000]}, "it falls from")
put_group(S, "squared_newey_west_over_long_run_median", {f"L{L}": dm("sp500_sq", 200, L)["nw_over_lr_sd"]["median"]
                                                         for L in DEPENDENT}, "the median newey--west estimate is")
put_group(S, "squared_marginal_over_long_run_sd",
          {f"L{L}": math.sqrt(dm("sp500_sq", 200, L)["truth"]["var"] / dm("sp500_sq", 200, L)["truth"]["lr_var"])
           for L in DEPENDENT}, "the marginal standard deviation is")
assert all(dm("sp500_sq", 200, L)["coverage"]["newey_west"]["coverage"]
           < dm("sp500_sq", 200, L)["coverage"]["marginal"]["coverage"] for L in DEPENDENT)
v = [dm(s, n, L)["coverage"]["block_bootstrap"]["coverage"] for s in ABS_SQ for n in NS for L in DEPENDENT]
put_group(S, "abs_sq_block_bootstrap", {"low": min(v), "high": max(v)}, "the moving-block bootstrap covers")
v = [dm(s, n, L)["coverage"]["batch_means"]["coverage"] for s in ABS_SQ for n in NS for L in DEPENDENT]
put_group(S, "abs_sq_batch_means", {"low": min(v), "high": max(v)}, "and batch means")

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
