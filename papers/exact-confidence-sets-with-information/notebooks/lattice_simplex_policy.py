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
# # The lattice thresholds, the simplex, the bandit and the applications on real substrates
#
# This notebook writes the results tables and records the numbers of five parts of the
# paper's evaluation: "Law-freeness of the lattice threshold", "The cost of a law-free
# threshold", "The simplex: the identity in K dimensions", "The budget as samples: search
# and policy value" and "The applications on real substrates". It also draws the paper's
# four-panel figure of the applications on real substrates. It reads only the stored
# results in `../results/lattice_simplex_policy/`; it runs no experiment and needs no GPU.
# It finishes in a few seconds on a CPU.
#
# Figures go to `../figures/lattice_simplex_policy/`, saved without a timestamp, so a rerun
# with the versions pinned in `../requirements.txt` writes the same bytes. Each table goes to
# `../tables/lattice_simplex_policy/` as its `tabular` alone. Every number the paper prints
# in these parts is written to `../results/numbers_lattice_simplex_policy.json` at full
# precision, with the words printed just before it (`at`) and the part of the paper that
# prints it (`_in`), so a value counts only where the paper reports it.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))

import operator_reach as opr  # noqa: E402
from main_figures_style import METHOD_COLOR, METHOD_MARKER  # noqa: E402

TOPIC = "lattice_simplex_policy"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/lattice_simplex_policy/, by its file name."""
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


def put(stem: str, key: str, value, at) -> None:
    """One reported number, scoped to its part of the paper and to the words printed before it."""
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


# Where the text states a bound ("narrower than"), the recorded value is the measured extremum rounded
# toward the bound at the printed precision, with the extremum itself beside it as `extremum`. A range
# that the text says covers a set of values is recorded the same way: the low end rounded down and the
# high end rounded up, with the extremes beside them as `low_extremum` and `high_extremum`.
def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'exceeds' or 'at least'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'within' or 'at most'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def fixed(x: float, nd: int, half_up: bool = False) -> str:
    """``x`` at ``nd`` decimals.

    The paper's tables use two roundings, which differ only on an exact decimal half such
    as a coverage of 0.9185 at three decimals or a mean of 1554.5 pulls: the nearest value
    of the stored binary number (Python's own formatting) and half-up rounding of its
    shortest decimal form. Each table below uses the rounding the paper printed.
    """
    if half_up:
        q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
        return format(q, "f")
    return f"{x:.{nd}f}"


def lattice_cell(key: str) -> tuple[int, float]:
    """(n, m) from a lattice cell's name such as ``n25_m0.05``."""
    n_part, m_part = key.split("_")
    return int(n_part[1:]), float(m_part[1:])


# %% [markdown]
# ## Law-freeness of the lattice threshold
#
# For each sample size and mean, the exact Bernoulli-lattice threshold and the worst law at
# the same mean found by the adversarial sweep over two- and three-atom laws. The table
# prints the threshold, the two tails at it and their ratio to the level.

# %%
EXT = load("extremality_search.json")
ext = EXT["results"]
ext_cells = sorted(ext["cells"].items(), key=lambda kv: lattice_cell(kv[0]))


def atom(a: float) -> str:
    if a == 0.0:
        return "0"
    if a == 1.0:
        return "1"
    return fixed(a, 3)


lines = [
    r"\begin{tabular}{@{}rr rrr r l@{}}",
    r"    \toprule",
    r"    $n$ & $m$ & $c^\ast$ (nats) & Bernoulli tail & worst tail",
    r"      & $/\,\alpha$ & worst law \\",
    r"    \midrule",
]
last_n = None
for key, c in ext_cells:
    n, m = lattice_cell(key)
    if last_n is not None and n != last_n:
        lines.append(r"    \addlinespace[1pt]")
    last_n = n
    law = "$\\{" + ",".join(atom(a) for a in c["worst_law"]["atoms"]) + "\\}$"
    lines.append(
        f"    ${n}$ & ${m:g}$ & ${fixed(c['exact_bernoulli_threshold_nats'], 3)}$"
        f" & ${fixed(c['bernoulli_tail_at_threshold'], 4)}$"
        f" & ${fixed(c['worst_alternative_tail'], 4)}$"
        f" & ${fixed(c['violation_factor_vs_alpha'], 2)}$ & {law} \\\\"
    )
lines += [r"    \bottomrule", r"  \end{tabular}"]
write_table("lattice-threshold-extremality.tex", "\n".join(lines))

S = "lattice-threshold-extremality"
summary = ext["summary"]
assert summary["max_violation_factor"] == max(c["violation_factor_vs_alpha"] for _, c in ext_cells)
assert summary["max_tail"] == max(c["worst_alternative_tail"] for _, c in ext_cells)
put(S, "largest_violation_factor", summary["max_violation_factor"], "as much as a factor of")
put(S, "largest_worst_tail", summary["max_tail"], "excluded with probability")
put(S, "nominal_level", EXT["alpha"], "against a nominal")
smallest = {}
for key, c in ext_cells:
    n, _ = lattice_cell(key)
    smallest[f"n{n}"] = min(smallest.get(f"n{n}", math.inf), c["violation_factor_vs_alpha"])
put_group(S, "smallest_factor_by_sample_size", smallest, "sample size, from")
put(S, "caption_level", EXT["alpha"], "\\alpha =")
violating = [key for key, c in ext_cells if c["violation_factor_vs_alpha"] > 1]
print("settings with a law above the level:", len(violating), "of", len(ext_cells))
print("settings where the sweep found nothing:", [key for key, c in ext_cells if c["violation_factor_vs_alpha"] <= 1])

# %% [markdown]
# ## The cost of a law-free threshold
#
# The expected-shortfall threshold of the lattice law at each sample size and mean, against
# the exact threshold and Markov's. "Available" is Markov's threshold minus the exact one,
# "recovered" is Markov's minus the expected shortfall, and the share is their ratio.

# %%
ES = load("expected_shortfall_threshold.json")
es = ES["results"]
alpha = ES["alpha"]
es_cells = sorted(es["cells"].items(), key=lambda kv: lattice_cell(kv[0]))

lines = [
    r"\begin{tabular}{@{}rr rrr rr r@{}}",
    r"    \toprule",
    r"    $n$ & $m$ & exact & $c_{\mathrm{ES}}$ & Markov",
    r"      & recovered & available & share \\",
    r"    \midrule",
]
last_n = None
for key, c in es_cells:
    n, m = lattice_cell(key)
    if last_n is not None and n != last_n:
        lines.append(r"    \addlinespace[1pt]")
    last_n = n
    cols = [
        c["log_exact_bernoulli_threshold"],
        c["log_expected_shortfall_threshold"],
        c["log_markov_threshold"],
        c["nats_recovered_by_expected_shortfall"],
        c["nats_available"],
        c["fraction_of_gap_recovered"],
    ]
    lines.append(f"    ${n}$ & ${m:g}$ & " + " & ".join(f"${fixed(v, 3)}$" for v in cols) + r" \\")
lines += [r"    \bottomrule", r"  \end{tabular}"]
write_table("expected-shortfall-threshold.tex", "\n".join(lines))

S = "lattice-threshold-cost"
by_n: dict[int, list[dict]] = {}
for key, c in es_cells:
    by_n.setdefault(lattice_cell(key)[0], []).append(c)


def upper_tail_fraction(c: dict) -> float:
    """The fraction of the wealth's unit mean in the lattice's upper alpha-tail.

    The expected shortfall is that fraction divided by alpha, so the nats it recovers are
    minus its logarithm.
    """
    return math.exp(-c["nats_recovered_by_expected_shortfall"])


for n, word in ((25, "from between"), (400, "to between")):
    fr = [upper_tail_fraction(c) for c in by_n[n]]
    put_group(S, f"upper_tail_fraction_n{n}", {"low": min(fr), "high": max(fr)}, word)
cov = [c["coverage_delivered_at_expected_shortfall"] for _, c in es_cells]
put_group(S, "coverage_at_expected_shortfall", {"low": min(cov), "high": max(cov)}, "runs from")
put(S, "nominal_coverage", 1 - alpha, "against a nominal")
put(S, "expected_shortfall_worst_tail", es["validity_worst_tail"], "no law exceeding")
put(S, "validity_level", alpha, "against the nominal")
put(S, "exact_threshold_worst_tail", ext["summary"]["max_tail"], "and against the")
print("validity checks:", len(es["validity_checks"]), "all pass:", es["validity_all_pass"])
share = {n: [c["fraction_of_gap_recovered"] for c in cs] for n, cs in by_n.items()}
put_group(S, "share_recovered_n25", {"low": min(share[25]), "high": max(share[25])}, "the sample size, from")
put(S, "share_recovered_n400_largest", max(share[400]), "to under")
put(S, "caption_level", alpha, "\\alpha =")

# %% [markdown]
# The fixed-sample rematch on eight real columns: the ledger inverted at the
# expected-shortfall threshold in place of Markov's, on the same paths, at
# n in {25, 100, 300}.

# %%
rematch = load("real_column_threshold_rematch.json")["rows"]
assert len(rematch) == 24
# How much narrower the interval is at the expected-shortfall threshold, in percent of its width there.
narrowing = [100 * (r["threshold_rematch"]["ratios"]["markov_over_es_interp"]["ratio"] - 1) for r in rematch]
med = statistics.median(narrowing)
put_group(S, "real_column_narrowing_percent", {"median": med, "largest": max(narrowing)}, "narrows by a median of")
put(S, "real_column_median_narrowing_percent", med, "yields a median")


def narrower(member: str, threshold: str) -> int:
    return sum(r["threshold_rematch"]["ratios"][f"{member}_over_{threshold}_interp"]["ratio"] < 1 for r in rematch)


print("hedged capital narrower: Markov", narrower("hc_fixed", "markov"), "expected shortfall", narrower("hc_fixed", "es"))
print("empirical Bernstein narrower: Markov", narrower("prpl_ci", "markov"), "expected shortfall", narrower("prpl_ci", "es"))
changed = [
    (r["config"]["law"], r["config"]["n"])
    for r in rematch
    if (r["threshold_rematch"]["ratios"]["prpl_ci_over_markov_interp"]["ratio"] < 1)
    != (r["threshold_rematch"]["ratios"]["prpl_ci_over_es_interp"]["ratio"] < 1)
]
print("comparisons that change hands:", changed)
binary = next(r for r in rematch if r["config"]["law"] == "covtype_pool1" and r["config"]["n"] == 100)
band = binary["threshold_rematch"]["ratios"]["prpl_ci_over_markov_interp"]["band95"]
put(S, "band_level", 0.95, "threshold, with a")  # the level of the stored 95 percent band
put_group(S, "binary_column_band", {"low": band[0], "high": band[1]}, "band of")
ledger_cov = [r["threshold_rematch"]["members"][m]["coverage"]["mean"] for r in rematch for m in ("markov", "es")]
put_group(S, "ledger_coverage", {"low": min(ledger_cov), "high": max(ledger_cov)}, "coverage lies between")

# %% [markdown]
# The anytime threshold leaves a smaller deficit than the fixed-sample one: the ratio of the
# nats recovered at the sample size to the nats recovered uniformly over t <= n, over the
# twelve nulls of the exact lattice ledger.

# %%
ledger = load("fixed_sample_and_anytime_deficit.json")["results"]["nat_ledger"]
factor = [c["nats_recovered_fixed_n"] / c["nats_recovered_anytime"] for c in ledger.values()]
put_group(S, "anytime_deficit_factor", {"low": min(factor), "high": max(factor)}, "by a factor of")

# %% [markdown]
# ## The simplex: the identity in K dimensions
#
# The table prints, at the uniform null, the nats recovered by the calibrated threshold at a
# fixed sample size and over the running maximum up to n, and the finite-sample coverage of
# the Wilks set and of the calibrated-threshold set, for all twelve (K, n) pairs of that
# null, by K and then n.

# %%
SX = load("simplex_sets_rerun.json")
sx_alpha = SX["alpha"]
cells = SX["cells"]
cell = {(c["K"], c["n"], c["null"]): c for c in cells}
# Every (K, n) pair of the uniform null, by K and then n.
ROWS = [(K, n) for K in (3, 5, 10, 20) for n in (25, 100, 1000)]
assert sorted((K, n) for K, n, null in cell if null == "uniform") == ROWS

lines = [
    r"\begin{tabular}{@{}rrrrrr@{}}",
    r"    \toprule",
    r"    $K$ & $n$ & recovered, fixed $n$ & recovered, running max to $n$ & Wilks coverage & calibrated coverage \\",
    r"    \midrule",
]
last_K = None
for K, n in ROWS:
    if last_K is not None and K != last_K:
        lines.append(r"    \addlinespace[1pt]")
    last_K = K
    c = cell[(K, n, "uniform")]
    lines.append(
        f"    {K} & {n} & {fixed(c['recovery_calibrated_at_truth_nats'], 1, True)}"
        f" & {fixed(c['recovery_running_max_to_n_nats'], 2, True)}"
        f" & {fixed(c['coverage_at_truth']['wilks'], 3, True)}"
        f" & {fixed(c['coverage_at_truth']['calibrated'], 3, True)} \\\\"
    )
lines += [r"    \bottomrule", r"  \end{tabular}"]
write_table("simplex-recovery.tex", "\n".join(lines))

S = "simplex-exact-sets"
c = cell[(20, 25, "uniform")]
put(S, "regret_uniform_k20_n25", c["rho_mean"], "the measured regret is")
put(S, "leading_term_k20_n25", c["kt_envelope"], "nats against the")
# The regret of a sample confined to one symbol is minus the log of the Krichevsky-Trofimov
# probability of n repeats of one symbol out of K, a closed form in log-Gamma functions.
K, n = 20, 25
one_symbol = -(math.lgamma(n + 0.5) + math.lgamma(K / 2) - math.lgamma(0.5) - math.lgamma(n + K / 2))
put(S, "largest_regret_k20_n25", one_symbol, "confined to one symbol, is")
w = cell[(10, 1000, "uniform")]["proj_width_coord1_mean_all"]
put_group(S, "projection_width_k10_n1000", {"rectangle": w["bonf"], "ball": w["calibrated_const_ball"]},
          "narrower at large $k$ (")
vol = cell[(3, 100, "zipf")]["volume_K3"]["vol_frac"]
put(S, "volume_calibrated_k3_n100", vol["calibrated"], "it occupies")
put(S, "volume_rectangle_k3_n100", vol["bonf"], "against the rectangle's")
put(S, "volume_l1_ball_k3_n100", vol["weissman"], "weissman $l_1$ ball's")
put(S, "volume_types_ball_k3_n100", vol["types"], "method-of-types ball's")
rec = {kn: cell[(*kn, "uniform")]["recovery_calibrated_at_truth_nats"] for kn in ((3, 25), (20, 1000))}
put_group(S, "fixed_n_recovery", {"k3_n25": rec[(3, 25)], "k20_n1000": rec[(20, 1000)]}, "100$, from")
put_group(S, "fixed_n_recovery_caption", {"k3_n25": rec[(3, 25)], "k20_n1000": rec[(20, 1000)]},
          "threshold recovers")
running = [c["recovery_running_max_to_n_nats"] for c in cells]
# "recovers between 0.28 and 1.10 nats in all 36 configurations": a range that covers every configuration.
put_group(S, "running_max_recovery_covering_range",
          {"low": floor_to(min(running), 2), "high": ceil_to(max(running), 2),
           "low_extremum": min(running), "high_extremum": max(running)}, "recovers between")
# The validity margin tracks the fixed-n recovery it forgoes to within the running-maximum
# recovery, since the two differ by exactly that amount.
tracking = max(abs(c["running_max_minus_fixed_nats"] - c["recovery_calibrated_at_truth_nats"]) for c in cells)
put(S, "margin_tracks_recovery_within", tracking, "to within")
ratios = SX["ratios"]
enumerated = [r["calibrated_2d_hull_over_wilks"] for r in ratios if "calibrated_2d_hull_over_wilks" in r]
# "where the projection can be enumerated, it is 0.7 to 3.4 percent wider": a range that covers the six
# enumerated configurations.
wider_low, wider_high = 100 * (min(enumerated) - 1), 100 * (max(enumerated) - 1)
put_group(S, "enumerated_projection_wider_than_wilks_percent_covering_range",
          {"low": floor_to(wider_low, 1), "high": ceil_to(wider_high, 1),
           "low_extremum": wider_low, "high_extremum": wider_high}, "100$), it is")
estimated = [r["calibrated_union_mc_over_wilks"] for r in ratios if "calibrated_2d_hull_over_wilks" not in r]
# "elsewhere ... the estimate lies between 0.81 and 1.02 times the Wilks width": a range that covers the
# thirty configurations without an enumerated projection.
put_group(S, "curve_estimate_over_wilks_covering_range",
          {"low": floor_to(min(estimated), 2), "high": ceil_to(max(estimated), 2),
           "low_extremum": min(estimated), "high_extremum": max(estimated)}, "the estimate lies between")
k3 = [c for c in cells if c["K"] == 3 and c["n"] <= 100]
rel = [c["calibrated_curves_mc"]["mean_width_union"] / c["calibrated_2d_enumerated"]["mean_width_hull"] for c in k3]
# "falls between 3.8 percent below and 0.7 percent above the enumerated projection": a range that covers the
# six configurations where both are available. Its low end, a magnitude below the projection, is rounded
# outward too, so both magnitudes are rounded up.
mc_below, mc_above = 100 * (1 - min(rel)), 100 * (max(rel) - 1)
put_group(S, "monte_carlo_estimate_against_enumerated_percent_covering_range",
          {"below": ceil_to(mc_below, 1), "above": ceil_to(mc_above, 1),
           "below_extremum": mc_below, "above_extremum": mc_above}, "thresholds falls between")
wilks = [c["coverage_at_truth"]["wilks"] for c in cells]
put(S, "wilks_coverage_lowest", min(wilks), "coverage falls to")
MARK = 0.93  # the reference mark the text compares the Wilks coverages against (a level, not a measurement)
put(S, "wilks_coverage_mark", MARK, "it sits below")
print("Wilks coverages below the mark, besides the lowest:", sum(v < MARK for v in wilks) - 1)
calibrated = [c["coverage_at_truth"]["calibrated"] for c in cells]
put_group(S, "calibrated_coverage", {"low": min(calibrated), "high": max(calibrated), "mean": statistics.fmean(calibrated)},
          "the calibrated set holds")
reps = {c["budget"]["reps_cov"] for c in cells}
assert len(reps) == 1
se = math.sqrt(sx_alpha * (1 - sx_alpha) / reps.pop())  # binomial standard error of a coverage at the nominal level
put(S, "coverage_standard_error", se, "monte carlo standard error")
put(S, "coverage_standard_error_caption", se, "coverage se $\\approx")
ville = [c["coverage_at_truth"]["ville"] for c in cells]
# "the Ville member covers at 0.994--1.000 throughout": a range that covers all 36 configurations.
put_group(S, "ville_coverage_covering_range",
          {"low": floor_to(min(ville), 3), "high": ceil_to(max(ville), 3),
           "low_extremum": min(ville), "high_extremum": max(ville)}, "the ville member covers at")
types = [c["coverage_at_truth"]["types"] for c in cells]
assert min(types) == max(types)
put(S, "types_coverage", min(types), "method-of-types member at")
l1 = [c["coverage_at_truth"]["weissman"] for c in cells]
put_group(S, "l1_coverage", {"low": min(l1), "high": max(l1)}, "$l_1$ member at")
put(S, "caption_level", sx_alpha, "\\alpha =")

# %% [markdown]
# ## The budget as samples: search and policy value
#
# Successive elimination with each confidence sequence, and lil'UCB, on four bandit
# configurations, 200 replicates each: the interval widths after 100 pulls of one arm, and
# the mean pulls, with the hedged-capital and empirical Bernstein means over the ledger
# member's beside them.

# %%
BA = load("best_arm_rerun.json")
configs = BA["configs"]
ORDER = ["K5_flat_gap.2", "K5_staircase", "K10_gap.15", "K5_lowmean_gap.15"]


def gap(name: str) -> float:
    """The gap in a configuration's name, such as ``K10_gap.15``."""
    return float("0" + name.split("gap")[1])


head = [
    f"$K{{=}}5$, flat ${gap(ORDER[0]):g}$",
    "$K{=}5$, staircase",
    f"$K{{=}}10$, ${gap(ORDER[2]):g}$",
    "$K{=}5$, low-mean",
]

widths = BA["width_diagnostic"]
lines = [
    r"\begin{tabular}{@{}lrrr@{}}",
    r"\toprule",
    r"mean & ledger & hedged capital & empirical Bernstein \\",
    r"\midrule",
]
for key, wd in widths.items():
    mean = float(key.split("(")[1].split(")")[0])
    lines.append(f"${mean:g}$ & " + " & ".join(f"${fixed(wd[m], 3)}$" for m in ("KT", "hedged", "EB")) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write_table("best-arm-interval-widths.tex", "\n".join(lines))

ROW_NAMES = {
    "SE-KT": "SE, ledger (KT mixture)",
    "SE-hedged": "SE, hedged capital",
    "SE-EB": "SE, empirical Bernstein",
    "lilUCB": "lil'UCB (heuristic)",
}
SE_ROWS = ("SE-KT", "SE-hedged", "SE-EB")
RATIO_ROWS = ("SE-hedged", "SE-EB")  # their mean pulls over the ledger member's, in parentheses
fewest = {c: min(configs[c][m]["mean_pulls"] for m in SE_ROWS) for c in ORDER}
# Each configuration takes two columns: the mean pulls, and the factor over the ledger member's.
lines = [
    r"\begin{tabular}{@{}l" + r"r@{\ }l" * len(ORDER) + r"@{}}",
    r"    \toprule",
    "    & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in head) + r" \\",
    r"    \midrule",
]
for method, name in ROW_NAMES.items():
    cells_out = []
    for c in ORDER:
        v = configs[c][method]["mean_pulls"]
        s = fixed(v, 0, True)
        # Every cell is in text mode, so the bold of the fewest mean pulls among the three
        # successive-elimination rows prints in the bold body font.
        cells_out.append(f"\\textbf{{{s}}}" if method in SE_ROWS and v == fewest[c] else s)
        ratio = configs[c]["pull_ratio_vs_SE-KT"][method]
        assert math.isclose(ratio, v / configs[c]["SE-KT"]["mean_pulls"], rel_tol=1e-12)
        cells_out.append(f"({fixed(ratio, 2)}$\\times$)" if method in RATIO_ROWS else "")
    lines.append(f"    {name} & " + " & ".join(cells_out) + r" \\")
lines += [r"    \bottomrule", r"  \end{tabular}"]
write_table("best-arm-mean-pulls.tex", "\n".join(lines))

S = "search-and-policy-value"
put(S, "level", BA["delta"], "\\delta =")
put(S, "flat_gap", gap(ORDER[0]), "at a flat")
put(S, "ten_arm_gap", gap(ORDER[2]), "10 arms at a")
comparison = [configs[c]["pull_ratio_vs_SE-KT"][m] for c in ORDER for m in ("SE-hedged", "SE-EB")]
put_group(S, "comparison_pull_ratios", {"low": min(comparison), "high": max(comparison)}, "sequences need between")
low_mean = min(float(key.split("(")[1].split(")")[0]) for key in widths)
put(S, "width_diagnostic_low_mean", low_mean, "at a mean of")
lil = [configs[c]["pull_ratio_vs_SE-KT"]["lilUCB"] for c in ORDER[:3]]
put_group(S, "lilucb_pull_ratio_high_mean", {"low": min(lil), "high": max(lil)}, "high-mean configurations (")
# The arm means of the low-mean family, from the harness configuration (not stored in the results).
put(S, "low_mean_best_arm", 0.25, "family (best arm")
put(S, "low_mean_other_arms", 0.10, "rest at")
put(S, "lilucb_pull_ratio_low_mean", configs[ORDER[3]]["pull_ratio_vs_SE-KT"]["lilUCB"], "against lil'ucb's")
put(S, "bernoulli_arm_mean", low_mean, "a bernoulli$(")
put(S, "bernoulli_arm_variance", low_mean * (1 - low_mean), "arm's variance is")
errors = [configs[c][m]["error_rate"] for c in ORDER for m in ROW_NAMES]
put(S, "largest_error_rate", max(errors), "all error rates are")
# The caption's standard errors of the mean pulls, over the stored replicates of every cell of the table;
# the replicate count is printed in the text above the table.
assert {configs[c][m]["n_reps"] for c in ORDER for m in ROW_NAMES} == {BA["reps"]}
put(S, "replicates", BA["reps"], "\\delta = 0.05$ over")
se_pulls = [configs[c][m]["se_pulls"] for c in ORDER for m in ROW_NAMES]
put_group(S, "mean_pulls_standard_error", {"low": min(se_pulls), "high": max(se_pulls)}, "standard errors of the means are")
print("paired replicates of the Jeffreys member:", sum(configs[c]["up_vs_kt_paired"]["n_paired"] for c in ORDER),
      "identical pull counts:", all(configs[c]["up_vs_kt_paired"]["identical_pull_counts_fraction"] == 1.0 for c in ORDER))

# %% [markdown]
# ## The applications on real substrates
#
# Observable-noise calibration along constant-step SGD on the diabetes corpus, the width
# decomposition along the same run's intrinsic time, and best-arm identification on the
# digit-ink and covtype-elevation reward pools.

# %%
SG = load("sgd_calibration_real.json")
lines = [r"\begin{tabular}{@{}rr@{}}", r"\toprule", r"tilt & anytime crossing rate \\", r"\midrule"]
for eta in SG["etas"]:
    lines.append(f"${eta:g}$ & ${fixed(SG['anytime_crossing_rate_per_eta'][str(eta)], 4)}$ \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write_table("real-sgd-crossing-rates.tex", "\n".join(lines))

S = "applications-on-real-trajectories"
put(S, "sgd_step", SG["gamma"], "the step is")
# The step was fixed from the largest squared row norm of the standardized diabetes rows, so that every
# single-sample step is contractive (the step times that norm is below one). The rows are scikit-learn's
# diabetes features at its default scaling; each column is standardized as the run does, (x - mean) / std.
DB = load("diabetes_features.json")
Xd = np.asarray(DB["rows"], dtype=np.float64)
assert Xd.shape == tuple(DB["shape"]) == (442, 10)
assert hashlib.sha256(np.ascontiguousarray(Xd).tobytes()).hexdigest() == DB["sha256_float64_c_order"]
Zd = (Xd - Xd.mean(0)) / Xd.std(0)
largest_norm = float((Zd**2).sum(1).max())
assert SG["gamma"] * largest_norm < 1
put(S, "largest_squared_row_norm", largest_norm, "the largest squared row norm")
horizon = str(SG["T"])
final = SG["mean_E_at_checkpoints"]
for eta, word in (("4.0", "2{,}000$ is"), ("10.0", "at tilt $4$ and")):
    r = final[eta][horizon]
    put_group(S, f"mean_e_final_tilt{float(eta):g}", {"point": r["point"], "low": r["ci95"][0], "high": r["ci95"][1]}, word)
put(S, "mean_e_final_tilt25", final["25.0"][horizon]["point"], "(point")
# The separate short-horizon run: 8,000 replicates of the same SGD on the standardized diabetes rows, with the step
# of the run above, to T = 60 at each of the three tilts (seed 7). Its summary holds the mean, standard deviation and
# standard error of E_60 at each tilt and the run's checks; the per-replicate file holds log E_60 of every replicate.
# The printed spread is twice the standard error of the mean of E_60, and "covers one at all three tilts" reads as
# one lying within that spread of the mean at every tilt.
SH = load("short_horizon_summary.json")
with gzip.open(RES / "short_horizon_log_e_per_replicate.json.gz", "rt", encoding="utf-8") as fh:
    SH_REPS = json.load(fh)
assert SH["mode"] == "full" and (SH["R"], SH["T"], SH["seed"]) == (SH_REPS["R"], SH_REPS["T"], SH_REPS["seed"])
assert all(SH["controls"][c]["ok"] for c in SH["controls"])
short_horizon = {}
for eta in SH["etas"]:
    e_t = np.exp(np.asarray(SH_REPS["log_E_T"][str(eta)], dtype=np.float64))
    assert e_t.size == SH["R"]
    mean_t = float(e_t.mean())
    two_se_t = 2.0 * float(e_t.std(ddof=1)) / math.sqrt(e_t.size)
    assert abs(mean_t - SH["summary"][str(eta)]["mean_E_T"]) < 1e-12
    assert abs(mean_t - 1.0) <= two_se_t  # covers one
    short_horizon[eta] = {"point": mean_t, "two_se": two_se_t}
assert len(short_horizon) == 3
put(S, "short_horizon_replicates", SH["R"], "short-horizon run with")
put_group(S, "short_horizon_mean_e_tilt25", short_horizon[25.0], "covers one at all three tilts (")
put(S, "ville_budget", SG["ville_budget"], "stays below the level $")  # alpha, the reciprocal of the Ville budget
put(S, "clt_band_level", 0.95, "two-sided")  # the band is two-sided at the 0.975 normal quantile
put(S, "clt_band_anytime_exit", SG["clt_band_anytime_miss_rate"], "left anytime by")

WD = load("sgd_width_decomposition_real.json")
v_final = WD["V_at_checkpoints"]["2000"]
put(S, "intrinsic_time_median_final", v_final["median"], "has median")
put(S, "first_step_variance_over_horizon", v_final["t_times_V0"], "against the")
share = WD["surcharge_share_at_checkpoints"]
put_group(S, "surcharge_share_median", {f"t{t}": share[t]["median"] for t in ("100", "1000", "2000")}, "is a median")
widest_iqr = max(100 * (share[t]["q75"] - share[t]["q25"]) for t in share)  # percentage points
# "with every interquartile range narrower than 0.6 percentage points": an upper bound.
put_group(S, "surcharge_share_iqr_upper_bound", {"value": ceil_to(widest_iqr, 1), "extremum": widest_iqr},
          "range narrower than")
put(S, "leading_term_crossing", WD["crossing_rate_leading_only"], "alone is crossed by")
put(S, "width_level", WD["alpha"], "\\alpha =")
put(S, "full_boundary_crossing", WD["crossing_rate_closed_boundary"], "the full boundary by")
put(S, "exact_mixture_crossing", WD["crossing_rate_exact_mixture"], "on this stream, is crossed by")
g_final = next(g for g in WD["closed_vs_exact_mixture_nats_gap"] if g["t"] == 2000)
put_group(S, "log_evidence_gap_final", {"median": g_final["median_abs_nats_gap"], "max": g_final["max_abs_nats_gap"]},
          "sits a median")

RA = load("best_arm_real_streams.json")
tasks = RA["tasks"]
for task, word in (("digits-ink", "best arm class"), ("covtype-elevation", "best arm krummholz at")):
    t = tasks[task]
    props = sorted(t["true_proportions"], reverse=True)
    assert props[0] == t["true_proportions"][t["best_arm"]]
    put_group(S, f"{task.split('-')[0]}_arm_proportions", {"best": props[0], "runner_up": props[1]}, word)
put(S, "real_level", RA["delta"], "\\delta =")
dig = tasks["digits-ink"]["pull_ratio_vs_SE-KT"]
put(S, "digits_hedged_over_mixture", dig["SE-hedged"], "hedged-capital sequence (")
put(S, "digits_eb_over_mixture", dig["SE-EB"], "for empirical bernstein (")
cov_ratio = tasks["covtype-elevation"]["pull_ratio_vs_SE-KT"]
put_group(S, "covtype_comparison_over_mixture", {"hedged": cov_ratio["SE-hedged"], "eb": cov_ratio["SE-EB"]},
          "finishes in $280$ mean pulls")
for task, t in tasks.items():
    print(task, {m: round(r["mean_pulls"], 2) for m, r in t["methods"].items()},
          "errors:", sum(r["errors"] for r in t["methods"].values()))

# %% [markdown]
# The four-panel figure of the applications on real substrates: (a) the anytime calibration
# along the real SGD trajectories, (b) the anytime boundary along their intrinsic time split
# into its leading term and the surcharge, (c) the pulls to the best arm on the two real
# reward pools, over the mixture member's, and (d) the radius ledger of the operator fiber on
# six real noise geometries. The figure is authored at the text width (6.5 in) and placed at
# scale 1, so every string is at least 8 pt on the page.

# %%
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
REF = "#555555"
TEXT_WIDTH_IN = 6.5

plt.rcParams.update(
    {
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
)


def panel_a(ax):
    d = SG
    etas = d["etas"]
    rates = [d["anytime_crossing_rate_per_eta"][str(e)] for e in etas]
    ses = [d["anytime_crossing_se_per_eta"][str(e)] for e in etas]
    rates.append(d["clt_band_anytime_miss_rate"])
    ses.append(d["clt_band_anytime_miss_se"])
    labels = [f"$\\eta={e:g}$" for e in etas] + ["CLT band"]
    colors = [OKABE_ITO["blue"]] * len(etas) + [OKABE_ITO["vermillion"]]
    x = np.arange(len(rates))
    ax.bar(x, rates, 0.62, color=colors, edgecolor="white", zorder=3)
    ax.errorbar(x, rates, yerr=[1.96 * s for s in ses], fmt="none",
                ecolor="#333333", elinewidth=0.9, capsize=2.5, zorder=4)
    ax.axhline(d["alpha"], color=REF, lw=0.9, ls="--", zorder=2)
    ax.text(0.02, d["alpha"] + 0.012, f"level $\\alpha={d['alpha']:g}$",
            fontsize=8, color=REF)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("exact-CGF process at three tilts; pointwise CLT band", fontsize=8)
    ax.set_ylabel("anytime exceedance rate")
    ax.set_ylim(0, 0.52)
    ax.set_title("(a) Real SGD trajectories: anytime calibration", fontsize=9)


def panel_b(ax):
    d = WD
    p = d["sample_path"]
    t = np.asarray(p["t"], float)
    B = np.asarray(p["B"], float)
    L = np.asarray(p["L"], float)
    absM = np.asarray(p["absM"], float)
    ax.fill_between(t, L, B, color=OKABE_ITO["orange"], alpha=0.45, lw=0,
                    label="exact surcharge", zorder=2)
    ax.plot(t, B, color="#000000", lw=1.2, label="anytime boundary", zorder=4)
    ax.plot(t, L, color=OKABE_ITO["blue"], lw=1.0, ls="--",
            label="leading $\\sqrt{2V_t\\log(2/\\alpha)}$", zorder=3)
    ax.plot(t, absM, color="#888888", lw=0.8,
            label="$|M_t|$, one run", zorder=2)
    sh = d["surcharge_share_at_checkpoints"]["2000"]["median"]
    cb = d["crossing_rate_closed_boundary"]
    cl = d["crossing_rate_leading_only"]
    ax.text(0.97, 0.03,
            f"surcharge {100*sh:.0f}% at $t=2000$\n"
            f"crossed: boundary {100*cb:.3g}%, leading {100*cl:.3g}%",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            color="#333333")
    ax.set_xlabel("step $t$")
    ax.set_ylabel("boundary on $M_t$")
    ax.legend(fontsize=8, loc="upper left", framealpha=1.0,
              handlelength=1.4, borderpad=0.25, labelspacing=0.25)
    ax.set_title("(b) Real intrinsic time: width decomposed", fontsize=9)


def panel_c(ax):
    d = RA
    task_names = list(d["tasks"])
    methods = ["SE-hedged", "SE-EB", "lilUCB"]
    disp = {"SE-hedged": "hedged capital", "SE-EB": "empirical Bernstein",
            "lilUCB": "lil'UCB"}
    cols = {"SE-hedged": METHOD_COLOR["hedged"], "SE-EB": OKABE_ITO["purple"],
            "lilUCB": OKABE_ITO["sky"]}
    width = 0.26
    x = np.arange(len(task_names))
    for k, m in enumerate(methods):
        vals, errs = [], []
        for tname in task_names:
            rec_m = d["tasks"][tname]["methods"]
            kt = rec_m["SE-KT"]["mean_pulls"]
            vals.append(rec_m[m]["mean_pulls"] / kt)
            errs.append(1.96 * rec_m[m]["se_pulls"] / kt)
        ax.bar(x + (k - 1) * width, vals, width, color=cols[m],
               edgecolor="white", label=disp[m], zorder=3)
        ax.errorbar(x + (k - 1) * width, vals, yerr=errs, fmt="none",
                    ecolor="#333333", elinewidth=0.9, capsize=2.0, zorder=4)
    ax.axhline(1.0, color="#000000", lw=1.1, zorder=2)
    kt_digits = d["tasks"][task_names[0]]["methods"]["SE-KT"]["mean_pulls"]
    kt_cov = d["tasks"][task_names[1]]["methods"]["SE-KT"]["mean_pulls"]
    # The mixture member's own count is the unit of the axis; it goes under each category.
    ax.set_xticks(x)
    ax.set_xticklabels([f"digits: ink ($K=10$)\nmixture: {kt_digits:,.0f} pulls",
                        f"covtype: elevation ($K=7$)\nmixture: {kt_cov:,.0f} pulls"], fontsize=8)
    ax.set_ylabel("mean pulls / mixture member")
    ax.set_ylim(0, 2.3)
    ax.legend(fontsize=8, loc="upper left", framealpha=1.0,
              borderpad=0.25, labelspacing=0.25)
    ax.set_title("(c) Real reward streams: samples to the best arm", fontsize=9)


def panel_d(ax):
    d = load("operator_fiber_real_geometries.json")
    fiber_cells = [c for c in d["cells"] if c["arm"] == 1
                   and c["config"].get("theta") == "zero"
                   and c["config"].get("n_sub") == 1000]
    # The oracle intrinsic-dimension bound is the closest competitor the caption names, so it is drawn.
    comp = {
        "mtr_oracle": ("oracle intrinsic dim.", OKABE_ITO["blue"], "v"),
        "matrix_bernstein_historical": ("matrix Bernstein", OKABE_ITO["vermillion"], "o"),
        "mtr_empirical": ("empirical intrinsic dim.", OKABE_ITO["purple"], "s"),
        "wang_ramdas_eb": ("operator empirical Bernstein", OKABE_ITO["green"], "^"),
    }
    # Each fiber's worst-direction radius is its reach in operator norm (operator_reach.py), read from the
    # run's batches at the stored tilt; each reading first reproduces the stored rank-one radii.
    per_batch = json.loads(gzip.decompress(
        (ROOT / "results" / "operator_geometry" / "real_spectra_per_batch.json.gz").read_bytes()))
    pb = {c["cell_id"]: c for c in per_batch["cells"]}
    names, marks = [], []
    # Small horizontal offsets by series, so markers at a common dataset do not hide one another.
    dodge = dict(zip(comp, (-0.24, -0.12, 0.0, 0.12)))
    for k, c in enumerate(sorted(fiber_cells, key=lambda c: c["config"]["dataset"])):
        ds = c["config"]["dataset"]
        names.append(ds.replace("_", "\n"))
        rad = c["measurements"]["radius"]
        x = opr.per_batch_reach(pb[f"arm1-{ds}-n{c['config']['n_sub']}-theta_{c['config']['theta']}"])
        assert x["rank_one"]["fiber_exhausted"] == rad["fiber_exhausted"]["point"]
        assert math.isclose(x["rank_one"]["fiber_markov"], rad["fiber_markov"]["point"], rel_tol=1e-12)
        fib = x["reach"]["fiber_markov"]
        for key, (lab, col, mk) in comp.items():
            ax.plot(k + dodge[key], rad[key]["point"] / fib, mk, ms=5, color=col,
                    label=lab if k == 0 else None, zorder=3)
            marks.append(rad[key]["point"] / fib)
        marks.append(x["reach"]["fiber_exhausted"] / fib)
        ax.plot(k + 0.24, x["reach"]["fiber_exhausted"] / fib, METHOD_MARKER["calibrated"], ms=5,
                color=METHOD_COLOR["calibrated"],
                label="calibrated threshold" if k == 0 else None, zorder=4)
    ax.axhline(1.0, color=REF, lw=0.9, ls="--", zorder=2,
               label="Markov-threshold fiber = 1")
    ax.set_yscale("log")
    # The axis spans the marks (0.38 to 12) with a margin; the key goes below the axes (panel_d_key).
    ax.set_ylim(0.25, 20)
    assert all(0.25 < v < 20 for v in marks)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("\n", " ") for n in names], fontsize=8,
                       rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("radius / fiber radius")
    ax.set_title("(d) Real noise geometries: radius ledger", fontsize=9)


def panel_d_key(ax, gap_pt: float = 6.0) -> None:
    """Panel (d)'s key, below its tick labels at the bottom right of the figure.

    Called once the layout is fixed: the axes give up a strip at their bottom as tall as the
    key and a gap, their tick labels move up with them, and the key takes the labels' old place.
    """
    fig = ax.figure
    handles, labels = ax.get_legend_handles_labels()
    # Two columns of three, the competitors in the upper two rows and the two fibers in the
    # lowest; the longest names share the first column, so the key fits the panel's width.
    order = ["empirical intrinsic dim.", "operator empirical Bernstein", "Markov-threshold fiber = 1",
             "oracle intrinsic dim.", "matrix Bernstein", "calibrated threshold"]
    assert sorted(order) == sorted(labels)
    renderer = fig.canvas.get_renderer()
    bottom = ax.xaxis.get_tightbbox(renderer).y0 / fig.bbox.height  # the tick labels' lowest point
    right = ax.get_position().x1
    key = ax.legend([handles[labels.index(s)] for s in order], order, fontsize=8, ncols=2,
                    loc="lower right", bbox_to_anchor=(right, bottom), bbox_transform=fig.transFigure,
                    borderaxespad=0.0, framealpha=1.0, borderpad=0.25, labelspacing=0.2,
                    handlelength=1.0, handletextpad=0.3, columnspacing=0.8)
    strip = key.get_window_extent(renderer).height / fig.bbox.height + gap_pt / 72 / fig.get_figheight()
    p = ax.get_position()
    ax.set_position([p.x0, p.y0 + strip, p.width, p.height - strip])


fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 5.6), layout="constrained")
panel_a(axes[0, 0])
panel_b(axes[0, 1])
panel_c(axes[1, 0])
panel_d(axes[1, 1])
# The constrained layout places the four panels in one pass drawn as the PDF is drawn, and is
# then fixed, so that panel (d)'s key below its axes leaves panels (a) to (c) where they are.
fig.savefig(io.BytesIO(), format="pdf", metadata={"CreationDate": None})
fig.set_layout_engine("none")
panel_d_key(axes[1, 1])
save_pdf(fig, "application-panels.pdf")

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
