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
# # Non-convex fibers and irregular regions on real data, and the geometry spectrum at one budget
#
# This notebook writes the results tables and records the numbers of two parts of the paper's
# evaluation appendix: "Non-convex fibers and irregular regions on real data" and "The geometry
# spectrum on real data at a fixed information budget". It reads only the stored results in
# `../results/real_bimodal_geometry/`; it runs no experiment and needs no GPU. Most of its time
# goes to two bootstraps over the averaged merge budget; it finishes in under a minute on a CPU.
#
# The stored results are:
#
# - `bimodal_geometry_summary.json`: the run's summary (split rates, convexity defects,
#   coverages, the transition-law fits and the averaged-merge regressions);
# - `parent_subsample_fibers.json`: per-subsample fiber summaries of the two parent arms drawn
#   in the paper's non-convex fiber figure;
# - `simulated_transition_grid_cells.json`: the simulated grid of separations, scales and tail
#   indices, recomputed with the same code;
# - `within_block_disconnection.json`: the within-block rerun with 400 fresh draws per
#   configuration;
# - `averaged_merge_samples.json.gz`: every per-sample merge budget of the fitted and
#   equal-weight mixtures;
# - `convex_construction_cells.json`: the separable construction's fibers at alpha = 0.05.
#
# Each table goes to `../tables/real_bimodal_geometry/` as its `tabular` alone. Every number
# the paper prints in these sections is written to
# `../results/numbers_real_bimodal_geometry.json` at full precision, with the words printed
# just before it (`at`) and the part of the paper that prints it (`_in`), so a value counts
# only where the paper reports it. This part of the paper has no computed figure.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import json
import math
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy import stats

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
TOPIC = "real_bimodal_geometry"
RES = ROOT / "results" / TOPIC
TAB = ROOT / "tables" / TOPIC
TAB.mkdir(parents=True, exist_ok=True)

# The two parts of the paper, by their file stems.
RBG = "real-bimodal-geometry"
FGS = "full-geometry-spectrum-fixed-information"


def load(name: str):
    """One stored result file from ../results/real_bimodal_geometry/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_gz(name: str):
    """A gzipped stored result file, by its file name."""
    with gzip.open(RES / name, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def write_table(name: str, tabular: str) -> None:
    """A table's tabular environment alone; the caption and label stay in the paper."""
    body = tabular.strip()
    assert body.startswith("\\begin{tabular") and body.endswith(("\\end{tabular}", "\\end{tabular*}"))
    (TAB / name).write_text(body + "\n", encoding="utf-8")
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


# Where the text states a bound ("met to", "at most"), the recorded value is the measured extremum
# rounded toward the bound at the printed precision, with the extremum itself beside it (`extremum`).
def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'exceeds' or 'at least'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'within' or 'at most'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def num(v, d: int) -> str:
    """A value at d decimals, as the tables print it (a negative zero prints as zero)."""
    s = format(float(v), f".{d}f")
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s


def cell(v, d: int, zero_as_int: bool = False) -> str:
    """A table cell: the value in math mode, "--" when there is none, and "$0$" for an exact
    zero in the tables that print it that way."""
    if v is None:
        return "--"
    if zero_as_int and float(v) == 0.0:
        return "$0$"
    return f"${num(v, d)}$"


def level_tex(a: float) -> str:
    """A level as the table headers print it: 0.05, or 3 \\times 10^{-4} below one in a thousand."""
    if a >= 1e-3:
        return f"{a:g}"
    mant, exp = f"{a:.0e}".split("e")
    return f"{mant} \\times 10^{{{int(exp)}}}"


S = load("bimodal_geometry_summary.json")
SUB = S["substrate"]
L1 = S["split_lr_1d"]["arms"]
L2 = S["split_lr_2d"]["arms"]
FR = S["fieller_ratio"]
SA = S["sign_ambiguity"]
TL = S["transition_law"]
AM = S["averaged_merge"]
SP = S["spectrum_rows_alpha_0p05"]
PF = load("parent_subsample_fibers.json")
print("summary:", S["n_cells"], "cells,", S["n_ok"], "ok,", S["n_failed"], "failed")

# The levels of the run, read from the stored per-level results: four in one dimension and
# five in two dimensions (the extra one is 3e-4).
LEVELS_1D = [float(k.split("=")[1]) for k in L1["parent__cauchy"]["per_alpha"]]
LEVELS_2D = [float(k.split("=")[1]) for k in L2["parent__mvt3"]["per_alpha"]]
assert LEVELS_1D == LEVELS_2D[:4], (LEVELS_1D, LEVELS_2D)
ALPHA = 0.05  # the headline level; it is one of the stored levels
assert ALPHA in LEVELS_2D
for stem in (RBG, FGS):
    put_group(stem, "levels", {f"level_{i}": a for i, a in enumerate(LEVELS_2D)}, at="alpha =")

# %% [markdown]
# ## Substrates
#
# The latitude column of the California-housing data, its two clusters, the subsample sizes,
# and the three whitened real noise clouds.

# %%
put(RBG, "density_minimum_latitude_deg", SUB["kde_valley_threshold_latitude_deg"], at="a density minimum at")
put(RBG, "south_cluster_share", SUB["group_shares"]["south"], at="cluster, which holds")
lat_mean, lat_sd = SUB["latitude_mean_sd"]
put(RBG, "latitude_mean_deg", lat_mean, at="standardized by its mean,")
put(RBG, "latitude_sd_deg", lat_sd, at="by its standard deviation,")
cauchy_1d = PF["latitude_cauchy"]
mvt3_2d = PF["longitude_latitude_mvt3"]
assert abs(cauchy_1d["n_over_N"] - cauchy_1d["n"] / SUB["parent_N"]) < 1e-15
put(RBG, "sampling_fraction_1d", cauchy_1d["n_over_N"], at="without replacement ($n/N =")
put(RBG, "sampling_fraction_2d", mvt3_2d["n_over_N"], at="have $n = 30$ ($n/N =")
heavy = SUB["clouds"]["california_population_houseage"]
put(RBG, "heavy_cloud_whitened_skewness", heavy["whitened_skew"][0], at="with whitened skewness")
put(RBG, "heavy_cloud_whitened_excess_kurtosis", heavy["whitened_excess_kurtosis"][0], at="and excess kurtosis")

# %% [markdown]
# ## Split likelihood ratios in one and two dimensions
#
# The fraction of subsamples whose fiber has two or more components at each level, on the
# parent subsamples and on the fitted mixtures, and the median convexity defect among the
# subsamples that split at alpha = 0.05.

# %%
ROWS_1D = [
    ("Parent", "Cauchy", "parent__cauchy"),
    ("Parent", "Student-$t(2)$", "parent__student_t_2"),
    ("Parent", "Gaussian", "parent__gaussian"),
    ("Parent", "Cauchy, half scale", "parent__cauchy_scale_half"),
    ("Parent", "Cauchy, double scale", "parent__cauchy_scale_double"),
    ("Mixture", "Cauchy", "fitted_mixture__cauchy"),
    ("Mixture", "Student-$t(2)$", "fitted_mixture__student_t_2"),
    ("Mixture", "Gaussian", "fitted_mixture__gaussian"),
]
ROWS_2D = [
    ("Parent", "Student-$t(3)$", "parent__mvt3"),
    ("Parent", "Gaussian", "parent__gaussian"),
    ("Mixture", "Student-$t(3)$", "fitted_mixture__mvt3"),
    ("Mixture", "Gaussian", "fitted_mixture__gaussian"),
]
akey = f"alpha={ALPHA:g}"


def split_row(substrate: str, likelihood: str, arm: dict) -> str:
    pa = arm["per_alpha"]
    cells = []
    for a in LEVELS_2D:
        k = f"alpha={a:g}"
        cells.append(cell(pa[k]["disconnected"]["p"], 3, zero_as_int=True) if k in pa else "--")
    dd = pa[akey]["delta_conv_disconnected"]
    cells.append(cell(dd["median"], 2) if dd else "--")
    return f"{substrate} & {likelihood} & " + " & ".join(cells) + " \\\\"


head = [f"$\\alpha = {level_tex(LEVELS_2D[0])}$"] + [f"${level_tex(a)}$" for a in LEVELS_2D[1:]]
ncol = 2 + len(LEVELS_2D) + 1
lines = [
    "\\begin{tabular}{llrrrrrr}",
    "\\toprule",
    "Substrate & Likelihood & " + " & ".join(head) + " & defect \\\\",
    "\\midrule",
    f"\\multicolumn{{{ncol}}}{{l}}{{Latitude, $n = {cauchy_1d['n']}$}} \\\\",
]
lines += [split_row(s, lk, L1[a]) for s, lk, a in ROWS_1D]
lines += ["\\midrule", f"\\multicolumn{{{ncol}}}{{l}}{{(Longitude, latitude), $n = {mvt3_2d['n']}$}} \\\\"]
lines += [split_row(s, lk, L2[a]) for s, lk, a in ROWS_2D]
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("split_likelihood_ratio_rates.tex", "\n".join(lines))

# The standard error of each printed fraction, sqrt(p(1 - p)/n) over the n subsamples it counts.
# Every row draws 200 subsamples at every level; a fiber that reaches the window is left out of n.
# The text states the number of subsamples beside the table's reference. The caption states the
# largest standard error as a bound ("at most"): the recorded value is that extremum rounded up at
# the printed precision, with the extremum beside it. Two captions of this part print the same words
# before their bound, so each anchor also takes the end of the sentence before.
split_counts = [
    arms[key]["per_alpha"][f"alpha={lv:g}"]
    for arms, rows in ((L1, ROWS_1D), (L2, ROWS_2D))
    for _, _, key in rows
    for lv in LEVELS_2D
    if f"alpha={lv:g}" in arms[key]["per_alpha"]
]
assert all(pa["disconnected"]["n"] + pa["n_truncated"] == 200 for pa in split_counts)
split_se = max(math.sqrt(d["p"] * (1 - d["p"]) / d["n"]) for d in (pa["disconnected"] for pa in split_counts))
print("largest standard error of a split fraction:", split_se)
put_group(RBG, "split_fraction_se_bound", {"value": ceil_to(split_se, 3), "extremum": split_se},
          at="fitted to the two clusters. each fraction has standard error at most")
(n_drawn,) = {pa["disconnected"]["n"] + pa["n_truncated"] for pa in split_counts}
put(RBG, "subsamples_per_row", n_drawn, at="each row of the table has")

# Every traced fiber boundary: the largest budget residual over both dimensions, every arm and
# every level.
fiber_res = max(
    pa["max_abs_budget_residual"]
    for arms in (L1, L2)
    for arm in arms.values()
    for pa in arm["per_alpha"].values()
    if pa.get("max_abs_budget_residual") is not None
)
print("largest fiber-boundary budget residual:", fiber_res)
# "At every traced fiber boundary the budget is met to": an upper bound. Two readings are recorded.
# Over the split-likelihood-ratio fibers above, the bound is the largest residual rounded up at the
# printed precision (one digit at 10^-13). Over those fibers and the Fieller set's endpoints together,
# the largest residual is recorded below, once the Fieller endpoints are read.
put_group(RBG, "fiber_boundary_budget_residual_bound", {"value": ceil_to(fiber_res, 13), "extremum": fiber_res},
          at="traced fiber boundary the budget is met to")

c05 = L1["parent__cauchy"]["per_alpha"][akey]["disconnected"]
t05 = L1["parent__student_t_2"]["per_alpha"][akey]["disconnected"]
put(RBG, "cauchy_parent_split_rate", c05["p"], at="intervals on $43$ of $200$ parent subsamples (")
assert (c05["k"], c05["n"]) == (43, 200)
put(RBG, "clopper_pearson_level", 0.95, at="clopper--pearson")  # the interval's stated level
put_group(RBG, "cauchy_parent_clopper_pearson", {"low": c05["cp95"][0], "high": c05["cp95"][1]},
          at="pearson $95\\%$ interval")
put_group(RBG, "student_t2_parent_split_rate",
          {"rate": t05["p"], "low": t05["cp95"][0], "high": t05["cp95"][1]}, at="fiber splits on $34$ (")
assert (t05["k"], t05["n"]) == (34, 200)
fits = SUB["fits_1d"]
put_group(RBG, "tied_fit_scales",
          {"cauchy": fits["nu_1"]["s"], "student_t2": fits["nu_2"]["s"], "gaussian": fits["nu_inf"]["s"]},
          at="scale of its own tied fit,")
put(RBG, "cauchy_half_scale_split_rate", L1["parent__cauchy_scale_half"]["per_alpha"][akey]["disconnected"]["p"],
    at="raises the rate to")
put(RBG, "cauchy_double_scale_split_rate", L1["parent__cauchy_scale_double"]["per_alpha"][akey]["disconnected"]["p"],
    at="lowers the rate to")
put_group(RBG, "parent_median_defects_1d",
          {"cauchy": L1["parent__cauchy"]["per_alpha"][akey]["delta_conv_disconnected"]["median"],
           "student_t2": L1["parent__student_t_2"]["per_alpha"][akey]["delta_conv_disconnected"]["median"]},
          at="the median convexity defect is")
mc05 = L1["fitted_mixture__cauchy"]["per_alpha"][akey]["disconnected"]
mt05 = L1["fitted_mixture__student_t_2"]["per_alpha"][akey]["disconnected"]
put_group(RBG, "mixture_split_rates_1d", {"cauchy": mc05["p"], "student_t2": mt05["p"]},
          at="the fitted mixtures split at")


def newcombe_difference(k1: int, n1: int, k2: int, n2: int, z: float = 1.959963984540054):
    """Newcombe's hybrid score interval for p1 - p2 from two independent binomial counts."""

    def wilson(k, n):
        p = k / n
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return c - h, c + h

    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, float(d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)), float(d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


_, nc_lo, nc_hi = newcombe_difference(c05["k"], c05["n"], mc05["k"], mc05["n"])
_, nt_lo, nt_hi = newcombe_difference(t05["k"], t05["n"], mt05["k"], mt05["n"])
print("Newcombe 95% for parent minus mixture:", (nc_lo, nc_hi), (nt_lo, nt_hi))
put(RBG, "newcombe_level", 0.95, at="have newcombe")  # the interval's stated level
put_group(RBG, "newcombe_parent_minus_mixture",
          {"cauchy_low": nc_lo, "cauchy_high": nc_hi, "student_t2_low": nt_lo, "student_t2_high": nt_hi},
          at="newcombe $95\\%$ intervals")


def median_defect_replicate(arm: dict, trunc_key: str, upper: bool) -> int:
    """The subsample drawn in the paper's figure: the median convexity defect among the subsamples
    that split at the headline level (the upper of the two middle ones when their number is even)."""
    i_alpha = LEVELS_2D.index(ALPHA)
    split = [
        (r["per_alpha"][i_alpha]["delta_conv"], i)
        for i, r in enumerate(arm["replicates"])
        if r["per_alpha"][i_alpha]["n_components"] >= 2 and not r["per_alpha"][i_alpha][trunc_key]
    ]
    split.sort()
    m = len(split)
    j = m // 2 if (m % 2 == 1 or upper) else m // 2 - 1
    return split[j][1]


rep1 = median_defect_replicate(cauchy_1d, "boundary_truncated", upper=True)
rep2 = median_defect_replicate(mvt3_2d, "touches_window", upper=True)
assert rep1 == cauchy_1d["representative_replicate_alpha_0p05"], rep1
assert rep2 == mvt3_2d["representative_replicate_alpha_0p05"], rep2
barrier_1d = cauchy_1d["replicates"][rep1]["two_well_barrier"]
put(RBG, "drawn_cauchy_subsample_barrier_nats", barrier_1d, at="barrier between them, at")

# Two dimensions.
m01 = L2["parent__mvt3"]["per_alpha"]["alpha=0.01"]["disconnected"]
assert (m01["k"], m01["n"]) == (9, 200)
put_group(RBG, "mvt3_parent_split_rate_alpha_0p01", {"rate": m01["p"], "low": m01["cp95"][0], "high": m01["cp95"][1]},
          at="two components on $9$ of $200$ parent subsamples (")
put(RBG, "gaussian_2d_pixel_defect_median", L2["parent__gaussian"]["per_alpha"][akey]["delta_conv_all"]["median"],
    at="convexity defect, with median")
put(RBG, "mvt3_parent_median_defect", L2["parent__mvt3"]["per_alpha"][akey]["delta_conv_disconnected"]["median"],
    at="the median defect is")
# The tested range of budgets is log(1/alpha) over the five two-dimensional levels.
put_group(RBG, "tested_budget_range_nats",
          {"low": math.log(1 / max(LEVELS_2D)), "high": math.log(1 / min(LEVELS_2D))},
          at="tested range of budgets,")
br = L2["parent__mvt3"]["merge_budget_bracket"]
assert br["n"] == 15
put(RBG, "mvt3_parent_bisected_merge_median_nats", br["median"], at="merge budget has median")
put(RBG, "mvt3_mixture_split_rate_alpha_0p05", L2["fitted_mixture__mvt3"]["per_alpha"][akey]["disconnected"]["p"],
    at="splits more often, at")
put(RBG, "mvt3_mixture_split_rate_alpha_0p01", L2["fitted_mixture__mvt3"]["per_alpha"]["alpha=0.01"]["disconnected"]["p"],
    at="\\alpha = 0.05$ and")
i05 = LEVELS_2D.index(ALPHA)
put(RBG, "drawn_mvt3_subsample_defect", mvt3_2d["replicates"][rep2]["per_alpha"][i05]["delta_conv"],
    at="two middle ones by defect (")
put(RBG, "drawn_mvt3_subsample_merge_nats", mvt3_2d["replicates"][rep2]["merge_budget_bracket"],
    at="two components merge at")

# %% [markdown]
# ## A non-linear functional under real noise: the Fieller ratio set
#
# The split fraction and the coverage of the true ratio on each noise cloud at each
# denominator mean, beside the Gaussian closed form.

# %%
CLOUDS = [
    ("diabetes_bmi_bp", "Diabetes, near-Gaussian"),
    ("california_medinc_houseage", "Income and age, moderate"),
    ("california_population_houseage", "Population and age, heavy"),
    ("gaussian_control", "Gaussian control"),
]
REAL = [c for c, _ in CLOUDS[:3]]
mu_keys = sorted(FR["diabetes_bmi_bp"], key=lambda k: FR["diabetes_bmi_bp"][k]["design"]["mu"][1])
mu2s = [FR["diabetes_bmi_bp"][k]["design"]["mu"][1] for k in mu_keys]
mu1 = FR["diabetes_bmi_bp"][mu_keys[0]]["design"]["mu"][0]
assert all(FR[c][k]["design"]["mu"] == [mu1, m] for c, _ in CLOUDS for k, m in zip(mu_keys, mu2s, strict=True))


def at05(cloud: str, k: str) -> dict:
    return FR[cloud][k]["per_alpha"][akey]


# The Gaussian closed form at the matched mean, sample size and covariance is the same for every
# cloud, since each cloud is whitened to the identity.
gauss = [at05("diabetes_bmi_bp", k)["gaussian"] for k in mu_keys]
for c, _ in CLOUDS:
    for k, g in zip(mu_keys, gauss, strict=True):
        assert at05(c, k)["gaussian"] == g
lines = [
    "\\begin{tabular}{llrrrrr}",
    "\\toprule",
    "Noise & & " + " & ".join([f"$\\mu_2 = {mu2s[0]:g}$"] + [f"${m:g}$" for m in mu2s[1:]]) + " \\\\",
    "\\midrule",
    "Gaussian closed form & split & " + " & ".join(cell(g["p_disconnected"], 3) for g in gauss) + " \\\\",
    " & coverage & " + " & ".join(cell(g["coverage"], 3) for g in gauss) + " \\\\",
    "\\midrule",
]
for c, label in CLOUDS:
    lines.append(f"{label} & split & " + " & ".join(cell(at05(c, k)["disconnected"]["p"], 3) for k in mu_keys) + " \\\\")
    lines.append(" & coverage & " + " & ".join(cell(at05(c, k)["coverage"]["p"], 3) for k in mu_keys) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("fieller_ratio_real_noise.tex", "\n".join(lines))

put(RBG, "fieller_mean_first_coordinate", mu1, at=["and mean $(", "coverage of the true ratio"])
put_group(RBG, "fieller_denominator_means", {"low": min(mu2s), "high": max(mu2s)}, at="with $\\mu_2$ from")
gap = max(abs(at05(c, k)["disconnected_minus_gaussian"]) for c in REAL for k in mu_keys)
put(RBG, "fieller_max_split_gap_to_gaussian", gap, at="the split fraction lies within")
covs = [at05(c, k)["coverage"]["p"] for c in REAL for k in mu_keys]
put_group(RBG, "fieller_coverage_range", {"low": min(covs), "high": max(covs)}, at="the true ratio runs from")
g_cov = gauss[0]["coverage"]
assert all(g["coverage"] == g_cov for g in gauss)
put(RBG, "gaussian_coverage", g_cov, at=["against the gaussian value", "for a coverage near"])
small = [at05("diabetes_bmi_bp", k)["coverage"]["p"] for k in mu_keys[:3]]
put_group(RBG, "diabetes_coverage_smallest_three", {"low": min(small), "high": max(small)},
          at="the three smallest $\\mu_2$, at")
# The Gaussian-noise instrument check reads both closed forms against a tolerance of 2.5 Monte
# Carlo standard errors (the analysis's stated criterion); the largest |z| is printed beside it.
zmax = max(
    max(abs(at05("gaussian_control", k)["disconnected_minus_gaussian"]) / at05("gaussian_control", k)["mc_se_disconnected_at_gaussian"],
        abs(at05("gaussian_control", k)["coverage_minus_gaussian"]) / at05("gaussian_control", k)["mc_se_coverage_at_gaussian"])
    for k in mu_keys
)
print("Gaussian-noise check: largest |difference| in standard errors:", zmax)
assert zmax <= 2.5
put(RBG, "gaussian_noise_check_tolerance_se", 2.5, at="both closed forms within")
fieller_res = max(pa["max_abs_budget_residual"] for c, _ in CLOUDS for k in mu_keys for pa in FR[c][k]["per_alpha"].values())
put(RBG, "fieller_max_endpoint_budget_residual", fieller_res, at="endpoints of the set the budget is met to")
# The second reading of the bound on every traced fiber boundary: the fibers and the Fieller endpoints.
put(RBG, "fiber_and_fieller_endpoint_budget_residual_largest", max(fiber_res, fieller_res),
    at="traced fiber boundary the budget is met to")
mu2_pullback = 0.3  # the denominator mean of the pullback; it is one of the stored means
assert mu2_pullback in mu2s
k03 = mu_keys[mu2s.index(mu2_pullback)]
put(RBG, "pullback_denominator_mean", mu2_pullback, at="at $\\mu_2 =")
pull = [FR[c][k03]["pullback_alpha_0p05"]["delta_conv_2d_disconnected"]["median"] for c in REAL]
put_group(RBG, "pullback_median_defect_range", {"low": min(pull), "high": max(pull)},
          at="with median convexity defect")
se_split = max(at05(c, k)["mc_se_disconnected_at_gaussian"] for c, _ in CLOUDS for k in mu_keys)
se_cov = max(at05(c, k)["mc_se_coverage_at_gaussian"] for c, _ in CLOUDS for k in mu_keys)
print("largest Monte Carlo standard errors (split fraction, coverage):", se_split, se_cov)
# "Is at most ... for a split fraction": an upper bound on the largest standard error, rounded up at
# three decimals.
put_group(RBG, "mc_se_split_fraction_bound", {"value": ceil_to(se_split, 3), "extremum": se_split},
          at="standard error is at most")
# "... and 0.0035 for a coverage": the same upper bound on the largest coverage standard error, rounded up at
# four decimals.
put_group(RBG, "max_mc_se_coverage", {"value": ceil_to(se_cov, 4), "extremum": se_cov}, at="for a split fraction and")

# %% [markdown]
# ## An irregular region under real noise: the sign-ambiguity model
#
# The likelihood-ratio region's shape and level and the coverage of three convex
# certificates on each noise cloud.

# %%
MU_STAR_1 = 1.5  # the first coordinate of the design point mu* = (1.5, 0), a setting of the design


def two_component_fraction(c: str) -> float:
    cov, spr = SA[c]["coverage"], SA[c]["spread"]
    n2 = cov["n_components_grid120"].get("2", 0) + spr["n_components_counts"].get("2", 0)
    n = sum(cov["n_components_grid120"].values()) + sum(spr["n_components_counts"].values())
    return n2 / n


def cov_of(c: str, name: str) -> float:
    return SA[c]["coverage"]["coverage"][name]["min_over_orbit"]


def area_ratio(c: str) -> float:
    return SA[c]["spread"]["ratio_to_likelihood_ratio_region"]["sign_invariant_wald_ellipse"]["median"]


lines = [
    "\\begin{tabular}{lrrrrrr}",
    "\\toprule",
    "Noise & two components & Wilks & Mahalanobis & Wald box & sign-invariant & area ratio \\\\",
    "\\midrule",
]
for c, label in CLOUDS:
    lines.append(
        f"{label} & {cell(two_component_fraction(c), 2)} & {cell(cov_of(c, 'wilks_refined'), 3)} & "
        f"{cell(cov_of(c, 'mahalanobis_ybar_S'), 3)} & {cell(cov_of(c, 'wald_box_fair_tiebreak'), 3)} & "
        f"{cell(cov_of(c, 'sign_invariant_wald_ellipse'), 3)} & {cell(area_ratio(c), 2)} \\\\"
    )
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("sign_ambiguity_real_noise.tex", "\n".join(lines))

put(RBG, "design_point_first_coordinate", MU_STAR_1, at="\\mu^\\ast = (")
put_group(RBG, "wilks_coverage_three_clouds", {c: cov_of(c, "wilks_refined") for c in REAL}, at="$-\\mu^\\ast$, is")
put(RBG, "mahalanobis_coverage_max", max(cov_of(c, "mahalanobis_ybar_S") for c in REAL),
    at="sample mean and covariance covers")
box = [cov_of(c, "wald_box_fair_tiebreak") for c in REAL]
put_group(RBG, "wald_box_coverage_range", {"low": min(box), "high": max(box)}, at="box of wald marginals covers")
sinv = [cov_of(c, "sign_invariant_wald_ellipse") for c in REAL]
put_group(RBG, "sign_invariant_coverage_range", {"low": min(sinv), "high": max(sinv)}, at="wald ellipse covers")
ratios = [area_ratio(c) for c in REAL]
put_group(RBG, "area_ratio_median_range", {"low": min(ratios), "high": max(ratios)}, at="at a median")
put(RBG, "heavy_cloud_median_area_ratio", area_ratio("california_population_houseage"), at="at the median area ratio,")
# The Monte Carlo standard error of a coverage near 1 - alpha on the coverage samples.
n_cov = sum(SA["diabetes_bmi_bp"]["coverage"]["n_components_grid120"].values())
assert all(sum(SA[c]["coverage"]["n_components_grid120"].values()) == n_cov for c, _ in CLOUDS)
put(RBG, "nominal_coverage", 1 - ALPHA, at="error of a coverage near")
put(RBG, "mc_se_coverage_near_nominal", math.sqrt((1 - ALPHA) * ALPHA / n_cov), at="near $0.95$ is")

# %% [markdown]
# ## The topology-transition law on fitted mixtures
#
# The disconnection frequency of every configuration, the monotonicity readings, the
# within-block rerun on 400 fresh draws per configuration, and the merge-budget laws.

# %%
NU_ORDER = ["nu_1", "nu_fit", "nu_5", "nu_inf"]


def block_cells(block: str) -> dict[str, list[dict]]:
    out = {lab: [] for lab in NU_ORDER}
    for c in TL[block]["cells"]:
        out[c["nu_label"]].append(c)
    for lab in out:
        out[lab].sort(key=lambda c: c["factor"])
    return out


fitted, equal = block_cells("1d__fitted_mixture"), block_cells("1d__equal_weight_mixture")
factors = [c["factor"] for c in fitted["nu_1"]]
assert all([c["factor"] for c in blk[lab]] == factors for blk in (fitted, equal) for lab in NU_ORDER)


def nu_tex(c: dict) -> str:
    if c["nu"] is None:
        return "$\\infty$"
    if c["nu_label"] == "nu_fit":
        return f"${num(c['nu'], 2)}$"
    return f"${c['nu']:g}$"


lines = [
    "\\begin{tabular}{llrrrrrrr}",
    "\\toprule",
    "Mixture & $\\nu$ & " + " & ".join(f"${f:g}$" for f in factors) + " \\\\",
    "\\midrule",
]
for name, blk in (("Fitted", fitted), ("Equal weights", equal)):
    if name == "Equal weights":
        lines.append("\\midrule")
    for lab in NU_ORDER:
        cs = blk[lab]
        lines.append(f"{name} & {nu_tex(cs[0])} & " + " & ".join(cell(c["frac_disc_capped"], 3, zero_as_int=True) for c in cs) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("transition_disconnection_frequency.tex", "\n".join(lines))

# The standard error of each printed frequency, sqrt(p(1 - p)/n) over the 40 draws of its
# configuration, which the text states beside the table's reference. The caption states the largest
# as a bound ("at most"): the recorded value is that extremum rounded up at the printed precision,
# with the extremum beside it. Its anchor takes the end of the caption's sentence before, as above.
freq_cells = [c for blk in (fitted, equal) for lab in NU_ORDER for c in blk[lab]]
assert {c["design"]["n_draw"] for c in freq_cells} == {40}
freq_se = max(math.sqrt(c["frac_disc_capped"] * (1 - c["frac_disc_capped"]) / c["design"]["n_draw"]) for c in freq_cells)
print("largest standard error of a disconnection frequency:", freq_se)
put_group(RBG, "transition_frequency_se_bound", {"value": ceil_to(freq_se, 3), "extremum": freq_se},
          at="scale and tail index. each fraction has standard error at most")

put(RBG, "fitted_tail_index", fits["nu_fit"]["nu"], at="tail indices $1$, $")
# The capped statistic's budget grid runs over 60 levels from alpha = 0.5 down to 1e-6 (a setting
# of the transition-law design), so it spans log 2 to log 1e6 nats.
GRID_ALPHA_HIGH, GRID_ALPHA_LOW = 0.5, 1e-6
grid_low, grid_top = math.log(1 / GRID_ALPHA_HIGH), math.log(1 / GRID_ALPHA_LOW)
put_group(RBG, "transition_budget_grid_nats", {"low": grid_low, "high": grid_top}, at="at some budget from")
put(RBG, "transition_budget_grid_top_nats", grid_top,
    at=["the largest budget up to", "statistic stops at", "some budget up to"])
cap_f, cap_e = TL["1d__fitted_mixture"]["law_capped"], TL["1d__equal_weight_mixture"]["law_capped"]
mono = cap_f["monotonicity"]
put_group(RBG, "tail_index_monotonicity", {"spearman": mono["spearman_fracdisc_vs_nu"], "p": mono["p_nu"]},
          at="the tail index (spearman correlation")
put_group(RBG, "pooled_separation_test", {"spearman": mono["spearman_fracdisc_vs_delta"], "p": mono["p_delta"]},
          at="configurations, fails (spearman correlation")
me = cap_e["monotonicity"]
put_group(RBG, "pooled_separation_test_equal_weights", {"spearman": me["spearman_fracdisc_vs_delta"], "p": me["p_delta"]},
          at="fails it as well (")

# The within-block reading on the 400 fresh draws per configuration, recomputed from the stored
# frequencies: the Spearman correlation of frequency with separation in each heavy-tailed block
# and its exact one-sided p-value over the 7! orderings of the seven frequencies (mid-ranks).
WB = load("within_block_disconnection.json")
wfac = WB["config"]["separation_factors"]
assert wfac == factors


def exact_spearman(x, y) -> tuple[float, float]:
    """Spearman's rho (the correlation of the mid-ranks) and its exact one-sided p-value: the
    share of all orderings of y whose rho is at least the observed one."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)

    def rho_of(a) -> float:
        return float(np.corrcoef(rx, a)[0, 1])

    rho = rho_of(ry)
    perms = np.array([rho_of(np.asarray(p)) for p in permutations(ry)])
    return rho, float(np.mean(perms >= rho - 1e-12))


within = {}
for arm in ("fitted_mixture", "equal_weight_mixture"):
    for lab in ("nu_1", "nu_fit", "nu_5"):
        rec = WB["arms"][arm][lab]
        rho, p = exact_spearman(wfac, rec["frequencies"])
        assert abs(rho - rec["spearman_rho"]) < 1e-12 and abs(p - rec["p_one_sided_exact"]) < 1e-12, (arm, lab)
        within[(arm, lab)] = (rho, p)
        print(f"within block {arm:22s} {lab:7s} rho {rho:.4f} exact one-sided p {p:.6f}")
put(RBG, "within_block_min_rank_correlation", min(within[("fitted_mixture", lab)][0] for lab in ("nu_1", "nu_fit", "nu_5")),
    at="rank correlation is at least")
put(RBG, "within_block_max_exact_p", max(within[("fitted_mixture", lab)][1] for lab in ("nu_1", "nu_fit", "nu_5")),
    at="one-sided $p$ of at most")
put(RBG, "within_block_equal_weight_min_rank_correlation",
    min(within[("equal_weight_mixture", lab)][0] for lab in ("nu_1", "nu_fit", "nu_5")),
    at="equal-weight mixture it is")
m2 = TL["2d__fitted_mixture"]["law_capped"]["monotonicity"]
put_group(RBG, "monotonicity_2d", {"separation": m2["spearman_fracdisc_vs_delta"], "tail_index": m2["spearman_fracdisc_vs_nu"]},
          at="falls with the tail index (spearman correlation")
parent_fit = [c for c in TL["1d__parent"]["cells"] if c["nu_label"] == "nu_fit"]
assert len(parent_fit) == 1 and parent_fit[0]["factor"] == 1.0
mix_fit = [c for c in fitted["nu_fit"] if c["factor"] == 1.0][0]
put_group(RBG, "parent_vs_mixture_at_fit", {"parent": parent_fit[0]["frac_disc_capped"], "mixture": mix_fit["frac_disc_capped"]},
          at="the parent disconnects at a rate of")

# The merge-budget laws.
LAW_ROWS = [
    (f"Capped at ${num(grid_top, 1)}$ nats", "law_capped"),
    ("Extended to $40$ nats", "law_extended"),  # the extended grid's end, a setting of the design
    ("Two deepest wells", "law_two_well_saddle"),
]
SUBSTRATES = [
    ("fitted mixture", TL["1d__fitted_mixture"]),
    ("equal weights", TL["1d__equal_weight_mixture"]),
    ("simulated grid", TL["synthetic_grid_reproduction"]),
]
lines = [
    "\\begin{tabular}{llrrrr}",
    "\\toprule",
    "Statistic & Substrate & slope (95\\% interval) & $R^2$ & held-out $R^2$ & Pearson $r$ \\\\",
    "\\midrule",
]
for stat_label, law in LAW_ROWS:
    for i, (sub_label, blk) in enumerate(SUBSTRATES):
        fit, boot = blk[law]["fit"], blk[law]["slope_bootstrap95_over_cells"]
        lines.append(
            f"{stat_label if i == 0 else ''} & {sub_label} & {cell(fit['c'], 2)} ({cell(boot[0], 2)}, {cell(boot[1], 2)}) & "
            f"{cell(fit['r2_full'], 2)} & {cell(fit['r2_heldout'], 2)} & {cell(fit['pearson_r_budget_vs_g'], 2)} \\\\"
        )
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("transition_merge_budget_laws.tex", "\n".join(lines))

fc = TL["1d__fitted_mixture"]["law_capped"]
put(RBG, "capped_slope_fitted", fc["fit"]["c"], at="two components remain, the slope is")
put_group(RBG, "capped_slope_fitted_bootstrap",
          {"low": fc["slope_bootstrap95_over_cells"][0], "high": fc["slope_bootstrap95_over_cells"][1]},
          at="over configurations gives the interval")
put(RBG, "capped_slope_simulated_grid", TL["synthetic_grid_reproduction"]["law_capped"]["fit"]["c"],
    at="the simulated grid gives")

# Censoring of the capped statistic: the draws whose last two-component budget is the grid's top.
n_draw = TL["1d__fitted_mixture"]["cells"][0]["design"]["n_draw"]
assert all(c["design"]["n_draw"] == n_draw for c in TL["1d__fitted_mixture"]["cells"])


def censoring(cells: list[dict]) -> tuple[int, int]:
    disc = [c["frac_disc_capped"] * n_draw for c in cells]
    assert all(abs(x - round(x)) < 1e-9 for x in disc)
    return sum(c["n_censored_capped"] for c in cells), sum(round(x) for x in disc)


# The simulated grid reproduces the transition-law design, which draws the same number of
# samples per configuration; the integer check above confirms it on every configuration.
SG = load("simulated_transition_grid_cells.json")["cells"]
cf_n, cf_d = censoring(TL["1d__fitted_mixture"]["cells"])
cs_n, cs_d = censoring(SG)
assert cs_n == TL["synthetic_grid_reproduction"]["n_censored_capped_draws"]
print(f"censored at the grid's top: fitted mixtures {cf_n} of {cf_d}, simulated grid {cs_n} of {cs_d}")
put(RBG, "censored_share_fitted", cf_n / cf_d, at="it censors")
put(RBG, "censored_share_simulated", cs_n / cs_d, at="draws on the fitted mixtures, against")
tw = TL["1d__fitted_mixture"]["law_two_well_saddle"]
put_group(RBG, "two_well_slope_fitted",
          {"slope": tw["fit"]["c"], "low": tw["slope_bootstrap95_over_cells"][0], "high": tw["slope_bootstrap95_over_cells"][1]},
          at="two deepest wells. it is")
put(RBG, "two_well_slope_simulated", TL["synthetic_grid_reproduction"]["law_two_well_saddle"]["fit"]["c"],
    at=") on the fitted mixtures, against")
dtw = TL["1d__fitted_mixture"]["law_two_well_saddle__minus_synthetic_grid"]
assert abs(dtw["slope_real_anchored"] - tw["fit"]["c"]) < 1e-12
put_group(RBG, "two_well_slope_difference",
          {"difference": dtw["difference"], "low": dtw["difference_bootstrap95"][0], "high": dtw["difference_bootstrap95"][1]},
          at=["the difference,", "has bootstrap interval"])
te = TL["1d__equal_weight_mixture"]["law_two_well_saddle"]
put_group(RBG, "two_well_slope_equal_weights",
          {"slope": te["fit"]["c"], "low": te["slope_bootstrap95_over_cells"][0], "high": te["slope_bootstrap95_over_cells"][1]},
          at="the same parameters the slope is")
put_group(RBG, "slopes_2d", {"capped": TL["2d__fitted_mixture"]["law_capped"]["fit"]["c"],
                             "two_well": TL["2d__fitted_mixture"]["law_two_well_saddle"]["fit"]["c"]},
          at="in two dimensions the slopes,")
put(RBG, "bootstrap_level", 0.95, at="with a bootstrap")  # the intervals' stated level

# %% [markdown]
# ## The averaged merge budget
#
# The coefficient of determination of the merge budget against the valley depth g, for single
# samples and for the per-configuration mean, on two readings of the merge budget: the barrier
# height above the deeper well, and the critical budget (the value of log E_n at the barrier).
# The single-sample value is the mean over sample indices of the fit across configurations.
# Configurations enter when at least 100 of their 500 samples have a two-well curve. The two
# bootstraps resample configurations with the seeds of the published analysis.

# %%
AMS = load_gz("averaged_merge_samples.json.gz")["configs"]


def r2(y: np.ndarray, x: np.ndarray) -> float:
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    return 1 - float(res @ res) / float(((y - y.mean()) ** 2).sum())


def arm_configs(arm: str) -> dict:
    return {(c["nu_label"], c["factor"]): c for c in AMS if c["arm"] == arm}


def usable(cfgs: dict) -> dict:
    return {k: v for k, v in cfgs.items() if v["n_valid"] >= 100 and v["var_hatdelta"] is not None}


def lift(cfgs: dict, keys: list, field: str) -> tuple[float, float, float]:
    g = np.array([cfgs[k]["g"] for k in keys])
    kk = min(len(cfgs[k][field]) for k in keys)
    single = float(np.mean([r2(np.array([cfgs[k][field][j] for k in keys]), g) for j in range(kk)]))
    avg = r2(np.array([np.mean(cfgs[k][field]) for k in keys]), g)
    return single, avg, avg - single


mix, ctl = arm_configs("fitted_mixture"), arm_configs("equal_weight_mixture")
um, uc = usable(mix), usable(ctl)
common = sorted(set(um) & set(uc))
assert len(um) == len(uc) == len(common) == AM["fitted_mixture"]["regressions"]["n_usable"] == 19

# The barrier height (the stored readings; recomputed here as a check).
rm = AM["fitted_mixture"]["regressions"]
rc = AM["equal_weight_mixture"]["regressions"]
rg = AM["synthetic_grid_this_pipeline"]["regressions"]
sm, am_, lm = lift(mix, common, "budgets")
sc, ac, lc = lift(ctl, common, "budgets")
check = {"fitted single": sm - rm["r2_single_sample_mean"], "fitted averaged": am_ - rm["r2_mean_budget_vs_g"],
         "equal single": sc - rc["r2_single_sample_mean"], "equal averaged": ac - rc["r2_mean_budget_vs_g"]}
print("barrier height recomputed minus stored:", check)
assert max(abs(v) for v in check.values()) < 1e-6

# Paired bootstrap over configurations of the difference of the two lifts (barrier height).
rng = np.random.default_rng([60823, 9237, 2])
diffs = []
for _ in range(2000):
    ii = rng.integers(0, len(common), len(common))
    keys = [common[i] for i in ii]
    if np.ptp([mix[k]["g"] for k in keys]) <= 0:
        continue
    diffs.append(lift(mix, keys, "budgets")[2] - lift(ctl, keys, "budgets")[2])
diff_lo, diff_hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
print(f"lift difference {lm - lc:+.4f}; paired bootstrap ({len(diffs)}) 95%: [{diff_lo:+.4f}, {diff_hi:+.4f}]")

# The critical budget (un-anchored): fits, the Jensen term's change, and a bootstrap of the
# averaged fit.
critical = {}
for name, cfgs in (("fitted_mixture", mix), ("equal_weight_mixture", ctl)):
    u = usable(cfgs)
    keys = sorted(u)
    g = np.array([u[k]["g"] for k in keys])
    s_u, a_u, l_u = lift(u, keys, "budgets_unanchored")
    gpp = np.array([u[k]["gpp"] for k in keys])
    var = np.array([np.var(u[k]["half_seps"], ddof=1) for k in keys])
    mean_u = np.array([np.mean(u[k]["budgets_unanchored"]) for k in keys])
    jensen_change = r2(mean_u, g + 0.5 * gpp * var) - a_u
    boots = []
    rng = np.random.default_rng([60823, 9237, 3])
    for _ in range(2000):
        ii = rng.integers(0, len(keys), len(keys))
        if np.ptp(g[ii]) > 0:
            boots.append(r2(mean_u[ii], g[ii]))
    critical[name] = {"single": s_u, "averaged": a_u, "rise": l_u, "jensen_change": jensen_change,
                      "low": float(np.quantile(boots, 0.025)), "high": float(np.quantile(boots, 0.975))}
    print(name, {k: round(v, 5) for k, v in critical[name].items()})


def avg_row(reading: str, substrate: str, single, averaged, low, high, rise, jensen) -> str:
    return (f"{reading} & {substrate} & {cell(single, 2)} & {cell(averaged, 2)} ({cell(low, 2)}, {cell(high, 2)}) & "
            f"{cell(rise, 2)} & {cell(jensen, 4)} \\\\")


lines = [
    "\\begin{tabular}{llrrrr}",
    "\\toprule",
    "Reading & Substrate & single sample & averaged (95\\% interval) & rise & Jensen change \\\\",
    "\\midrule",
]
for i, (label, r) in enumerate((("fitted mixture", rm), ("equal weights", rc), ("simulated grid", rg))):
    b = r["r2_mean_budget_vs_g_bootstrap95"]
    lines.append(avg_row("Barrier height" if i == 0 else "", label, r["r2_single_sample_mean"], r["r2_mean_budget_vs_g"],
                         b[0], b[1], r["lift_single_to_mean"], r["jensen_delta_r2"]))
for i, (label, name) in enumerate((("fitted mixture", "fitted_mixture"), ("equal weights", "equal_weight_mixture"))):
    c = critical[name]
    lines.append(avg_row("Critical budget" if i == 0 else "", label, c["single"], c["averaged"], c["low"], c["high"],
                         c["rise"], c["jensen_change"]))
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("averaged_merge_budget_fits.tex", "\n".join(lines))

put_group(RBG, "barrier_height_fitted", {"single": rm["r2_single_sample_mean"], "averaged": rm["r2_mean_budget_vs_g"]},
          at="against $g$ rises from")
cm, cq = critical["fitted_mixture"], critical["equal_weight_mixture"]
put_group(RBG, "critical_budget_fitted", {"single": cm["single"], "averaged": cm["averaged"]},
          at="the critical budget it rises from")
put_group(RBG, "averaged_bootstrap_upper", {"barrier_height": rm["r2_mean_budget_vs_g_bootstrap95"][1], "critical_budget": cm["high"]},
          at="averaged values reach up to")
put_group(RBG, "barrier_height_equal_weights", {"single": rc["r2_single_sample_mean"], "averaged": rc["r2_mean_budget_vs_g"]},
          at="with probability one half, it rises from")
put_group(RBG, "critical_budget_equal_weights", {"single": cq["single"], "averaged": cq["averaged"]},
          at="the barrier height and from")
put(RBG, "lift_difference_barrier_height", lm - lc, at="the rise on that mixture by")
put_group(RBG, "lift_difference_paired_bootstrap", {"low": diff_lo, "high": diff_hi}, at="paired bootstrap interval")
put(RBG, "jensen_term_median_abs_nats", rm["jensen_term_median_abs"], at="has median size")
put(RBG, "jensen_term_over_residual_sd", rm["jensen_over_residual"], at="that size is")
put(RBG, "jensen_change_r2", rm["jensen_delta_r2"], at="coefficient of determination by")

# %% [markdown]
# ## The geometry spectrum at a fixed information budget
#
# At alpha = 0.05 (a budget of log 20 nats), the fraction of samples whose fiber splits, the
# most common number of components among them, and their median convexity defect: two rows of
# the separable Legendre-dual construction on real feature pairs, and the three non-convex
# mechanisms above.

# %%
CV = load("convex_construction_cells.json")["cells"]
assert all(c["alpha"] == ALPHA and not c["trace_failed"] and c["k_valid"] == c["k_rays"] for c in CV)


def convex_row(kind: str) -> tuple[float, int, float, int]:
    cs = [c for c in CV if c["kind"] == kind]
    split = sum(1 for c in cs if c["n_flip"] > 0) / len(cs)
    # One radial crossing on every ray (no flip) is one star-shaped component.
    n_comp = 1 if all(c["n_flip"] == 0 for c in cs) else 2
    defect = max(abs(c["delta_conv"]) for c in cs)
    return split, n_comp, defect, len(cs)


def zero_or(v: float, d: int) -> str:
    """A convexity defect within float64 rounding of zero prints as 0."""
    return "$0$" if abs(v) < 1e-12 else cell(v, d)


dia = convex_row("diabetes_pair")
cif = convex_row("cifar_x_diabetes")
assert dia[3] == 5 and cif[3] == 1
print("convex rows: largest |defect|", dia[2], cif[2])

cau = SP["mechanism_1_cauchy_split_lr_1d"]
fie = SP["mechanism_2_fieller_ratio"]
mvt = SP["mechanism_3_mvt3_split_lr_2d"]
assert cau["disconnected"] == L1["parent__cauchy"]["per_alpha"][akey]["disconnected"]
assert mvt["disconnected"] == L2["parent__mvt3"]["per_alpha"][akey]["disconnected"]


def mode_count(counts: dict) -> int:
    return int(max(counts.items(), key=lambda kv: (kv[1], -int(kv[0])))[0])


cau_counts = {k: v for k, v in L1["parent__cauchy"]["per_alpha"][akey]["component_counts"].items() if int(k) >= 2}
mvt_counts = {k: v for k, v in L2["parent__mvt3"]["per_alpha"][akey]["component_counts"].items() if int(k) >= 2}
fie_counts: dict[str, int] = {}
for c in REAL:
    for k, v in fie[c]["pullback"]["n_components_disconnected"].items():
        fie_counts[k] = fie_counts.get(k, 0) + v
fie_split = [fie[c]["disconnected"]["p"] for c in REAL]
fie_defect = [fie[c]["pullback"]["delta_conv_2d_disconnected"]["median"] for c in REAL]
assert fie_defect == pull

lines = [
    "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lllrrr@{}}",
    "\\toprule",
    "Regime (mechanism) & Dim & Substrate & split & $n_{\\mathrm{comp}}$ & $\\delta_{\\mathrm{conv}}$ \\\\",
    "\\midrule",
    f"Convex (separable Legendre dual) & $2$ & five diabetes feature pairs & {cell(dia[0], 3, zero_as_int=True)} & ${dia[1]}$ & {zero_or(dia[2], 2)} \\\\",
    f"Convex (separable Legendre dual) & $2$ & CIFAR feature and diabetes target & {cell(cif[0], 3, zero_as_int=True)} & ${cif[1]}$ & {zero_or(cif[2], 2)} \\\\",
    "\\midrule",
    f"Non-convex, disconnected (split-LR, non-log-concave) & $1$ & Cauchy, latitude & {cell(cau['disconnected']['p'], 3)} & "
    f"${mode_count(cau_counts)}$ & {cell(cau['delta_conv_disconnected']['median'], 2)} \\\\",
    f"Non-convex, multi-component (non-linear functional) & $2$ & Fieller pullback, real noise & "
    f"{cell(min(fie_split), 2)}--{cell(max(fie_split), 2)} & ${mode_count(fie_counts)}$ & "
    f"{cell(min(fie_defect), 2)}--{cell(max(fie_defect), 2)} \\\\",
    f"Non-convex, coupled (split-LR, non-log-concave) & $2$ & Student-$t(3)$, longitude and latitude & "
    f"{cell(mvt['disconnected']['p'], 3)} & ${mode_count(mvt_counts)}$ & {cell(mvt['delta_conv_disconnected']['median'], 2)} \\\\",
    "\\bottomrule",
    "\\end{tabular*}",
]
write_table("geometry_spectrum_fixed_budget.tex", "\n".join(lines))

put(FGS, "budget_nats", math.log(1 / ALPHA), at="\\approx")
put(FGS, "pullback_denominator_mean", mu2_pullback, at="pullback at $\\mu_2 =")
nonconvex_defects = [cau["delta_conv_disconnected"]["median"], *fie_defect, mvt["delta_conv_disconnected"]["median"]]
put_group(FGS, "nonconvex_median_defect_range", {"low": min(nonconvex_defects), "high": max(nonconvex_defects)},
          at="over the split samples is")

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
