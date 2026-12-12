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
# # The appendix on experimental detail: the two lead-figure captions and the findings by family
#
# This notebook records the numbers printed in the paper's appendix "Experimental detail": the
# captions of its two lead figures (the coverage landscape, and the likelihood-ratio region under
# real noise beside the two-source combination) and the paragraphs on the principal findings by
# family. Those figures are drawn by the notebooks of the main figures and of the synthetic coverage
# studies; this notebook draws no figure and writes no table.
#
# Almost every number here restates a result of an evaluation section, or a closed form. Each one
# is recomputed from the stored results of the section that reports it, read by explicit path under
# `../results/`, or computed here as a closed form (an exact binomial coverage, a normal coverage, a
# critical-value ratio). It runs no experiment and needs no GPU, and it finishes in a few seconds on
# a CPU.
#
# Every number is written to `../results/numbers_experimental_detail.json` at full precision, with
# the words printed just before it (`at`), so a value counts only where the paper prints it. A range
# is recorded as its two extremes.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy import stats

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))

import coverage_synthetic_binomial as cb  # noqa: E402
import meta_analysis_coincidence_numbers as meta_nums  # noqa: E402
import multidimensional_sanov_slope as sanov  # noqa: E402
import operator_reach as opr  # noqa: E402

TOPIC = "experimental_detail"
RES = ROOT / "results"


def load_json(path: Path):
    """One stored result file, by its explicit path under ../results/."""
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(path: Path) -> list[dict]:
    """Stored per-cell rows (JSON lines, gzipped or not), in the order the run wrote them."""
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            text = fh.read()
    else:
        text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


NUMBERS: dict[str, dict] = {}


def put(group: str, key: str, value, at: str) -> None:
    """One reported number, scoped to the words printed before it (an appendix of the main text: no file scope)."""
    v = float(value)
    assert math.isfinite(v), (group, key, value)
    g = NUMBERS.setdefault(group, {})
    assert key not in g, f"duplicate key {group}.{key}"
    g[key] = {"value": v, "at": at}


def put_group(group: str, key: str, values: dict, at: str) -> None:
    """Several reported numbers under one anchor (a range, a pair, a list)."""
    g = NUMBERS.setdefault(group, {})
    assert key not in g, f"duplicate key {group}.{key}"
    rec: dict = {"at": at}
    for k, v in values.items():
        v = float(v)
        assert math.isfinite(v), (group, key, k, v)
        rec[k] = v
    g[key] = rec


def close(a: float, b: float, what: str, tol: float = 1e-12) -> None:
    if abs(a - b) > tol:
        raise AssertionError(f"check failed: {what}: recomputed {a!r} against stored {b!r}")


# %% [markdown]
# ## The coverage landscape: a proportion at $n = 50$, and Wald over the $(p, n)$ plane
#
# Panels (a) and (b) of the coverage-landscape figure. Coverage of a set for the binomial proportion
# is an exact finite sum over the counts, so every coverage here is an enumeration with no seed. The
# grids are those of the stored run (200 proportions in $[0.005, 0.5]$ at $n = 50$; 90 proportions by
# 22 sample sizes from 8 to 500 for the plane). The grid minima and the plane's under-coverage share
# are recomputed and checked against the stored run's summary, whose minima are over that grid. Each
# minimum coverage is then recorded as the infimum of the exact coverage over $p \in [0.005, 0.5]$,
# including both one-sided limits at every jump. The coverage of a discrete set is piecewise in $p$,
# so that infimum is at most the minimum over the grid.

# %%
LAND = load_json(RES / "coverage_synthetic" / "coverage_landscape_summary.json")
alpha_a = float(LAND["alpha"])
n_a = int(LAND["n_frontier"])
assert LAND["p_grid_panel_a"] == [0.005, 0.5, 200] and alpha_a == cb.ALPHA
ps_a = np.linspace(0.005, 0.5, 200)
cis_a = cb.cis_for_n(n_a, alpha_a)
cov_chernoff = cb.coverage_interval(ps_a, n_a, cis_a[cb.CHERNOFF])
cov_wald = cb.coverage_interval(ps_a, n_a, cis_a["Wald"])
cov_fiber = cb.fiber_coverage(ps_a, n_a, alpha_a)["coverage"]
ns_b = np.unique(np.geomspace(8, 500, 22).round().astype(int)).tolist()
_ps_b, _ns_b, grid_b = cb.wald_coverage_plane(alpha_a, ns_b, ngrid=90)
wald_under_share = float((grid_b < 0).mean())

stored_a = LAND["coverage_panel_a"]
close(float(cov_fiber.min()), stored_a[cb.FIBER]["min"], "fixed-tilt fiber minimum coverage")
close(float(cov_chernoff.min()), stored_a[cb.CHERNOFF]["min"], "Chernoff interval minimum coverage")
close(float(cov_wald.min()), stored_a["Wald"]["min"], "Wald minimum coverage")
close(wald_under_share, LAND["frac_wald_cells_undercover"], "Wald under-coverage share of the plane")
print(f"n = {n_a}: minimum coverage fiber {cov_fiber.min():.6f}, Chernoff {cov_chernoff.min():.6f}, "
      f"Wald {cov_wald.min():.6f}; Wald under-covers on {wald_under_share:.4f} of the plane")

# Each caption minimum is the infimum of the exact coverage over the whole range, from the same sums:
# a discrete set's coverage is piecewise in p, so its infimum can be a one-sided limit at a jump.
lo_a, hi_a = float(ps_a[0]), float(ps_a[-1])
cov_a = {cb.FIBER: cov_fiber, cb.CHERNOFF: cov_chernoff, "Wald": cov_wald,
         "Clopper-Pearson": cb.coverage_interval(ps_a, n_a, cis_a["Clopper-Pearson"])}
covered = {m: cb.interval_covered(cis_a[m]) for m in cov_a if m in cb.INTERVALS}
covered[cb.FIBER] = cb.fiber_covered(n_a, alpha_a)
jumps = {m: cb.interval_jumps(cis_a[m]) for m in cov_a if m in cb.INTERVALS}
jumps[cb.FIBER] = cb.fiber_jumps(n_a, alpha_a, lo_a, hi_a)
finer = cb.fiber_jumps(n_a, alpha_a, lo_a, hi_a, ngrid=200001)
assert finer.size == jumps[cb.FIBER].size and np.abs(finer - jumps[cb.FIBER]).max() < 1e-12
SIDE = {"at": "at p =", "below": "as p rises to", "above": "as p falls to"}
STEP = {"at": 0.0, "below": -1e-9, "above": 1e-9}
inf_cov = {}
for m in cov_a:
    # On the 200 proportions of the stored run alone the same sums give the curve checked above.
    on_grid = cb.coverage_at(ps_a, n_a, covered[m])
    assert (on_grid == cov_a[m]).all(), m
    low, at_p, side = cb.coverage_infimum(n_a, covered[m], jumps[m], lo_a, hi_a)
    near = cb.coverage_at(np.array([at_p + STEP[side]]), n_a, covered[m])[0]
    assert low <= on_grid.min() and -1e-12 <= near - low < 1e-6, (m, low, near)
    inf_cov[m] = low
    print(f"{m}: infimum {low:.10f} {SIDE[side]} {at_p:.10f}; "
          f"minimum over the stored run's grid {on_grid.min():.10f}")
# Clopper-Pearson covers at least 1 - alpha at every p: a known answer for the computation.
assert inf_cov["Clopper-Pearson"] >= 1 - alpha_a

G = "coverage-landscape-caption"
put(G, "nominal_level", 1.0 - alpha_a, "stays above the nominal")
put(G, "fiber_min_coverage_n50", inf_cov[cb.FIBER], "level everywhere (minimum")
put(G, "chernoff_min_coverage_n50", inf_cov[cb.CHERNOFF], "relative-entropy) interval, a supremum over tilts, reaches down to")
put(G, "wald_min_coverage_n50", inf_cov["Wald"], "while wald collapses near the boundary (to")
put(G, "wald_undercoverage_share_of_plane", wald_under_share, "red marks under-coverage, which fills")

# %% [markdown]
# ## The coverage landscape: a Gaussian mean against priors centered at 0
#
# Panel (c). The stored run is the empirical coverage of Wald, the Bellman fiber and the Bayesian
# credible interval under four prior scales, at 31 true means in $[-3, 3]$, with $n = 100$, $\sigma = 1$
# known, $\alpha = 0.05$ and 2,000 replicates per mean. The coverages the caption calls exact are closed
# forms: Wald's is $2\Phi(z_{\alpha/2}) - 1$; the Bellman fiber's is $1 - 2\Phi(-z_\ast)$ with
# $z_\ast = \operatorname{arccosh}(\alpha^{-2}) / \sqrt{2\log(1/\alpha)}$; the credible interval's at a true
# mean $\theta$ follows from its posterior mean $s\bar x$, $s = (n/\sigma^2)/(n/\sigma^2 + 1/\tau^2)$.

# %%
CAL = load_json(RES / "main_figures" / "gaussian_mean_coverage_across_theta.json")
theta = np.asarray(CAL["theta"], dtype=float)
n_c, n_sims, alpha_c = int(CAL["n"]), int(CAL["n_sims"]), float(CAL["alpha"])
taus = [float(t) for t in CAL["bayes_tau_list"]]
assert theta[0] == -3.0 and theta[-1] == 3.0 and theta[len(theta) // 2] == 0.0 and len(theta) == 31
assert taus == [0.1, 0.3, 1.0, 10.0]
SIGMA_C = 1.0  # the known scale of the stored sweep (a setting of the run)
i0 = len(theta) // 2


def z_half(alpha: float) -> float:
    return float(stats.norm.ppf(1.0 - alpha / 2.0))


def z_star(alpha: float) -> float:
    """The symmetric fiber's quantile, arccosh(alpha^-2) / sqrt(2 log(1/alpha))."""
    return math.acosh(alpha**-2) / math.sqrt(2.0 * math.log(1.0 / alpha))


def bayes_exact_coverage(theta0: float, n: int, sigma: float, tau: float, alpha: float) -> float:
    """Exact frequentist coverage of the N(0, tau^2)-prior credible interval at the true mean theta0."""
    data_prec = n / sigma**2
    post_prec = data_prec + 1.0 / tau**2
    s = data_prec / post_prec
    half = z_half(alpha) / math.sqrt(post_prec)
    bias = (s - 1.0) * theta0
    sd = s * sigma / math.sqrt(n)
    return float(stats.norm.cdf((half - bias) / sd) - stats.norm.cdf((-half - bias) / sd))


wald_exact = 2.0 * float(stats.norm.cdf(z_half(alpha_c))) - 1.0
bellman_exact = 1.0 - 2.0 * float(stats.norm.cdf(-z_star(alpha_c)))
wald_mc = np.asarray(CAL["wald_coverage"], dtype=float)
bell_mc = np.asarray(CAL["bellman_coverage"], dtype=float)
tau03 = np.asarray(CAL["bayes_tau0p3_coverage"], dtype=float)
tau01 = np.asarray(CAL["bayes_tau0p1_coverage"], dtype=float)
tau1 = np.asarray(CAL["bayes_tau1_coverage"], dtype=float)
tau1_exact_0 = bayes_exact_coverage(0.0, n_c, SIGMA_C, 1.0, alpha_c)
tau1_exact_3 = bayes_exact_coverage(3.0, n_c, SIGMA_C, 1.0, alpha_c)


# Instrument check: the measured coverages sit within four Monte Carlo standard errors of the closed forms.
def within_mc(measured: float, exact: float, what: str) -> None:
    se = math.sqrt(exact * (1.0 - exact) / n_sims)
    if abs(measured - exact) > 4.0 * se:
        raise AssertionError(f"{what}: measured {measured} against exact {exact} (se {se})")


within_mc(float(wald_mc.mean()), wald_exact, "Wald, mean over the grid")
within_mc(float(bell_mc.mean()), bellman_exact, "Bellman, mean over the grid")
within_mc(float(tau1[i0]), tau1_exact_0, "tau = 1 at the prior mean")
within_mc(float(min(tau1[0], tau1[-1])), tau1_exact_3, "tau = 1 at |theta| = 3")

# Where the strongly informative prior's coverage collapses: the smallest |theta| on the grid from which
# every stored coverage prints as zero at the caption's two decimals.
abs_t = np.abs(theta)
prints_zero = np.round(tau01, 2) == 0.0
collapse_from = min(float(t) for t in np.unique(abs_t) if prints_zero[abs_t >= t - 1e-12].all())
# Instrument check: the exact coverage of that interval is far below one in a hundred from there on.
assert bayes_exact_coverage(collapse_from, n_c, SIGMA_C, 0.1, alpha_c) < 0.005
assert bayes_exact_coverage(collapse_from - 0.2, n_c, SIGMA_C, 0.1, alpha_c) > 0.005
print(f"Wald exact {wald_exact:.6f}, Bellman exact {bellman_exact:.6f}; spreads {wald_mc.max() - wald_mc.min():.4f}, "
      f"{bell_mc.max() - bell_mc.min():.4f}; tau = 0.3 {tau03[i0]} to {min(tau03[0], tau03[-1])}; "
      f"tau = 0.1 zero from |theta| = {collapse_from}; tau = 1 exact {tau1_exact_0:.6f} to {tau1_exact_3:.6f}")

put(G, "gaussian_mean_level", alpha_c, "varies in $[-3, 3]$ at $n = 100$, $\\alpha =")
put(G, "wald_exact_coverage", wald_exact, "is independent of $\\theta$ by construction, at")
put(G, "bellman_exact_coverage", bellman_exact, "by construction, at $0.95$ and")
put(G, "wald_spread_over_theta", wald_mc.max() - wald_mc.min(), "$; the plotted spreads,")
put(G, "bellman_spread_over_theta", bell_mc.max() - bell_mc.min(), "the plotted spreads, $0.022$ and")
put(G, "moderate_prior_scale", taus[1], "a moderately informative prior ($\\tau =")
put(G, "moderate_prior_coverage_at_prior_mean", tau03[i0], "falls away as the truth moves off the prior mean (")
put(G, "moderate_prior_coverage_at_edge", min(tau03[0], tau03[-1]), "0.96$ at $\\theta = 0$ down to")
put(G, "strong_prior_scale", taus[0], "a strongly informative prior ($\\tau =")
put(G, "strong_prior_collapse_abs_theta", collapse_from, "collapsing to zero once $|\\theta| \\gtrsim")
put(G, "weak_prior_exact_coverage_at_prior_mean", tau1_exact_0, "prior mean. its exact coverage falls from")
put(G, "weak_prior_exact_coverage_at_edge", tau1_exact_3, "exact coverage falls from $0.951$ at $\\theta = 0$ to")

# %% [markdown]
# ## The likelihood-ratio region under real noise against the convex certificates
#
# The top row of the figure on richer structure. $Y_i = s_i\mu^\ast + \varepsilon_i$ with
# $\mu^\ast = (1.5, 0)$, $n = 60$ and $\alpha = 0.05$, with $\varepsilon_i$ drawn with replacement from
# each of three whitened real noise clouds. A coverage is the smaller of the coverages at $\mu^\ast$ and
# $-\mu^\ast$, over 1,200 datasets. The certificates of panel (a) are those of the drawn cloud (block
# population and dwelling age in the California-housing data), whose stored run is the one the figure
# draws; it is checked against the same cloud's row of the three-cloud summary.

# %%
BG = load_json(RES / "real_bimodal_geometry" / "bimodal_geometry_summary.json")
SA = BG["sign_ambiguity"]
CLOUDS3 = ("diabetes_bmi_bp", "california_medinc_houseage", "california_population_houseage")
DRAWN = "california_population_houseage"


def cov_of(c: str, name: str) -> float:
    return float(SA[c]["coverage"]["coverage"][name]["min_over_orbit"])


wilks3 = [cov_of(c, "wilks_refined") for c in CLOUDS3]
SG = load_json(RES / "main_figures" / "sign_ambiguity_shape_datasets.json")
sg_cov = {k: float(v["min_over_orbit"]) for k, v in SG["coverage"].items()}
area_ratio = float(np.median([d["ratios"]["sign_invariant_wald_ellipse"] for d in SG["shape_datasets"]]))
for name in ("wilks_refined", "mahalanobis_ybar_S", "wald_box_fair_tiebreak", "sign_invariant_wald_ellipse"):
    close(sg_cov[name], cov_of(DRAWN, name), f"the drawn cloud's {name} coverage in the two stored runs")
close(area_ratio, SA[DRAWN]["spread"]["ratio_to_likelihood_ratio_region"]["sign_invariant_wald_ellipse"]["median"],
      "the drawn cloud's median area ratio in the two stored runs")
print("Wilks coverage on the three clouds:", dict(zip(CLOUDS3, wilks3, strict=True)))
print("drawn cloud:", {k: sg_cov[k] for k in ("mahalanobis_ybar_S", "wald_box_fair_tiebreak",
                                               "sign_invariant_wald_ellipse")}, "median area ratio", area_ratio)

G = "budget-structure-caption"
put_group(G, "likelihood_ratio_region_coverage_three_clouds", {"low": min(wilks3), "high": max(wilks3)},
          "over three real noise clouds the region covers")
put(G, "mahalanobis_ellipse_coverage", sg_cov["mahalanobis_ybar_S"],
    "model: the mahalanobis ellipse from the sample mean and covariance covers")
put(G, "bonferroni_box_coverage", sg_cov["wald_box_fair_tiebreak"],
    "covers $0.00$ and the bonferroni box of wald marginals")
put(G, "sign_invariant_ellipse_coverage", sg_cov["sign_invariant_wald_ellipse"],
    "$0.475$, while the sign-invariant wald ellipse covers")
put(G, "sign_invariant_ellipse_area_ratio_median", area_ratio, "the sign-invariant wald ellipse covers $0.99$ at")

# %% [markdown]
# ## Principal findings by family
#
# ### Calibration and width against baselines
#
# Five real columns treated as finite populations, every method's level tuned so that its realized
# coverage is $1 - \alpha$. A width ratio is formed where the fiber with the population scale tunes and
# the compared method tunes (or is an untuned reference), as the run summarized them.

# %%
MC = load_json(RES / "coverage_synthetic" / "matched_coverage_widths.json")
FIB_KNOWN = "fiber, known scale"


def ratio_values(refm: str, m: str) -> list[float]:
    v = []
    for r in MC["records"]:
        rv = r.get(f"{refm}__mean_width", float("nan"))
        if r.get(f"{refm}__status") != "tuned" or not np.isfinite(rv):
            continue
        w = r.get(f"{m}__mean_width", float("nan"))
        st = r.get(f"{m}__status", "untuned_reference")
        if np.isfinite(w) and st in ("tuned", "untuned_reference"):
            v.append(w / rv)
    return v


wald_t = ratio_values(FIB_KNOWN, "Wald-t")
boot = ratio_values(FIB_KNOWN, "bootstrap-pct")
assert len(wald_t) == 7 and len(boot) == 7 and min(wald_t) > 1 and min(boot) > 1
close(float(np.median(wald_t)), MC["width_ratio_vs_known_scale_fiber"]["Wald-t"]["median"], "Wald-t median ratio")
close(float(np.median(boot)), MC["width_ratio_vs_known_scale_fiber"]["bootstrap-pct"]["median"],
      "bootstrap median ratio")
print("median width ratio to the fiber with the population scale: Wald-t", np.median(wald_t),
      "bootstrap", np.median(boot))

G = "findings-calibration-and-width"
put(G, "tuned_realized_coverage", 1.0 - float(MC["alpha"]), "each method is tuned to a realized coverage of")
put(G, "wald_t_over_fiber_median", np.median(wald_t), "it is narrower than the wald-$t$ interval (median factor")
put(G, "bootstrap_over_fiber_median", np.median(boot), "interval (median factor $1.052$) and the bootstrap (median")

# %% [markdown]
# ### The nested thresholds on a generalized linear null
#
# The 24 main configurations on the two real designs. For each, the stored run holds the Lipschitz
# bound tabulated for the published threshold over the constant measured on the design, and the nats of
# that threshold charged to the tabulated bound.

# %%
glm = load_rows(RES / "pac_bayes_glm_pool" / "glm_ladder_per_cell.jsonl")
glm_main = [r for r in glm if r["config"]["kind"] == "main" and r["exit_status"] == "ok"]
assert len(glm_main) == 24
lip = [r["measurements"]["lipschitz"] for r in glm_main]
tab_over_meas = [float(x["table1_over_measured"]) for x in lip]
nats_charged = [float(x["nats_charged_to_the_bound"]) for x in lip]
print("tabulated over measured Lipschitz constant:", min(tab_over_meas), "to", max(tab_over_meas),
      "; nats charged:", min(nats_charged), "to", max(nats_charged))

G = "findings-glm-thresholds"
put_group(G, "tabulated_over_measured_lipschitz", {"low": min(tab_over_meas), "high": max(tab_over_meas)},
          "exceeds the measured constant by a factor of")
put_group(G, "nats_charged_to_tabulated_bound", {"low": min(nats_charged), "high": max(nats_charged)},
          "to $626$. it accounts for")

# %% [markdown]
# ### Dimension and geometry
#
# The calibrated ellipsoid on MNIST pixels at $n = 100$, with the exact covariance of the cloud: its
# shortfall from nominal coverage at the two levels printed, over the four dimensions measured. Then the
# simplex: the nats recovered by the calibrated threshold at the true parameter, over the 36 measured
# configurations (three nulls, twelve pairs of alphabet size and horizon).

# %%
cloud_rows = load_rows(RES / "multidimensional_sanov" / "multivariate_clouds_and_pairs_cells.jsonl.gz")
mnist = {r["config"]["d"]: r for r in cloud_rows
         if r["config"]["kind"] == "ellipsoid" and r["config"]["cloud"] == "mnist" and r["config"]["n"] == 100}
MNIST_LEVELS = ("0.1", "0.05")  # the two levels the text prints, as the rows key them


def ellipsoid_coverage(r: dict, a: str) -> float:
    e = r["measurements"]["arms"]["real_wr"]["oracle"][a]["ell_chi2"]
    return 1.0 - e["misses"] / e["R"]


assert sorted(mnist) == [100, 200, 500, 653]
short = {(d, a): (1.0 - float(a)) - ellipsoid_coverage(r, a) for d, r in mnist.items() for a in MNIST_LEVELS}
assert min(short.values()) > 0
print("MNIST shortfall:", {k: round(v, 4) for k, v in short.items()})

SX = load_json(RES / "lattice_simplex_policy" / "simplex_sets_rerun.json")
recovered = [float(c["recovery_calibrated_at_truth_nats"]) for c in SX["cells"]]
assert len(recovered) == 36
print("simplex recovery at a fixed horizon:", min(recovered), "to", max(recovered), "nats")

G = "findings-dimension-and-geometry"
put_group(G, "mnist_ellipsoid_shortfall", {"low": min(short.values()), "high": max(short.values())},
          "it falls short of its nominal coverage by")
put_group(G, "mnist_levels", {f"alpha_{a}": float(a) for a in MNIST_LEVELS}, "by $0.08$ to $0.15$ at $\\alpha =")
put_group(G, "simplex_fixed_n_recovery_nats", {"low": min(recovered), "high": max(recovered)},
          "realized regret. the calibrated-threshold member recovers")

# %% [markdown]
# ### Combination across sources
#
# The eight canonical meta-analyses. The summaries (the width contrast over the six with a non-empty
# Bonferroni intersection, its rank correlation with $I^2$, the mean width ratio to DerSimonian--Laird by
# heterogeneity tier, and the Markov-threshold factor $z_\ast/z_{\alpha/2}$, checked against every
# meta-analysis's stored ratio to the fixed-effect width) are recomputed from the eight stored rows.

# %%
META = load_json(RES / "meta_analysis_coincidence" / "canonical_meta_analyses.json")
meta_summary = meta_nums.meta_summary(META["meta_analyses"], float(META["alpha"]))
rw = meta_summary["R_W"]
tiers = meta_summary["tiers"]
print("width contrast", rw["min"], "to", rw["max"], "; rank correlation with I^2",
      meta_summary["correlations"]["I2"]["spearman"], "; tiers",
      {t: tiers[t]["mci_over_dl"] for t in ("low", "moderate", "high")}, "; factor", meta_summary["factor"])

G = "findings-combination"
put_group(G, "width_contrast_extremes", {"low": rw["min"], "high": rw["max"]},
          "bonferroni-combined and combined intervals runs from")
put(G, "width_contrast_i2_rank_correlation", meta_summary["correlations"]["I2"]["spearman"],
    "to $0.23$ and falls with $i^2$ (rank correlation")
put_group(G, "combined_over_dersimonian_laird_by_tier",
          {"low": tiers["low"]["mci_over_dl"], "moderate": tiers["moderate"]["mci_over_dl"],
           "high": tiers["high"]["mci_over_dl"]},
          "tier the combined interval is on average")
put(G, "markov_threshold_factor_over_fixed_effect", meta_summary["factor"], "its markov-threshold radius makes it")

# %% [markdown]
# ### Operator sets and the dimensional term
#
# The 36 panel configurations on six real noise geometries: the median ratio of each of the four
# Bernstein-type and intrinsic-dimension competitors' radius to the radius of the Markov-threshold fiber.

# %%
SPECTRA = load_json(RES / "operator_geometry" / "real_spectra_results.json.gz")
PANEL = [c for c in SPECTRA["cells"] if c["arm"] == 1 and "volume" not in c["cell_id"]]
assert len(PANEL) == 36
COMPETITORS = ("wang_ramdas_eb", "mtr_empirical", "matrix_bernstein_historical", "mtr_oracle")
# The fiber's worst-direction radius is its reach in operator norm (operator_reach.py), read at the stored
# tilt; each reading first reproduces the stored rank-one radius.
PB = {c["cell_id"]: c for c in load_json(RES / "operator_geometry" / "real_spectra_per_batch.json.gz")["cells"]}
FIBER_REACH = {"fiber_markov": {}}
for c in PANEL:
    x = opr.per_batch_reach(PB[c["cell_id"]])
    assert math.isclose(x["rank_one"]["fiber_markov"], c["measurements"]["radius"]["fiber_markov"], rel_tol=1e-12)
    FIBER_REACH["fiber_markov"][c["cell_id"]] = x["reach"]["fiber_markov"]


def factors(base: str, comp: str) -> list[float]:
    return [c["measurements"]["radius"][comp] / FIBER_REACH[base][c["cell_id"]] for c in PANEL]


markov_medians = [statistics.median(factors("fiber_markov", k)) for k in COMPETITORS]
assert all(min(factors("fiber_markov", k)) > 1 for k in COMPETITORS)
print("median competitor-to-fiber radius ratios at the Markov threshold:", markov_medians)
# "At that threshold every margin widens as n falls": at each dataset and planted parameter, the factor
# over each competitor grows from n = 1000 to n = 200 to n = 50.
MARGIN = {(c["config"]["dataset"], c["config"]["theta"], c["config"]["n_sub"], k): f
          for k in COMPETITORS for c, f in zip(PANEL, factors("fiber_markov", k))}
NS = sorted({c["config"]["n_sub"] for c in PANEL})
assert all(MARGIN[(ds, th, n0, k)] > MARGIN[(ds, th, n1, k)] for ds, th, _, k in MARGIN for n0, n1 in zip(NS, NS[1:]))

G = "findings-operator-sets"
put_group(G, "markov_fiber_median_competitor_ratios", {"low": min(markov_medians), "high": max(markov_medians)},
          "competitor-to-fiber radius ratios run from")

# %% [markdown]
# ### Testing and sequential deployment
#
# At a fixed sample size the tilt-optimized likelihood-ratio test rejects at $|\bar X_n|\sqrt n/\sigma \ge
# \sqrt{2\log(1/\alpha)}$ and Wald at $z_{\alpha/2}$, so Wald's critical value is
# $z_{\alpha/2}/\sqrt{2\log(1/\alpha)}$ of the likelihood ratio's. Neglecting the far tail, a test with
# critical value $c$ reaches power $\pi$ at $\delta\sqrt n = c + z_\pi$, so matching Wald's power costs the
# sample-size factor $((\sqrt{2\log(1/\alpha)} + z_\pi)/(z_{\alpha/2} + z_\pi))^2$. Then the four real
# reward pools: the mean final regret of the Bellman index over that of UCB1 on each pool.

# %%
ALPHA_TEST = 0.05  # the level at which the text evaluates these closed forms (a setting)
c_lr = math.sqrt(2.0 * math.log(1.0 / ALPHA_TEST))
c_wald = z_half(ALPHA_TEST)


def sample_size_factor(power: float) -> float:
    zp = float(stats.norm.ppf(power))
    return ((c_lr + zp) / (c_wald + zp)) ** 2


# Instrument check against the exact two-sided power: at the matched sample sizes the two tests' powers
# agree to within the neglected far tail.
for pw in (0.5, 0.8):
    x_w = c_wald + float(stats.norm.ppf(pw))
    x_l = x_w * math.sqrt(sample_size_factor(pw))
    p_w = stats.norm.cdf(x_w - c_wald) + stats.norm.cdf(-x_w - c_wald)
    p_l = stats.norm.cdf(x_l - c_lr) + stats.norm.cdf(-x_l - c_lr)
    assert abs(p_w - p_l) < 1e-4, (pw, p_w, p_l)

bandit_rows = load_json(RES / "real_streams" / "bandit_regret_cells.json")
per_algo: dict[tuple[str, str], list[float]] = {}
for r in bandit_rows:
    pool = r["cell"][1]
    for algo, lst in r["measurements"]["per_algo"].items():
        per_algo.setdefault((pool, algo), []).extend(float(x["final_regret"]) for x in lst)
POOLS = sorted({p for p, _ in per_algo})
assert len(POOLS) == 4 and all(len(per_algo[(p, a)]) == 200 for p in POOLS for a in ("ucb1", "bellman_ucb"))
bellman_over_ucb1 = [float(np.mean(per_algo[(p, "bellman_ucb")]) / np.mean(per_algo[(p, "ucb1")])) for p in POOLS]
print("critical-value ratio", c_wald / c_lr, "; sample-size factors", sample_size_factor(0.5), sample_size_factor(0.8),
      "; Bellman over UCB1 regret", dict(zip(POOLS, bellman_over_ucb1, strict=True)))

G = "findings-testing-and-sequential"
put(G, "wald_over_likelihood_ratio_critical_value", c_wald / c_lr,
    "critical value: wald's is $z_{\\alpha/2}/\\sqrt{2\\log(1/\\alpha)} \\approx")
put(G, "testing_level", ALPHA_TEST, "of the likelihood ratio's at $\\alpha =")
put(G, "sample_size_factor_half_power", sample_size_factor(0.5), "matching wald's power costs a factor")
put(G, "sample_size_factor_80_percent_power", sample_size_factor(0.8), "in sample size at $50$ percent power and")
put_group(G, "bellman_over_ucb1_regret", {"low": min(bellman_over_ucb1), "high": max(bellman_over_ucb1)},
          "hedged-capital betting index. its regret is")

# %% [markdown]
# ### Saturation on the Sanov route
#
# Thirteen real discrete laws at four sample sizes. The relative error of the chi-square predictor of
# the normalizer's slope at the budget line, over the resolved configurations at the primary half-width,
# and the ratio $n r_\alpha / \log(1/\alpha)$ of the radius at which the relative-entropy ball's probability
# reaches $1 - \alpha$ to the budget-saturating radius, at $\alpha = 0.05$.

# %%
slope_rows = load_rows(RES / "multidimensional_sanov" / "discrete_laws_normalizer_slope_cells.jsonl.gz")
real_laws, _unif, _ctrl = sanov.by_arm(slope_rows)
assert len({r["config"]["label"] for r in real_laws}) == 13
resolved = [(r, a) for r in real_laws for a in sanov.ALPHAS if sanov.lvl(r, a)["by_h"][sanov.H]["resolved"]]
assert len(resolved) == 206
relerr = np.array([sanov.rel(r, a) for r, a in resolved])
relerr_by_n = {n: float(np.mean([sanov.rel(r, a) for r, a in resolved if r["config"]["n"] == n])) for n in sanov.NS}
SANOV_LEVEL = "0.05"  # the level the text prints, as the rows key it
assert SANOV_LEVEL in sanov.ALPHAS
radius_ratio = [sanov.lvl(r, SANOV_LEVEL)["radius"]["r_alpha_cum"] / math.log(1.0 / float(SANOV_LEVEL))
                for r in real_laws]
assert len(radius_ratio) == 52 and min(radius_ratio) > 1
print("mean relative error", relerr.mean(), "; by n", relerr_by_n, "; radius ratio", min(radius_ratio), "to",
      max(radius_ratio))

G = "findings-sanov-saturation"
put(G, "slope_mean_relative_error", relerr.mean(), "at the budget line to a mean relative error of")
put_group(G, "slope_mean_relative_error_n50_n5000", {"n50": relerr_by_n[50], "n5000": relerr_by_n[5000]},
          "configurations. the mean error falls from")
put_group(G, "radius_over_saturating_radius", {"low": min(radius_ratio), "high": max(radius_ratio)},
          "budget-saturating radius in every configuration, by a factor of")
put(G, "radius_ratio_level", float(SANOV_LEVEL), "configuration, by a factor of $2.09$ to $4.74$ at $\\alpha =")

# %% [markdown]
# ## The numbers

# %%
(RES / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) for g in NUMBERS.values()), "records")
