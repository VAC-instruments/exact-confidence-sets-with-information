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
# # The numbers of the main text: the comparison figure, the applications and the experiments
#
# This notebook records the numbers the main text prints in three figure captions (the comparison
# figure of the Introduction, the applications figure and the generalized-linear threshold figure)
# and in the text of the Experiments section. It draws no figure and writes no table: the figures and
# tables behind these numbers are drawn by the notebooks of their own sections. It reads only stored
# results under `../results/`, each by its explicit path; it runs no experiment and needs no GPU. It
# finishes in a few seconds on a CPU.
#
# Most of these numbers restate a result that an evaluation section of the supplement also reports.
# Each is computed here from the stored rows that section's notebook reads. A few are closed forms
# (a normal quantile, the volumes of a ball and of a box, the acceptance region of a binomial
# lattice), computed here. A level or a parameter printed as a decimal is read from the stored
# configuration of its run where the run stored it.
#
# Every number goes to `../results/numbers_body_summary.json` at full precision, with the words
# printed just before it (`at`), so a value counts only where the main text reports it. Where the
# text states a bound ("at most", "up to"), the recorded value is the stored extremum rounded toward
# the bound at the printed precision, with the extremum beside it. A range the text reports by its
# ends is recorded as its two extremes, unless its printed ends are the outward rounding of the
# extremes, in which case both are recorded.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import special, stats

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))
TOPIC = "body_summary"
RESULTS = ROOT / "results"

import multidimensional_sanov_clouds as clouds  # noqa: E402
import operator_reach as opr  # noqa: E402
import real_parent_followup_tables as parent_tables  # noqa: E402


def load(topic: str, name: str):
    """One stored result file from ../results/<topic>/, by its file name."""
    path = RESULTS / topic / name
    if name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.loads(fh.read())
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(topic: str, name: str) -> list[dict]:
    """Stored per-cell rows (JSON lines, gzipped or not), in the order the run wrote them."""
    path = RESULTS / topic / name
    if name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            text = fh.read()
    else:
        text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


NUMBERS: dict[str, dict] = {}


def put(group: str, key: str, value, at) -> None:
    """One number of the main text, with the words printed just before it."""
    v = float(value)
    assert math.isfinite(v), (group, key, value)
    g = NUMBERS.setdefault(group, {})
    assert key not in g, f"duplicate key {group}.{key}"
    g[key] = {"value": v, "at": at}


def put_group(group: str, key: str, values: dict, at) -> None:
    """Several numbers under one anchor (a range, a pair, a list)."""
    g = NUMBERS.setdefault(group, {})
    assert key not in g, f"duplicate key {group}.{key}"
    rec = {"at": at}
    for k, v in values.items():
        v = float(v)
        assert math.isfinite(v), (group, key, k, v)
        rec[k] = v
    g[key] = rec


def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the low end of a range its text rounds outward."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'at most' or 'up to'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


# %% [markdown]
# ## The comparison figure (Introduction)
#
# Coverage and width at n = 40 of the calibrated-threshold member and its competitors on three
# synthetic substrates (a Gaussian, a Bernoulli and a right-skewed mixture) and on the
# block-population column of the California-housing data. These are the stored results the
# comparison figure is drawn from.

# %%
G = "comparison_figure_caption"
C = load("real_bounded_mean", "comparison_panels.json")
P = load("real_bounded_mean", "block_population_comparison.json")
SPENT = "Exact (budget spent)"
WALD = "Wald (Gaussian CGF)"
CATONI = "Catoni (true variance)"
assert P["panel_a_row"] == P["sweep_n"][str(C["n"])] and P["alpha"] == C["alpha"]
SYN = C["panel_a"]
REAL = P["panel_a_row"]
BERN = next(s for s in SYN if s.startswith("Bernoulli("))
GAUSS, SKEW = "Gaussian", "Skewed mixture"
assert set(SYN) == {GAUSS, BERN, SKEW}

put(G, "level", C["alpha"], "in units of that set's own width, at $\\alpha =")
# The Bernoulli parameter is named by the stored substrate, "Bernoulli(p)".
put(G, "bernoulli_parameter", float(BERN[len("Bernoulli("):-1]), "a gaussian, a bernoulli$(")

# The bars are Wilson intervals at 95 percent: every stored interval is the Wilson interval of its
# stored coverage at the critical value 1.96, which the assertions recompute.
WILSON_LEVEL = 0.95
Z_WILSON = 1.96


def wilson(p: float, m: int, z: float = Z_WILSON) -> tuple[float, float]:
    den = 1 + z * z / m
    centre = p + z * z / (2 * m)
    half = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m))
    return (centre - half) / den, (centre + half) / den


for members, m in [(SYN[s], C["reps"]) for s in SYN] + [(REAL, P["reps"])]:
    for name, rec in members.items():
        if name.startswith("_"):
            continue
        lo, hi = wilson(rec["coverage"], m)
        assert abs(lo - rec["coverage_ci"][0]) < 1e-12 and abs(hi - rec["coverage_ci"][1]) < 1e-12, name
put(G, "wilson_interval_level", WILSON_LEVEL, "drawn lighter as synthetic controls. bars are $")

# The calibrated-threshold member's coverage on the skewed, real and Gaussian substrates.
calibrated = {"gaussian": SYN[GAUSS][SPENT], "skewed_mixture": SYN[SKEW][SPENT], "real_block_population": REAL[SPENT]}
replicates = {"gaussian": C["reps"], "skewed_mixture": C["reps"], "real_block_population": P["reps"]}
put_group(G, "calibrated_coverage_three_substrates", {k: r["coverage"] for k, r in calibrated.items()},
          "puts the set on the nominal level, at coverage $")
# Its Monte-Carlo half-width on those three substrates: half the length of the stored Wilson interval,
# and the normal approximation 1.96 sqrt(p (1 - p) / m). The text states a bound ("at most").
wilson_half = {k: (r["coverage_ci"][1] - r["coverage_ci"][0]) / 2 for k, r in calibrated.items()}
normal_half = {k: Z_WILSON * math.sqrt(r["coverage"] * (1 - r["coverage"]) / replicates[k])
               for k, r in calibrated.items()}
print("Monte-Carlo half-widths, Wilson:", wilson_half)
print("Monte-Carlo half-widths, normal approximation:", normal_half)
put_group(G, "monte_carlo_half_width_largest",
          {"wilson_value": ceil_to(max(wilson_half.values()), 3),
           "wilson_extremum": max(wilson_half.values()),
           "normal_approximation_value": ceil_to(max(normal_half.values()), 3),
           "normal_approximation_extremum": max(normal_half.values())},
          "(monte-carlo half-width at most $\\pm")
# The caption printed the half-width bound as 0.010 before the Wilson bound 0.011; the cross-reference
# stub of the supplement still prints the older caption, so both anchors stay until it is regenerated.
put(G, "bernoulli_calibrated_coverage", SYN[BERN][SPENT]["coverage"],
    ["half-width at most $\\pm 0.011$) and $", "half-width at most $\\pm 0.010$) and $"])

# The lattice of the Bernoulli substrate: the sum of n = 40 draws lies on the 41 points 0, ..., 40.
# Every interval of the lattice is enumerated; the one of least probability at least 1 - alpha is the
# acceptance region the lattice admits closest to the nominal level.
N_A = C["n"]
P_BERN = float(BERN[len("Bernoulli("):-1])
PMF = stats.binom.pmf(np.arange(N_A + 1), N_A, P_BERN)
lattice = min((float(PMF[lo:hi + 1].sum()), lo, hi) for lo in range(N_A + 1) for hi in range(lo, N_A + 1)
              if PMF[lo:hi + 1].sum() >= 1 - C["alpha"])
print("least acceptance interval at or above the level:", lattice)
put(G, "lattice_acceptance_region_probability", lattice[0], "the lattice itself admits an acceptance region at $")

# Wald off the Gaussian substrate: the Bernoulli, the skewed mixture and the real column.
wald = {"bernoulli": SYN[BERN][WALD]["coverage"], "skewed_mixture": SYN[SKEW][WALD]["coverage"],
        "real_block_population": REAL[WALD]["coverage"]}
assert max(wald.values()) < 1 - C["alpha"]
put_group(G, "wald_coverage_off_gaussian_range", {"low": min(wald.values()), "high": max(wald.values())},
          "into the shaded under-coverage region, at coverage $")

# Catoni's interval at the true variance, in units of the calibrated-threshold member's width. The real
# substrate's Catoni member was measured on its own draw and stored beside the comparison panels.
catoni = {"gaussian": SYN[GAUSS][CATONI]["width"] / SYN[GAUSS][SPENT]["width"],
          "skewed_mixture": SYN[SKEW][CATONI]["width"] / SYN[SKEW][SPENT]["width"],
          "real_block_population": C["real_substrate_extra"][CATONI]["width"] / REAL[SPENT]["width"]}
print("Catoni width over calibrated:", catoni)
put_group(G, "catoni_width_over_calibrated_range", {"low": min(catoni.values()), "high": max(catoni.values())},
          "needs no range and covers at $")

# %% [markdown]
# ## The applications figure (Connections and applications)
#
# (a) The anytime calibration along real SGD trajectories on the diabetes corpus; (b) the anytime
# boundary along their intrinsic time, split into its leading term and the surcharge; (c) best-arm
# identification on two real reward pools; (d) the radius ledger of the operator fiber on six real
# noise geometries. The stored results are those the applications figure is drawn from.

# %%
G = "application_panels_caption"
SG = load("lattice_simplex_policy", "sgd_calibration_real.json")
WD = load("lattice_simplex_policy", "sgd_width_decomposition_real.json")
RA = load("lattice_simplex_policy", "best_arm_real_streams.json")
OP = load("lattice_simplex_policy", "operator_fiber_real_geometries.json")

exceedance = {f"tilt_{e:g}": SG["anytime_crossing_rate_per_eta"][str(e)] for e in SG["etas"]}
assert max(exceedance.values()) < SG["ville_budget"]
put_group(G, "anytime_exceedance_by_tilt", exceedance, "the anytime exceedance is $")
put(G, "ville_budget", SG["ville_budget"], "$25$ against the level $\\alpha =")
put(G, "clt_band_anytime_exit", SG["clt_band_anytime_miss_rate"], "on the same functional is left anytime by $")
put(G, "full_boundary_crossing", WD["crossing_rate_closed_boundary"], "the full boundary is crossed on $")
put(G, "leading_term_crossing", WD["crossing_rate_leading_only"], "of runs and the leading term alone on $")

put(G, "best_arm_level", RA["delta"], "best-arm identification at $\\delta =")
pull_ratio = []
for task in RA["tasks"].values():
    kt = task["methods"]["SE-KT"]["mean_pulls"]
    for m in ("SE-hedged", "SE-EB"):
        assert abs(task["pull_ratio_vs_SE-KT"][m] - task["methods"][m]["mean_pulls"] / kt) < 1e-12
        pull_ratio.append(task["pull_ratio_vs_SE-KT"][m])
    assert all(r["errors"] == 0 for r in task["methods"].values())  # no misidentification anywhere
put_group(G, "hedged_and_bernstein_pulls_over_mixture_range", {"low": min(pull_ratio), "high": max(pull_ratio)},
          "the hedged-capital and empirical-bernstein sequences need $")

# Panel (d): each radius over the always-valid (Markov-threshold) fiber's, on the six geometries at
# n = 1000. The four competitors are the ones the panel draws. Each fiber's worst-direction radius is its
# reach in operator norm (operator_reach.py), read from the run's batches at the stored tilt; each reading
# first reproduces the stored rank-one radii.
COMPETITORS = ("mtr_oracle", "matrix_bernstein_historical", "mtr_empirical", "wang_ramdas_eb")
op_cells = [c for c in OP["cells"] if c["arm"] == 1 and c["config"].get("theta") == "zero"
            and c["config"].get("n_sub") == 1000]
assert len(op_cells) == 6 and {c["config"]["alpha"] for c in op_cells} == {OP["alpha"]}
put(G, "operator_level", OP["alpha"], "six real noise geometries at $n = 1{,}000$ and $\\alpha =")
PB = {c["cell_id"]: c for c in load("operator_geometry", "real_spectra_per_batch.json.gz")["cells"]}
over_fiber, oracle_over_fiber, fiber_over_calibrated = [], [], []
for c in op_cells:
    rad, cfg = c["measurements"]["radius"], c["config"]
    x = opr.per_batch_reach(PB[f"arm1-{cfg['dataset']}-n{cfg['n_sub']}-theta_{cfg['theta']}"])
    assert x["rank_one"]["fiber_exhausted"] == rad["fiber_exhausted"]["point"]
    assert math.isclose(x["rank_one"]["fiber_markov"], rad["fiber_markov"]["point"], rel_tol=1e-12)
    fiber = x["reach"]["fiber_markov"]
    ratios = {k: rad[k]["point"] / fiber for k in COMPETITORS}
    assert min(ratios, key=ratios.get) == "mtr_oracle"  # the closest competitor on every geometry
    over_fiber += list(ratios.values())
    oracle_over_fiber.append(ratios["mtr_oracle"])
    fiber_over_calibrated.append(fiber / x["reach"]["fiber_exhausted"])
assert min(over_fiber) > 1
put_group(G, "competitor_over_fiber_range", {"low": min(over_fiber), "high": max(over_fiber)},
          "sit above the markov-threshold fiber, by factors of $")
put_group(G, "oracle_intrinsic_dimension_over_fiber_range",
          {"low": min(oracle_over_fiber), "high": max(oracle_over_fiber)},
          "the closest is the oracle intrinsic-dimension bound, at $")
put_group(G, "fiber_over_calibrated_threshold_range",
          {"low": min(fiber_over_calibrated), "high": max(fiber_over_calibrated)},
          "the calibrated threshold tightens the same fiber by a further $")

# %% [markdown]
# ## The generalized-linear threshold figure (Experiments)
#
# The thresholds and coverages of the nested members of one constrained generalized log-likelihood
# ratio on the breast-cancer and cover-type designs under a planted logistic null, 24 configurations
# of dimension, sample size and radius. The stored rows are those the figure is drawn from.

# %%
G = "glm_threshold_ladder_caption"
glm_rows = load_rows("pac_bayes_glm_pool", "glm_ladder_per_cell.jsonl")
glm_main = [r for r in glm_rows if r["config"]["kind"] == "main" and r["exit_status"] == "ok"]
assert len(glm_main) == 24
glm_matched = load("pac_bayes_glm_pool", "glm_matched_proposal.json")
glm_alpha = {r["config"]["alpha"] for r in glm_main}
assert len(glm_alpha) == 1
GLM_ALPHA = glm_alpha.pop()
put(G, "level", GLM_ALPHA, "bernoulli responses at a planted parameter, $\\alpha =")
thresholds = [r["measurements"]["thresholds_nats"] for r in glm_main]
published_over_calibrated = [t["lyj_meas_mean"] / t["spent"] for t in thresholds]
put_group(G, "published_at_measured_constant_over_calibrated",
          {"low": min(published_over_calibrated), "high": max(published_over_calibrated)},
          "at the measured constant the published threshold stands at $")
# The mixture threshold at breast cancer (d, n, S) = (10, 1000, 4), from the sampler refitted there.
cell = next(r for r in glm_main if r["cell_id"] == glm_matched["cell"])
assert (cell["config"]["design"], cell["config"]["d"], cell["config"]["n"], cell["config"]["S"]) == \
    ("breast_cancer", 10, 1000, 4)
put(G, "mixture_threshold_breast_cancer_10_1000_4", glm_matched["matched"]["mixture_threshold"],
    "at breast cancer $(10, 1000, 4)$ it is $")
# The Wilson intervals of the plug-in calibrated member are at 95 percent: each stored interval is
# recomputed from its stored count at the critical value 1.96.
for r in glm_main:
    pl = r["measurements"]["coverage"]["plugin"]
    lo, hi = wilson(pl["covered"] / pl["R"], pl["R"])
    assert abs(max(0.0, lo) - pl["wilson95"][0]) < 1e-12 and abs(min(1.0, hi) - pl["wilson95"][1]) < 1e-12
put(G, "wilson_interval_level", WILSON_LEVEL, "at the measured constant, with wilson")
put(G, "published_at_tabulated_bound_coverage", min(r["measurements"]["coverage"]["lyj_tab"]["p"] for r in glm_main),
    "the published set at the tabulated bound covers $")

# %% [markdown]
# ## Experiments: calibration and width against baselines

# %%
G = "experiments_calibration_and_width"
# The published construction at the numerically maximized Lipschitz constant, against the calibrated
# threshold; every replicate of its 150-replicate control covers.
assert all(r["measurements"]["coverage"]["lyj_meas"]["covered"] == r["measurements"]["coverage"]["lyj_meas"]["R"] == 150
           for r in glm_main)
put_group(G, "published_at_measured_constant_over_calibrated",
          {"low": min(published_over_calibrated), "high": max(published_over_calibrated)},
          "an optimistic choice in its favor, still leaves its threshold at $")

# %% [markdown]
# ## Experiments: the scope boundary
#
# The exact miss probability q of the Gaussian-CGF fiber at the true variance on eight real columns,
# computed exactly over the finite population of each column, at each stored level and sample size.

# %%
G = "experiments_scope_boundary"
PF = {r["cell_id"]: r for r in load_rows("real_parent_followup", "parent_followup_cells.jsonl.gz")}
LEVELS = {f"{a:g}": a for a in sorted({float(a) for r in PF.values() if r["config"]["kind"] in ("levels", "largen")
                                       for a in r["config"]["alphas"]})}
COLS = [p for p, _ in parent_tables.COLUMNS]
LARGEST_TAIL, BLOCK_POPULATION = "ca_aveoccup", "ca_population"  # average occupancy and block population
assert len(COLS) == 8 and LARGEST_TAIL in COLS and BLOCK_POPULATION in COLS


def miss(parent: str, n: int, level: str) -> float:
    blocks = parent_tables.levels_block if n in parent_tables.SMALL_N else parent_tables.large_block
    return blocks(PF, parent, n)[level]["members"]["gauss_zstar"]["q"]


# The fiber keeps its level at 0.05 on all eight columns for n up to 500.
assert all(miss(p, n, "0.05") <= LEVELS["0.05"] for p in COLS for n in parent_tables.SMALL_N)
put(G, "level_kept", LEVELS["0.05"], "fiber at the true variance keeps its level at $\\alpha =")
put(G, "largest_tail_column_miss_n1000", miss(LARGEST_TAIL, 1000, "0.05"),
    "above its mean it misses with probability $")
put(G, "largest_tail_column_miss_level", LEVELS["0.05"], "it misses with probability $0.051$ at $\\alpha =")
# Where the fiber under-covers on that column (q above the level), as the text states it.
under = {(n, a) for n in parent_tables.SMALL_N + parent_tables.LARGE_N for a in LEVELS
         if a in (parent_tables.levels_block if n in parent_tables.SMALL_N else parent_tables.large_block)(PF, LARGEST_TAIL, n)
         and miss(LARGEST_TAIL, n, a) > LEVELS[a]}
assert {n for n, a in under if a == "0.001"} == set(parent_tables.SMALL_N)
assert {n for n, a in under if a == "0.01"} == {100, 200, 500, 1000}
assert {n for n, a in under if a == "0.025"} == {200, 500}
put(G, "largest_tail_column_under_coverage_level_a", LEVELS["0.001"], "it also under-covers there at $\\alpha =")
put(G, "largest_tail_column_under_coverage_level_b", LEVELS["0.01"], "for every $n \\le 500$, at $\\alpha =")
put(G, "largest_tail_column_under_coverage_level_c", LEVELS["0.025"],
    "for $n$ from $100$ to $1000$ and at $\\alpha =")
assert {n for n in parent_tables.SMALL_N if miss(BLOCK_POPULATION, n, "0.001") > LEVELS["0.001"]} == {20, 50, 100}
put(G, "block_population_under_coverage_level", LEVELS["0.001"], "above its mean, it under-covers at $\\alpha =")

# %% [markdown]
# ## Experiments: the remaining directions
#
# The calibrated ellipsoid against the Šidák and Bonferroni boxes (closed forms), the calibrated
# ellipsoid and the dimension-free ball on real multivariate clouds, the fixed-effect interval on three
# published meta-analyses, and the volume of the operator fiber on six real noise geometries.

# %%
G = "experiments_remaining_directions"
# With independent unit-variance coordinates the calibrated ellipsoid is the ball of radius
# sqrt(chi2_d quantile); the Šidák box has half-side z at (1 + (1 - alpha)^(1/d)) / 2 and the
# Bonferroni box half-side z at 1 - alpha / (2 d). The level is that of the stored volume comparison.
CLOUD_ROWS = load_rows("multidimensional_sanov", "multivariate_clouds_and_pairs_cells.jsonl.gz")
ELL, _PAIRS = clouds.split_rows(CLOUD_ROWS)
CLOUD_LEVELS = {f"{a:g}": a for a in sorted({float(a) for r in ELL.values() for a in r["config"]["alphas"]})}
VOL_LEVEL = CLOUD_LEVELS["0.05"]


def log_volume_ratio(d: int, alpha: float, box: str) -> float:
    """log(volume of the calibrated ball / volume of the box), both at coverage level 1 - alpha."""
    r2 = stats.chi2.ppf(1 - alpha, d)
    log_ball = 0.5 * d * math.log(math.pi) + 0.5 * d * math.log(r2) - special.gammaln(0.5 * d + 1)
    if box == "sidak":
        half_side = stats.norm.ppf(0.5 * (1 + (1 - alpha) ** (1 / d)))
    else:
        half_side = stats.norm.ppf(1 - alpha / (2 * d))
    return log_ball - d * math.log(2 * half_side)


# The closed form agrees with the independent-Gaussian ratio stored beside the cloud volumes at d = 10.
indep = {ELL[(c, 10, 200)]["measurements"]["volumes"]["0.05"]["indep_gauss_log_ratio_ell_over_bonf"]
         for c in ("diabetes", "wine", "breast_cancer", "digits", "olivetti")}
assert len(indep) == 1 and abs(indep.pop() - log_volume_ratio(10, VOL_LEVEL, "bonferroni")) < 1e-12
put_group(G, "ellipsoid_over_sidak_box_volume",
          {f"d{d}": math.exp(log_volume_ratio(d, VOL_LEVEL, "sidak")) for d in (10, 50)},
          "is then exactly nominal, is $")
put_group(G, "ellipsoid_over_bonferroni_box_volume",
          {f"d{d}": math.exp(log_volume_ratio(d, VOL_LEVEL, "bonferroni")) for d in (10, 50)},
          "which over-covers slightly, it is $")

# The chi2_d threshold with the exact covariance of each cloud: its shortfall below nominal.
THREE = ("digits", "breast_cancer", "california")
short3 = [(1 - float(a)) - clouds.coverage(r, a, "ell_chi2")
          for (c, d, n), r in ELL.items() if c in THREE and n >= 200 for a in clouds.ALPHAS]
x = max(short3)
put_group(G, "three_clouds_shortfall_bound", {"value": ceil_to(x, 3), "extremum": x},
          "configurations at $n \\ge 200$, by up to $")
mnist = [(1 - float(a)) - clouds.coverage(ELL[("mnist", 653, 100)], a, "ell_chi2") for a in clouds.ALPHAS]
x = max(mnist)
put_group(G, "mnist_d653_shortfall_bound", {"value": ceil_to(x, 2), "extremum": x},
          "on mnist pixels at $d = 653$ and $n = 100$ it under-covers by up to $")
# The ball at the dimension-free radius sqrt(2 log(1/alpha)), at alpha = 0.05.
ball_d3 = [clouds.coverage(r, "0.05", "ball_1side") for (c, d, n), r in ELL.items() if d == 3]
assert max(clouds.coverage(r, "0.05", "ball_1side") for (c, d, n), r in ELL.items() if d >= 30) == 0.0
put_group(G, "dimension_free_ball_d3_coverage_range", {"low": min(ball_d3), "high": max(ball_d3)},
          "for which no markov guarantee holds, covers $")
put(G, "dimension_free_ball_level", CLOUD_LEVELS["0.05"], "at $d = 3$ on the real clouds at $\\alpha =")

# Three published meta-analyses: their heterogeneity, and the leave-one-study-out predictive coverage
# of the fixed-effect interval at the Markov-threshold radius (held-out studies covered over studies).
# The text prints the coverage range by its two extremes at the nearest rounding, so the extremes
# are recorded.
RE = load("meta_analysis_coincidence", "random_effects_correction.json")
i2 = [c["I2_percent"] for c in RE["corpora"]]
put_group(G, "meta_analysis_heterogeneity_percent_range", {"low": min(i2), "high": max(i2)},
          "on three published meta-analyses spanning $i^2$ from $")
loo = [c["loo_hits"]["markov_threshold"]["FE"] / c["k"] for c in RE["corpora"]]
put_group(G, "fixed_effect_held_out_coverage_range", {"low": min(loo), "high": max(loo)},
          "predictive coverage at the markov-threshold radius is $")
put(G, "nominal_coverage", 1 - RE["alpha"], "$0.83$ against the nominal $")

# The operator fiber against the operator-norm ball calibrated under the same law, at matched
# coverage: log10 of the volume ratio. A radial estimate counts where its Kish effective sample size
# is at least 30 (a setting of the run); the Markov-threshold fiber's volume falls back on the spectral
# estimate (an integral over the eigenvalues) where its own radial estimate is not resolved.
ESS_FLOOR = 30.0
ARMS = load_rows("operator_geometry", "operator_real_arms_cells.jsonl.gz")
SPECTRAL = load("operator_geometry", "markov_volume_spectral_read.json")
VOL = [r for r in ARMS if r["config"]["arm"] == "vol" and r["exit_status"] == "ok"]
SOLVED = [r for r in VOL if not r["measurements"]["volume"].get("skipped", True)]
QUOTED = [r for r in SOLVED if r["measurements"]["volume"]["kish_ess_fiber"] >= ESS_FLOOR]
print("volume configurations:", len(VOL), "solved", len(SOLVED), "quoted", len(QUOTED))
log10_ratio = [r["measurements"]["volume"]["log10_volume_ratio"] for r in QUOTED]
assert max(log10_ratio) < 0
put_group(G, "fiber_over_ball_log10_volume_range", {"largest": max(log10_ratio), "smallest": min(log10_ratio)},
          "fiber's volume at matched coverage is $10^{")
markov = []
for r in SOLVED:
    mo = r["measurements"]["markov_at_own_volume_tilt"]
    markov.append(mo["log10_volume_ratio"] if mo["kish_ess_fiber"] >= ESS_FLOOR else SPECTRAL[r["cell_id"]]["min_log10_ratio"])
assert min(markov) > 0
put_group(G, "markov_fiber_over_ball_log10_excess_range", {"low": min(markov), "high": max(markov)},
          "where both volumes are resolved, by $")

# %% [markdown]
# ## Experiments: sequential deployment

# %%
G = "experiments_sequential_deployment"
# The Markov-threshold fiber with its tilt fixed at the horizon, under K equally spaced looks of a
# simulated two-arm trial: its exact Type-I error, by recursive numerical integration.
TRIAL = load("sequential_monitoring", "clinical_trial_looks_results.json")
type1 = {K: TRIAL["by_K"][str(K)]["markov_fiber_fixed_tilt"]["exact_H0"]["reject"] for K in TRIAL["K_list"]}
assert max(type1.values()) < TRIAL["alpha"]
assert list(type1.values()) == sorted(type1.values())  # rises with the number of looks
print("exact Type-I by number of looks:", type1)
put(G, "fiber_type1_one_look", type1[1], "that error runs from $")
put(G, "fiber_type1_300_looks", type1[300], "from $0.0063$ at one look to $")
# The critical values at a fixed sample size: the tilt-optimized likelihood-ratio test's
# sqrt(2 log(1/alpha)) and Wald's z at 1 - alpha/2, at the level of the fixed-sample comparison.
ALPHA_FIXED_N = 0.05  # the level of the fixed-sample comparison figure (its caption: "alpha = 0.05")
put(G, "likelihood_ratio_critical_value", math.sqrt(2 * math.log(1 / ALPHA_FIXED_N)),
    "through its critical value, $\\sqrt{2\\log(1/\\alpha)} =")
put(G, "wald_critical_value", stats.norm.ppf(1 - ALPHA_FIXED_N / 2), "2.448$ against wald's $")
# Hedged capital against the Markov-threshold fiber of the mixture statistic at a fixed sample size,
# on eight real bounded columns at four sample sizes: hedged capital is narrower in 15 of the 32, and in
# 13 of the 16 on the four columns of highest variance.
RL = load("bounded_mean_observations", "real_columns_ledger.json")
ledger = {(c["column"], c["n"]): c for c in RL["cells"]}
N4 = (25, 50, 100, 300)
HIGH4 = sorted(RL["parents"], key=lambda p: -RL["parents"][p]["v0"])[:4]
narrower = [k for k, c in ledger.items() if k[1] in N4 and c["ratio_interp"]["hc_fixed_over_up_end"] < 1]
assert len([k for k in ledger if k[1] in N4]) == 32 and len(narrower) == 15
assert len([k for k in narrower if k[0] in HIGH4]) == 13
put(G, "hedged_comparison_level", RL["alpha"], "in 15 of 32 configurations at $\\alpha =")

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) for g in NUMBERS.values()), "records")
