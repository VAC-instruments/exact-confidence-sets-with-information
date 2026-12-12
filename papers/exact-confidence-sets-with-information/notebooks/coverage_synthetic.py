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
# # Coverage of exact and conservative confidence sets: levels, priors, lattices and real data
#
# This notebook draws the figures, writes the results tables and records the numbers of the
# paper's evaluation sections on coverage: the coverage identity read across nearly three decades of
# level; coverage calibration across the true mean (the pivotality test); Bayesian undercoverage
# across the true mean and the prior scale; the coverage landscape for a proportion (the main
# text's two-panel landscape figure); the information-budget ledger across constructions; and
# real-data width at matched empirical coverage. It reads only the stored results in
# `../results/coverage_synthetic/`; it runs no experiment and needs no GPU. Two computations go
# beyond aggregation, both with no seed: the exact binomial coverage behind the landscape figure,
# a finite sum checked against the stored run before it is drawn, and the two inverted fibers'
# sets behind the ledger's component-width bound, with every edge located by bisection. It
# finishes in well under a minute on a CPU.
#
# Figures go to `../figures/coverage_synthetic/`, saved without a timestamp, so a rerun with
# the versions pinned in `../requirements.txt` writes the same bytes. Each table goes to
# `../tables/coverage_synthetic/` as its `tabular` alone. Every number the paper prints in
# these sections is written to `../results/numbers_coverage_synthetic.json` at full precision,
# with the words printed just before it (`at`) and the part of the paper that prints it
# (`_in`), so a value counts only where the paper reports it.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import json
import math
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))
import coverage_synthetic_binomial as cb  # noqa: E402
import coverage_synthetic_fiber_sets as fs  # noqa: E402
from main_figures_style import METHOD_COLOR, METHOD_LABEL, METHOD_MARKER  # noqa: E402

TOPIC = "coverage_synthetic"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/coverage_synthetic/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_gz(name: str):
    """One gzipped stored result file, by its file name."""
    with gzip.open(RES / name, "rt", encoding="utf-8") as fh:
        return json.loads(fh.read())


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
    """One reported number, scoped to its fragment and to the words printed before it."""
    v = float(value)
    assert math.isfinite(v), (stem, key, value)
    group = NUMBERS.setdefault(stem, {"_in": stem})
    assert key not in group, f"duplicate key {stem}.{key}"
    group[key] = {"value": v, "at": at}


def put_group(stem: str, key: str, values: dict, at, within: tuple[str, ...] = ()) -> None:
    """Several reported numbers under one anchor (a range, a pair, a list); ``within`` names the other
    files that print them, beside the fragment."""
    group = NUMBERS.setdefault(stem, {"_in": stem})
    assert key not in group, f"duplicate key {stem}.{key}"
    rec = {"at": at}
    for k, v in values.items():
        v = float(v)
        assert math.isfinite(v), (stem, key, k, v)
        rec[k] = v
    if within:
        rec["in"] = [stem, *within]
    group[key] = rec


def fmt(v: float, d: int) -> str:
    """``v`` printed at ``d`` decimals, rounded half up on its shortest decimal spelling."""
    q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    s = format(q, "f")
    return s.lstrip("-") if set(s) <= set("-0.") else s


def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'at least'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'within' or 'at most'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


# %% [markdown]
# ## The coverage identity read across nearly three decades of level
#
# The stored rows hold, for each of 36 configurations (six measured covariance spectra, three
# subsample sizes, two parameter targets) and each of five arms, the miscoverage curve at 40
# log-spaced levels re-thresholded from one fixed set of draws, its margin curve in nats, and the
# per-configuration fits and test statistics. The run summary holds the falsification probe and
# the measured size of the simultaneous test's nulls.

# %%
LEV = load_gz("level_sweep_cells.json.gz")
LEV_SUM = load("level_sweep_summary.json")
alphas = np.asarray(LEV["alphas"], dtype=float)
cells = LEV["cells"]
# The two empirical-Bernstein arms, from their own run of 125,000 replicates per configuration, read beside
# the five arms above and merged into each configuration by (dataset, n_sub, theta).  Their file also holds
# matrix Bernstein's miscoverage on those same replicates, for the ordering of the two arms against it.
LEV_EB = load_gz("level_sweep_eb_cells.json.gz")
assert np.array_equal(np.asarray(LEV_EB["alphas"], dtype=float), alphas)
EB_BY_CFG = {(c["config"]["dataset"], c["config"]["n_sub"], c["config"]["theta"]): c for c in LEV_EB["cells"]}
assert len(EB_BY_CFG) == len(LEV_EB["cells"]) == 36
for c in cells:
    eb = EB_BY_CFG[(c["config"]["dataset"], c["config"]["n_sub"], c["config"]["theta"])]
    assert eb["config"]["d_effective"] == c["config"]["d_effective"]
    assert eb["config"]["n_evaluation"] == c["config"]["n_evaluation"]
    assert not set(eb["arms"]) & set(c["arms"])
    c["arms"].update(eb["arms"])
    c["eb_same_draws"] = eb["matrix_bernstein_same_draws"]
EB_ARMS = ("wang_ramdas_eb", "mtr_empirical")
ARMS = (
    ("fiber_exhausted", "calibrated-threshold fiber"),
    ("oracle_ball", "exactly calibrated norm ball"),
    ("fiber_markov", "Markov-threshold fiber"),
    ("mtr_oracle", "oracle intrinsic-dimension bound"),
    ("matrix_bernstein", "matrix Bernstein"),
    ("wang_ramdas_eb", "sharp matrix empirical Bernstein"),
    ("mtr_empirical", "empirical intrinsic-dimension bound"),
)
EXACT_ARMS = ("fiber_exhausted", "oracle_ball")
LABEL = dict(ARMS)
assert len(cells) == 36 and alphas.size == 40


def arm_values(arm: str, key: str) -> np.ndarray:
    return np.array([c["arms"][arm][key] for c in cells], dtype=float)


arm_curves = arm_values  # a per-configuration curve: one row per configuration


# %%
# The figure that checks the two calibrated arms at ratio scale, as drawn by the harness.
okabe = {"fiber_exhausted": "#0072B2", "oracle_ball": "#009E73",
         "fiber_markov": "#D55E00", "mtr_oracle": "#CC79A7",
         "matrix_bernstein": "#E69F00", "wang_ramdas_eb": "#56B4E9",
         "mtr_empirical": "#000000"}
style = {"fiber_exhausted": ("-", 1.7), "oracle_ball": ((0, (4, 2)), 1.2),
         "fiber_markov": ("-", 1.4), "mtr_oracle": ("-", 1.4),
         "matrix_bernstein": ("-", 1.4), "wang_ramdas_eb": ((0, (5, 2)), 1.4),
         "mtr_empirical": ((0, (1, 1.5)), 1.4)}

figr, axr = plt.subplots(figsize=(6.6, 4.0))
for arm in EXACT_ARMS:
    label = LABEL[arm]
    M = arm_curves(arm, "ratio_to_nominal")
    med = np.median(M, 0)
    ls, lw = style[arm]
    axr.plot(alphas, med, ls=ls, color=okabe[arm], lw=lw, label=f"{label} (median over cells)")
    axr.fill_between(alphas, np.quantile(M, 0.1, 0), np.quantile(M, 0.9, 0),
                     color=okabe[arm], alpha=0.16, lw=0)
m_eval = cells[0]["config"]["n_evaluation"]
ENVELOPE_SD = 2.5  # the figure's pointwise envelope, in standard deviations under exact calibration
band = 1.0 + ENVELOPE_SD * np.sqrt((1 - alphas) / (alphas * m_eval))
axr.plot(alphas, band, color="0.35", lw=0.9, ls=":", label="pointwise 2.5 s.d. under exact calibration")
axr.plot(alphas, 2.0 - band, color="0.35", lw=0.9, ls=":")
axr.axhline(1.0, color="k", ls="--", lw=1.0)
axr.set_xscale("log")
axr.set_xlabel("nominal level")
axr.set_ylabel("empirical miscoverage / nominal")
axr.set_title("The same curves at ratio scale, where a few percent is visible",
              fontsize=11)
axr.legend(fontsize=8, frameon=False)
figr.tight_layout()
save_pdf(figr, "coverage-ratio-to-nominal.pdf")

# %%
# The margin each conservative body leaves, as a curve in the level. The figure is drawn at the width at which
# the paper prints it, 0.86 of the 6.5 in text width, so that every string prints at the size set here.
fig, ax = plt.subplots(figsize=(0.86 * 6.5, 3.6))
for arm, label in ARMS:
    if arm in EXACT_ARMS:
        continue
    M = arm_curves(arm, "unspent_nats_curve")
    med, lo, hi = np.median(M, 0), np.quantile(M, 0.1, 0), np.quantile(M, 0.9, 0)
    ls, lw = style[arm]
    ax.plot(alphas, med, ls=ls, color=okabe[arm], lw=lw + 0.2, label=label)
    ax.fill_between(alphas, lo, hi, color=okabe[arm], alpha=0.18, lw=0)
ax.set_xscale("log")
ax.axhline(0.0, color="k", ls="--", lw=1.0)
ax.set_xlabel("nominal level")
ax.set_ylabel("margin (nats)")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
save_pdf(fig, "unspent-budget-across-levels.pdf")

# %%
# The table: medians over the 36 configurations.
ROW_LABEL = {"fiber_exhausted": "Calibrated-threshold fiber", "oracle_ball": "Exactly calibrated norm ball",
             "fiber_markov": "Markov-threshold fiber", "mtr_oracle": "Oracle intrinsic-dimension bound",
             "matrix_bernstein": "Matrix Bernstein", "wang_ramdas_eb": "Sharp matrix empirical Bernstein",
             "mtr_empirical": "Empirical intrinsic-dimension bound"}
lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Body & Slope $\to 1$ & Traces identity & Sup statistic & Margin (nats) \\", r"\midrule"]
for arm, _label in ARMS:
    exact = arm in EXACT_ARMS
    slope = np.median(arm_values(arm, "slope_linear"))
    sup = np.median(arm_values(arm, "sup_statistic"))
    margin = np.median(arm_values(arm, "mean_unspent_nats"))
    traces = int(sum(bool(c["arms"][arm]["traces_identity"]) for c in cells))
    d_slope, d_sup, d_margin = (5, 2, 3) if exact else (4, 1, 2)
    lines.append(f"{ROW_LABEL[arm]} & ${fmt(slope, d_slope)}$ & ${traces}/{len(cells)}$ & "
                 f"${fmt(sup, d_sup)}$ & ${fmt(margin, d_margin)}$ \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write_table("coverage-across-levels.tex", "\n".join(lines))

# %%
# The numbers of this section.
S = "coverage-level-sweep"
cfg = LEV_SUM["config"]
put(S, "highest_level_swept", cfg["alpha_max"], "levels spanning")

size = LEV_SUM["null_size"]
put(S, "null_size_calibrated", size["measured_size_calibrated"], "measured size is")
put(S, "null_size_deterministic", size["measured_size_deterministic"], "for the calibrated null and")
put(S, "null_size_nominal", size["nominal"], "against a nominal")
put(S, "null_size_standard_error", size["standard_error"], "with a standard error of")

# The split-conformal order statistic makes the expected held-out miscoverage differ from the
# level by at most 1/(m + 1), m the calibration-half size.
m_cal = cells[0]["config"]["n_calibration"]
assert all(c["config"]["n_calibration"] == m_cal for c in cells)
put(S, "conformal_offset_bound", 1.0 / (m_cal + 1.0), "miscoverage within")

slope_fiber = arm_values("fiber_exhausted", "slope_linear")
icpt_fiber = arm_values("fiber_exhausted", "intercept_linear")
put(S, "calibrated_fiber_slope_median", np.median(slope_fiber), "weighted slope")
put_group(S, "calibrated_fiber_slope_range", {"low": slope_fiber.min(), "high": slope_fiber.max()},
          "median configuration (range")
# The slope and intercept tolerances of the fit check, fixed before the run.
put(S, "slope_tolerance", 0.05, "1.013$, tolerance")
put(S, "calibrated_fiber_intercept_median", np.median(icpt_fiber), "and intercept")
put_group(S, "calibrated_fiber_intercept_range", {"low": icpt_fiber.min(), "high": icpt_fiber.max()},
          "10^{-5}$ (range")
put(S, "intercept_tolerance", 5e-3, "10^{-4}$, tolerance")

margin_markov = arm_values("fiber_markov", "mean_unspent_nats")
put_group(S, "markov_margin_range_nats", {"low": margin_markov.min(), "high": margin_markov.max()},
          "markov member runs from")
put(S, "envelope_standard_deviations", ENVELOPE_SD, "against the pointwise")

probe = LEV_SUM["falsification_probe"]
put(S, "probe_fixed_point_level", probe["fixed_point_alpha"], "quantile at level")
# The probe's stretch is fixed at the swept level nearest this level, a setting of the probe.
put(S, "probe_target_level", 0.05, "nearest swept level to")
stretch = {s["stretch"]: s for s in probe["shape_stretch"]}
pointwise = {s["pointwise_rejection_rate"] for s in probe["shape_stretch"]}
assert len(pointwise) == 1
put(S, "pointwise_size_at_every_stretch", pointwise.pop(), "holds its own size of")
small_stretch, large_stretch = cfg["probe_stretches"][1], cfg["probe_stretches"][2]
put(S, "curve_power_small_stretch", stretch[small_stretch]["curve_rejection_rate"], "curve test rejects at")
put(S, "small_stretch", small_stretch, "for a stretch of")
assert all(stretch[c]["curve_rejection_rate"] == stretch[large_stretch]["curve_rejection_rate"]
           for c in cfg["probe_stretches"][2:])
put(S, "curve_power_large_stretch", stretch[large_stretch]["curve_rejection_rate"], "1.01$ and at")
put(S, "large_stretch", large_stretch, "1.000$ for")
put(S, "curve_rate_unit_stretch", stretch[1.0]["curve_rejection_rate"], "at zero perturbation, at")
put(S, "pointwise_rate_unit_stretch", stretch[1.0]["pointwise_rejection_rate"], "0.045$ and")
shift = {s["shift_nats"]: s for s in probe["threshold_shift"]}
detected = probe["smallest_detected_shift_nats"]
put(S, "smallest_detected_shift_nats", detected, "threshold shift of")
put(S, "power_at_detected_shift", shift[detected]["rejection_rate"], "nats with power")
small_shift = cfg["probe_shifts"][2]
put(S, "small_shift_nats", small_shift, "$0.95$. at")
put(S, "power_at_small_shift", shift[small_shift]["rejection_rate"], "already attains power")

# Below which level the median margin curve of a body coincides with the matrix Bernstein curve
# (both arms exclude nothing there, so both entries sit at the rule-of-three floor).
med_bern = np.median(arm_curves("matrix_bernstein", "unspent_nats_curve"), 0)


def last_shared_level(arm: str) -> float:
    same = np.isclose(np.median(arm_curves(arm, "unspent_nats_curve"), 0), med_bern, rtol=0.0, atol=1e-12)
    j = int(np.argmin(same))
    assert j > 0 and same[:j].all() and not same[j:].any()
    return float(alphas[j - 1])


put(S, "markov_on_bernstein_curve_below_level", last_shared_level("fiber_markov"), "below a level of about")
put(S, "intdim_on_bernstein_curve_below_level", last_shared_level("mtr_oracle"), "on it below about")

pairs = len(cells) * alphas.size
put(S, "bernstein_excludes_nothing_share", arm_values("matrix_bernstein", "censored_points").sum() / pairs,
    "excludes nothing in")
put(S, "intdim_excludes_nothing_share", arm_values("mtr_oracle", "censored_points").sum() / pairs,
    "intrinsic-dimension arm in")
put(S, "markov_fiber_excludes_nothing_share", arm_values("fiber_markov", "censored_points").sum() / pairs,
    "and the Markov-threshold fiber in")
for arm in EB_ARMS:  # the anchors ("at") follow the sentence the section prints for these two shares
    put(S, f"{arm}_excludes_nothing_share", arm_values(arm, "censored_points").sum() / pairs, LABEL[arm])
mis_intdim = arm_curves("mtr_oracle", "miscoverage")
mis_bern = arm_curves("matrix_bernstein", "miscoverage")
put(S, "strict_last_link_share", float(np.mean(mis_intdim > mis_bern)), "strict inequality in")
mis_eb = {arm: arm_curves(arm, "miscoverage") for arm in EB_ARMS}
# Matrix Bernstein on the two arms' own replicates: the chain's new last links are read pair by pair on the
# same draws (the arms' radii are functions of each sample, so the sets are not nested by construction).
mis_bern_eb = np.array([c["eb_same_draws"]["miscoverage"] for c in cells], dtype=float)
for arm in EB_ARMS:  # matrix Bernstein >= each empirical-Bernstein arm, the chain's new last links
    put(S, f"strict_link_bernstein_{arm}_share", float(np.mean(mis_bern_eb > mis_eb[arm])), LABEL[arm])

# Pooled signed mean standardized error and its null standard error (the per-configuration null
# spread over the square root of the number of configurations).
null_se = float(np.median(arm_values("fiber_exhausted", "mean_z_null_sd"))) / math.sqrt(len(cells))
pooled = {arm: float(arm_values(arm, "mean_z").mean()) for arm in EXACT_ARMS}
put(S, "pooled_mean_z_calibrated_fiber", pooled["fiber_exhausted"], "pooled over configurations is")
put(S, "pooled_mean_z_norm_ball", pooled["oracle_ball"], "calibrated-threshold fiber and")
put(S, "pooled_mean_z_null_se", null_se, "null standard error of")
put(S, "pooled_mean_z_calibrated_fiber_in_se", pooled["fiber_exhausted"] / null_se, "fixed in advance, at")
put(S, "pooled_mean_z_norm_ball_in_se", pooled["oracle_ball"] / null_se, "1.49$ and")

# "Relative to the level, the departure is a fraction of a percent at alpha >= 0.02 and a few percent at the
# smallest levels swept": for each swept level and each of the two calibrated arms, the mean over configurations of
# the relative departure (realized miscoverage minus the level, over the level). It stays below 0.01 in absolute
# value at every swept level at or above 0.02, and lies between 0.01 and 0.10 at the smallest level swept.
DEPARTURE_LEVEL = 0.02  # the level the sentence prints
at_or_above = alphas >= DEPARTURE_LEVEL
smallest = int(np.argmin(alphas))
assert at_or_above.any() and not at_or_above[smallest]
for arm in EXACT_ARMS:
    rel_departure = (arm_curves(arm, "miscoverage") - alphas).mean(0) / alphas
    largest_above = float(np.abs(rel_departure[at_or_above]).max())
    print(f"{LABEL[arm]}: mean relative departure {rel_departure[smallest]:+.5f} at the smallest level "
          f"{alphas[smallest]:.5f}; largest in absolute value at levels >= {DEPARTURE_LEVEL}: {largest_above:.5f}")
    assert largest_above < 0.01, (arm, largest_above)
    assert 0.01 <= rel_departure[smallest] <= 0.10, (arm, rel_departure[smallest])
put(S, "relative_departure_level", DEPARTURE_LEVEL, "a fraction of a percent at $\\alpha \\ge")

# Facts printed as words or integers, checked here.
ex = arm_curves("fiber_exhausted", "miscoverage")
mk = arm_curves("fiber_markov", "miscoverage")
tol = 1.0 / m_eval
assert (ex >= mk - tol).all() and (mk >= mis_intdim - tol).all() and (mis_intdim >= mis_bern - tol).all()
assert all((mis_bern_eb >= mis_eb[arm] - tol).all() for arm in EB_ARMS)  # on the same draws
for arm in ("fiber_markov", "mtr_oracle", "matrix_bernstein", *EB_ARMS):
    assert arm_values(arm, "anticonservative_levels").sum() == 0
for arm in EB_ARMS:  # recorded beside the matrix Bernstein value; equal when the null was regenerated bit for bit
    print(f"{LABEL[arm]}: null sd {np.median(arm_values(arm, 'mean_z_null_sd'))!r} against matrix Bernstein's "
          f"{np.median(arm_values('matrix_bernstein', 'mean_z_null_sd'))!r}")
assert (margin_markov > 0).all()

# %% [markdown]
# ## Coverage calibration across the true mean (pivotality test)
#
# Empirical coverage of Wald, the Bellman fiber and the Bayesian credible interval under four
# prior scales, at 31 true means in [-3, 3], with n = 100, sigma = 1 known, alpha = 0.05 and
# 2000 Monte Carlo replicates per mean. The exact coverages printed beside the measurements are
# closed forms: Wald's is 1 - alpha; the Bellman fiber's is 1 - 2 Phi(-z_*), with
# z_* = arccosh(alpha^-2) / sqrt(2 log(1/alpha)); and the credible interval's at a true mean
# theta follows from its posterior mean s x_bar, s = (n/sigma^2) / (n/sigma^2 + 1/tau^2).

# %%
PIV = load("pivotality_across_theta.json")
theta = np.asarray(PIV["theta"], dtype=float)
assert theta[0] == -3.0 and theta[-1] == 3.0 and theta[len(theta) // 2] == 0.0
n_piv, n_sims, a_piv = PIV["n"], PIV["n_sims"], PIV["alpha"]
taus = PIV["bayes_tau_list"]
TAU_KEY = {0.1: "bayes_tau0p1_coverage", 0.3: "bayes_tau0p3_coverage", 1.0: "bayes_tau1_coverage",
           10.0: "bayes_tau10_coverage"}
res = {"theta": PIV["theta"], "wald_coverage": PIV["wald_coverage"], "bellman_coverage": PIV["bellman_coverage"]}
for tau in taus:
    res[f"bayes_tau={tau}_coverage"] = PIV[TAU_KEY[tau]]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(res["theta"], res["wald_coverage"], "o-", color="#0072B2", label="Wald", ms=4)
ax.plot(res["theta"], res["bellman_coverage"], "s-", color="#D55E00", label="Bellman", ms=4)
for tau in taus:
    key = f"bayes_tau={tau}_coverage"
    ax.plot(res["theta"], res[key], "^-", label=f"Bayesian ($\\tau={tau}$)", ms=4)
ax.axhline(0.95, color="k", linestyle="--", alpha=0.6, lw=0.8, label=r"$1-\alpha$")
ax.set_xlabel(r"True $\theta$")
ax.set_ylabel("Empirical coverage")
ax.set_ylim(0.5, 1.05)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
save_pdf(fig, "coverage-calibration-across-theta.pdf")

# %%
rows = [("Wald", "wald_coverage"), ("Bellman", "bellman_coverage")]
rows += [(f"Bayesian, $\\tau={tau:g}$", f"bayes_tau={tau}_coverage") for tau in taus]
lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Method & min & max & at $\theta=-3$ & at $\theta=3$ \\", r"\midrule"]
for label, key in rows:
    a = np.asarray(res[key], dtype=float)
    lines.append(f"{label} & {fmt(a.min(), 3)} & {fmt(a.max(), 3)} & {fmt(a[0], 3)} & {fmt(a[-1], 3)} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write_table("coverage-pivotality-across-theta.tex", "\n".join(lines))

# %%
S = "coverage-pivotality-across-theta"


def z_star(alpha: float) -> float:
    """The symmetric fiber's quantile, arccosh(alpha^-2) / sqrt(2 log(1/alpha))."""
    return math.acosh(alpha**-2) / math.sqrt(2.0 * math.log(1.0 / alpha))


def bayes_exact_coverage(theta0: float, n: int, sigma: float, tau: float, alpha: float) -> float:
    """Exact frequentist coverage of the N(0, tau^2)-prior credible interval at the true mean theta0."""
    data_prec = n / sigma**2
    post_prec = data_prec + 1.0 / tau**2
    s = data_prec / post_prec
    half = stats.norm.ppf(1.0 - alpha / 2.0) / math.sqrt(post_prec)
    bias = (s - 1.0) * theta0
    sd = s * sigma / math.sqrt(n)
    return float(stats.norm.cdf((half - bias) / sd) - stats.norm.cdf((-half - bias) / sd))


sigma_piv = 1.0  # the known scale of the sweep
wald_exact = 1.0 - a_piv
bellman_exact = 1.0 - 2.0 * stats.norm.cdf(-z_star(a_piv))
put(S, "alpha", a_piv, r"known, $\alpha=")
put_group(S, "prior_scales_swept", {"low": taus[0], "mid": taus[1]}, r"with $\tau\in\{")
put(S, "wald_exact_coverage", wald_exact, ["their exact coverages,", "their exact coverages are", "0.9937 -"])
put(S, "bellman_exact_coverage", bellman_exact, ["0.95$ and", r"2\Phi(-z_*) =", "computable Markov slack,"])
put_group(S, "collapsing_prior_scales", {"low": taus[0], "mid": taus[1]},
          [r"the priors with $\tau =", r"0.1$ and $\tau ="])
tau03 = np.asarray(res["bayes_tau=0.3_coverage"], dtype=float)
put(S, "conflict_prior_scale", taus[1], r"prior mean. with $\tau =")
put(S, "tau03_coverage_at_prior_mean", tau03[len(tau03) // 2], "coverage falls from")
put(S, "tau03_coverage_at_edge", min(tau03[0], tau03[-1]), r"0.956$ at $\theta = 0$ to")
put(S, "tight_prior_scale", taus[0], r"= 3$. with $\tau =")
put(S, "data_scale", sigma_piv / math.sqrt(n_piv), r"\sigma/\sqrt{n} =")
put(S, "tau1_exact_coverage_at_prior_mean", bayes_exact_coverage(0.0, n_piv, sigma_piv, 1.0, a_piv),
    "coverage drifts from")
put(S, "tau1_exact_coverage_at_edge", bayes_exact_coverage(3.0, n_piv, sigma_piv, 1.0, a_piv),
    r"0.951$ at $\theta = 0$ to")
wald_cov = np.asarray(res["wald_coverage"], dtype=float)
bell_cov = np.asarray(res["bellman_coverage"], dtype=float)
put(S, "wald_spread", wald_cov.max() - wald_cov.min(), r"$\theta$-grid,")
put(S, "bellman_spread", bell_cov.max() - bell_cov.min(), "(Wald) and")
put(S, "wald_mc_standard_error", math.sqrt(wald_exact * (1.0 - wald_exact) / n_sims), "standard errors are")
put(S, "bellman_mc_standard_error", math.sqrt(bellman_exact * (1.0 - bellman_exact) / n_sims), "0.0049$ and")
put(S, "bellman_markov_slack", bellman_exact - wald_exact, "- 0.95 =")

# %% [markdown]
# ## Bayesian undercoverage across the true mean and the prior scale
#
# The full 9 x 6 grid of true means and prior scales at n = 100, alpha = 0.05, with 5000 Monte
# Carlo replicates per pair.

# %%
BAY = load("bayesian_undercoverage_grid.json")
S = "bayesian-undercoverage"
bc = BAY["cells"]
assert len(bc) == 54
bell = np.array([c["bellman_coverage"] for c in bc])
wald = np.array([c["wald_coverage"] for c in bc])
put(S, "alpha", BAY["alpha"], [r"$n = 100$, $\alpha =", r"0.994$ at $\alpha="])
put_group(S, "bellman_min_coverage_bound", {"value": floor_to(bell.min(), 3), "extremum": bell.min()},
          r"empirical coverage $\ge")
put(S, "bellman_exact_coverage", 1.0 - 2.0 * stats.norm.cdf(-z_star(BAY["alpha"])), r"2\Phi(-z_*) \approx")
put_group(S, "wald_min_coverage_bound", {"value": floor_to(wald.min(), 2), "extremum": wald.min()},
          r"while Wald achieves $\ge")
edge = [c["bayes_coverage"] for c in bc if c["tau"] == 0.1 and abs(c["theta"]) == 3.0]
assert len(edge) == 2
put(S, "bayes_coverage_tight_prior_edge", max(edge), "coverage drops to")
put(S, "tight_prior_scale", min(BAY["tau_grid"]), r"0.000$ at $\tau =")
conflict = [c for c in bc if c["tau"] > 0]
rho = stats.spearmanr([c["conflict_ratio_abs"] for c in conflict], [c["bayes_coverage"] for c in conflict])
assert abs(float(rho.statistic) - BAY["monotone_decline_in_conflict_spearman_rho"]) < 1e-12
put(S, "spearman_coverage_vs_conflict", rho.statistic, "(Spearman correlation")
at10 = [(c["bayes_coverage"], c["wald_coverage"]) for c in bc if c["tau"] == 10.0]
gap10 = max(abs(b - w) for b, w in at10)
# The tolerance of the consistency check at the widest prior scale, fixed before the run; the
# largest gap it bounds is recorded beside it.
assert gap10 < 0.05
put_group(S, "tau10_consistency_tolerance", {"value": 0.05, "largest_gap": gap10}, r"\text{coverage}| <")

# %% [markdown]
# ## The coverage landscape for a proportion
#
# Coverage of a set for the binomial proportion is an exact finite sum over the counts, so the
# landscape is an enumeration with no seed. The stored run holds its summaries; the curves are
# recomputed here with the same finite sums and checked against those summaries before they are
# drawn. The five minimum coverages are computed below from the same sums; the other numbers of the
# section are read from the stored run.

# %%
LAND = load("coverage_landscape_summary.json")
n_a = LAND["n_frontier"]
assert LAND["p_grid_panel_a"] == [0.005, 0.5, 200] and LAND["alpha"] == cb.ALPHA
ps_a = np.linspace(0.005, 0.5, 200)
ns_b = np.unique(np.geomspace(8, 500, 22).round().astype(int)).tolist()
cis = cb.cis_for_n(n_a, cb.ALPHA)
cov_a = {m: cb.coverage_interval(ps_a, n_a, cis[m]) for m in cb.INTERVALS}
fc = cb.fiber_coverage(ps_a, n_a, cb.ALPHA)
cov_a[cb.FIBER] = fc["coverage"]
ps_b, ns_b_arr, grid_b = cb.wald_coverage_plane(cb.ALPHA, ns_b, ngrid=90)

worst = 0.0
for m, v in [*((m, cov_a[m]) for m in cb.PLOTTED), (f"{cb.FIBER}, calibrated threshold", fc["coverage_calibrated"])]:
    fresh = {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()), "mean": float(v.mean())}
    for k, x in fresh.items():
        worst = max(worst, abs(x - LAND["coverage_panel_a"][m][k]))
worst = max(worst, abs(float((grid_b < 0).mean()) - LAND["frac_wald_cells_undercover"]))
assert worst <= 1e-12, worst
print(f"recomputed coverages match the stored run; max |diff| {worst:.2e}")

# %%
LAND_LABEL = {cb.FIBER: METHOD_LABEL["bellman"], cb.CHERNOFF: "Chernoff (relative-entropy) interval",
              "Wald": "Wald", "Wilson": "Wilson", "Hoeffding": "Hoeffding"}
LAND_COLOR = {cb.FIBER: METHOD_COLOR["bellman"], cb.CHERNOFF: cb.STYLE[cb.CHERNOFF],
              "Wald": METHOD_COLOR["wald"], "Wilson": "#56B4E9", "Hoeffding": METHOD_COLOR["hoeffding"]}
LAND_MARKER = {cb.FIBER: METHOD_MARKER["bellman"], "Wald": METHOD_MARKER["wald"]}
LAND_LINE = {cb.CHERNOFF: ":", "Wilson": "-."}
TEXT_WIDTH_IN = 6.5  # the paper's text width; the figure is placed at scale 1.000
HOUSE_STYLE = {
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.8, "lines.linewidth": 1.4,
    "axes.grid": False, "savefig.dpi": 200, "savefig.bbox": None, "pdf.fonttype": 42,
}
with matplotlib.rc_context(HOUSE_STYLE):
    alpha = cb.ALPHA
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.35),
                                   gridspec_kw={"width_ratios": [1.05, 1.15]})
    ax0.axhspan(0.80, 1 - alpha, color="#D55E00", alpha=0.07, zorder=0)
    ax0.axhline(1 - alpha, color="#555555", lw=1.0, ls="--", zorder=1)
    for m in cb.PLOTTED:
        ax0.plot(ps_a, cov_a[m], color=LAND_COLOR[m], lw=1.7 if m == cb.FIBER else 1.3,
                 marker=LAND_MARKER.get(m), markevery=(3 if m == cb.FIBER else 11, 23), ms=3.2,
                 label=LAND_LABEL[m], zorder=5 if m == cb.FIBER else 3, ls=LAND_LINE.get(m, "-"))
    ax0.text(0.495, 0.8215, "shaded: under-covers 95%", ha="right", va="bottom", fontsize=8,
             color="#D55E00")
    ax0.set_xlabel(r"true proportion $p$")
    ax0.set_ylabel("coverage")
    ax0.set_xlim(0.0, 0.5)
    ax0.set_ylim(0.82, 1.006)
    ax0.set_title(f"(a) who is valid, where ($n={n_a}$)", fontsize=9)
    ax0.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.42, -0.19), ncol=2,
               frameon=False, handletextpad=0.4, columnspacing=1.0, labelspacing=0.3)
    clip = 0.12
    im = ax1.pcolormesh(ps_b, ns_b_arr, grid_b, cmap="RdBu", vmin=-clip, vmax=clip, shading="auto")
    ax1.set_yscale("log")
    ax1.set_yticks([10, 30, 100, 300])
    ax1.set_yticklabels(["10", "30", "100", "300"])
    ax1.set_xlabel(r"true proportion $p$")
    ax1.set_ylabel(r"sample size $n$ (log)")
    ax1.set_title("(b) Wald $-$ nominal: red under-covers", fontsize=9)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03, extend="min")
    cbar.set_label("coverage $-$ 0.95", fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    save_pdf(fig, "coverage-landscape-fixed-tilt.pdf")

# %% [markdown]
# Each minimum coverage below is the infimum of the exact coverage over p in [0.005, 0.5], including
# both one-sided limits at every interval endpoint.

# %%
lo_a, hi_a = float(ps_a[0]), float(ps_a[-1])
covered = {m: cb.interval_covered(cis[m]) for m in cb.INTERVALS}
covered[cb.FIBER] = cb.fiber_covered(n_a, cb.ALPHA)
jumps = {m: cb.interval_jumps(cis[m]) for m in cb.INTERVALS}
jumps[cb.FIBER] = cb.fiber_jumps(n_a, cb.ALPHA, lo_a, hi_a)
finer = cb.fiber_jumps(n_a, cb.ALPHA, lo_a, hi_a, ngrid=200001)
assert finer.size == jumps[cb.FIBER].size and np.abs(finer - jumps[cb.FIBER]).max() < 1e-12
SIDE = {"at": "at p =", "below": "as p rises to", "above": "as p falls to"}
STEP = {"at": 0.0, "below": -1e-9, "above": 1e-9}
inf_cov = {}
for m in [*cb.PLOTTED, "Clopper-Pearson"]:
    # On the 200 plotted proportions alone the same sums give the plotted curve, whose minimum is
    # matched to the stored run by the check above.
    on_grid = cb.coverage_at(ps_a, n_a, covered[m])
    assert (on_grid == cov_a[m]).all(), m
    low, at_p, side = cb.coverage_infimum(n_a, covered[m], jumps[m], lo_a, hi_a)
    near = cb.coverage_at(np.array([at_p + STEP[side]]), n_a, covered[m])[0]
    assert low <= on_grid.min() and -1e-12 <= near - low < 1e-6, (m, low, near)
    inf_cov[m] = low
    print(f"{m}: infimum {low:.10f} {SIDE[side]} {at_p:.10f}; "
          f"minimum over the plotted grid {on_grid.min():.10f}")
# Clopper-Pearson covers at least 1 - alpha at every p: a known answer for the computation.
assert inf_cov["Clopper-Pearson"] >= 1 - cb.ALPHA

# %%
S = "coverage-landscape-proportion"
cp = LAND["coverage_panel_a"]
put(S, "fiber_min_coverage", inf_cov[cb.FIBER], "at $n=50$ being")
put(S, "chernoff_min_coverage", inf_cov[cb.CHERNOFF], "reaches down to")
put(S, "wald_min_coverage", inf_cov["Wald"], "Wald collapses to")
put(S, "wald_undercover_share", LAND["frac_wald_cells_undercover"], "boundary and under-covers on")
put(S, "wilson_min_coverage", inf_cov["Wilson"], "still dips to")
put(S, "hoeffding_min_coverage", inf_cov["Hoeffding"], "throughout (minimum")
widths = {k: np.asarray(v, dtype=float) for k, v in LAND["mean_width_at_n50_by_p"].items()}
ratio_markov = np.median(widths[f"{cb.FIBER}, markov threshold, lebesgue"] / widths["Clopper-Pearson"])
ratio_calib = np.median(widths[f"{cb.FIBER}, calibrated threshold, lebesgue"] / widths["Clopper-Pearson"])
stored = LAND["width_ratio_to_clopper_pearson_over_p_grid"]
assert abs(ratio_markov - stored[f"{cb.FIBER}, markov threshold, lebesgue"]["median"]) < 1e-12
assert abs(ratio_calib - stored[f"{cb.FIBER}, calibrated threshold, lebesgue"]["median"]) < 1e-12
put(S, "fiber_width_over_clopper_pearson_median", ratio_markov, "at $n = 50$ it is")
calib_cov = cp[f"{cb.FIBER}, calibrated threshold"]
put_group(S, "calibrated_fiber_coverage_range", {"low": calib_cov["min"], "high": calib_cov["max"]},
          "fiber covers between")
put(S, "calibrated_fiber_width_over_clopper_pearson_median", ratio_calib, "and $1.000$ at")

# %% [markdown]
# ## The information-budget ledger across constructions
#
# Eight named constructions on the binomial proportion at alpha = 0.05, every coverage an
# enumeration over the counts. The stored rows give, for each construction and configuration,
# the realized non-coverage q, the nats used, the margin against the budget log(1/alpha), the
# widths relative to Clopper-Pearson and the probability that the set is not an interval.

# %%
LED = load("budget_ledger.json")
budget = LED["budget_nats"]
assert abs(budget - math.log(1.0 / LED["alpha"])) < 1e-15
MARKOV = "budget fiber, Markov threshold"
CALIB = "budget fiber, calibrated threshold"
# MARKOV and CALIB are the stored names in budget_ledger.json; the figure and the table print them as PRINTED.
PRINTED = {MARKOV: "Bellman fiber, Markov threshold", CALIB: "Bellman fiber, calibrated threshold"}
TRAJ_NS = LED["trajectory_ns"]
ALPHA_LED = LED["alpha"]
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "vermillion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "yellow": "#F0E442", "black": "#000000"}
traj = LED["trajectory_margins_nats"]

# The figure is drawn at the width at which the paper prints it, 0.86 of the 6.5 in text width, so that every
# string prints at the size set here.
fig, ax = plt.subplots(figsize=(0.86 * 6.5, 3.42), layout="constrained")
style_led = {"Hoeffding": OI["vermillion"], "Bernstein": OI["orange"],
             MARKOV: OI["purple"], "Clopper-Pearson": OI["blue"],
             CALIB: METHOD_COLOR["calibrated"], "Wilson score": OI["sky"],
             "Wald": OI["black"], "Agresti-Coull": OI["yellow"]}
for nm, ys in traj.items():
    ax.plot(TRAJ_NS, ys, marker=METHOD_MARKER["calibrated"] if nm == CALIB else "o",
            lw=1.8, ms=5, color=style_led.get(nm, "grey"),
            label=PRINTED.get(nm, nm), ls="--" if nm in ("Wald", "Wilson score") else "-")
ax.axhline(0.0, color="k", lw=1.0)
# The labels and the legend sit in empty space, clear of every curve and marker at print size: the zero
# line's label above the line at the left edge, the under-coverage label below the line at the right, and
# the legend above the axes.
ax.text(0.01, 0.465, "budget attained", fontsize=9, va="bottom", transform=ax.get_yaxis_transform())
ax.text(TRAJ_NS[-1], -0.7, "under-coverage (invalid)", fontsize=9, va="top", ha="right", color=OI["vermillion"])
ax.set_xscale("log")
ax.set_xticks(TRAJ_NS)
ax.set_xticklabels([str(v) for v in TRAJ_NS])
ax.set_xlabel("sample size $n$")
ax.set_ylabel(r"margin $\log(\alpha/q)$  (nats)")
# At 8 pt the legend's four columns are wider than the axes, so it is placed as the figure's legend and the axes
# keep their full width.
fig.legend(fontsize=8, ncol=4, frameon=False, loc="outside upper center", handlelength=1.5, handletextpad=0.4,
           columnspacing=1.0)
ax.grid(alpha=0.25, lw=0.5)
save_pdf(fig, "budget-shortfall-trajectory.pdf")

# %%
H = {r["name"]: r for r in LED["headline_rows"]}
assert (LED["headline_cell"]["n"], LED["headline_cell"]["p"]) == (50, 0.1)
LEDGER_ROWS = [  # printed name, printed implied prior or surrogate, stored name
    ("Hoeffding", "range-only least-favorable", "Hoeffding"),
    ("Bernstein", "variance-capped sub-exponential", "Bernstein"),
    ("Bellman fiber, Markov threshold", r"exact CGF, $1/\alpha$", MARKOV),
    ("Clopper--Pearson", "classical exact lattice inversion", "Clopper-Pearson"),
    ("Agresti--Coull", "Beta pseudocount", "Agresti-Coull"),
    ("Wilson score", "quadratic rate approximation", "Wilson score"),
    ("Bellman fiber, calibrated threshold", "exact CGF, calibrated at each candidate", CALIB),
    ("Wald", "Gaussian conjugate (asymptotic)", "Wald"),
]
valid_rows = [r for _, _, r in LEDGER_ROWS if H[r]["valid"]]
assert [H[r]["shortfall_nats"] for r in valid_rows] == sorted((H[r]["shortfall_nats"] for r in valid_rows), reverse=True)
# The column types are the kernel's own: the frozen NeurIPS variant reads this table and does not load the
# array package. Each p cell opens with the \raggedright or \raggedleft that >{...} put there, so the table
# prints as before.
RAGGED, RAGGED_LEFT = r"\raggedright ", r"\raggedleft "
lines = [r"\begin{tabular}{@{}p{0.20\linewidth}p{0.25\linewidth}rrrrp{0.08\linewidth}c@{}}",
         r"\toprule",
         rf"{RAGGED}Construction & {RAGGED}Implied prior or surrogate & $q$ & used & margin~$\downarrow$ "
         rf"& width~$\downarrow$ & {RAGGED_LEFT}not an interval & valid \\",
         r"\midrule"]
# A rule between every two body rows: four rows wrap at print size, and without a rule a wrapped line can be
# read as the next row's.
for k, (printed, prior, name) in enumerate(LEDGER_ROWS):
    r = H[name]
    if k > 0:
        lines.append(r"\midrule")
    disc = "0" if r["p_disconnected"] == 0 else fmt(r["p_disconnected"], 3)
    valid = "yes" if r["valid"] else r"\textbf{no}"
    lines.append(f"{RAGGED}{printed} & {RAGGED}{prior} & ${fmt(r['q'], 5)}$ & ${fmt(r['spend_nats'], 3)}$ & "
                 f"${fmt(r['shortfall_nats'], 3)}$ & ${fmt(r['w_vs_clopper_pearson'], 3)}$ & {RAGGED_LEFT}${disc}$ & "
                 f"{valid} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write_table("budget-ledger-across-constructions.tex", "\n".join(lines))

# %%
S = "information-budget-ledger-across-constructions"
MAIN_TEXT = "confidence_with_information_submission"  # the stem of the main text
put(S, "alpha", ALPHA_LED, [r"binomial proportion at $\alpha =", r"0.1$, $\alpha =", r"0.1)$ at $\alpha ="])
put(S, "budget_nats", budget, ["where the budget is", "against the budget of"])
put(S, "headline_p", LED["headline_cell"]["p"], "$n = 50$, $p =")
put(S, "trajectory_p", LED["trajectory_p"], "Bernoulli$(")
put(S, "hoeffding_width_over_clopper_pearson", H["Hoeffding"]["w_vs_clopper_pearson"],
    ["granted by its level and is", "they are"])
classical = {H[r]["q"] for r in ("Clopper-Pearson", "Agresti-Coull", "Wilson score")}
assert len(classical) == 1
put(S, "classical_q", classical.pop(), "share $q =")
put(S, "hoeffding_margin_share_of_budget", H["Hoeffding"]["shortfall_nats"] / budget, "Hoeffding at a margin of")
put(S, "bernstein_margin_share_of_budget", H["Bernstein"]["shortfall_nats"] / budget, "budget and Bernstein at")
put(S, "bernstein_width_over_clopper_pearson", H["Bernstein"]["w_vs_clopper_pearson"], "2.13$ and")
put(S, "markov_fiber_margin_share_of_budget", H[MARKOV]["shortfall_nats"] / budget, "leaves a margin of")
put(S, "markov_fiber_width_over_clopper_pearson", H[MARKOV]["w_vs_clopper_pearson"], "92\\%$ and is $")
put(S, "calibrated_fiber_margin_nats", H[CALIB]["shortfall_nats"], "threshold fiber leaves a margin of")
put(S, "calibrated_fiber_margin_share_of_budget", H[CALIB]["shortfall_nats"] / budget, "0.15$ nats,")
classical_margin = {H[r]["shortfall_nats"] for r in ("Clopper-Pearson", "Agresti-Coull", "Wilson score")}
assert len(classical_margin) == 1
put(S, "classical_margin_nats", classical_margin.pop(), "of the budget, against the")
excess = abs(H[CALIB]["w_vs_clopper_pearson"] - 1.0)
put_group(S, "calibrated_fiber_width_within_bound", {"value": ceil_to(excess, 2), "extremum": excess},
          "its width is within")
fibers = (MARKOV, CALIB)
assert H[MARKOV]["p_disconnected"] == H[CALIB]["p_disconnected"]
put(S, "fiber_not_interval_probability", H[CALIB]["p_disconnected"], "configuration: with probability")
fiber_rows = [r for r in LED["all_binomial_rows"] if r["name"] in fibers]
assert len(fiber_rows) == 10
# "the component containing the point estimate is within 1.5% of the Lebesgue width in every configuration":
# the largest shortfall 1 - w_component / w_lebesgue over the ten fiber rows, rounded up at 3 decimals, with
# the extremum beside it. The stored widths locate each edge of a set on a grid of 40,000 cells, which
# understates the largest shortfall, so both widths are taken here from the sets with every edge located by
# bisection. A grid of half the density gives the same shortfalls, and the stored widths agree with these
# to within 0.1%.
FIBER_RULE = {MARKOV: "markov", CALIB: "calibrated"}
fiber_cfgs = sorted({(r["n"], r["p"]) for r in fiber_rows})
exact_sets = {c: fs.fiber_set_widths(*c, ALPHA_LED) for c in fiber_cfgs}
half_grid = {c: fs.fiber_set_widths(*c, ALPHA_LED, per_decade=250, step=2e-5) for c in fiber_cfgs}
shortfalls = []
for r in fiber_rows:
    e = exact_sets[(r["n"], r["p"])][FIBER_RULE[r["name"]]]
    assert abs(e["shortfall"] - half_grid[(r["n"], r["p"])][FIBER_RULE[r["name"]]]["shortfall"]) < 1e-12
    assert abs(e["w_lebesgue"] / r["w_lebesgue"] - 1) < 1e-3 and abs(e["w_component"] / r["w_component"] - 1) < 1e-3
    shortfalls.append(e["shortfall"])
shortfall_share = max(shortfalls)
put_group(S, "component_within_lebesgue_bound", {"value": ceil_to(shortfall_share, 3), "extremum": shortfall_share},
          "point estimate is within")
assert TRAJ_NS[-1] == 320
put(S, "calibrated_fiber_margin_at_largest_n", traj[CALIB][-1], "80$ and is $")
# "the calibrated-threshold fiber's margin is below 0.51 nats at every plotted size from n = 40": the
# largest margin over those sizes, rounded up at 2 decimals (an upper bound), with the extremum beside it.
m40 = max(m for n_, m in zip(TRAJ_NS, traj[CALIB]) if n_ >= 40)
put_group(S, "calibrated_fiber_margin_bound_from_n40", {"value": ceil_to(m40, 2), "extremum": m40},
          ["fiber's margin is below $", "fiber comes within $"])
# The limits as n grows of the majorants' margins log(alpha/q_n) at p = trajectory_p. By the central limit
# theorem q_n tends to 2 Phi_bar(z), with z the radius over the standard error sqrt(p (1 - p) / n):
# z = sqrt(log(2/alpha)/2) / sqrt(p (1 - p)) for Hoeffding's radius sqrt(log(2/alpha) / (2n)), and
# z = sqrt(2 log(2/alpha)) for Bernstein's sqrt(2 p (1 - p) log(2/alpha) / n) + 2 log(2/alpha) / (3n).
L2_LED = math.log(2 / ALPHA_LED)
SD_LED = math.sqrt(LED["trajectory_p"] * (1 - LED["trajectory_p"]))
put(S, "hoeffding_margin_limit_nats", math.log(ALPHA_LED / (2 * stats.norm.sf(math.sqrt(L2_LED / 2) / SD_LED))),
    "hoeffding's margin tends to $")
put(S, "bernstein_margin_limit_nats", math.log(ALPHA_LED / (2 * stats.norm.sf(math.sqrt(2 * L2_LED)))),
    "nats and bernstein's to $")
calib_rows = [r for r in LED["all_binomial_rows"] if r["name"] == CALIB]
assert len(calib_rows) == 5
leb = np.array([r["w_lebesgue_vs_clopper_pearson"] for r in calib_rows])
comp = np.array([r["w_component_vs_clopper_pearson"] for r in calib_rows])
disc = np.array([r["p_disconnected"] for r in calib_rows])
put_group(S, "calibrated_fiber_lebesgue_width_range", {"low": leb.min(), "high": leb.max()},
          "Lebesgue width lies between")
put_group(S, "calibrated_fiber_component_width_range", {"low": comp.min(), "high": comp.max()},
          "point estimate between")
# "not intervals with probability $0.65$ to $1.00$", or "is not an interval lies between $0.65$ and $1.00$",
# in this section and in the main text.
put_group(S, "calibrated_fiber_not_interval_range", {"low": disc.min(), "high": disc.max()},
          ["not intervals with probability", "is not an interval lies between"], within=(MAIN_TEXT,))
assert int((leb < 1).sum()) == 4 and int((leb > 1).sum()) == 1
for name, invalid in (("Wald", 5), ("Wilson score", 2), ("Agresti-Coull", 1)):
    assert sum(1 for r in LED["all_binomial_rows"] if r["name"] == name and not r["valid"]) == invalid

# %% [markdown]
# ## Real-data width at matched empirical coverage
#
# Five real columns treated as finite populations, subsamples of n = 25 and 100 drawn without
# replacement, 8 seeds of 1500 subsamples per configuration; every method's level tuned so its
# realized coverage is 1 - alpha. The stored records hold each configuration's per-method tuning
# status, mean half-width and its across-seed standard error.

# %%
MC = load("matched_coverage_widths.json")
recs = MC["records"]
assert len(recs) == 10
Z_KNOWN = "known-sigma z"
FIB_KNOWN = "fiber, known scale"
FIB_PLUGIN = "fiber, plug-in"
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "vermillion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "black": "#000000", "yellow": "#F0E442"}

ref = FIB_PLUGIN
usable = [r for r in recs if r.get(f"{ref}__status") == "tuned" and np.isfinite(r[f"{ref}__mean_width"])]
# The figure is drawn at the width at which the paper prints it, 0.92 of the 6.5 in text width, so that every
# string prints at the size set here.
fig, ax = plt.subplots(figsize=(0.92 * 6.5, 3.13))
short = {"california:MedInc": "MedInc", "california:AveOccup": "AveOccup", "diabetes:bmi": "bmi",
         "breast_cancer:mean area": "area", "wine:malic_acid": "malic"}
labels = [f"n={r['n']}" for r in usable]
xpos = np.arange(len(usable))
plot = [("Wald-t", "Wald-t", OI["black"]), ("bootstrap-pct", "bootstrap", OI["sky"]),
        (Z_KNOWN, r"known-$\sigma$ $z$", OI["orange"]), (FIB_KNOWN, "fiber, known scale", OI["green"]),
        ("untuned_fiber_plugin", "fiber, plug-in, Markov threshold", OI["purple"])]
wdt = 0.8 / len(plot)
top = 1.8
for j, (key, lab, col) in enumerate(plot):
    ok = [r.get(f"{key}__status", "untuned_reference") in ("tuned", "untuned_reference")
          and np.isfinite(r[f"{key}__mean_width"]) for r in usable]
    vals = np.array([r[f"{key}__mean_width"] / r[f"{ref}__mean_width"] if o else np.nan
                     for r, o in zip(usable, ok, strict=True)])
    errs = np.array([(r[f"{key}__se_width"] / r[f"{ref}__mean_width"])
                     if o and np.isfinite(r[f"{key}__se_width"]) else 0.0 for r, o in zip(usable, ok, strict=True)])
    xs_j = xpos + (j - (len(plot) - 1) / 2) * wdt
    ax.bar(xs_j, np.minimum(vals, top), wdt, yerr=np.where(vals > top, 0.0, errs), capsize=2,
           color=col, label=lab)
    for xj, v in zip(xs_j, vals, strict=True):
        if np.isfinite(v) and v > top:
            ax.text(xj, top, f"{v:.3g}", rotation=90, ha="center", va="top", fontsize=8, color="white")
ax.axhline(1.0, color="k", lw=1.0, ls="--")
ax.set_ylim(0.0, top)
ax.set_xticks(xpos)
ax.set_xticklabels(labels, fontsize=8)
# Each column's name once, centered under its sample sizes: printed under each bar group at 8 pt, the longest
# name would run into its neighbor's.
pops = [r["population"] for r in usable]
for pop in dict.fromkeys(pops):
    at = [x for x, p in zip(xpos, pops, strict=True) if p == pop]
    ax.annotate(short.get(pop, pop), xy=(float(np.mean(at)), 0.0), xycoords=("data", "axes fraction"),
                xytext=(0, -17), textcoords="offset points", ha="center", va="top", fontsize=8)
ax.set_ylabel("mean half-width / plug-in fiber", fontsize=9)
ax.tick_params(labelsize=8)
ax.legend(fontsize=8, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2))
fig.tight_layout()
save_pdf(fig, "matched-coverage-widths-plugin.pdf")

# %%
# Width ratios against a reference, formed only where the reference tunes and the method tunes
# (or is an untuned reference), as the run summarized them.
RATIO_METHODS = ["Wald-t", "bootstrap-pct", Z_KNOWN, FIB_KNOWN, FIB_PLUGIN, "untuned_fiber_known"]


def ratio_values(refm: str, m: str) -> list[float]:
    v = []
    for r in recs:
        rv = r.get(f"{refm}__mean_width", float("nan"))
        if r.get(f"{refm}__status") != "tuned" or not np.isfinite(rv):
            continue
        w = r.get(f"{m}__mean_width", float("nan"))
        st = r.get(f"{m}__status", "untuned_reference")
        if np.isfinite(w) and st in ("tuned", "untuned_reference"):
            v.append(w / rv)
    return v


for refm, key in ((FIB_KNOWN, "width_ratio_vs_known_scale_fiber"), (FIB_PLUGIN, "width_ratio_vs_plugin_fiber")):
    for m in RATIO_METHODS:
        v = ratio_values(refm, m)
        s = MC[key][m]
        assert len(v) == s["n_cells"]
        assert abs(np.median(v) - s["median"]) < 1e-12 and abs(min(v) - s["min"]) < 1e-12
        assert abs(max(v) - s["max"]) < 1e-12

POP_LABEL = {"california:MedInc": r"california \texttt{MedInc}", "diabetes:bmi": r"diabetes \texttt{bmi}",
             "breast_cancer:mean area": r"breast-cancer \texttt{mean area}",
             "wine:malic_acid": r"wine \texttt{malic\_acid}"}
TABLE_METHODS = ["Wald-t", "bootstrap-pct", Z_KNOWN, FIB_PLUGIN, "untuned_fiber_known"]
tuned = [r for r in recs if r[f"{FIB_KNOWN}__status"] == "tuned"]
assert len(tuned) == 7
lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Population (column), $n$ & skew & Wald-$t$ & bootstrap & known-$\sigma$ $z$ & fiber, plug-in "
         r"& fiber at $1/\alpha$ \\", r"\midrule"]
cols = {m: [] for m in TABLE_METHODS}
for r in tuned:
    ratios = []
    for m in TABLE_METHODS:
        assert r.get(f"{m}__status", "untuned_reference") in ("tuned", "untuned_reference")
        x = r[f"{m}__mean_width"] / r[f"{FIB_KNOWN}__mean_width"]
        cols[m].append(x)
        ratios.append(f"${fmt(x, 3)}$")
    lines.append(f"{POP_LABEL[r['population']]}, $n={r['n']}$ & ${fmt(r['pop_skew'], 2)}$ & " + " & ".join(ratios) + r" \\")
lines.append(r"\midrule")
lines.append("median & & " + " & ".join(f"${fmt(np.median(cols[m]), 3)}$" for m in TABLE_METHODS) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write_table("real-data-width-matched-coverage.tex", "\n".join(lines))

# %%
S = "real-data-width-matched-empirical"
known = MC["width_ratio_vs_known_scale_fiber"]
plugin = MC["width_ratio_vs_plugin_fiber"]
put(S, "tuned_coverage_target", 1.0 - MC["alpha"], "tuned to realized coverage")
put(S, "wald_t_over_known_scale_fiber_median", known["Wald-t"]["median"], "where it tunes, by a median factor")
put(S, "wald_t_over_known_scale_fiber_max", known["Wald-t"]["max"], "1.052$ and by as much as")
put(S, "bootstrap_over_known_scale_fiber_median", known["bootstrap-pct"]["median"], "percentile bootstrap by a median")
put(S, "known_sigma_z_over_known_scale_fiber_median", known[Z_KNOWN]["median"], "in each of them, by a median factor")
put(S, "wald_t_over_plugin_fiber_median", plugin["Wald-t"]["median"], "narrower in all nine, at a median")
put(S, "wald_t_over_plugin_fiber_min", plugin["Wald-t"]["min"], "width and as little as")
put(S, "bootstrap_over_plugin_fiber_median", plugin["bootstrap-pct"]["median"], "where both tune, at a median")
put(S, "untuned_over_tuned_known_scale_fiber_median", known["untuned_fiber_known"]["median"], "Markov threshold is")
skew = {r["population"]: r["pop_skew"] for r in recs}
put(S, "heavy_tail_column_skew", skew["california:AveOccup"], "population skew is")
assert known["Wald-t"]["n_cells"] == 7 and plugin["Wald-t"]["n_cells"] == 9 and plugin["bootstrap-pct"]["n_cells"] == 7

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
