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
# # Sequential monitoring: A/B tests, a clinical trial with interim looks, and exact-CGF substitution
#
# This notebook draws the figures, writes the results table and records the numbers of the paper's
# sections "A/B detection-time scaling on Bernoulli data", "A/B testing with continuous monitoring
# (Bernoulli)", "Sequential clinical-trial monitoring (simulated, K interim looks)" and "Principal-CGF
# substitution exactness across three exponential families". It reads only the stored results in
# `../results/sequential_monitoring/`; it runs no experiment and needs no GPU. It finishes in a few
# seconds on a CPU.
#
# The stored results are the summaries of four runs: an A/B detection study on Bernoulli, Gaussian and
# Poisson data with eleven geometric looks (300 runs per lift, 10,000 at no lift); an A/B monitoring
# study with 100 looks on Bernoulli data and on Gaussian data with known variance; a two-arm trial whose
# Type-I error, power and expected sample size are computed exactly by recursive numerical integration
# at seven numbers of looks; and the coverage and half-widths of four confidence constructions over 54
# configurations of three exponential families, computed without simulation, with stress scans.
#
# Figures go to `../figures/sequential_monitoring/`, saved without a timestamp, so a rerun with the
# versions pinned in `../requirements.txt` writes the same bytes. The table goes to
# `../tables/sequential_monitoring/` as its `tabular` alone. Every number the paper prints in these
# sections is written to `../results/numbers_sequential_monitoring.json` at full precision, with the
# words printed just before it (`at`) and the part of the paper that prints it (`_in`), so a value counts
# only where the paper reports it. A sentence that states a bound ("at least", "within", "up to") is
# recorded as the measured extremum rounded toward the bound at the printed precision, with the extremum
# beside it.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
TOPIC = "sequential_monitoring"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/<topic>/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def save_pdf(fig, name: str, **kw) -> None:
    fig.savefig(FIG / name, metadata={"CreationDate": None}, **kw)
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
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'exceeds' or 'at least'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'within' or 'at most'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def wilson(k: int, n: int, z: float) -> tuple[float, float]:
    """The Wilson score interval for k successes in n trials at the normal quantile z."""
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2.0 * n)
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (c - h) / d, (c + h) / d


def fresh_style(rc: dict | None = None) -> None:
    """Start each figure from Matplotlib's defaults, as each drawing script did in its own process."""
    matplotlib.rcdefaults()
    if rc:
        plt.rcParams.update(rc)


# %% [markdown]
# ## The stored results

# %%
AB_SCALING = load("ab_detection_scaling_results.json")
AB_MONITOR = load("ab_monitoring_results.json")
TRIAL = load("clinical_trial_looks_results.json")
CGF = load("cgf_substitution_results.json")
print("A/B detection study:", len(AB_SCALING["cells"]), "cells;", "A/B monitoring study:",
      sum(len(v) for v in AB_MONITOR["cells"].values()), "substrate-lift cells;",
      "trial:", len(TRIAL["K_list"]), "look counts;", "CGF substitution:", len(CGF["cells"]), "configurations")

# The 95% Wilson intervals stored with every rejection rate are the score intervals at the normal
# quantile for 0.975; recomputing them from the stored counts confirms the level the captions print.
WILSON_LEVEL = 0.95
Z_WILSON = float(stats.norm.ppf(0.5 + WILSON_LEVEL / 2.0))
for c in AB_SCALING["cells"]:
    for m, r in c["by_method"].items():
        lo, hi = wilson(r["n_detected"], r["n_reps"], Z_WILSON)
        assert abs(lo - r["detection_rate_wilson95"][0]) < 1e-12 and abs(hi - r["detection_rate_wilson95"][1]) < 1e-12, (c["dist"], c["delta"], m)
for sub, by_lift in AB_MONITOR["cells"].items():
    for lift, by_m in by_lift.items():
        for m, r in by_m.items():
            lo, hi = wilson(r["n_reject"], r["n_reps"], Z_WILSON)
            assert abs(lo - r["reject_rate_wilson95"][0]) < 1e-12 and abs(hi - r["reject_rate_wilson95"][1]) < 1e-12, (sub, lift, m)
print(f"Wilson intervals recomputed at z = {Z_WILSON:.12f}: all stored intervals agree")

# %% [markdown]
# ## A/B detection-time scaling on Bernoulli data
#
# Two arms on Bernoulli data with control rate 0.05, six lifts and no lift, a budget of 102,400
# observations per arm and eleven geometric looks. Four members are calibrated from the null law alone;
# four reference rules run on the same draws. The figure shows the Bernoulli cells: mean detection time
# (counting the budget for runs that never detect), detection rate by the budget, and the Type-I error at
# no lift with its 95% Wilson interval.

# %%
STEM_SCALING = "ab-detection-time-scaling"
DIST = "bernoulli"
ALPHA_S = AB_SCALING["alpha"]
M_KT, M_FT, M_GM, M_HC, M_BELL = (
    "kt_null_mixture", "fixed_tilt_null", "gaussian_mixture_plugin", "hedged_capital", "bellman")
STYLE_S = {M_KT: ("#D55E00", "D", "-"), M_FT: ("#E69F00", "v", "-"), M_GM: ("#0072B2", "o", "-"),
           M_HC: ("#009E73", "s", "-"), M_BELL: ("#444444", "x", "--")}
LABEL_S = {M_KT: "Markov-threshold KT mixture, exact null law",
           M_FT: "Markov-threshold fiber, tilt fixed at the budget",
           M_GM: "Gaussian-approximation mixture, pooled null variance",
           M_HC: "hedged capital, anytime",
           M_BELL: "one-sided radius at the true-lift variance\n(not anytime-valid)"}
# Small multiplicative offsets on the log lift axis, so members with equal values (detection time near
# the budget at the smallest lifts, detection rate 1 at the largest) stay visible side by side.
DODGE = {M_KT: 0.84, M_FT: 0.92, M_GM: 1.0, M_HC: 1.085, M_BELL: 1.18}
SHORT = {M_KT: "KT mixture", M_FT: "fixed tilt", M_GM: "Gaussian mixture",
         M_HC: "hedged capital", M_BELL: "one-sided radius"}
# The paper's text block is 6.5 in wide; this figure is authored at 0.99 of it with no tight bounding
# box, so it prints at scale 1 and every point size is the printed size.
TEXT_WIDTH_IN = 6.5
FRAC = 0.99

fresh_style({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
             "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.8, "lines.linewidth": 1.4,
             "axes.grid": False, "savefig.dpi": 200, "savefig.bbox": None, "pdf.fonttype": 42})
cells_s = [c for c in AB_SCALING["cells"] if c["dist"] == DIST]
sub_s = sorted((c for c in cells_s if c["delta"] > 0), key=lambda c: c["delta"])
null_s = next(c for c in cells_s if c["delta"] == 0.0)
deltas_s = [c["delta"] for c in sub_s]
members_s = [m for m in STYLE_S if m in null_s["by_method"]]

fig, axes = plt.subplots(3, 1, figsize=(FRAC * TEXT_WIDTH_IN, 5.7), layout="constrained")
for m in members_s:
    col, mk, ls = STYLE_S[m]
    kw = {"color": col, "marker": mk, "ls": ls, "lw": 1.0, "ms": 4.5, "mfc": "none", "mew": 1.0}
    med = [c["by_method"][m]["restricted_mean_detect_n"] for c in sub_s]
    rate = [c["by_method"][m]["detection_rate"] for c in sub_s]
    xd = np.asarray(deltas_s) * DODGE[m]
    axes[0].plot(xd, med, label=LABEL_S[m], **kw)
    axes[1].plot(xd, rate, **kw)
ys = np.arange(len(members_s))[::-1]
for y, m in zip(ys, members_s, strict=True):
    r = null_s["by_method"][m]
    lo, hi = r["detection_rate_wilson95"]
    col, mk, _ = STYLE_S[m]
    axes[2].errorbar([r["detection_rate"]], [y],
                     xerr=[[max(r["detection_rate"] - lo, 0.0)], [max(hi - r["detection_rate"], 0.0)]],
                     fmt=mk, color=col, mfc="none", ms=5, mew=1.0, capsize=2.5, lw=1.0)
axes[2].axvline(ALPHA_S, color="k", lw=0.8, ls=":")
axes[2].set_yticks(ys)
axes[2].set_yticklabels([SHORT[m] for m in members_s])
axes[2].set_ylim(-0.6, len(members_s) - 0.4)
axes[2].set_xlim(-0.004, 0.125)
axes[2].set_xlabel(r"Type-I error at $\delta=0$")
axes[0].set_xscale("log")
axes[0].set_yscale("log")
axes[1].set_xscale("log")
axes[1].set_ylim(-0.05, 1.05)
# Plain tick labels at the six design lifts and at powers of ten, so no tick text is an exponent below
# the 8 pt floor.
for ax in axes[:2]:
    ax.set_xticks(deltas_s)
    ax.set_xticklabels([f"{x:g}" for x in deltas_s])
    ax.minorticks_off()
axes[0].set_yticks([1e3, 1e4, 1e5])
axes[0].set_yticklabels(["1,000", "10,000", "100,000"])
axes[0].set_title("Bernoulli")
axes[1].set_xlabel(r"Lift $\delta$")
axes[0].set_ylabel("Mean detection $n$\n(censored at $N$)")
axes[1].set_ylabel("Detection rate by $N$")
for ax in axes:
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False,
           handlelength=2.2, columnspacing=1.2)
save_pdf(fig, "ab-detection-bernoulli.pdf")

# %% [markdown]
# The numbers of this section. The four members calibrated from the null law are the KT mixture and the
# fixed tilt on the exact null law, the Gaussian-approximation mixture and hedged capital; the reference
# rules are the one-sided radius, the always-valid mixture, the look-spaced betting approximation and the
# fixed-horizon Hoeffding radius, all at the true-lift variance.

# %%
by0 = null_s["by_method"]
by_lift_s = {c["delta"]: c["by_method"] for c in sub_s}
NEW_MEMBERS = AB_SCALING["methods_new"]
type1_new = {m: by0[m]["detection_rate"] for m in NEW_MEMBERS}
print("Type-I at no lift, members calibrated from the null law:", type1_new)
print("Type-I at no lift, reference rules:", {m: by0[m]["detection_rate"] for m in AB_SCALING["methods_legacy"]})
assert max(type1_new, key=type1_new.get) == M_HC

# Settings of the design, from the stored configuration.
put(STEM_SCALING, "control_rate", AB_SCALING["theta_a"][DIST], "with control rate")
put(STEM_SCALING, "level_alpha", ALPHA_S, r"$\alpha =")
put_group(STEM_SCALING, "design_lifts", {f"lift_{i}": d for i, d in enumerate(AB_SCALING["deltas"][DIST]) if d > 0},
          "a lift of")
put(STEM_SCALING, "wilson_interval_level", WILSON_LEVEL, [r"$\delta = 0$ with", "of both ends of its"])

# Type-I error at no lift (10,000 runs).
put_group(STEM_SCALING, "null_calibrated_members_type1_range",
          {"low": min(type1_new.values()), "high": max(type1_new.values())}, "from the null law reject between")
put(STEM_SCALING, "betting_approximation_type1", by0["wsr"]["detection_rate"], "betting approximation rejects")
put(STEM_SCALING, "hoeffding_radius_type1", by0["hoeffding"]["detection_rate"], "checked at every look, rejects")
put(STEM_SCALING, "always_valid_mixture_type1", by0["always_valid"]["detection_rate"], "the always-valid mixture rejects")
put(STEM_SCALING, "one_sided_radius_type1", by0[M_BELL]["detection_rate"], "rejects a true null in")

# Detection at a lift of 0.005 (300 runs).
lift_small = 0.005
assert lift_small in by_lift_s
rates_small = {m: by_lift_s[lift_small][m]["detection_rate"] for m in NEW_MEMBERS}
print(f"detection rate by the budget at lift {lift_small}:", rates_small)
assert max(rates_small, key=rates_small.get) == M_FT
put(STEM_SCALING, "fixed_tilt_detection_rate_small_lift", rates_small[M_FT], "it detects in")

# The middle panel's rates: each is over the same number of runs, which the setup states, and both ends of its
# stored 95% Wilson interval lie within a bound of it, which the caption states. The bound is the farthest end from
# a drawn rate, rounded up at two decimals ("within"), with the extremum beside it.
runs_lift = AB_SCALING["n_reps"]["per_original_cell"]
assert {c["n_reps"] for c in sub_s} | {c["by_method"][m]["n_reps"] for c in sub_s for m in members_s} == {runs_lift}
reach = max(max(r["detection_rate"] - r["detection_rate_wilson95"][0], r["detection_rate_wilson95"][1] - r["detection_rate"])
            for c in sub_s for r in (c["by_method"][m] for m in members_s))
print(f"middle panel: {runs_lift} runs at each lift; farthest 95% Wilson end from a drawn rate {reach:.6f}")
put(STEM_SCALING, "runs_per_lift", runs_lift, r"at $\delta = 0$ and")
put_group(STEM_SCALING, "lift_rate_wilson_reach_upper_bound", {"value": ceil_to(reach, 2), "extremum": reach},
          "middle panel lies within")
lift_large = 0.05
print(f"mean detection time at lift {lift_large} (budget for runs that never detect):",
      {m: by_lift_s[lift_large][m]["restricted_mean_detect_n"] for m in NEW_MEMBERS})
print(f"one-sided radius at lift {lift_small}:", by_lift_s[lift_small][M_BELL]["restricted_mean_detect_n"],
      "; always-valid mixture:", by_lift_s[lift_small]["always_valid"]["restricted_mean_detect_n"],
      "; fixed tilt:", by_lift_s[lift_small][M_FT]["restricted_mean_detect_n"])

# %% [markdown]
# The two mixtures' priors at the null, in units of the lift. The KT mixture places Beta(1/2, 1/2) on the
# probability q that a discordant pair favours the treatment arm; the Gaussian-approximation mixture
# places a normal law of variance v0 on the lift standardized by the pooled null standard deviation of a
# difference, sqrt(2 p (1 - p)). With control rate p and treatment rate p + delta,
# q(delta) = (p + delta)(1 - p) / [(p + delta)(1 - p) + p (1 - p - delta)], so dq/d delta = 1 / (4 p (1 - p))
# at delta = 0. Where the two likelihoods agree, the log ratio of the two prior densities is the
# difference in the two mixtures' log evidence.

# %%
p0 = AB_SCALING["theta_a"][DIST]
v0 = AB_SCALING["mixture_v0"]


def q_of_lift(delta: float, p: float) -> float:
    up = (p + delta) * (1.0 - p)
    down = p * (1.0 - p - delta)
    return up / (up + down)


h = 1e-6
dq_numeric = (q_of_lift(h, p0) - q_of_lift(-h, p0)) / (2.0 * h)
dq_closed = 1.0 / (4.0 * p0 * (1.0 - p0))
assert abs(dq_numeric / dq_closed - 1.0) < 1e-8, (dq_numeric, dq_closed)
sigma_null = math.sqrt(2.0 * p0 * (1.0 - p0))
kt_density_per_lift = stats.beta.pdf(0.5, 0.5, 0.5) * dq_closed
gauss_density_per_lift = stats.norm.pdf(0.0, scale=math.sqrt(v0)) / sigma_null
prior_density_ratio = kt_density_per_lift / gauss_density_per_lift
assert abs(prior_density_ratio - 1.0 / math.sqrt(math.pi * p0 * (1.0 - p0))) < 1e-12
print(f"KT prior {kt_density_per_lift:.6f} and Gaussian prior {gauss_density_per_lift:.6f} per unit lift at the null: "
      f"ratio {prior_density_ratio:.6f}, log ratio {math.log(prior_density_ratio):.6f} nats")
put(STEM_SCALING, "kt_over_gaussian_prior_density_at_null", prior_density_ratio, "the lift the first is")
put(STEM_SCALING, "kt_over_gaussian_log_evidence_nats", math.log(prior_density_ratio), "worth about")

# %% [markdown]
# ## A/B testing with continuous monitoring (Bernoulli)
#
# Control rate 0.05, lifts 0, 0.005, 0.01 and 0.02, 10,000 observations per arm and a look every 100
# pairs. The same boundaries run on Bernoulli data and on Gaussian data with known variance. The figure
# shows the Type-I error at no lift on both substrates with 95% Wilson intervals, then the detection rate
# by the horizon and the mean detection time on Bernoulli data.

# %%
STEM_MONITOR = "ab-testing-continuous-monitoring"
ALPHA_M = AB_MONITOR["alpha"]
Z_METHODS = ("fixed_z_end", "constant_z_star", "constant_2448", "fixed_tilt", "gaussian_mixture")
EXACT_METHODS = ("kt_null_mixture", "fixed_tilt_null", "hedged_capital")
# Every marker has a hollow and a filled form, so the Type-I panel's key (hollow for Bernoulli data, filled for
# Gaussian data) applies to every row: the constant boundaries take the filled crosses X and P, and the Gaussian
# mixture takes the pentagon.
STYLE_M = {"fixed_z_end": ("#0072B2", "s"), "constant_z_star": ("#444444", "X"),
           "constant_2448": ("#999999", "P"), "fixed_tilt": ("#E69F00", "v"),
           "gaussian_mixture": ("#CC79A7", "p"), "kt_null_mixture": ("#D55E00", "D"),
           "fixed_tilt_null": ("#56B4E9", "^"), "hedged_capital": ("#009E73", "o")}
LABEL_M = {"fixed_z_end": "fixed-horizon z (one look)",
           "constant_z_star": r"constant $z_*$ (not anytime-valid)",
           "constant_2448": "constant 2.448 (not anytime-valid)",
           "fixed_tilt": r"Markov-threshold fiber, tilt fixed at $N$",
           "gaussian_mixture": "Gaussian mixture, Markov threshold",
           "kt_null_mixture": "KT mixture, exact null law",
           "fixed_tilt_null": r"fiber at fixed tilt, exact null law",
           "hedged_capital": "hedged capital, anytime"}

fresh_style({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8,
             "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42})
# Drawn at its include width, 0.99 of the 6.5 in text block, so it prints at scale 1 and 8 pt prints at 8 pt.
fig, axes = plt.subplots(1, 3, figsize=(6.435, 3.267), gridspec_kw={"width_ratios": [1.5, 1, 1]})
ax = axes[0]
order = list(Z_METHODS) + list(EXACT_METHODS)
ys = np.arange(len(order))[::-1]
# A hollow (Bernoulli) marker has a white face, drawn above its Wilson interval, so neither the interval nor the
# alpha line shows through it, and at 6 pt it keeps a clear interior at print size. The two substrates sit 0.22 of
# a row from the row's tick, so the two markers of a row do not touch.
MS_T1, DY_T1 = 6, 0.22
drawn_t1 = []
for y, m in zip(ys, order, strict=True):
    for sub, dy, face in (("bernoulli", DY_T1, "white"), ("gaussian", -DY_T1, None)):
        rec = AB_MONITOR["cells"][sub]["0.0"].get(m)
        if rec is None:
            continue
        p = rec["reject_rate"]
        lo, hi = rec["reject_rate_wilson95"]
        col, mk = STYLE_M[m]
        ax.errorbar([p], [y + dy], xerr=[[max(p - lo, 0.0)], [max(hi - p, 0.0)]], fmt=mk, color=col, ms=MS_T1,
                    capsize=1.5, lw=0.9, mfc=face or col)
        drawn_t1.append((lo, hi, y + dy))
ax.axvline(ALPHA_M, color="k", lw=0.6, ls=":")
# A wider x margin than the default keeps the markers at the smallest and largest rates clear of the left spine and
# of the panel's right edge.
ax.margins(x=0.1)
ax.set_yticks(ys)
ax.set_yticklabels([LABEL_M[m] for m in order], fontsize=8)
for tick, m in zip(ax.get_yticklabels(), order, strict=True):
    tick.set_color(STYLE_M[m][0])
ax.set_xlabel(r"Type-I error at $\delta=0$")
ax.set_title("Type-I error")
ax.legend(handles=[Line2D([], [], marker="o", ls="none", color="0.3", mfc="white", ms=MS_T1,
                          label="Bernoulli"),
                   Line2D([], [], marker="o", ls="none", color="0.3", ms=MS_T1, label="Gaussian")],
          frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
          handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)
lifts_m = [d for d in AB_MONITOR["lifts"] if d > 0]
for m in order:
    col, mk = STYLE_M[m]
    pw = [AB_MONITOR["cells"]["bernoulli"][str(d)][m]["reject_rate"] for d in lifts_m]
    td = [AB_MONITOR["cells"]["bernoulli"][str(d)][m]["avg_detection"] for d in lifts_m]
    kw = {"color": col, "marker": mk, "lw": 1.0, "ms": 3.6, "mfc": "none", "mew": 1.0,
          "ls": "--" if m.startswith("constant") else "-", "label": LABEL_M[m], "clip_on": False}
    axes[1].plot(lifts_m, pw, **kw)
    axes[2].plot(lifts_m, td, **kw)
# An x margin wider than the default keeps the unclipped markers at the smallest lift clear of the left spine.
axes[1].margins(x=0.12)
axes[2].margins(x=0.12)
axes[1].set_xlabel(r"Lift $\delta$ (Bernoulli)")
axes[1].set_ylabel("Detection rate by $N$")
axes[1].set_title("Power")
axes[2].set_xlabel(r"Lift $\delta$ (Bernoulli)")
axes[2].set_ylabel("Mean detection time ($N$ if none)")
axes[2].set_yscale("log")
axes[2].set_title("Time to detection")
for a_ in axes:
    for sp in ("top", "right"):
        a_.spines[sp].set_visible(False)
# Tight layout counts a title as one pixel wide, and the right panel's title is wider than its axes. The layout
# leaves the right 2% of the width free, so that title ends inside the canvas.
fig.tight_layout(rect=(0, 0, 0.98, 1))
# Every 95% Wilson interval in the Type-I panel is narrower than its marker at the printed scale, so the markers
# cover the intervals, which the caption states.
widest_t1 = max(float(np.diff(axes[0].transData.transform([(lo, yy), (hi, yy)])[:, 0])[0]) * 72 / fig.dpi
                for lo, hi, yy in drawn_t1)
print(f"Type-I panel: widest 95% Wilson interval {widest_t1:.3f} pt against a {MS_T1} pt marker")
assert widest_t1 < MS_T1
save_pdf(fig, "ab-monitoring-ablation.pdf", dpi=200)

# %% [markdown]
# The numbers of this section. The five members that monitor at every look are the fiber with its tilt
# fixed at the horizon (Gaussian cumulant generating function), the Gaussian mixture, the KT mixture and
# the fixed tilt on the exact null law of the discordant pairs, and hedged capital.

# %%
bern = AB_MONITOR["cells"]["bernoulli"]
gauss = AB_MONITOR["cells"]["gaussian"]
FIVE = ("fixed_tilt", "gaussian_mixture", "kt_null_mixture", "fixed_tilt_null", "hedged_capital")
bnd = AB_MONITOR["boundaries"]
alpha_m = AB_MONITOR["alpha"]
# The two constant boundaries: z_* = arccosh(alpha^-2) / sqrt(2 log(1/alpha)), the fiber's boundary at the
# final look, and sqrt(2 log(1/alpha)).
assert abs(bnd["z_star"] - math.acosh(alpha_m**-2) / math.sqrt(2.0 * math.log(1.0 / alpha_m))) < 1e-12
assert abs(bnd["constant_2448"] - math.sqrt(2.0 * math.log(1.0 / alpha_m))) < 1e-12
assert abs(bnd["fixed_tilt_boundary_first_last"][1] - bnd["z_star"]) < 1e-12

put(STEM_MONITOR, "control_rate", AB_MONITOR["p_control"], "with $p =")
put_group(STEM_MONITOR, "design_lifts", {f"lift_{i}": d for i, d in enumerate(AB_MONITOR["lifts"]) if d > 0},
          ["the lift takes the values", r"at $\delta ="])
put(STEM_MONITOR, "fiber_boundary_final_look", bnd["z_star"], r"$z_\ast =")
put(STEM_MONITOR, "constant_boundary_sqrt_2_log_inv_alpha", bnd["constant_2448"],
    [r"$\sqrt{2 \log(1/\alpha)} =", "of bernoulli runs and the one at"])
reps = AB_MONITOR["reps"]
alt_bern = {reps[f"bernoulli|{d}"] for d in lifts_m}
alt_gauss = {reps[f"gaussian|{d}"] for d in lifts_m}
assert len(alt_bern) == 1 and len(alt_gauss) == 1
print("runs per cell:", reps)
put(STEM_MONITOR, "bernoulli_runs_per_alternative", alt_bern.pop(), "bernoulli runs under the null and")
put(STEM_MONITOR, "gaussian_runs_per_alternative", alt_gauss.pop(), "and over $10^6$ and")

# Type-I error at no lift.
b0, g0 = bern["0.0"], gauss["0.0"]
print("Bernoulli Type-I:", {m: b0[m]["reject_rate"] for m in b0})
print("Gaussian Type-I:", {m: g0[m]["reject_rate"] for m in g0})
put(STEM_MONITOR, "bernoulli_constant_z_star_type1", b0["constant_z_star"]["reject_rate"],
    r"the constant boundary at $z_\ast$ rejects")
put(STEM_MONITOR, "bernoulli_constant_2448_type1", b0["constant_2448"]["reject_rate"], "and the one at $2.448$ rejects")
put_group(STEM_MONITOR, "gaussian_constant_boundaries_type1",
          {"constant_z_star": g0["constant_z_star"]["reject_rate"], "constant_2448": g0["constant_2448"]["reject_rate"]},
          "the same boundaries reject")
put(STEM_MONITOR, "gaussian_fiber_type1", g0["fixed_tilt"]["reject_rate"], "the gaussian data the fiber rejects")
put(STEM_MONITOR, "gaussian_mixture_type1_gaussian_data", g0["gaussian_mixture"]["reject_rate"], "and the gaussian mixture")
put(STEM_MONITOR, "bernoulli_fixed_horizon_type1", b0["fixed_z_end"]["reject_rate"],
    ["the fixed-horizon test rejects", "the fixed-horizon test holds"])
t1_five = {m: b0[m]["reject_rate"] for m in FIVE}
assert min(t1_five, key=t1_five.get) == "gaussian_mixture" and max(t1_five, key=t1_five.get) == "hedged_capital"
put_group(STEM_MONITOR, "five_members_type1_range",
          {"low": min(t1_five.values()), "high": max(t1_five.values())}, "five members reject between")
spread = max(t1_five.values()) - min(t1_five.values())
put_group(STEM_MONITOR, "five_members_type1_spread_upper_bound", {"value": ceil_to(spread, 2), "extremum": spread},
          "in type-i error by up to")

# Power and detection time.
b1, b2 = bern["0.01"], bern["0.02"]
pw1 = {m: b1[m]["reject_rate"] for m in FIVE}
assert max(pw1, key=pw1.get) == "fixed_tilt_null" or max(pw1, key=pw1.get) == "fixed_tilt"
print("power at lift 0.01:", {m: b1[m]["reject_rate"] for m in b1})
print("mean detection time at lift 0.01:", {m: b1[m]["avg_detection"] for m in b1})
put(STEM_MONITOR, "fiber_power_lift_0p01", b1["fixed_tilt"]["reject_rate"], "it detects in")
put(STEM_MONITOR, "kt_power_lift_0p01", b1["kt_null_mixture"]["reject_rate"], "pairs, against")
put(STEM_MONITOR, "hedged_power_lift_0p01", b1["hedged_capital"]["reject_rate"], "for the kt mixture and")
put(STEM_MONITOR, "exact_null_fiber_power_lift_0p01", b1["fixed_tilt_null"]["reject_rate"], "the exact null law detects in")
put(STEM_MONITOR, "fixed_horizon_power_lift_0p01", b1["fixed_z_end"]["reject_rate"], "the fixed-horizon test detects in")
pw2 = {m: b2[m]["reject_rate"] for m in FIVE}
print("power at lift 0.02:", {m: b2[m]["reject_rate"] for m in b2})
print("mean detection time at lift 0.02:", {m: b2[m]["avg_detection"] for m in b2})
lowest2 = min(pw2.values())
put_group(STEM_MONITOR, "every_member_power_lift_0p02_lower_bound", {"value": floor_to(lowest2, 3), "extremum": lowest2},
          "every member detects in at least")
put(STEM_MONITOR, "level_alpha", alpha_m, r"$\alpha =")
put(STEM_MONITOR, "wilson_interval_level", WILSON_LEVEL, r"known variance, each $")

# %% [markdown]
# ## Sequential clinical-trial monitoring (simulated, K interim looks)
#
# A two-arm trial with 300 patients per arm, effect 0.3 and unit variance, monitored at K equally spaced
# looks. Pocock, O'Brien--Fleming and Lan--DeMets are calibrated to an exact Type-I error at each K; the
# Markov-threshold fiber with its tilt fixed at the horizon and the Gaussian mixture are valid at every
# stopping time. Every value is the exact one, by recursive numerical integration.

# %%
STEM_TRIAL = "sequential-clinical-trial-monitoring"
KS = TRIAL["K_list"]
BYK = TRIAL["by_K"]
TABLE_COLUMNS = ("pocock", "obrien_fleming", "lan_demets_obf", "markov_fiber_fixed_tilt")


def power_ess(m: str, K: int) -> str:
    r = BYK[str(K)][m]["exact_H1"]
    return f"${r['reject']:.3f}$ / ${r['ess']:.0f}$"


lines = [r"\begin{tabular}{rcccccc}", r"\toprule",
         r"$K$ & Pocock & O'Brien--Fleming & Lan--DeMets & Markov-threshold fiber & fiber Type-I & Gaussian mixture \\",
         r"\midrule"]
for K in KS:
    cells_k = [power_ess(m, K) for m in TABLE_COLUMNS]
    cells_k.append(f"${BYK[str(K)]['markov_fiber_fixed_tilt']['exact_H0']['reject']:.3f}$")
    cells_k.append(power_ess("gaussian_mixture", K))
    lines.append(f"{K} & " + " & ".join(cells_k) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write_table("clinical-trial-power-ess.tex", "\n".join(lines))

FIG_STYLE_T = {
    "fixed_wald": ("#0072B2", "s", "-"),
    "pocock": ("#009E73", "o", "-"),
    "obrien_fleming": ("#56B4E9", "^", "-"),
    "lan_demets_obf": ("#E69F00", "v", "-"),
    "markov_fiber_fixed_tilt": ("#D55E00", "D", "-"),
    "gaussian_mixture": ("#CC79A7", "P", "-"),
    "constant_z_star": ("#444444", "x", "--"),
}
FIG_LABEL_T = {
    "fixed_wald": "fixed-sample Wald",
    "pocock": "Pocock",
    "obrien_fleming": "O'Brien-Fleming",
    "lan_demets_obf": "Lan-DeMets spending (O'Brien-Fleming type)",
    "markov_fiber_fixed_tilt": r"Markov-threshold fiber, tilt fixed at $n_{\max}$",
    "gaussian_mixture": "Gaussian mixture, Markov threshold",
    "constant_z_star": r"constant boundary $z_*$ (not anytime-valid)",
}
# Tick labels at five of the seven look counts; 10 and 50 keep unlabelled ticks, so no two labels run together.
K_LABELLED = (1, 5, 20, 100, 300)
assert set(K_LABELLED) <= set(KS)
fresh_style({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8,
             "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42})
# Drawn at its include width, 0.99 of the 6.5 in text block, so it prints at scale 1 and 8 pt prints at 8 pt.
fig, axes = plt.subplots(1, 3, figsize=(6.435, 2.574))
for m, (col, mk, ls) in FIG_STYLE_T.items():
    t1 = [BYK[str(K)][m]["exact_H0"]["reject"] for K in KS]
    pw = [BYK[str(K)][m]["exact_H1"]["reject"] for K in KS]
    es = [BYK[str(K)][m]["exact_H1"]["ess"] for K in KS]
    kw = {"color": col, "marker": mk, "ls": ls, "lw": 1.0, "ms": 3.6, "mfc": "none", "mew": 1.0,
          "label": FIG_LABEL_T[m]}
    axes[0].plot(KS, t1, **kw)
    axes[1].plot(KS, pw, **kw)
    axes[2].plot(KS, es, **kw)
axes[0].axhline(TRIAL["alpha"], color="k", lw=0.6, ls=":")
for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) if k in K_LABELLED else "" for k in KS])
    ax.set_xlabel("Looks $K$")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Type-I error under $H_0$")
axes[0].set_title("Type-I error")
axes[1].set_ylabel(r"Power under $H_1$ ($\theta=0.3$)")
axes[1].set_title("Power")
axes[2].set_ylabel("ESS per arm under $H_1$")
axes[2].set_title("Expected sample size")
handles, labels = axes[0].get_legend_handles_labels()
# Two columns, since an 8 pt legend in three is wider than the canvas; the deeper bottom margin holds the fourth row.
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.25, 1, 1))
save_pdf(fig, "sequential-trial-looks.pdf", dpi=200)

# %% [markdown]
# The numbers of this section.

# %%
assert TRIAL["theta_H1"] == 0.3  # the figure's axis label prints this effect
CALIBRATED = ("fixed_wald", "pocock", "obrien_fleming", "lan_demets_obf")
cal_t1 = [BYK[str(K)][m]["exact_H0"]["reject"] for K in KS for m in CALIBRATED]
print(f"calibrated designs' exact Type-I error: {min(cal_t1):.15f} to {max(cal_t1):.15f}")


def h1(m: str, K: int, field: str = "reject") -> float:
    return BYK[str(K)][m]["exact_H1"][field]


def h0(m: str, K: int) -> float:
    return BYK[str(K)][m]["exact_H0"]["reject"]


for K in KS:
    if K >= 5:
        assert h1("lan_demets_obf", K) > h1("markov_fiber_fixed_tilt", K)
        assert h1("lan_demets_obf", K, "ess") < h1("markov_fiber_fixed_tilt", K, "ess")
        assert min(TABLE_COLUMNS + ("gaussian_mixture",), key=lambda m: h1(m, K, "ess")) == "pocock"
fiber_t1 = [h0("markov_fiber_fixed_tilt", K) for K in KS]
assert fiber_t1 == sorted(fiber_t1) and max(fiber_t1) < TRIAL["alpha"]
const_t1 = {K: h0("constant_z_star", K) for K in KS}
print("constant boundary at z_* Type-I by K:", const_t1)
first_over = min(K for K in KS if const_t1[K] > TRIAL["alpha"])
assert first_over == 50
gm_power = [h1("gaussian_mixture", K) for K in KS]
for K in KS:
    others = [h1(m, K) for m in ("pocock", "obrien_fleming", "lan_demets_obf", "markov_fiber_fixed_tilt", "fixed_wald")]
    assert h1("gaussian_mixture", K) < min(others)
print("Gaussian mixture power by K:", gm_power)

put(STEM_TRIAL, "treatment_effect", TRIAL["theta_H1"],
    [r"treatment effect $\theta =", r"per arm under $\theta =", r"$H_1\colon \theta ="])
put_group(STEM_TRIAL, "calibrated_designs_exact_type1", {"low": min(cal_t1), "high": max(cal_t1)},
          ["an exact type-i error of", "have type-i error exactly", "design spends exactly",
           "calibrated designs coincide at"])
put(STEM_TRIAL, "nominal_level", TRIAL["alpha"], "its type-i error exceeds")
put(STEM_TRIAL, "monte_carlo_alternative_paths", TRIAL["n_reps"]["H1"], "$10^6$ null and")
put(STEM_TRIAL, "lan_demets_power_k20", h1("lan_demets_obf", 20), "than the always-valid member,")
put(STEM_TRIAL, "fiber_power_k20", h1("markov_fiber_fixed_tilt", 20), "$179$ against")
put(STEM_TRIAL, "pocock_power_k5", h1("pocock", 5), "its power falls from")
put(STEM_TRIAL, "pocock_power_k300", h1("pocock", 300), "at $k = 5$ to")
put(STEM_TRIAL, "fiber_type1_k1", h0("markov_fiber_fixed_tilt", 1), "with the number of looks, from")
put(STEM_TRIAL, "fiber_type1_k300", h0("markov_fiber_fixed_tilt", 300), "at $k = 1$ to")
put(STEM_TRIAL, "constant_z_star_type1_k50", const_t1[50], "from $k = 50$ (")
put(STEM_TRIAL, "constant_z_star_type1_k300", const_t1[300], "and reaches")
put_group(STEM_TRIAL, "gaussian_mixture_power_range_bounds",
          {"low": floor_to(min(gm_power), 2), "high": ceil_to(max(gm_power), 2),
           "low_extremum": min(gm_power), "high_extremum": max(gm_power)},
          "the lowest power of the members,")

# %% [markdown]
# ## Principal-CGF substitution exactness across three exponential families
#
# Bernoulli, Poisson and Gamma with known shape, three parameters each, three sample sizes and two levels:
# 54 configurations. Four constructions: the fixed-tilt fiber and the tilt-mixture fiber with the exact
# cumulant generating function, the Chernoff set (a supremum over tilts), and the fixed-tilt fiber with
# the Gaussian cumulant generating function at the correct variance. Coverage is computed without
# simulation. The figure plots coverage against the nominal level, one panel per family: the marker is the
# mean over the family's (parameter, sample size) configurations and the bar their range. Its legend calls the
# fixed-tilt fiber the one-shot fiber, as the section does.

# %%
STEM_CGF = "principal-cgf-substitution-exactness"
CONSTRUCTIONS = ("fixed_tilt", "tilt_mixture", "chernoff_sup", "gauss_stub")
FAMILIES = ("bernoulli", "poisson", "gamma")
ALPHAS_C = CGF["alphas"]
GAMMA_KAPPA = CGF["gamma_kappa"]
LABELS_C = {"fixed_tilt": "one-shot fiber, exact CGF",
            "tilt_mixture": "tilt-mixture fiber, exact CGF",
            "chernoff_sup": r"Chernoff set, sup over tilts (valid at $2\alpha$)",
            "gauss_stub": "one-shot fiber, Gaussian CGF"}
COLORS_C = {"fixed_tilt": "#D55E00", "tilt_mixture": "#009E73", "chernoff_sup": "#555555",
            "gauss_stub": "#0072B2"}
cells_c = CGF["cells"]

fresh_style()
# Drawn at its include width, 0.99 of the 6.5 in text block, so it prints at scale 1 and 8 pt prints at 8 pt.
fig, axes = plt.subplots(1, 3, figsize=(6.435, 2.574), sharey=True)
titles = {"bernoulli": r"Bernoulli$(p)$", "poisson": r"Poisson$(\lambda)$",
          "gamma": rf"Gamma$(\kappa={int(GAMMA_KAPPA)}, \theta)$"}
nominal = np.array([1 - a for a in ALPHAS_C])
for ax, fname in zip(axes, FAMILIES, strict=True):
    ax.plot([0.88, 0.97], [0.88, 0.97], color="#999999", lw=0.8, ls="--", label=r"$y=x$")
    for j, k in enumerate(CONSTRUCTIONS):
        vals = [[c[f"coverage_{k}"] for c in cells_c if c["family"] == fname and c["alpha"] == a]
                for a in ALPHAS_C]
        mean = np.array([np.mean(v) for v in vals])
        lo = np.array([np.min(v) for v in vals])
        hi = np.array([np.max(v) for v in vals])
        off = (j - 1.5) * 0.0018
        ax.errorbar(nominal + off, mean, yerr=[mean - lo, hi - mean], fmt="o-", ms=3.5, lw=1.1,
                    capsize=2, color=COLORS_C[k], label=LABELS_C[k])
    ax.set_title(titles[fname], fontsize=9)
    ax.set_xlim(0.885, 0.965)
    ax.set_xticks([0.90, 0.95])
    ax.set_xlabel(r"nominal $1-\alpha$", fontsize=9)
    ax.tick_params(labelsize=8)
axes[0].set_ylabel("coverage", fontsize=9)
handles, labels = axes[0].get_legend_handles_labels()
# Two columns of three rows keep every entry inside the page width; the deeper bottom margin holds the third row.
fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False,
           bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.23, 1, 1))
save_pdf(fig, "cgf-substitution-fixed-tilt.pdf", dpi=None)

# %% [markdown]
# The numbers of this section, recomputed from the 54 configurations and the stress scans.

# %%
assert len(cells_c) == 54


def cov(c: dict, k: str) -> float:
    return c[f"coverage_{k}"]


def excess(k: str, cs=cells_c) -> list[float]:
    return [cov(c, k) - c["nominal_coverage"] for c in cs]


summ = CGF["summary"]
for k in CONSTRUCTIONS:
    assert abs(min(excess(k)) - summ[k]["min_coverage_minus_nominal"]) < 1e-15
    assert summ[k]["cells_below_nominal"] == 0
print("smallest coverage over nominal on the 54 configurations:", {k: min(excess(k)) for k in CONSTRUCTIONS})

put_group(STEM_CGF, "bernoulli_rates", {f"p_{i}": p for i, p in enumerate(CGF["bernoulli_ps"])}, r"$p \in \{")
put_group(STEM_CGF, "poisson_means", {f"lambda_{i}": x for i, x in enumerate(CGF["poisson_lambdas"])}, r"$\lambda \in \{")
put_group(STEM_CGF, "gamma_scales", {f"theta_{i}": x for i, x in enumerate(CGF["gamma_thetas"])}, r"$\theta \in \{")
put_group(STEM_CGF, "levels_alpha", {f"alpha_{i}": a for i, a in enumerate(ALPHAS_C)},
          [r"levels $\alpha \in \{", r"$\alpha ="])

# "by at least": the smallest excess over nominal of each e-value fiber, rounded down at three decimals (a
# lower bound), with the extremum beside it. The section calls the fixed-tilt fiber the one-shot fiber.
ex_ft = min(excess("fixed_tilt"))
ex_tm = min(excess("tilt_mixture"))
put_group(STEM_CGF, "fixed_tilt_min_excess_over_nominal", {"value": floor_to(ex_ft, 3), "extremum": ex_ft},
          "configurations, by at least")
put_group(STEM_CGF, "tilt_mixture_min_excess_lower_bound", {"value": floor_to(ex_tm, 3), "extremum": ex_tm},
          "(one-shot) and")

# The fixed-tilt fiber's coverage range on each family's grid.
cov_ft = {f: [cov(c, "fixed_tilt") for c in cells_c if c["family"] == f] for f in FAMILIES}
pg = cov_ft["poisson"] + cov_ft["gamma"]
print("fixed-tilt coverage: Bernoulli", (min(cov_ft["bernoulli"]), max(cov_ft["bernoulli"])),
      "Poisson and Gamma", (min(pg), max(pg)))
put_group(STEM_CGF, "fixed_tilt_coverage_bernoulli_range",
          {"low": min(cov_ft["bernoulli"]), "high": max(cov_ft["bernoulli"])}, "coverage lies between")
put_group(STEM_CGF, "fixed_tilt_coverage_poisson_gamma_range", {"low": min(pg), "high": max(pg)},
          "the bernoulli grid and between")
put(STEM_CGF, "chernoff_min_excess_over_nominal", min(excess("chernoff_sup")), "by as little as")

# The two stress cells where the Chernoff set's 1 - 2 alpha guarantee binds.
stress = CGF["stress"]
cell_a, cell_b = stress["cells"]
assert (cell_a["n"], cell_b["n"]) == (40, 5)
put_group(STEM_CGF, "stress_cell_n40", {"p": cell_a["p"], "alpha": cell_a["alpha"], "chernoff_coverage": cell_a["chernoff_sup"]},
          r"(n, p, \alpha) = (40,")
put_group(STEM_CGF, "stress_cell_n5", {"p": cell_b["p"], "alpha": cell_b["alpha"], "chernoff_coverage": cell_b["chernoff_sup"]},
          "at $(5,")
bs = stress["bernoulli_scan"]
ps = stress["poisson_scan"]
print("Bernoulli scan cells below nominal:", {a: bs[a]["cells_below_nominal"] for a in bs},
      "of", {a: bs[a]["cells_scanned"] for a in bs})
print("Poisson scan cells below nominal:", {a: ps[a]["cells_below_nominal"] for a in ps})
gauss_min = {a: min(bs[f"alpha={a}"]["min_coverage"]["gauss_stub"], ps[f"alpha={a}"]["min_coverage"]["gauss_stub"],
                    min(cov(c, "gauss_stub") for c in cells_c if c["alpha"] == a)) for a in ALPHAS_C}
print("Gaussian substitute's smallest coverage:", gauss_min)
put_group(STEM_CGF, "gaussian_substitute_min_coverage", {f"alpha_{a}": v for a, v in gauss_min.items()},
          ["falls as low as", "0.05$ and"])

# Predicted against computed half-width, and the width of the fixed tilt against the Chernoff set.
rel_ft = sorted(c["half_width_rel_error_fixed_tilt"] for c in cells_c)
assert abs(sum(rel_ft) / len(rel_ft) - summ["fixed_tilt"]["half_width_rel_error"]["mean"]) < 1e-15
assert sum(e <= 0.05 for e in rel_ft) == summ["fixed_tilt"]["half_width_rel_error"]["cells_within_5pct"] == 54
assert sum(e <= 0.03 for e in rel_ft) == summ["fixed_tilt"]["half_width_rel_error"]["cells_within_3pct"] == 53
print("fixed-tilt relative error, three largest:", rel_ft[-3:])
# "within 5% in all 54": the largest error, rounded up; "within 3% in 53": the 53rd smallest, rounded up.
put_group(STEM_CGF, "fixed_tilt_rel_error_all_cells_upper_bound", {"value": ceil_to(rel_ft[-1], 2), "extremum": rel_ft[-1]},
          "half-width to within")
put_group(STEM_CGF, "fixed_tilt_rel_error_53_cells_upper_bound", {"value": ceil_to(rel_ft[-2], 2), "extremum": rel_ft[-2]},
          "configurations and within")
put(STEM_CGF, "fixed_tilt_mean_rel_error", sum(rel_ft) / len(rel_ft), "mean relative error")
# Width ratio: the half-width of the piece containing the point estimate, fixed tilt over Chernoff set.
ratio = {f: [c["widths"]["fixed_tilt"]["half_width_component"] / c["widths"]["chernoff_sup"]["half_width_component"]
             for c in cells_c if c["family"] == f] for f in FAMILIES}
all_ratio = [x for f in FAMILIES for x in ratio[f]]
medians = {f: statistics.median(ratio[f]) for f in FAMILIES}
print("fixed tilt over Chernoff half-width: medians", medians, "range", (min(all_ratio), max(all_ratio)))
put_group(STEM_CGF, "fixed_tilt_over_chernoff_median_by_family", medians, "by a median factor of")
put_group(STEM_CGF, "fixed_tilt_over_chernoff_range", {"low": min(all_ratio), "high": max(all_ratio)},
          "in each family (range")

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
