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
# # The main-text figures: budget fibers, tail regimes, the fixed-sample price, real-data fibers, coverage, bubbles and the coincidence bonus
#
# This notebook draws the figures that the paper's main text includes directly and records the numbers
# printed in their captions. It reads only the stored results in `../results/main_figures/`; it runs no
# experiment and needs no GPU. Several panels are closed forms, computed here. The real-data fibers and the
# sign-ambiguity region are recomputed from the stored parent rows and seeds, and checked against the
# stored measurements before anything is drawn. It finishes in under a minute on a CPU.
#
# Figures go to `../figures/main_figures/`, saved without a timestamp, so a rerun with the versions pinned
# in `../requirements.txt` writes the same bytes. Every number the paper prints in these captions is written
# to `../results/numbers_main_figures.json` at full precision, with the words printed just before it (`at`),
# so a value counts only where the paper reports it.
#
# The figure of the five increment laws (two bounds each, the information each keeps and discards) and the
# numbers of its caption are in `information_decomposition.py`.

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
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
import sys  # noqa: E402

if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))

import main_figures_closed_forms as cf  # noqa: E402
import main_figures_geometry as geo  # noqa: E402
from main_figures_style import METHOD_COLOR, METHOD_LABEL, METHOD_MARKER, OKABE_ITO  # noqa: E402
from main_figures_style import REF, TEXT_WIDTH_IN, apply_style  # noqa: E402

TOPIC = "main_figures"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/main_figures/, by its file name."""
    if name.endswith(".gz"):
        with gzip.open(RES / name, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads((RES / name).read_text(encoding="utf-8"))


def save_pdf(fig, name: str) -> None:
    fig.savefig(FIG / name, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote figures/{TOPIC}/{name}")


NUMBERS: dict[str, dict] = {}


def put(group: str, key: str, value, at: str) -> None:
    """One reported number, scoped to the words printed before it (main-text captions take no file scope)."""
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


def close(a: float, b: float, what: str, rtol: float = 1e-9, atol: float = 1e-12) -> None:
    if not np.isclose(a, b, rtol=rtol, atol=atol):
        raise AssertionError(f"check failed: {what}: recomputed {a!r} against stored {b!r}")


# %% [markdown]
# ## The confidence sets at every level are contours of one information surface
#
# Two coordinates, uniform allocation $(1/2, 1/2)$, $n = 40$, a stake fixed across levels. The surface is a
# closed form of the two stored observed means; the stored normalizers and the area of every level's region
# are reproduced before the contours are drawn.

# %%
bf = load("budget_fiber_surfaces.json")
N_BF = int(bf["n"])
W_BF = np.asarray(bf["weights"], float)
ALPHAS_BF = [float(a) for a in bf["alphas"]]
ETA_G, ETA_B = float(bf["eta"]["gauss"]), float(bf["eta"]["bern"])
SIGMA_BF = 1.0  # the Gaussian coordinates' known standard deviation
# The data-generating parameters (the star in each panel): settings of the stored run, not in its results.
THETA_G = np.array([0.35, -0.20])
THETA_B = np.array([0.10, 0.62])


def budget_surfaces() -> dict:
    sub = bf["substrates"]
    logz_g = sum(cf.log_z_gauss_coord(a, N_BF, ETA_G, SIGMA_BF) for a in W_BF)
    close(logz_g, sub["gauss"]["log_Z_n"], "Gaussian log Z_n")
    logz_b_truth = float(cf.log_z_bern_axis(THETA_B[:1], W_BF[0], N_BF, ETA_B)[0]
                         + cf.log_z_bern_axis(THETA_B[1:], W_BF[1], N_BF, ETA_B)[0])
    close(logz_b_truth, sub["bern"]["log_Z_n_at_truth"], "Bernoulli log Z_n at the truth")
    out = {}
    for kind in ("gauss", "bern"):
        rec = sub[kind]
        xbar = np.asarray(rec["xbar"], float)
        (x0, x1), (y0, y1) = rec["window"]
        ng = int(rec["grid_points_per_axis"])
        g1 = np.linspace(x0, x1, ng)
        g2 = np.linspace(y0, y1, ng)
        if kind == "gauss":
            S = cf.surface(kind, xbar, g1, g2, logz_g / 2.0, logz_g / 2.0, W_BF, N_BF, ETA_G, SIGMA_BF)
        else:
            z1 = cf.log_z_bern_axis(g1, W_BF[0], N_BF, ETA_B)
            z2 = cf.log_z_bern_axis(g2, W_BF[1], N_BF, ETA_B)
            zgrid = z1[None, :] + z2[:, None]
            close(float(zgrid.min()), rec["log_Z_n_min_over_window"], "Bernoulli log Z_n minimum")
            close(float(zgrid.max()), rec["log_Z_n_max_over_window"], "Bernoulli log Z_n maximum")
            S = cf.surface(kind, xbar, g1, g2, z1, z2, W_BF, N_BF, ETA_B)
        cell = (g1[1] - g1[0]) * (g2[1] - g2[0])
        for a in ALPHAS_BF:
            area = float((S < np.log(1.0 / a)).sum() * cell)
            close(area, rec["region_area_in_window"][f"{a}"]["per_candidate_normalizer"],
                  f"{kind} region area at alpha = {a}")
        out[kind] = (g1, g2, S, tuple(map(tuple, rec["window"])))
    print("budget fibers: both normalizers and all twelve region areas reproduced")
    return out


grids_bf = budget_surfaces()

HALO = [pe.withStroke(linewidth=3.0, foreground="white")]
BUDGET_HUE = {0.5: OKABE_ITO["black"], 0.2: OKABE_ITO["blue"], 0.1: OKABE_ITO["green"],
              0.05: OKABE_ITO["orange"], 0.01: OKABE_ITO["vermillion"], 0.001: OKABE_ITO["purple"]}

apply_style()
fig, axes = plt.subplots(1, 2, figsize=(0.86 * TEXT_WIDTH_IN, 2.58))
levels = [float(np.log(1.0 / a)) for a in ALPHAS_BF]
ladder = [BUDGET_HUE[a] for a in ALPHAS_BF]
panels = [
    ("gauss", THETA_G, r"$\theta_1$", r"$\theta_2$", "(a) Gaussian components", (0.35, -1.53), "center", "bottom"),
    ("bern", THETA_B, r"$p_1$", r"$p_2$", "(b) Bernoulli components", None, "center", "bottom"),
]
for ax, (kind, truth, xlab, ylab, title, lab_xy, lab_ha, lab_va) in zip(axes, panels, strict=True):
    g1, g2, S, window = grids_bf[kind]
    ax.contourf(g1, g2, S, levels=[min(S.min(), levels[0] - 1.0), *levels], colors=ladder, alpha=0.28)
    cs = ax.contour(g1, g2, S, levels=levels, colors=ladder, linewidths=1.1)
    texts = ax.clabel(cs, fmt={lv: f"{lv:.1f}" for lv in levels}, fontsize=8, inline=True, colors="#222222")
    for t in texts:
        t.set_path_effects(HALO)
    ax.plot(*truth, marker="*", ms=9, mfc="white", mec="#000000", mew=0.9, ls="none", zorder=5)
    if lab_xy is not None:
        ax.annotate("true parameter", xy=truth, xytext=lab_xy, textcoords="data", fontsize=8, color=REF,
                    ha=lab_ha, va=lab_va, path_effects=HALO,
                    arrowprops={"arrowstyle": "-", "color": REF, "lw": 0.7, "shrinkA": 1, "shrinkB": 4})
    ax.set_xlim(*window[0])
    ax.set_ylim(*window[1])
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title)
fig.tight_layout()
save_pdf(fig, "budget-fibers.pdf")

# %%
# The caption's numbers.
G = "fiber_geometry_caption"
put_group(G, "contour_levels_alpha", {f"level_{i}": a for i, a in enumerate(ALPHAS_BF)},
          at=r"$\log(1/\alpha)$ for $\alpha \in \{")
put(G, "bernoulli_true_p1", THETA_B[0], at="bernoulli components with $p_1 =")  # the run's setting (above)
sub_bf = bf["substrates"]
put(G, "gaussian_log_normalizer", sub_bf["gauss"]["log_Z_n"], at=r"the gaussian normalizer is $\log z_n =")
put_group(G, "bernoulli_log_normalizer_over_window",
          {"minimum": sub_bf["bern"]["log_Z_n_min_over_window"], "maximum": sub_bf["bern"]["log_Z_n_max_over_window"]},
          at="normalizer depends on the candidate, from $")
put(G, "bernoulli_log_normalizer_at_truth", sub_bf["bern"]["log_Z_n_at_truth"], at="over the plotted window and $")
over = {}
for kind in ("gauss", "bern"):
    cov = sub_bf[kind]["coverage_at_truth"]
    over[f"{kind}_over_coverage_alpha_0p5"] = cov["0.5"] - (1.0 - 0.5)
    over[f"{kind}_over_coverage_alpha_0p001"] = cov["0.001"] - (1.0 - 0.001)
over["level_largest"] = max(ALPHAS_BF)
over["level_smallest"] = min(ALPHAS_BF)
put_group(G, "over_coverage_largest_and_smallest_level", over, at="with the budget, from about $+")
print(json.dumps(NUMBERS[G], indent=1))

# %% [markdown]
# ## The Gaussian-CGF fiber fails where the variance is infinite
#
# Coverage and mean width at $n = 200$, $\alpha = 0.05$, $3{,}000$ simulations per cell, over five increment
# laws, each with its exact-Beta 95% interval (coverage) and bootstrap 95% interval (width).

# %%
tr = load("tail_regime_coverage_and_width.json")
rows_tr = tr["rows"]
LAWS = ["gaussian", "uniform", "laplace", "t4", "t2"]
LAW_LABEL = {"gaussian": "Gaussian", "uniform": "uniform", "laplace": "Laplace", "t4": "t4", "t2": "t2"}
METHODS = ["wald", "bellman", "catoni", "p_catoni_cs", "p_catoni_ci", "hoeffding", "emp_bernstein_mp",
           "prpl_eb", "hedged_capital", "ge_betting"]
COLOUR = {"wald": "#0072B2", "bellman": "#D55E00", "catoni": "#009E73", "p_catoni_cs": "#009E73",
          "p_catoni_ci": "#009E73", "hoeffding": "#E69F00", "emp_bernstein_mp": "#CC79A7",
          "prpl_eb": "#56B4E9", "hedged_capital": "#000000", "ge_betting": "#F0E442"}
PRETTY = {"wald": "Wald", "bellman": "Bellman", "catoni": "Catoni ($v=1$)",
          "p_catoni_cs": "$p$-Catoni CS ($p=1.5$)", "p_catoni_ci": "$p$-Catoni, fixed $n$",
          "hoeffding": "Hoeffding", "emp_bernstein_mp": "Emp. Bernstein (MP)",
          "prpl_eb": "PrPl-EB (WSR)", "hedged_capital": "Hedged capital (WSR)", "ge_betting": "GE-betting"}
MARK = {"wald": "o", "bellman": "D", "catoni": "v", "p_catoni_cs": "^", "p_catoni_ci": "<",
        "hoeffding": "s", "emp_bernstein_mp": "^", "prpl_eb": "P", "hedged_capital": "X", "ge_betting": "*"}
EDGE = {"ge_betting": "#000000"}
BAR_Q = (0.025, 0.975)  # the equal-tailed 95% quantiles of every bar


def get_tr(law: str, m: str) -> dict | None:
    hit = [r for r in rows_tr if r["distribution"] == law and r["method"] == m]
    return hit[0] if hit else None


def coverage_band(r: dict) -> tuple[float, float]:
    """The equal-tailed 95% interval of Beta(k + 1, n - k + 1), with k of the row's n simulations covering.

    The count is read from the stored coverage, so a row that covers in every simulation (k = n) has its
    interval too. At 0 < k < n the stored interval is this one, and it is checked here.
    """
    n = int(r["n_sims"])
    k = round(r["coverage_mean"] * n)
    what = f"{r['distribution']}, {r['method']}"
    close(k, r["coverage_mean"] * n, f"{what}: a whole number of covering simulations", rtol=0.0, atol=1e-6)
    lo, hi = (float(q) for q in stats.beta.ppf(BAR_Q, k + 1, n - k + 1))
    if 0 < k < n:
        close(lo, r["coverage_ci95"][0], f"{what}: the lower end of the stored coverage interval")
        close(hi, r["coverage_ci95"][1], f"{what}: the upper end of the stored coverage interval")
    return lo, hi


def errorbar_over(ax, xs, ys, lo, hi, **kw):
    """Marks at ys with bars and caps over [lo, hi].

    At k = n the upper quantile lies just below the mark at 1, which errorbar's offsets from the mark
    cannot express, so the bars and caps are set to [lo, hi] once drawn.
    """
    eb = ax.errorbar(xs, ys, yerr=[np.maximum(ys - lo, 0.0), np.maximum(hi - ys, 0.0)], **kw)
    _, (cap_lo, cap_hi), (bars,) = eb.lines
    bars.set_segments([np.array([[x, a], [x, b]]) for x, a, b in zip(xs, lo, hi, strict=True)])
    cap_lo.set_ydata(lo)
    cap_hi.set_ydata(hi)
    return eb


apply_style()
covs_all = np.array([r["coverage_mean"] for r in rows_tr])
hi_band = covs_all[covs_all >= 0.9]
lo_band = covs_all[covs_all < 0.9]
fig = plt.figure(figsize=(TEXT_WIDTH_IN, 4.2))
gs = fig.add_gridspec(2, 2, height_ratios=[2.6, 1.0], hspace=0.10, wspace=0.30,
                      left=0.14, right=0.98, top=0.946, bottom=0.276)
ax_hi = fig.add_subplot(gs[0, 0])
ax_lo = fig.add_subplot(gs[1, 0], sharex=ax_hi)
axw = fig.add_subplot(gs[:, 1])
n_law, n_meth = len(LAWS), len(METHODS)
off = 0.8 / n_meth
x_pos = np.arange(n_law)
for k, m in enumerate(METHODS):
    pts = [(i, get_tr(law, m)) for i, law in enumerate(LAWS) if get_tr(law, m)]
    if not pts:
        continue
    xs = np.array([i for i, _ in pts]) + (k - n_meth / 2 + 0.5) * off
    cov = np.array([r["coverage_mean"] for _, r in pts])
    lo, hi = np.array([coverage_band(r) for _, r in pts]).T
    for ax in (ax_hi, ax_lo):
        errorbar_over(ax, xs, cov, lo, hi, fmt=MARK[m], ms=4, color=COLOUR[m],
                      mec=EDGE.get(m, COLOUR[m]), mew=0.5, label=PRETTY[m] if ax is ax_hi else None,
                      lw=0, elinewidth=0.9, capsize=2, zorder=3)
for ax in (ax_hi, ax_lo):
    ax.axhline(0.95, color="k", ls="--", alpha=0.6, lw=0.8, zorder=1)
    ax.set_xlim(-0.55, n_law - 0.45)
hi_min = float(min(hi_band.min(), 0.94)) if hi_band.size else 0.94
ax_hi.set_ylim(hi_min - 0.012, 1.008)
ax_hi.set_yticks([t for t in (0.925, 0.95, 0.975, 1.0) if t >= hi_min - 0.012])
if lo_band.size:
    ax_lo.set_ylim(float(lo_band.min()) - 0.04, float(lo_band.max()) + 0.05)
ax_hi.spines["bottom"].set_visible(False)
ax_lo.spines["top"].set_visible(False)
ax_hi.tick_params(labelbottom=False, bottom=False)
ax_hi.annotate("nominal $1-\\alpha$", xy=(n_law - 0.5, 0.95), xytext=(-2, 2), textcoords="offset points",
               fontsize=8, color="0.35", ha="right", va="bottom")
for ax, y in ((ax_hi, 0.0), (ax_lo, 1.0)):
    ax.plot([0, 1], [y, y], transform=ax.transAxes, color="k", lw=0.8, marker=[(-1, -0.6), (1, 0.6)],
            markersize=5, linestyle="none", mec="k", mew=0.8, clip_on=False, zorder=5)
ax_hi.set_ylabel("empirical coverage")
ax_hi.yaxis.set_label_coords(-0.21, 0.32)
ax_hi.set_title("(a)", loc="left")
ax_lo.set_xticks(x_pos)
ax_lo.set_xticklabels([LAW_LABEL[w] for w in LAWS], fontsize=8, rotation=30, ha="right", rotation_mode="anchor")
for k, m in enumerate(METHODS):
    pts = [(i, get_tr(law, m)) for i, law in enumerate(LAWS) if get_tr(law, m)]
    if not pts:
        continue
    xs = np.array([i for i, _ in pts]) + (k - n_meth / 2 + 0.5) * off
    ws = np.array([r["width_mean"] for _, r in pts])
    wlo = np.array([r["width_bootstrap95"][0] for _, r in pts])
    whi = np.array([r["width_bootstrap95"][1] for _, r in pts])
    axw.errorbar(xs, ws, yerr=[ws - wlo, whi - ws], fmt=MARK[m], ms=4, color=COLOUR[m],
                 mec=EDGE.get(m, COLOUR[m]), mew=0.5, lw=0, elinewidth=0.9, capsize=2, zorder=3)
axw.set_yscale("log")
axw.set_xlim(-0.55, n_law - 0.45)
axw.set_xticks(x_pos)
axw.set_xticklabels([LAW_LABEL[w] for w in LAWS], fontsize=8, rotation=30, ha="right", rotation_mode="anchor")
w_all = np.array([r["width_mean"] for r in rows_tr])
axw.set_ylim(float(w_all.min()) * 0.85, float(w_all.max()) * 1.2)
ticks = [t for t in (0.2, 0.3, 0.5, 1.0, 2.0) if w_all.min() * 0.85 <= t <= w_all.max() * 1.2]
axw.set_yticks(ticks)
axw.set_yticklabels([f"{t:g}" for t in ticks])
axw.minorticks_off()
axw.set_ylabel("average interval width")
axw.set_title("(b)", loc="left")
handles, labels = ax_hi.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0),
           columnspacing=1.2, handletextpad=0.3)
save_pdf(fig, "distributional-robustness.pdf")

# %%
G = "tail_regimes_caption"
put(G, "level", tr["alpha"], at="coverage (a) and mean width (b) at")
put(G, "bar_level", BAR_Q[1] - BAR_Q[0], at="except $t_2$. bars are $")
t2_fiber, t2_wald = get_tr("t2", "bellman"), get_tr("t2", "wald")
put_group(G, "t2_coverage_fiber_and_wald",
          {"fiber": t2_fiber["coverage_mean"], "wald": t2_wald["coverage_mean"]}, at="at $t_2$ the fiber covers")
cs_, ci_ = get_tr("t2", "p_catoni_cs"), get_tr("t2", "p_catoni_ci")
put_group(G, "p_catoni_on_t2",
          {"central_moment_order": tr["p_moment_bound"]["t2"]["p"],
           "sequence_coverage": cs_["coverage_mean"], "fixed_n_coverage": ci_["coverage_mean"],
           "sequence_width_over_fiber_width": cs_["width_mean"] / t2_fiber["width_mean"],
           "fixed_n_width_over_fiber_width": ci_["width_mean"] / t2_fiber["width_mean"]},
          at="central moment of order $")
finite = [get_tr(law, "bellman")["coverage_mean"] for law in ("gaussian", "uniform", "laplace", "t4")]
put_group(G, "fiber_coverage_range_finite_variance", {"smallest": min(finite), "largest": max(finite)},
          at="fiber at the true variance covers $")
print(json.dumps(NUMBERS[G], indent=1))

# %% [markdown]
# ## At a fixed sample size the Markov threshold costs the interval a width premium and the test a power gap
#
# Closed forms only. Gaussian data with known unit variance, $\alpha = 0.05$; the standardized statistic
# $Z = \sqrt n(\bar X_n - \theta_0)/\sigma$ is $N(\delta\sqrt n, 1)$ at effect size $\delta$, and each test
# rejects when $|Z| \ge c$, so its power is $\Phi(\delta\sqrt n - c) + \Phi(-\delta\sqrt n - c)$.

# %%
ALPHA_FN = 0.05  # the figure's level, a setting
SIGMA_FN = 1.0
TAU2 = 1.0  # the prior variance of the Gaussian mixing law over the mean
V0 = SIGMA_FN ** 2 / TAU2
Z_HALF = float(stats.norm.ppf(1.0 - ALPHA_FN / 2.0))
Z_STAR = math.acosh(ALPHA_FN ** -2) / math.sqrt(2.0 * math.log(1.0 / ALPHA_FN))
C_LR = math.sqrt(2.0 * math.log(1.0 / ALPHA_FN))
HALO_FN = [pe.withStroke(linewidth=3.0, foreground="white")]


def c_mix(n):
    """Critical value of the Gaussian-mixture e-value at threshold 1/alpha, on the scale of |Z|."""
    vn = np.asarray(n, float) * SIGMA_FN ** 2
    return np.sqrt(2.0 * (vn + V0) / vn * (math.log(1.0 / ALPHA_FN) + 0.5 * np.log1p(vn / V0)))


def coverage_bellman():
    return 1.0 - 2.0 * float(stats.norm.cdf(-Z_STAR))


def coverage_wald():
    return 1.0 - 2.0 * float(stats.norm.cdf(-Z_HALF))


def width_fn(z, n):
    return 2.0 * SIGMA_FN * z / np.sqrt(np.asarray(n, float))


def power(c, n, delta):
    m = np.asarray(delta, float) * np.sqrt(np.asarray(n, float)) / SIGMA_FN
    return stats.norm.cdf(m - c) + stats.norm.cdf(-m - c)


WALD = (OKABE_ITO["blue"], "o", "Wald")
TILT_IV = (OKABE_ITO["vermillion"], "s", "Bellman")
TILT_TS = (OKABE_ITO["vermillion"], "s", r"tilt-optimized likelihood ratio, threshold $1/\alpha$")
MIX = (OKABE_ITO["green"], "^", r"Gaussian-mixture e-value, $\tau^2=1$")
MS = 4.5


def _label_fn(ax, x, y, s, **kw):
    ax.text(x, y, s, fontsize=8, path_effects=HALO_FN, **kw)


def interval_block(ax_c, ax_w) -> dict:
    ns_dense = np.geomspace(8.0, 1250.0, 300)
    ns_mark = np.array([10, 20, 50, 100, 200, 500, 1000], float)
    cb, cw = coverage_bellman(), coverage_wald()
    for (col, mk, _), val in ((WALD, cw), (TILT_IV, cb)):
        ax_c.plot(ns_dense, np.full_like(ns_dense, val), "-", color=col, lw=1.0, zorder=2)
        ax_c.plot(ns_mark, np.full_like(ns_mark, val), mk, color=col, ms=MS, ls="none", zorder=3)
    _label_fn(ax_c, 0.5, cb + 0.0035, r"Bellman: $1-2\Phi(-z_*)=%.4f$" % cb, color=TILT_IV[0],
              ha="center", va="bottom", transform=ax_c.get_yaxis_transform())
    _label_fn(ax_c, 0.5, cw + 0.0035, r"Wald: $1-\alpha=%.2f$" % cw, color=WALD[0],
              ha="center", va="bottom", transform=ax_c.get_yaxis_transform())
    ax_c.set_ylim(0.935, 1.008)
    ax_c.set_yticks([0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00])
    ax_c.set_ylabel("coverage")
    ax_c.set_title("(a) Coverage", loc="left")
    for (col, mk, _), z in ((WALD, Z_HALF), (TILT_IV, Z_STAR)):
        ax_w.plot(ns_dense, width_fn(z, ns_dense), "-", color=col, lw=1.0, zorder=2)
        ax_w.plot(ns_mark, width_fn(z, ns_mark), mk, color=col, ms=MS, ls="none", zorder=3)
    ratio = Z_STAR / Z_HALF
    n_arrow = 30.0
    lo, hi = float(width_fn(Z_HALF, n_arrow)), float(width_fn(Z_STAR, n_arrow))
    ax_w.annotate("", xy=(n_arrow, hi), xytext=(n_arrow, lo),
                  arrowprops={"arrowstyle": "<->", "color": REF, "lw": 0.9, "shrinkA": 0, "shrinkB": 0}, zorder=4)
    _label_fn(ax_w, n_arrow * 1.1, hi * 1.15, r"$\times\,z_*/z_{\alpha/2}=%.3f$" % ratio, color=REF,
              ha="left", va="bottom")
    ax_w.set_yscale("log")
    ax_w.set_yticks([0.1, 0.2, 0.5, 1.0, 2.0])
    ax_w.set_yticklabels(["0.1", "0.2", "0.5", "1", "2"])
    ax_w.minorticks_off()
    ax_w.set_ylim(0.1, 2.3)
    ax_w.set_ylabel("interval width")
    ax_w.set_title("(b) Width", loc="left")
    for ax in (ax_c, ax_w):
        ax.set_xscale("log")
        ax.set_xlim(8.0, 1250.0)
        ax.set_xlabel("sample size $n$")
        ax.set_xticks([10, 100, 1000])
        ax.set_xticklabels(["10", "100", "1000"])
    return {"coverage_bellman": cb, "coverage_wald": cw, "ratio": ratio}


def test_block(ax_p, ax_t, ax_g) -> None:
    ns_dense = np.geomspace(40.0, 620.0, 300)
    ns_mark = np.array([50, 100, 200, 500], float)
    tests = ((WALD, lambda n: Z_HALF, 0.87), (TILT_TS, lambda n: C_LR, 1.0), (MIX, c_mix, 1.15))
    for ax, delta in ((ax_p, 0.5), (ax_t, 0.0)):
        for (col, mk, _), crit, dodge in tests:
            ax.plot(ns_dense, power(crit(ns_dense), ns_dense, delta), "-", color=col, lw=1.0, zorder=2)
            xm = ns_mark * (dodge if delta > 0 else 1.0)
            ax.plot(xm, power(crit(xm), xm, delta), mk, color=col, ms=MS, ls="none", zorder=3)
    ax_p.set_ylim(0.45, 1.03)
    ax_p.set_ylabel("power")
    ax_p.set_title(r"(c) Power at $\delta=0.5$", loc="left")
    ax_t.set_yscale("log")
    ax_t.set_ylim(2.5e-4, 0.12)
    ax_t.set_yticks([1e-3, 1e-2, 0.05])
    ax_t.set_yticklabels(["0.001", "0.01", "0.05"])
    ax_t.set_ylabel("size")
    ax_t.set_title(r"(d) Size under $H_0$", loc="left")
    for ax in (ax_p, ax_t):
        ax.set_xscale("log")
        ax.set_xlim(40.0, 620.0)
        ax.set_xlabel("sample size $n$")
        ax.set_xticks([50, 100, 200, 500])
        ax.set_xticklabels(["50", "100", "200", "500"])
        ax.minorticks_off()
    n_focus = 200.0
    dd = np.linspace(0.0, 0.6, 400)
    d_mark = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

    def p_wald(d):
        return power(Z_HALF, n_focus, d)

    for (col, mk, _), crit, offs in ((TILT_TS, C_LR, -0.017), (MIX, float(c_mix(n_focus)), 0.017)):
        ax_g.plot(dd, p_wald(dd) - power(crit, n_focus, dd), "-", color=col, lw=1.0, zorder=2)
        xm = d_mark + offs
        ax_g.plot(xm, p_wald(xm) - power(crit, n_focus, xm), mk, color=col, ms=MS, ls="none", zorder=3)
    ax_g.axhline(0.0, color=REF, ls="--", lw=0.8, zorder=1)
    ax_g.set_xlim(0.0, 0.6)
    ax_g.set_ylim(-0.04, 0.62)
    ax_g.set_xlabel(r"effect size $\delta$")
    ax_g.set_ylabel("power gap to Wald")
    ax_g.set_title(r"(e) Gap at $n=200$", loc="left")


apply_style()
fig = plt.figure(figsize=(TEXT_WIDTH_IN, 4.95), layout="constrained")
top, bot = fig.subfigures(2, 1, height_ratios=[2.3, 2.65], hspace=0.03)
ax_c, ax_w = top.subplots(1, 2)
ax_p, ax_t, ax_g = bot.subplots(1, 3)
iv = interval_block(ax_c, ax_w)
test_block(ax_p, ax_t, ax_g)
h_iv = [Line2D([], [], color=c, marker=mk, ms=MS, lw=1.0, label=lab) for c, mk, lab in (WALD, TILT_IV)]
top.legend(handles=h_iv, loc="outside lower center", ncols=2, frameon=False, handlelength=1.8, columnspacing=1.6)
h_ts = [Line2D([], [], color=c, marker=mk, ms=MS, lw=1.0, label=lab) for c, mk, lab in (WALD, TILT_TS, MIX)]
bot.legend(handles=h_ts, loc="outside lower center", ncols=3, frameon=False, handlelength=1.8, columnspacing=1.2)
save_pdf(fig, "fixed-n-price-closed.pdf")

# %%
G = "fixed_n_price_caption"
put(G, "level", ALPHA_FN, at=r"gaussian data with known unit variance, $\alpha =")
put(G, "bellman_coverage", coverage_bellman(), at=r"(a) coverage: $1 - 2\phi(-z_\ast) =")
put(G, "bellman_over_wald_width", Z_STAR / Z_HALF, at=r"the bellman interval is $z_\ast/z_{\alpha/2} =")
put(G, "wald_critical_value", Z_HALF, at=r"the critical value is $z_{\alpha/2} =")
put(G, "likelihood_ratio_critical_value", C_LR, at=r"for wald and $\sqrt{2\log(1/\alpha)} =")
put_group(G, "mixture_critical_value_n50_and_n500", {"n50": float(c_mix(50)), "n500": float(c_mix(500))},
          at="that critical value rises from $")
put(G, "power_panel_effect_size", 0.5, at=r"(c) power at $\delta =")  # the panel's setting
put(G, "wald_size", float(power(Z_HALF, 50, 0.0)), at="(d) size under $h_0$, on a log scale:")
put(G, "likelihood_ratio_size", float(power(C_LR, 50, 0.0)),
    at=r"for wald, $2\phi(-\sqrt{2\log(1/\alpha)}) =")
put_group(G, "mixture_size_n50_and_n500",
          {"n50": float(power(c_mix(50), 50, 0.0)), "n500": float(power(c_mix(500), 500, 0.0))},
          at="and for the mixture e-value $")
put(G, "gap_panel_effect_size", 0.2, at=r"power given up to wald at $n = 200$. at $\delta =")  # a setting
put_group(G, "power_at_n200_effect_0p2",
          {"mixture": float(power(c_mix(200), 200, 0.2)), "wald": float(power(Z_HALF, 200, 0.2))},
          at="the mixture e-value has power $")
print(json.dumps(NUMBERS[G], indent=1))

# %% [markdown]
# ## Outside the separable Legendre-dual class a fiber on real data can be non-convex and even disconnected
#
# Two subsamples of the California-housing block groups, each the one with the median convexity defect
# among those whose fiber splits at $\alpha = 0.05$: the Cauchy split-likelihood-ratio fiber on 20
# latitudes (10 fit, 10 score), and the multivariate Student-$t$(3) fiber on 30 (longitude, latitude) pairs
# (15 fit, 15 score). The surfaces are recomputed from the stored parent rows and checked against the stored
# roots, component counts, areas and merge budgets before anything is drawn.

# %%
ca = load("california_housing_columns.json.gz")
lat = np.asarray(ca["columns"]["latitude"], float)
lon = np.asarray(ca["columns"]["longitude"], float)
fib = load("bimodal_fiber_subsamples.json.gz")
fsub = fib["substrate"]
lat_mu, lat_sd = float(lat.mean()), float(lat.std())
lon_mu, lon_sd = float(lon.mean()), float(lon.std())
close(lat_mu, fsub["latitude_mean_sd"][0], "latitude mean")
close(lat_sd, fsub["latitude_mean_sd"][1], "latitude sd")
close(lon_mu, fsub["longitude_mean_sd"][0], "longitude mean")
close(lon_sd, fsub["longitude_mean_sd"][1], "longitude sd")
z1 = (lat - lat_mu) / lat_sd
z2 = np.c_[(lon - lon_mu) / lon_sd, z1]

lc = fib["latitude_cauchy"]
lo_g, hi_g, step_g = lc["theta_grid"]
THETA_GRID = lo_g + step_g * np.arange(int(round((hi_g - lo_g) / step_g)) + 1)
ALPHAS_1D = [pa["alpha"] for pa in lc["replicates"][0]["per_alpha"]]
mv = fib["longitude_latitude_mvt3"]
ALPHAS_2D = [pa["alpha"] for pa in mv["replicates"][0]["per_alpha"]]
AI = ALPHAS_1D.index(0.05)
assert geo.representative(lc["replicates"], AI) == lc["representative_replicate_alpha_0p05"]
assert geo.representative(mv["replicates"], ALPHAS_2D.index(0.05)) == mv["representative_replicate_alpha_0p05"]


def panel_1d() -> dict:
    i = lc["representative_replicate_alpha_0p05"]
    rep = lc["replicates"][i]
    idx = np.asarray(rep["parent_rows"], dtype=int)
    d = z1[idx]
    half = lc["n"] // 2
    d1, d2 = d[:half], d[half:]
    mle, loge, scalar = geo.loge_1d(d1, d2, 1.0, fsub["cauchy_tied_scale"], THETA_GRID)
    if abs(mle - rep["mle"]) > 1e-12:
        raise AssertionError(f"location {mle} differs from the stored {rep['mle']}")
    checks = []
    for a, pa in zip(ALPHAS_1D, rep["per_alpha"], strict=True):
        level = float(np.log(1.0 / a))
        res = max(abs(scalar(float(r)) - level) for r in pa["roots"])
        ivs = geo.intervals(THETA_GRID, loge, level)
        flat = [x for iv in ivs for x in iv]
        end_err = (max(abs(x - y) for x, y in zip(flat, pa["roots"], strict=True))
                   if len(flat) == len(pa["roots"]) else np.inf)
        if res > 1e-10 or len(ivs) != pa["n_components"] or end_err > 2 * step_g:
            raise AssertionError(f"alpha={a}: residual {res:.2e}, components {len(ivs)} vs {pa['n_components']}, "
                                 f"endpoint error {end_err:.2e}")
        checks.append({"alpha": a, "budget_nats": level, "roots": pa["roots"]})
    barrier = geo.merge_budget(loge)
    if abs(barrier - rep["two_well_barrier"]) > 1e-9:
        raise AssertionError(f"barrier {barrier} differs from the stored {rep['two_well_barrier']}")
    gauss = geo.gaussian_companion_1d(d2, fsub["gaussian_tied_scale"], THETA_GRID)
    return {"theta_deg": lat_mu + lat_sd * THETA_GRID, "curve": loge, "gauss": gauss,
            "d2_deg": lat_mu + lat_sd * d2, "barrier": float(barrier), "checks": checks}


def panel_2d() -> dict:
    i = mv["representative_replicate_alpha_0p05"]
    rep = mv["replicates"][i]
    idx = np.asarray(rep["parent_rows"], dtype=int)
    W = geo.sym_inv_sqrt(np.asarray(fsub["mvt3_tied_scatter"]))
    U = z2[idx] @ W.T
    half = mv["n"] // 2
    D1, D2 = U[:half], U[half:]
    Up = z2 @ W.T
    margin = mv["window_margin"]
    clip = (Up.min(axis=0) - margin, Up.max(axis=0) + margin)
    t1, t2, hh = geo.window_2d(np.vstack([D1, D2]), mv["grid_step"], margin, clip=clip)
    th, loge = geo.loge_2d(D1, D2, 3.0, t1, t2)
    if np.max(np.abs(th - np.asarray(rep["mle"]))) > 1e-6:
        raise AssertionError(f"location {th} differs from the stored {rep['mle']}")
    checks = []
    for a, pa in zip(ALPHAS_2D, rep["per_alpha"], strict=True):
        level = float(np.log(1.0 / a))
        mask = loge <= level
        ncomp = int(geo.label(mask)[1])
        area = float(mask.sum()) * hh * hh
        touches = bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())
        if ncomp != pa["n_components"] or abs(area - pa["area"]) > 1e-9 or touches:
            raise AssertionError(f"alpha={a}: components {ncomp} vs {pa['n_components']}, area {area} vs "
                                 f"{pa['area']}, touches {touches}")
        checks.append({"alpha": a, "budget_nats": level})
    merge = geo.bisect_last_transition(lambda L: geo.label(loge <= L)[1], float(np.log(1 / 0.2)),
                                       float(np.log(1 / 3e-4)))
    if merge is None or abs(merge - rep["merge_budget_bracket"]) > 1e-6:
        raise AssertionError(f"merge {merge} differs from the stored {rep['merge_budget_bracket']}")
    Winv = np.linalg.inv(W)
    T1, T2 = np.meshgrid(t1, t2)
    Z = np.stack([T1, T2], axis=-1) @ Winv.T

    def to_deg(P):
        Q = np.atleast_2d(P) @ Winv.T
        return lon_mu + lon_sd * Q[:, 0], lat_mu + lat_sd * Q[:, 1]

    return {"lon": lon_mu + lon_sd * Z[..., 0], "lat": lat_mu + lat_sd * Z[..., 1], "loge": loge,
            "merge": float(merge), "checks": checks, "mle_deg": to_deg(th), "d2_deg": to_deg(D2)}


pa1, pb2 = panel_1d(), panel_2d()
print("real-data fibers: stored locations, roots, component counts, areas, barrier and merge budget reproduced")

_LADDER = [OKABE_ITO[c] for c in ("blue", "green", "orange", "vermillion", "purple")]
_LADDER_NATS = [float(np.log(1.0 / a)) for a in ALPHAS_2D]


def budget_color(nats: float) -> str:
    return _LADDER[int(np.argmin([abs(nats - b) for b in _LADDER_NATS]))]


apply_style()
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.15), gridspec_kw={"width_ratios": [1.0, 1.05]})
th, curve = pa1["theta_deg"], pa1["curve"]
lo_deg, hi_deg = 32.0, 40.5
keep = (th >= lo_deg) & (th <= hi_deg)
ax_a.plot(th[keep], pa1["gauss"][keep], color=REF, lw=1.1, ls="--", zorder=2)
ax_a.plot(th[keep], curve[keep], color=OKABE_ITO["black"], lw=1.3, zorder=3)
ax_a.axhline(pa1["barrier"], color=REF, lw=0.9, zorder=1)
ax_a.annotate("barrier", xy=(38.75, pa1["barrier"]), xytext=(0, 2), textcoords="offset points",
              fontsize=8, color=REF, ha="left", va="bottom")
ax_a.annotate(f"{pa1['barrier']:.1f}", xy=(hi_deg, pa1["barrier"]), xytext=(4, 0), textcoords="offset points",
              fontsize=8, color=REF, va="center", ha="left")
for c in pa1["checks"]:
    level, col = c["budget_nats"], budget_color(c["budget_nats"])
    ax_a.axhline(level, color=col, lw=0.7, ls=":", zorder=1)
    r = c["roots"]
    for k in range(0, len(r), 2):
        lo_r = lat_mu + lat_sd * r[k]
        hi_r = lat_mu + lat_sd * r[k + 1]
        ax_a.plot([lo_r, hi_r], [level, level], color=col, lw=3.4, solid_capstyle="butt", zorder=4)
    ax_a.annotate(f"{level:.1f}", xy=(hi_deg, level), xytext=(4, 0), textcoords="offset points",
                  fontsize=8, color=col, va="center", ha="left")
ax_a.plot(pa1["d2_deg"], np.full(len(pa1["d2_deg"]), -6.35), "|", color=OKABE_ITO["black"], ms=7, mew=1.0, zorder=5)
g_th = th[keep]
g_val = pa1["gauss"][keep]
j = int(np.argmin(g_val))
ax_a.annotate("Gaussian\nconstruction,\nsame data", xy=(float(g_th[j]), float(g_val[j])), xytext=(36.25, -3.1),
              textcoords="data", fontsize=8, color=REF, ha="center", va="center", linespacing=1.1,
              arrowprops={"arrowstyle": "-", "color": REF, "lw": 0.7, "shrinkA": 2, "shrinkB": 1})
ax_a.set_xlim(lo_deg, hi_deg)
ax_a.set_ylim(-7.0, 9.6)
ax_a.set_xlabel(r"latitude $\theta$ (degrees)")
ax_a.set_ylabel(r"$\log E_n(\theta)$  (nats)")
ax_a.set_title("(a) One dimension")
levels2 = [c["budget_nats"] for c in pb2["checks"]]
cols2 = [budget_color(v) for v in levels2]
ax_b.contourf(pb2["lon"], pb2["lat"], pb2["loge"], levels=[float(pb2["loge"].min()), *levels2], colors=cols2,
              alpha=0.28)
ax_b.contour(pb2["lon"], pb2["lat"], pb2["loge"], levels=levels2, colors=cols2, linewidths=1.1)
ax_b.plot(*pb2["d2_deg"], "o", ms=2.6, mfc="none", mec=OKABE_ITO["black"], mew=0.7, zorder=5)
ax_b.plot(*pb2["mle_deg"], marker="*", ms=8, color=REF, ls="none", zorder=6)
handles = [plt.Line2D([], [], color=c, lw=1.6, label=f"{v:.1f}") for v, c in zip(levels2, cols2, strict=True)]
ax_b.legend(handles=handles, title="budget (nats)", title_fontsize=8, fontsize=8, loc="upper right",
            frameon=False, handlelength=1.2, handletextpad=0.4, borderaxespad=0.3)
ax_b.set_xlim(-124.6, -115.6)
ax_b.set_ylim(32.3, 39.9)
ax_b.set_aspect("equal", adjustable="box")
ax_b.set_xlabel(r"longitude $\theta_1$ (degrees)")
ax_b.set_ylabel(r"latitude $\theta_2$ (degrees)")
ax_b.set_title("(b) Two dimensions")
fig.tight_layout()
save_pdf(fig, "nonconvex-fibers-real.pdf")

# %%
G = "nonconvex_fibers_caption"
put(G, "latitude_barrier_nats", lc["replicates"][lc["representative_replicate_alpha_0p05"]]["two_well_barrier"],
    at="the two intervals merge once the budget reaches the barrier of $")
put(G, "longitude_latitude_merge_budget_nats",
    mv["replicates"][mv["representative_replicate_alpha_0p05"]]["merge_budget_bracket"],
    at="the barrier between the two clusters at $")
put(G, "representative_split_level", ALPHAS_1D[AI], at=r"among those whose fiber splits at $\alpha =")
print(json.dumps(NUMBERS[G], indent=1))

# %% [markdown]
# ## Coverage across the true mean for a Gaussian mean
#
# The exact coverage of Wald, Bellman and four Bayesian credible intervals (prior scales
# $\tau \in \{0.1, 0.3, 1, 10\}$, prior mean 0) at the true means of the stored sweep, $n = 100$, $\sigma = 1$
# known: closed forms (part 3 of `main_figures_closed_forms.py`), checked against the sweep's stored Monte Carlo
# coverage before they are drawn. The plot at the right magnifies the band from 0.93 to 1.

# %%
cal = load("gaussian_mean_coverage_across_theta.json")
apply_style()
theta_c = np.asarray(cal["theta"], dtype=float)
n_cal, alpha_cal, reps_cal = int(cal["n"]), float(cal["alpha"]), int(cal["n_sims"])
SIGMA_CAL = 1.0  # the known scale of the stored sweep (a setting of the run)
CAL_KEY = {"wald": "wald_coverage", "bellman": "bellman_coverage", 0.1: "bayes_tau0p1_coverage",
           0.3: "bayes_tau0p3_coverage", 1.0: "bayes_tau1_coverage", 10.0: "bayes_tau10_coverage"}
assert [float(t) for t in cal["bayes_tau_list"]] == [0.1, 0.3, 1.0, 10.0]
assert len(theta_c) == 31 and theta_c[0] == -3.0 and theta_c[-1] == 3.0 and theta_c[15] == 0.0


def cal_exact(m, theta) -> np.ndarray:
    """The exact coverage of interval `m` ("wald", "bellman" or a prior scale tau) at the true means `theta`."""
    th = np.asarray(theta, dtype=float)
    if m == "wald":
        return np.full_like(th, cf.wald_coverage(alpha_cal))
    if m == "bellman":
        return np.full_like(th, cf.bellman_coverage(alpha_cal))
    return cf.credible_coverage(th, n_cal, SIGMA_CAL, m, alpha_cal)


# Instrument check: at each of the 31 stored true means, every interval's stored Monte Carlo coverage lies
# within four binomial standard errors of its closed form (the variance floored at one replicate's).
for m, key in CAL_KEY.items():
    p = cal_exact(m, theta_c)
    se = np.sqrt(np.maximum(p * (1.0 - p), 1.0 / reps_cal) / reps_cal)
    z_worst = float(np.max(np.abs(np.asarray(cal[key], dtype=float) - p) / se))
    assert z_worst < 4.0, (m, z_worst)
    print(f"{m}: stored Monte Carlo coverage within {z_worst:.2f} standard errors of the closed form")

# Each curve keeps its colour, marker and legend name. Lines are drawn under every marker, and each curve's
# markers sit at true means of its own, so that no marker covers another where the curves meet.
CAL_STYLE = {
    "wald": dict(color=METHOD_COLOR["wald"], marker=METHOD_MARKER["wald"], label="Wald", ms=5, lw=1.0, mfc="white", mew=1.1),
    "bellman": dict(color=METHOD_COLOR["bellman"], marker=METHOD_MARKER["bellman"],
                    label=METHOD_LABEL["bellman"], ms=4, lw=1.2),
    0.1: dict(color=OKABE_ITO["purple"], marker="D", label=r"Bayesian, $\tau=0.1$", ms=4, lw=1.2),
    0.3: dict(color=OKABE_ITO["orange"], marker="X", label=r"Bayesian, $\tau=0.3$", ms=4, lw=1.2),
    1.0: dict(color=OKABE_ITO["green"], marker="^", label=r"Bayesian, $\tau=1$", ms=3.5, lw=1.0),
    10.0: dict(color=OKABE_ITO["sky"], marker="v", label=r"Bayesian, $\tau=10$", ms=3.5, lw=1.0),
}
DRAW_ORDER = [1.0, 10.0, 0.3, 0.1, "bellman", "wald"]  # bottom to top
MARKS = {  # the true means that carry each curve's markers: the full range, then the magnified band
    "main": {"wald": [-3.0, -1.8, -0.6, 0.6, 1.8, 3.0], "bellman": [-2.4, -1.2, 1.2, 2.4],
             0.1: [-2.5, -1.5, -0.4, 0.4, 1.5, 2.5], 0.3: [-2.7, -1.8, -0.9, 0.9, 1.8, 2.7],
             1.0: [-2.2, -1.0, 1.0, 2.2], 10.0: [-2.6, -1.4, 1.4, 2.6]},
    "band": {"wald": [-3.0, -1.5, 1.5, 3.0], "bellman": [-2.25, -0.75, 0.75, 2.25],
             1.0: [-2.5, -1.0, 0.0, 1.0, 2.5], 10.0: [-2.0, -0.5, 0.5, 2.0]},
}
BAND = (0.93, 1.0)  # the coverage band the right-hand plot magnifies
theta_f = np.linspace(theta_c[0], theta_c[-1], 601)

fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw={"width_ratios": [2.2, 1.0]})
for a, part in ((ax, "main"), (ax_b, "band")):
    members = [m for m in DRAW_ORDER if m in MARKS[part]]
    for k, m in enumerate(members):
        st = CAL_STYLE[m]
        a.plot(theta_f, cal_exact(m, theta_f), "-", color=st["color"], lw=st["lw"], zorder=2.0 + 0.1 * k)
        mt = np.asarray(MARKS[part][m], dtype=float)
        a.plot(mt, cal_exact(m, mt), st["marker"], ls="none", color=st["color"], ms=st["ms"],
               mfc=st.get("mfc", st["color"]), mew=st.get("mew", 1.0), zorder=3.0 + 0.1 * k)
    a.axhline(1.0 - alpha_cal, color=REF, linestyle="--", lw=0.8, zorder=2.9)
ax.axhspan(*BAND, color=REF, alpha=0.12, lw=0, zorder=1.0)
ax.set_xlabel(r"true $\theta$ (prior mean $0$)")
ax.set_ylabel("exact coverage")
ax.set_title(rf"(c) coverage across $\theta$ for a Gaussian mean ($n={n_cal}$)", loc="left")
ax.set_ylim(-0.05, 1.05)  # the markers on zero clear the lower axis
ax_b.set_xlabel(r"true $\theta$")
ax_b.set_ylim(*BAND)
ax_b.set_yticks([0.93, 0.95, 0.97, 0.99])
handles = [Line2D([], [], color=CAL_STYLE[m]["color"], marker=CAL_STYLE[m]["marker"], ms=CAL_STYLE[m]["ms"],
                  lw=CAL_STYLE[m]["lw"], mfc=CAL_STYLE[m].get("mfc", CAL_STYLE[m]["color"]),
                  mew=CAL_STYLE[m].get("mew", 1.0), label=CAL_STYLE[m]["label"])
           for m in ("wald", "bellman", 0.1, 0.3, 1.0, 10.0)]
handles.append(Line2D([], [], color=REF, linestyle="--", lw=0.8, label=r"nominal $1-\alpha$"))
fig.legend(handles=handles, fontsize=8, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0),
           handlelength=1.8, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.17, 1, 1))
save_pdf(fig, "calibration.pdf")

# %%
G = "calibration_caption"
taus_cal = [float(t) for t in cal["bayes_tau_list"]]
cov_mod = cal_exact(taus_cal[1], [0.0, -3.0, 3.0])  # tau = 0.3 at the prior mean and at the two edges
cov_weak = cal_exact(taus_cal[2], [0.0, -3.0, 3.0])  # tau = 1
assert abs(cov_mod[1] - cov_mod[2]) < 1e-12 and abs(cov_weak[1] - cov_weak[2]) < 1e-12  # even in theta
# The smallest |theta| of the sweep's grid from which the strongly informative prior's exact coverage prints
# as zero at the caption's two decimals.
abs_c = np.abs(theta_c)
prints_zero = np.round(cal_exact(taus_cal[0], theta_c), 2) == 0.0
collapse_from = min(float(t) for t in np.unique(abs_c) if prints_zero[abs_c >= t - 1e-12].all())
# The |theta| from which the weak prior's exact coverage is below nominal: the coverage falls as |theta| grows
# (checked on a grid of step 0.01), so the crossing is the one root that a bisection finds.
assert (np.diff(cal_exact(taus_cal[2], np.linspace(0.0, 3.0, 301))) < 0.0).all()
lo, hi = 0.0, 3.0
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if cal_exact(taus_cal[2], [mid])[0] >= 1.0 - alpha_cal else (lo, mid)
weak_below_from = hi

put(G, "gaussian_mean_level", alpha_cal, at=r"varies in $[-3, 3]$ at $n = 100$, $\alpha =")
put(G, "wald_exact_coverage", cf.wald_coverage(alpha_cal), at=r"independent of $\theta$ by construction, at $")
put(G, "bellman_exact_coverage", cf.bellman_coverage(alpha_cal), at="by construction, at $0.95$ and $")
put(G, "moderate_prior_scale", taus_cal[1], at=r"a moderately informative prior ($\tau =")
put(G, "moderate_prior_coverage_at_prior_mean", cov_mod[0], at="as the truth moves off the prior mean ($")
put(G, "moderate_prior_coverage_at_edge", min(cov_mod[1:]), at=r"0.96$ at $\theta = 0$ down to $")
put(G, "strong_prior_scale", taus_cal[0], at=r"a strongly informative prior ($\tau =")
put(G, "strong_prior_collapse_abs_theta", collapse_from, at=r"collapsing to zero once $|\theta| \gtrsim")
put(G, "weak_prior_coverage_at_prior_mean", cov_weak[0], at="its exact coverage falls from $")
put(G, "weak_prior_coverage_at_edge", min(cov_weak[1:]), at=r"0.951$ at $\theta = 0$ to $")
put(G, "weak_prior_below_nominal_from_abs_theta", weak_below_from, at=r"is below nominal from $|\theta| \approx")
print(json.dumps(NUMBERS[G], indent=1))

# %% [markdown]
# ## The likelihood-ratio region under real noise against the convex certificates
#
# $Y_i = s_i\mu^\ast + \varepsilon_i$ with $\mu^\ast = (1.5, 0)$, $n = 60$, and $\varepsilon_i$ drawn with
# replacement from the whitened (Population, HouseAge) rows of the California-housing data. The dataset drawn
# is the one with the median sign-invariant area ratio among the 100 shape datasets. It is regenerated from
# its stored seed and checked against the stored maximum, areas and component count before it is drawn; the
# coverages in the legend are the stored values over 1,200 datasets.

# %%
sg = load("sign_ambiguity_shape_datasets.json")
atoms = geo.whiten_cloud(np.c_[np.asarray(ca["columns"]["population"], float),
                               np.asarray(ca["columns"]["house_age"], float)])
rows_sg = sg["shape_datasets"]
order_sg = sorted(range(len(rows_sg)), key=lambda k: (rows_sg[k]["ratios"]["sign_invariant_wald_ellipse"], k))
want = rows_sg[order_sg[len(order_sg) // 2]]
rng = np.random.default_rng([*sg["seed_entropy"], int(want["dataset"])])
Y = geo.sign_sample(atoms, rng)
a_sg = geo.analyse_dataset(Y)
errs = {"mu_hat": float(np.max(np.abs(a_sg["mu_hat"] - np.asarray(want["mu_hat"]))))}
for k, v in want["areas"].items():
    errs[f"area:{k}"] = abs(a_sg["areas"][k] - v) / v
if a_sg["n_components"] != want["n_components"] or max(errs.values()) > 1e-9:
    raise AssertionError(f"regenerated dataset {want['dataset']} differs from the stored row: {errs}")
print("sign ambiguity: dataset", want["dataset"], "reproduced; largest relative error", max(errs.values()))

cov_sg = sg["coverage"]
r_sg = a_sg["ratios"]
CHI2 = geo.CHI2
apply_style()
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.2), gridspec_kw={"width_ratios": [1.2, 1.0]})
TT1, TT2, region = a_sg["TT1"], a_sg["TT2"], a_sg["region"]
ax0.contourf(TT1, TT2, region.astype(float), levels=[0.5, 1.5], colors=[OKABE_ITO["sky"]], alpha=0.55)
ax0.contour(TT1, TT2, region.astype(float), levels=[0.5], colors=[OKABE_ITO["blue"]], linewidths=1.2)
m = a_sg["maha"]
w_e, V_e = np.linalg.eigh(np.linalg.inv(m["Sinv"]) * CHI2 / geo.N_SIGN)
ang = np.degrees(np.arctan2(V_e[1, 1], V_e[0, 1]))
ax0.add_patch(mpatches.Ellipse(m["center"], 2 * np.sqrt(w_e[1]), 2 * np.sqrt(w_e[0]), angle=ang, fill=False,
                               edgecolor=OKABE_ITO["vermillion"], lw=1.4, ls="--"))
b = a_sg["wald_box"]
ax0.add_patch(mpatches.Rectangle(b["center"] - b["half"], 2 * b["half"][0], 2 * b["half"][1], fill=False,
                                 edgecolor=OKABE_ITO["orange"], lw=1.8, ls="-.", zorder=5))
e0 = a_sg["ell0"]
wb, Vb = np.linalg.eigh(np.linalg.inv(e0["B"]))
angb = np.degrees(np.arctan2(Vb[1, 1], Vb[0, 1]))
ax0.add_patch(mpatches.Ellipse((0.0, 0.0), 2 * np.sqrt(wb[1]), 2 * np.sqrt(wb[0]), angle=angb, fill=False,
                               edgecolor=OKABE_ITO["green"], lw=1.4, ls="-"))
MU_STAR = geo.MU_STAR
ax0.plot([MU_STAR[0], -MU_STAR[0]], [MU_STAR[1], -MU_STAR[1]], "*", color="#000000", ms=10)
ax0.plot(0, 0, "x", color=REF, ms=6, mew=1.4)
ax0.set_xlabel(r"$\theta_1$")
ax0.set_ylabel(r"$\theta_2$")
ax0.set_xlim(geo.GRID_LO, geo.GRID_HI)
ax0.set_ylim(-2.4, 2.4)
ax0.set_aspect("equal")
ax0.set_title("(a) Wilks region and convex certificates", loc="left")
COV_DECIMALS = 3  # the box covers 570 of 1,200 datasets, 0.475, which two decimals would print as 0.47


def lab_sg(name, key):
    c = cov_sg[key]["min_over_orbit"]
    return f"{name} ({r_sg[key.replace('_fair_tiebreak', '')]:.1f}$\\times$, cov. {c:.{COV_DECIMALS}f})"


handles = [
    mpatches.Patch(facecolor=OKABE_ITO["sky"], edgecolor=OKABE_ITO["blue"], alpha=0.7,
                   label=f"likelihood-ratio (Wilks) region (cov. {cov_sg['wilks_refined']['min_over_orbit']:.{COV_DECIMALS}f})"),
    plt.Line2D([], [], color=OKABE_ITO["vermillion"], ls="--", lw=1.4,
               label=lab_sg("Mahalanobis ellipse from $(\\bar y, S)$", "mahalanobis_ybar_S")),
    plt.Line2D([], [], color=OKABE_ITO["orange"], ls="-.", lw=1.8,
               label=lab_sg("Bonferroni box of Wald marginals", "wald_box_fair_tiebreak")),
    plt.Line2D([], [], color=OKABE_ITO["green"], ls="-", lw=1.4,
               label=lab_sg("sign-invariant Wald ellipse", "sign_invariant_wald_ellipse")),
    plt.Line2D([], [], color="#000000", marker="*", ls="", ms=8, label=r"true $\pm\mu^\ast$"),
]
t1 = TT1[0, :]
proj = []
mask = region.any(axis=0)
edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
proj.append(("Wilks region", [(t1[edges[i]], t1[edges[i + 1] - 1]) for i in range(0, len(edges), 2)],
             OKABE_ITO["blue"]))
mw = np.sqrt(CHI2 / geo.N_SIGN * np.linalg.inv(m["Sinv"])[0, 0])
proj.append(("Mahalanobis", [(m["center"][0] - mw, m["center"][0] + mw)], OKABE_ITO["vermillion"]))
proj.append(("Wald box", [(b["center"][0] - b["half"][0], b["center"][0] + b["half"][0])], OKABE_ITO["orange"]))
ew = np.sqrt(np.linalg.inv(e0["B"])[0, 0])
proj.append(("sign-invariant", [(-ew, ew)], OKABE_ITO["green"]))
for k, (_name, segs, col) in enumerate(proj):
    y = len(proj) - 1 - k
    for lo_s, hi_s in segs:
        ax1.plot([lo_s, hi_s], [y, y], color=col, lw=5, solid_capstyle="butt")
for mm in (-MU_STAR[0], MU_STAR[0]):
    ax1.axvline(mm, color="#000000", lw=0.8, ls=":")
ax1.set_yticks(range(len(proj)))
ax1.set_yticklabels([rw[0] for rw in proj][::-1])
ax1.set_xlim(geo.GRID_LO, geo.GRID_HI)
ax1.set_ylim(-0.6, len(proj) - 0.4)
ax1.set_xlabel(r"$\theta_1$")
ax1.set_title(r"(b) Projection onto $\theta_1$", loc="left")
fig.tight_layout(rect=(0, 0.2, 1, 1))
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0),
           handlelength=2.0, columnspacing=1.2)
save_pdf(fig, "bubbles-real.pdf")

# %% [markdown]
# ## Between-source statistic and combined width against the true mean separation
#
# Closed forms. Two sources, each $n = 50$ independent $N(\mu_j, \sigma^2)$ draws with $\sigma = 1$ known,
# $\mu_2 - \mu_1 = \Delta$, $\alpha = 0.05$. At equal study variances the between-source statistic is a
# quarter of a noncentral chi-square with one degree of freedom; the Bonferroni intersection of the two
# sources' intervals at $\alpha/2$ has a folded-normal mean width.

# %%
ALPHA_CB = 0.05
SIGMA_CB = 1.0
N_CB = 50
DELTA_MAX = 2.0
COL_D = OKABE_ITO["purple"]
COL_POOL = "#000000"
COL_BONF = OKABE_ITO["orange"]
COL_ONE = "0.45"
MS_CB = 4.5


def z_star(alpha: float) -> float:
    return math.acosh(alpha ** -2) / math.sqrt(2.0 * math.log(1.0 / alpha))


SD_D = SIGMA_CB * math.sqrt(2.0 / N_CB)


def dbar_noncentrality(delta):
    return N_CB * np.asarray(delta, float) ** 2 / (2.0 * SIGMA_CB ** 2)


def dbar_mean(delta):
    return (1.0 + dbar_noncentrality(delta)) / 4.0


def dbar_quantile(q: float, delta):
    lam = np.atleast_1d(dbar_noncentrality(delta))
    out = np.where(lam > 0, stats.ncx2.ppf(q, 1, np.maximum(lam, 1e-300)), stats.chi2.ppf(q, 1))
    return out / 4.0


def width_pooled() -> float:
    return 2.0 * z_star(ALPHA_CB) / math.sqrt(2.0 * N_CB / SIGMA_CB ** 2)


def width_one_source() -> float:
    return 2.0 * SIGMA_CB * z_star(ALPHA_CB) / math.sqrt(N_CB)


H_BONF = SIGMA_CB * z_star(ALPHA_CB / 2.0) / math.sqrt(N_CB)


def _m(lo: float, hi: float, mu: float, s: float) -> float:
    a, bb = (lo - mu) / s, (hi - mu) / s
    return mu * (stats.norm.cdf(bb) - stats.norm.cdf(a)) + s * (stats.norm.pdf(a) - stats.norm.pdf(bb))


def width_bonferroni_mean(delta: float) -> float:
    a, mu, s = 2.0 * H_BONF, float(delta), SD_D
    p_in = stats.norm.cdf((a - mu) / s) - stats.norm.cdf((-a - mu) / s)
    return float(a * p_in - (_m(0.0, a, mu, s) - _m(-a, 0.0, mu, s)))


apply_style()
dd = np.linspace(0.0, DELTA_MAX, 401)
dm = np.linspace(0.0, DELTA_MAX, 9)
fig, (ax_c, ax_d) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.7))
ax_c.fill_between(dd, dbar_quantile(0.25, dd), dbar_quantile(0.75, dd), color=COL_D, alpha=0.2, lw=0, zorder=1)
ax_c.plot(dd, dbar_mean(dd), "-", color=COL_D, lw=1.2, zorder=2)
ax_c.plot(dm, dbar_mean(dm), "D", color=COL_D, ms=MS_CB - 0.5, ls="none", zorder=3)
ax_c.set_xlabel(r"true mean separation $\Delta = \mu_2 - \mu_1$")
ax_c.set_ylabel(r"between-source statistic $\bar D_w$")
ax_c.set_title("(c) Between-source statistic, two sources", loc="left")
ax_c.set_xlim(-0.05, DELTA_MAX + 0.05)
ax_c.set_ylim(0.0, 31.0)
ax_c.legend(handles=[Line2D([], [], color=COL_D, marker="D", ms=MS_CB - 0.5, lw=1.2, label=r"$\bar D_w$, mean"),
                     Patch(facecolor=COL_D, alpha=0.2, label="interquartile range")],
            loc="upper left", frameon=False)
w_pool, w_one = width_pooled(), width_one_source()
w_bonf = np.array([width_bonferroni_mean(x) for x in dd])
for y, col, mk in ((w_one, COL_ONE, "^"), (w_pool, COL_POOL, "o")):
    ax_d.plot(dd, np.full_like(dd, y), "-", color=col, lw=1.2, zorder=2)
    ax_d.plot(dm, np.full_like(dm, y), mk, color=col, ms=MS_CB, ls="none", zorder=3)
ax_d.plot(dd, w_bonf, "-", color=COL_BONF, lw=1.2, zorder=2)
dm_b = dm[:-1] + (dm[1] - dm[0]) / 2.0
ax_d.plot(dm_b, [width_bonferroni_mean(x) for x in dm_b], "s", color=COL_BONF, ms=MS_CB, ls="none", zorder=3)
ax_d.set_xlabel(r"true mean separation $\Delta$")
ax_d.set_ylabel("combined interval width")
ax_d.set_title(rf"(d) Combined width, $n_j={N_CB}$", loc="left")
ax_d.set_xlim(-0.05, DELTA_MAX + 0.05)
ax_d.set_ylim(-0.03, 0.86)
ax_d.legend(handles=[Line2D([], [], color=COL_POOL, marker="o", ms=MS_CB, lw=1.2, label="Pooled statistic"),
                     Line2D([], [], color=COL_BONF, marker="s", ms=MS_CB, lw=1.2, label=r"Bonferroni $\alpha/2$"),
                     Line2D([], [], color=COL_ONE, marker="^", ms=MS_CB, lw=1.2, label="Single source")],
            loc="center right", bbox_to_anchor=(1.0, 0.36), frameon=False)
fig.tight_layout()
save_pdf(fig, "coincidence-bonus-widths-closed.pdf")

# %% [markdown]
# ## Coincidence bonus against separation
#
# $B_{\mathrm{coinc}}$ for Gaussian sources at uniform weights over the mean separation, over the weight
# simplex at $k = 3$, and the Jensen gap for categorical sources over the perturbation scale. The sweep is
# recomputed from its seed and closed forms (relative entropies of Gaussians and an 8000-point quadrature for
# the mixture), and checked against the stored summary of the sweep before it is drawn.
#
# The Gaussian curves are the same closed forms on a grid of 401 separations from 0 to 5, and pass through the
# five stored separations, drawn as markers. At $k = 2$, with means $\pm\Delta/2$, the bonus is
# $\mathbb{E}\log\cosh(\Delta Z/2)$ for $Z \sim N(0, 1)$; that curve is computed by adaptive quadrature and checked
# against the closed form at every separation. The value axis is linear below $0.01$ nats and logarithmic above,
# so the two-source curve shows beside the ten-source one.

# %%
from scipy import integrate  # noqa: E402

cbs = load("coincidence_bonus_sweep_summary.json")
rows_gauss, simplex, rows_cat = cf.coincidence_bonus_sweep(int(cbs["seed"]))
fresh = {
    "n_gauss_cells": len(rows_gauss),
    "n_cat_cells": len(rows_cat),
    "n_simplex_cells": len(simplex),
    "min_B_simplex": float(min(r["B"] for r in simplex)),
    "min_B_gauss": float(min(r["B_jensen"] for r in rows_gauss)),
    "max_two_formulae_residual_gauss": float(max(abs(r["two_formulae_residual"]) for r in rows_gauss)),
    "max_two_formulae_residual_cat": float(max(abs(r["two_formulae_residual"]) for r in rows_cat)),
    "rows_gauss_summary": rows_gauss[:5],
    "rows_cat_summary": rows_cat[:5],
}


def _max_dev(x, y) -> float:
    """Largest absolute difference between two JSON-like objects of the same shape (inf on a shape change)."""
    if isinstance(x, dict) and isinstance(y, dict):
        return max([_max_dev(x[k], y[k]) for k in x] or [0.0]) if set(x) == set(y) else math.inf
    if isinstance(x, list) and isinstance(y, list):
        return max([_max_dev(a, b) for a, b in zip(x, y, strict=True)] or [0.0]) if len(x) == len(y) else math.inf
    if isinstance(x, str) or isinstance(y, str):
        return 0.0 if x == y else math.inf
    return abs(float(x) - float(y))


dev = {k: _max_dev(json.loads(json.dumps(v)), cbs[k]) for k, v in fresh.items()}
exact = [k for k, v in fresh.items() if json.loads(json.dumps(v)) == cbs[k]]
print("coincidence bonus: fields reproduced exactly:", len(exact), "of", len(fresh), "; largest deviation",
      max(dev.values()))
assert max(dev.values()) <= 1e-12, dev

KS = [2, 3, 5, 10]
DELTAS_DENSE = np.linspace(0.0, 5.0, 401)


def b_coinc_uniform(k: int, delta: float) -> float:
    """B_coinc of k unit-variance Gaussian sources with means spaced delta apart, at uniform weights."""
    mus = np.linspace(-delta / 2 * (k - 1), delta / 2 * (k - 1), k)
    return cf.gaussian_b_coinc(mus, np.ones(k), np.ones(k) / k)[0]


def b_coinc_two(delta: float) -> float:
    """B_coinc at k = 2: E log cosh(delta Z / 2) for Z ~ N(0, 1), by adaptive quadrature over z >= 0."""

    def f(z: float) -> float:
        a = delta * z / 2.0
        return (a + math.log1p(math.exp(-2.0 * a)) - math.log(2.0)) * math.exp(-z * z / 2.0)

    val, _err = integrate.quad(f, 0.0, math.inf, epsabs=0.0, epsrel=1e-13, limit=200)
    return 2.0 * val / math.sqrt(2.0 * math.pi)


curves = {k: np.array([b_coinc_uniform(k, d) for d in DELTAS_DENSE]) for k in KS}
two = np.array([b_coinc_two(d) for d in DELTAS_DENSE])
print("k = 2: largest |B_coinc - E log cosh(Delta Z/2)| over the dense grid:", float(np.max(np.abs(two - curves[2]))))
assert float(np.max(np.abs(two - curves[2]))) <= 1e-12
curves[2] = two
for r in rows_gauss:
    if r["scheme"] == "uniform":
        i = int(np.argmin(np.abs(DELTAS_DENSE - r["delta"])))
        assert abs(DELTAS_DENSE[i] - r["delta"]) <= 1e-12, r["delta"]
        close(float(curves[r["k"]][i]), r["B_jensen"], f"dense curve at k={r['k']}, delta={r['delta']}", rtol=0.0,
              atol=1e-12)

apply_style()
fig, axes = plt.subplots(1, 3, figsize=(0.99 * TEXT_WIDTH_IN, 2.45), layout="constrained",
                         gridspec_kw={"width_ratios": [1.0, 1.08, 1.0]})
fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.04)
colours = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
markers = ["o", "s", "^", "D"]
ax = axes[0]
for k, c, mk in zip(KS, colours, markers, strict=True):
    sub_rows = [r for r in rows_gauss if r["k"] == k and r["scheme"] == "uniform"]
    ax.plot(DELTAS_DENSE, curves[k], "-", color=c, lw=1.2)
    ax.plot([r["delta"] for r in sub_rows], [r["B_jensen"] for r in sub_rows], mk, color=c, ms=3.5, ls="none")
# linear below 0.01 nats, logarithmic above; this linscale makes the two parts meet with the same slope
ax.set_yscale("symlog", linthresh=0.01, linscale=0.9 / math.log(10.0))
ax.set_ylim(-0.005, 180.0)
ax.set_yticks([0.0, 0.01, 0.1, 1.0, 10.0, 100.0], ["0", "0.01", "0.1", "1", "10", "100"])
ax.set_xlabel(r"mean separation $\Delta$")
ax.set_ylabel(r"$B_{\mathrm{coinc}}$ (nats)")
ax.set_title("(a) Gaussian, uniform weights")
ax.legend(handles=[Line2D([], [], color=c, marker=mk, ms=3.5, lw=1.2, label=f"$k={k}$")
                   for k, c, mk in zip(KS, colours, markers, strict=True)],
          frameon=False, loc="lower right", handlelength=1.4, borderaxespad=0.2)
ax = axes[1]
a1 = np.array([r["alphas"][0] for r in simplex])
a2 = np.array([r["alphas"][1] for r in simplex])
sc = ax.scatter(a1, a2, c=[r["B"] for r in simplex], cmap="viridis", s=13, linewidths=0)
cb = fig.colorbar(sc, ax=ax, fraction=0.07, pad=0.04)
cb.set_label(r"$B_{\mathrm{coinc}}$ (nats)")
cb.ax.tick_params(labelsize=8)
ax.set_xlabel(r"$\alpha_1$")
ax.set_ylabel(r"$\alpha_2$")
ax.set_xlim(0.0, 0.95)
ax.set_ylim(0.0, 0.95)
ax.set_xticks([0.0, 0.3, 0.6, 0.9])
ax.set_yticks([0.0, 0.3, 0.6, 0.9])
ax.set_title(r"(b) Simplex, $k=3$")
ax = axes[2]
kvals = np.array([r["K"] for r in rows_cat], dtype=float)
ax.scatter([r["sep"] for r in rows_cat], [r["B_jensen"] for r in rows_cat], c=kvals, cmap="cividis",
           vmin=kvals.min(), vmax=kvals.max(), alpha=0.75, s=[3.0 * r["k"] for r in rows_cat], linewidths=0)
ax.axhline(0.0, color="#555555", ls="--", lw=0.8)
cmap = plt.get_cmap("cividis")
handles = [Line2D([], [], ls="", marker="o", ms=4.5, alpha=0.75,
                  color=cmap((kk - kvals.min()) / (kvals.max() - kvals.min())), label=f"$K={kk}$")
           for kk in (3, 5, 10)]
ax.add_artist(ax.legend(handles=handles, frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.2))
MEW_KEY = 0.5
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=math.sqrt(3.0 * k) - MEW_KEY, mfc="none", mec="black",
                          mew=MEW_KEY, label=f"$k={k}$") for k in KS],
          frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.7), handletextpad=0.2, borderaxespad=0.2)
ax.set_xlabel(r"perturbation $\sigma_{\mathrm{sep}}$")
ax.set_ylabel("Jensen gap (nats)")
ax.set_title(r"(c) Categorical, size $\propto k$", loc="right")
save_pdf(fig, "coincidence-bonus-separation.pdf")

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) for g in NUMBERS.values()), "records")
