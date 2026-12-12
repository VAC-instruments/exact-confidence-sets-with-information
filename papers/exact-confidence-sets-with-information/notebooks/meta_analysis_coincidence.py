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
# # Exact combination on real meta-analyses, the between-domain statistic, and the plug-in fiber
#
# This notebook draws the figures, writes the results tables and records the numbers of five of the
# paper's evaluation sections: "Large-scale meta-analysis on real published trial extracts",
# "Calibration of the random-effects correction on real heterogeneous meta-analyses", "A
# between-domain statistic ranks domain gap on real image representations", "The plug-in budget cost
# as a computable divergence and its convergence rate" and "The plug-in Bellman fiber against
# bootstrap under-coverage". It reads only the stored results in `../results/meta_analysis_coincidence/`;
# it runs no experiment and needs no GPU. It finishes in about 15 seconds on a CPU.
#
# The stored results are:
#
# - `canonical_meta_analyses.json`: one row per published meta-analysis (eight of them, from the
#   per-study tables distributed with the `metadat` package), with its heterogeneity statistics and
#   the seven combination intervals (fixed effect, DerSimonian-Laird, REML, the exact combination,
#   Bonferroni intersection, harmonic-mean p and e-value arithmetic mean), an empty set marked empty;
# - `random_effects_correction.json`: per real corpus (the BCG trials, the stroke-unit studies and the
#   high-latitude BCG subset), the variance estimates, the held-out studies each interval covers at
#   both radii, the study-level bootstrap interval of the variance difference, and the hits histograms
#   of the simulated power arm (4,000 corpora per design);
# - `domain_gap_cells.jsonl` and `domain_gap_earlier_subsample.jsonl`: per corruption and severity of
#   CIFAR-10-C, the between-domain statistic, the kernel MMD, the transfer-risk widening and the two
#   domains' standard deviations, for the run reported and for an earlier run that drew another MMD
#   subsample;
# - `plugin_budget_cells.jsonl`: per plug-in family, sample size and level, every seed's budget excess
#   (realized budget minus log(1/alpha));
# - `bootstrap_skew_cells.jsonl` and `bootstrap_skew_columns.json`: per column, sample size and level,
#   the coverages (each with its Wilson interval) and widths of the plug-in fiber and the bootstrap
#   intervals, and the six columns' skewness.
#
# Figures go to `../figures/meta_analysis_coincidence/`, saved without a timestamp, so a rerun with
# the versions pinned in `../requirements.txt` writes the same bytes. Each table goes to
# `../tables/meta_analysis_coincidence/` as its `tabular` alone. Every number the paper prints in these
# sections is written to `../results/numbers_meta_analysis_coincidence.json` at full precision, with
# the words printed just before it (`at`) and the part of the paper that prints it (`_in`), so a value
# counts only where the paper reports it. The summaries, tables and numbers are computed by
# `meta_analysis_coincidence_numbers.py`, beside this notebook.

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

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
TOPIC = "meta_analysis_coincidence"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/meta_analysis_coincidence/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_rows(name: str) -> list[dict]:
    """Stored per-cell rows (JSON lines), in the order the run wrote them."""
    text = (RES / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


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


def binder(stem: str):
    """`put` and `put_group` bound to one section of the paper."""
    return (lambda key, value, at: put(stem, key, value, at),
            lambda key, values, at: put_group(stem, key, values, at))


import meta_analysis_coincidence_numbers as nh  # noqa: E402

# %% [markdown]
# ## Large-scale meta-analysis on real published trial extracts
#
# The eight rows hold every interval; the summaries the section prints (the width contrast R_W over
# the six meta-analyses with a non-empty Bonferroni intersection, its correlations, the pairwise width
# ratios, the significance agreement and the means by heterogeneity tier) are recomputed from them.

# %%
meta = load("canonical_meta_analyses.json")
ALPHA = meta["alpha"]
per_meta = meta["meta_analyses"]
summary = nh.meta_summary(per_meta, ALPHA)
print("width contrast over", summary["R_W"]["n"], "meta-analyses: mean", round(summary["R_W"]["mean"], 4),
      "median", round(summary["R_W"]["median"], 4))
print("combined interval over fixed effect:", round(summary["factor"], 6))

# %% [markdown]
# The figures, in the paper's house style: the Okabe-Ito palette, 9-point type and 8-point at the
# smallest, no gridlines, embedded TrueType fonts, and a canvas the width the paper includes it at, so
# each figure prints at scale 1. The paper includes the section's two figures at 0.95 of the text width.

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
META_FIGURE_WIDTH_IN = 0.95 * TEXT_WIDTH_IN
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
METHOD_LABELS = {"ivw": "IVW", "dl": "DL", "reml": "REML", "bonferroni": "Bonferroni", "hmp": "HMP",
                 "evalue_am": "Evalue-AM"}

# %% [markdown]
# The width contrast R_W against Cochran's Q, empirical I^2 and the number of studies k, over the six
# meta-analyses with a non-empty Bonferroni intersection; the two with an empty intersection are
# marked by crosses at the top of each panel.

# %%
ok = [r for r in per_meta if r["R_W"] is not None]
emp = [r for r in per_meta if r["R_W"] is None]
short = {r["meta_id"]: r["label"] for r in per_meta}

fig, axes = plt.subplots(1, 3, figsize=(META_FIGURE_WIDTH_IN, 2.8), sharey=True)
rw = [r["R_W"] for r in ok]
lo_y, hi_y = min(rw + [0.0]), max(rw)
strip = hi_y + 0.14 * (hi_y - lo_y)
for ax, key, label, logx, ck in ((axes[0], "Q", "Cochran's $Q$", True, "Q"),
                                 (axes[1], "I2_empirical", "empirical $I^2$", False, "I2"),
                                 (axes[2], "k", "number of studies $k$", False, "k")):
    ax.scatter([r[key] for r in ok], rw, s=20, color=OKABE_ITO["vermillion"], edgecolor="black",
               linewidth=0.4, zorder=3)
    for r in emp:
        ax.scatter([r[key]], [strip], marker="x", s=28, color=OKABE_ITO["black"], zorder=3)
    ax.axhline(0.0, color=REF, ls="--", lw=0.8)
    c = summary["correlations"][ck]
    ax.set_title(f"Pearson {c['pearson']:.2f}, Spearman {c['spearman']:.2f}", fontsize=8)
    ax.set_xlabel(label)
    if logx:
        ax.set_xscale("log")
axes[0].set_ylabel("Width contrast $R_W$")
axes[0].set_ylim(lo_y - 0.08 * (hi_y - lo_y), strip + 0.12 * (hi_y - lo_y))
I2_TICKS = (0.0, 0.25, 0.5, 0.75, 1.0)
axes[1].xaxis.set_major_locator(FixedLocator(I2_TICKS))
axes[1].xaxis.set_major_formatter(FixedFormatter([f"{t:.2f}" for t in I2_TICKS]))
handles = [Line2D([], [], marker="o", ls="", color=OKABE_ITO["vermillion"], markeredgecolor="black",
                  markeredgewidth=0.4, label=f"non-empty Bonferroni intersection ({len(ok)})"),
           Line2D([], [], marker="x", ls="", color=OKABE_ITO["black"],
                  label=f"empty intersection, $R_W$ undefined ({len(emp)}: "
                        + ", ".join(short[r["meta_id"]] for r in emp) + ")")]
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0),
           columnspacing=1.0)
save_pdf(fig, "width_contrast_vs_heterogeneity.pdf")

# %% [markdown]
# The seven intervals' widths per meta-analysis, sorted by empirical I^2, and their ratios to the
# combined interval; an empty set is marked by a cross.

# %%
order = sorted(per_meta, key=lambda r: r["I2_empirical"])
xs = np.arange(len(order))
colors = {"ivw": OKABE_ITO["blue"], "dl": OKABE_ITO["sky"], "reml": OKABE_ITO["green"],
          "mci": OKABE_ITO["vermillion"], "bonferroni": "#777777", "hmp": OKABE_ITO["purple"],
          "evalue_am": OKABE_ITO["orange"]}
labels = {**METHOD_LABELS, "mci": "MCI"}
fig, axes = plt.subplots(2, 1, figsize=(META_FIGURE_WIDTH_IN, 5.6), sharex=True)
for key in ("ivw", "dl", "reml", "mci", "bonferroni", "hmp", "evalue_am"):
    ys = np.array([np.nan if r[key].get("empty") else r[key]["width"] for r in order], dtype=float)
    axes[0].plot(xs, ys, "o-", color=colors[key], label=labels[key], ms=3.5, lw=1.1,
                 markeredgecolor="black", markeredgewidth=0.3)
for key in ("ivw", "dl", "reml", "bonferroni", "hmp", "evalue_am"):
    ys = np.array([np.nan if r[key].get("empty") else r[key]["width"] / r["mci"]["width"] for r in order],
                  dtype=float)
    axes[1].plot(xs, ys, "o-", color=colors[key], label=labels[key], ms=3.5, lw=1.1,
                 markeredgecolor="black", markeredgewidth=0.3)
lims = []
for ax in axes:
    ax.set_yscale("log")
    y0, y1 = ax.get_ylim()
    lims.append((y0 / 2.0, y1))
    ax.set_ylim(*lims[-1])
for i, r in enumerate(order):
    for j, key in enumerate(r["empty_sets"]):
        for ax, (y0, _y1) in zip(axes, lims):
            ax.scatter([i + (j - 1) * 0.18], [y0 * 1.35], marker="x", s=24, color=colors[key], zorder=4)
for ax, lim in zip(axes, lims):
    ax.set_ylim(*lim)
# The ratio axis is labelled at powers of two, so the ratios the caption cites read off it.
RATIO_TICKS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
assert lims[1][0] < RATIO_TICKS[0] and RATIO_TICKS[-1] < lims[1][1], lims[1]
axes[1].yaxis.set_major_locator(FixedLocator(RATIO_TICKS))
axes[1].yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in RATIO_TICKS]))
axes[1].yaxis.set_minor_locator(NullLocator())
axes[1].axhline(1.0, color=REF, ls="--", lw=0.8)
axes[0].set_ylabel("95% interval width")
axes[1].set_ylabel("$W_{\\mathrm{method}} / W_{\\mathrm{MCI}}$")
axes[1].set_xticks(xs)
axes[1].set_xticklabels([f"{short[r['meta_id']]}\n$I^2$ {r['I2_empirical']:.2f}" for r in order],
                        rotation=45, ha="right", fontsize=8)
seen: dict[str, object] = {}
for ax in axes:
    for hnd, lab in zip(*ax.get_legend_handles_labels()):
        seen.setdefault(lab, hnd)
seen["empty set (no width)"] = Line2D([], [], marker="x", ls="", color="#777777")
axes[0].set_title("Interval widths, sorted by empirical $I^2$", fontsize=9)
axes[1].set_title("Width ratios to the combined interval (above 1: the combined interval is narrower)",
                  fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=5, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, 0.0))
save_pdf(fig, "combination_interval_widths.pdf")

# %% [markdown]
# The section's two tables and its numbers.

# %%
write_table("meta_analysis_catalog.tex", nh.catalog_tabular(per_meta))
write_table("combination_width_ratios.tex", nh.width_ratio_tabular(summary))
nh.record_meta_numbers(*binder("large-scale-meta-analysis-real"), per_meta, summary, ALPHA)

# %% [markdown]
# ## Calibration of the random-effects correction on real heterogeneous meta-analyses
#
# The held-out counts and variance estimates are read from the stored rows. The power arm's tail
# probabilities, P(held-out hits <= observed), are recomputed from the stored hits histograms.

# %%
correction = load("random_effects_correction.json")
write_table("random_effects_correction_coverage.tex", nh.correction_tabular(correction))
nh.record_correction_numbers(*binder("coincidence-bonus-correction-recovers-calibration"), correction)

# %% [markdown]
# ## A between-domain statistic ranks domain gap on real image representations
#
# The rank correlations, the exact permutation p-value of the severity ranking (every distinct
# assignment of the severity labels, four of each), the affine fits and the standard-deviation
# ratios are recomputed from the per-configuration rows.

# %%
gap = nh.domain_gap_summary(load_rows("domain_gap_cells.jsonl"), load_rows("domain_gap_earlier_subsample.jsonl"))
print("severity ranking:", round(gap["rho_severity"], 6), "exact permutation p =",
      f"{gap['perm_counts'][0]}/{gap['perm_counts'][1]}")
write_table("domain_gap_by_severity.tex", nh.domain_gap_tabular(gap))
nh.record_domain_gap_numbers(*binder("coincidence-bonus-measures-domain-gap"), gap)

# %% [markdown]
# ## The plug-in budget cost as a computable divergence and its convergence rate
#
# The mean budget excess in each cell is the mean over its seeds.

# %%
budget = load_rows("plugin_budget_cells.jsonl")
write_table("plugin_budget_excess.tex", nh.plugin_tabular(budget))
nh.record_plugin_numbers(*binder("plugin-budget-cost-divergence"), budget)

# %% [markdown]
# ## The plug-in Bellman fiber against bootstrap under-coverage
#
# The skewed set is every column with skewness at least 1, at level 0.05 and n at most 200; the
# near-symmetric control is the dwelling-age column.

# %%
skew = nh.skew_summary(load_rows("bootstrap_skew_cells.jsonl"))
print("skewed pairs:", skew["n_skewed"], "median width premium:", round(skew["median_premium"], 4))
write_table("skewed_columns.tex", nh.columns_tabular(load("bootstrap_skew_columns.json")["columns"]))
nh.record_skew_numbers(*binder("bellman-fiber-vs-bootstrap-undercoverage"), skew)

# %% [markdown]
# Coverage of the population mean against the sample size at the section's level, one panel per column
# in the table's order: the plug-in fiber and the percentile and BCa bootstraps, each coverage with the
# Wilson interval stored beside it, against the nominal coverage. The three sit side by side at each
# sample size.

# %%
skew_cells = load_rows("bootstrap_skew_cells.jsonl")
skewness = {c["column"]: c["skewness"] for c in load("bootstrap_skew_columns.json")["columns"]}
nominal = 1.0 - nh.SKEW_LEVEL
n_grid = sorted({c["n"] for c in skew_cells})
drawn = (("bellman", "plug-in fiber", OKABE_ITO["vermillion"], "o", 1 / 1.16),
         ("perc_boot", "percentile bootstrap", OKABE_ITO["blue"], "s", 1.0),
         ("bca_boot", "BCa bootstrap", OKABE_ITO["green"], "^", 1.16))
fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 4.1), sharex=True, sharey=True)
for ax, (_data_set, _printed, column, decimals) in zip(axes.flat, nh.COLUMN_ROWS, strict=True):
    rows = sorted((c for c in skew_cells if c["column"] == column and c["alpha"] == nh.SKEW_LEVEL),
                  key=lambda c: c["n"])
    assert [c["n"] for c in rows] == n_grid, column
    ax.axhline(nominal, color=REF, ls="--", lw=0.8, zorder=1)
    for key, label, color, marker, shift in drawn:
        cov = np.array([c[f"cov_{key}"] for c in rows])
        lo, hi = (np.array([c[f"cov_{key}_wilson"][i] for c in rows]) for i in (0, 1))
        ax.errorbar(np.array(n_grid) * shift, cov, yerr=np.clip([cov - lo, hi - cov], 0.0, None), fmt=marker,
                    color=color, ms=3.5, mec="black", mew=0.3, elinewidth=0.8, capsize=1.5, label=label, zorder=3)
    ax.set_title(f"{column}, skewness {skewness[column]:.{decimals}f}", fontsize=8)
    ax.set_xscale("log")
COVERAGE_TICKS = (0.85, 0.90, 0.95, 1.00)
axes[0, 0].set_xlim(n_grid[0] / 1.45, n_grid[-1] * 1.45)
axes[0, 0].set_ylim(0.845, 1.012)
axes[0, 0].xaxis.set_major_locator(FixedLocator(n_grid))
axes[0, 0].xaxis.set_major_formatter(FixedFormatter([str(n) for n in n_grid]))
axes[0, 0].xaxis.set_minor_locator(NullLocator())
axes[0, 0].yaxis.set_major_locator(FixedLocator(COVERAGE_TICKS))
axes[0, 0].yaxis.set_major_formatter(FixedFormatter([f"{t:.2f}" for t in COVERAGE_TICKS]))
for ax in axes[:, 0]:
    ax.set_ylabel("coverage")
for ax in axes[1]:
    ax.set_xlabel("sample size $n$")
handles = [*axes[0, 0].get_legend_handles_labels()[0], Line2D([], [], color=REF, ls="--", lw=0.8)]
labels = [label for _key, label, *_style in drawn] + [f"nominal coverage {nominal:.2f}"]
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
save_pdf(fig, "bootstrap_skew_coverage_by_n.pdf")

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
