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
# # Levels, proxy scales, large samples and long tails on eight real columns; two-dimensional fibers on real feature pairs
#
# This notebook draws the figures, writes the results tables and records the numbers of the paper's
# sections "Levels, proxy scales, large samples and long tails on eight real columns" and
# "Two-dimensional Bellman fibers on real feature pairs". It reads only the stored results in
# `../results/real_parent_followup/`; it runs no experiment and needs no GPU. It finishes in about 20
# seconds on a CPU.
#
# The stored results are, first, the per-cell records of one run over eight real columns, each a
# fully observed finite population drawn i.i.d. with replacement, and a discretized Gaussian control:
# the exact miss probability of the Gaussian-CGF fiber at six levels and nine proxy scales for n from
# 20 to 500, the exact-CGF and leading-term radii at n in {1000, 5000}, and the intervals run on five
# long-tailed columns. Beside them sit the run's summary (the columns' properties and the instrument
# checks), one Monte Carlo coverage from the paper's comparison of the fiber with hedged capital, two
# lines of a stored check on the raw average-occupancy column, and the per-configuration descriptors of
# the two-dimensional fiber traced on six real feature pairs.
#
# Figures go to `../figures/real_parent_followup/`, saved without a timestamp, so a rerun with the
# versions pinned in `../requirements.txt` writes the same bytes. Each table goes to
# `../tables/real_parent_followup/` as its `tabular` alone. Every number the paper prints in these
# sections is written to `../results/numbers_real_parent_followup.json` at full precision, with the
# words printed just before it (`at`) and the part of the paper that prints it (`_in`), so a value counts
# only where the paper reports it. The tables are built by `real_parent_followup_tables.py` and the
# numbers by `real_parent_followup_numbers.py`, beside this notebook.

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

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))
TOPIC = "real_parent_followup"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

import real_parent_followup_numbers as numbers_helper  # noqa: E402
import real_parent_followup_tables as tables  # noqa: E402


def load(name: str):
    """One stored result file from ../results/<topic>/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_rows_gz(name: str) -> list[dict]:
    """Stored per-cell rows (gzipped JSON lines), in the order the run wrote them."""
    with gzip.open(RES / name, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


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


# %% [markdown]
# ## The stored results

# %%
CELLS = {r["cell_id"]: r for r in load_rows_gz("parent_followup_cells.jsonl.gz")}
SUMMARY = load("parent_followup_summary.json")
HEDGED = load("hedged_comparison_plugin_fiber.json")
FAR_ROWS = (RES / "average_occupancy_far_rows.txt").read_text(encoding="utf-8")
SWEEP = load("two_dimensional_fiber_cells.json")
kinds = {}
for r in CELLS.values():
    kinds[r["config"]["kind"]] = kinds.get(r["config"]["kind"], 0) + 1
print(f"{len(CELLS)} per-cell records: {kinds}; {len(SWEEP['cells'])} two-dimensional fiber configurations")

# %% [markdown]
# ## A proxy standard deviation
#
# The fiber at a proxy scale on the eight real columns, against the Gaussian value. Every coverage in the
# stored rows is exact (the law of the sum on the lattice), so no interval is drawn; nothing is computed
# here except the closed form 2 Phi(z* r) - 1. Average occupancy is read on its 32,768-point lattice.
#
# (a) Coverage of xbar +/- z* r sigma / sqrt(n) against the ratio r of the proxy scale to the column's
# standard deviation, at n = 100 and alpha = 0.05, beside the Gaussian value. The groups are drawn side
# by side at each r (a small horizontal offset) so that no marker hides another; the five light-tailed
# columns overlap one another. (b) Coverage at r = 1/6 against n, at alpha = 0.05, on a broken axis:
# average occupancy above, the seven other columns below on an enlarged scale around the Gaussian value.
#
# The five columns with excess kurtosis below five share one style. Block population and average
# occupancy keep the colours and markers of the other real-column figures; the S&P 500 returns are drawn
# in black with a marker no other real-column figure uses. The figure is drawn at the width it prints at
# (6.5 in), so its 8-point labels print at 8 points.

# %%
FS = 8
ALPHA = "0.05"
N_A = 100
NS = (20, 50, 100, 200, 500)
RATIOS = (("1/6", 1 / 6), ("1/3", 1 / 3), ("1/2", 0.5), ("2/3", 2 / 3), ("1", 1.0), ("3/2", 1.5),
          ("2", 2.0), ("3", 3.0), ("6", 6.0))
LIGHT = ("ca_houseage", "ca_medinc", "diabetes_target", "bc_mean_area", "wine_malic_acid")
# key, legend label, colour, marker, marker size, horizontal offset factor; each column keeps the colour and
# marker it has in the sibling real-column figures, and the S&P 500 returns, which have no sibling, are black
GROUPS = (
    ("ca_houseage", "dwelling age", "#0072B2", "o", 3.2, 0.86),
    ("ca_medinc", "median income", "#E69F00", "s", 3.0, 0.89),
    ("diabetes_target", "diabetes target", "#009E73", "D", 2.8, 0.92),
    ("bc_mean_area", "mean nucleus area", "#F0E442", "*", 4.4, 0.95),
    ("wine_malic_acid", "malic acid", "#56B4E9", "X", 3.4, 0.98),
    ("ca_population", "block population", "#D55E00", "^", 3.6, 1.02),
    ("sp500_logret", "S&P 500 returns", "black", "h", 3.6, 1.06),
    ("ca_aveoccup_p32768", "average occupancy", "#CC79A7", "v", 3.6, 1.11),
)
GAUSS, NOMINAL_C = "0.35", "0.6"


def _levels_rows() -> dict[str, dict]:
    return {cid: r for cid, r in CELLS.items() if r["config"]["kind"] == "levels"}


def _cov(rows: dict, parent: str, n: int, lab: str) -> float:
    return 1.0 - rows[f"levels:{parent}:{n}"]["measurements"]["alphas"][ALPHA]["ratios"][lab]["q"]


def _style(key: str, col: str, mk: str, ms: float) -> dict:
    if key in LIGHT:
        # filled with a thin dark edge, so the yellow star keeps its contrast on white
        return {"ls": "", "marker": mk, "ms": ms, "mfc": col, "mec": "0.25", "mew": 0.35}
    return {"ls": "", "marker": mk, "ms": ms, "color": col, "mew": 0.4}


def _parents(key: str) -> tuple[str, ...]:
    return (key,)


def draw_proxy_scale() -> None:
    rows = _levels_rows()
    a = float(ALPHA)
    zs = math.acosh(a ** -2.0) / math.sqrt(2.0 * math.log(1.0 / a))
    q16 = 2.0 * stats.norm.cdf(zs / 6.0) - 1.0
    fig = plt.figure(figsize=(6.5, 3.25))
    gs = GridSpec(2, 2, figure=fig, height_ratios=(1.0, 1.6), hspace=0.08, wspace=0.32,
                  left=0.08, right=0.985, top=0.79, bottom=0.145)
    ax1 = fig.add_subplot(gs[:, 0])
    top = fig.add_subplot(gs[0, 1])
    bot = fig.add_subplot(gs[1, 1], sharex=top)

    # (a)
    rr = np.geomspace(1 / 6.8, 6.8, 300)
    ax1.plot(rr, 2.0 * stats.norm.cdf(zs * rr) - 1.0, "-", lw=1.2, color=GAUSS, zorder=1)
    ax1.axhline(1.0 - a, ls=":", lw=0.9, color=NOMINAL_C, zorder=0)
    xs = np.array([r for _, r in RATIOS])
    for key, _, col, mk, ms, off in GROUPS:
        for p in _parents(key):
            ys = [_cov(rows, p, N_A, lab) for lab, _ in RATIOS]
            ax1.plot(xs * off, ys, zorder=3, **_style(key, col, mk, ms))
        lo = [min(_cov(rows, p, N_A, lab) for p in _parents(key)) for lab, _ in RATIOS]
        hi = [max(_cov(rows, p, N_A, lab) for p in _parents(key)) for lab, _ in RATIOS]
        print(f"(a) {key}: " + ", ".join(f"r={lab} {x:.4f}-{y:.4f}" for (lab, _), x, y in zip(RATIOS, lo, hi, strict=True)))
    ax1.set_xscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["" if lab in ("2/3", "3/2") else lab for lab, _ in RATIOS])
    ax1.minorticks_off()
    ax1.set_xlim(1 / 7.5, 7.5)
    ax1.set_ylim(0.3, 1.025)
    ax1.set_xlabel("proxy scale over the column's standard deviation, $r$", fontsize=FS)
    ax1.set_ylabel("coverage", fontsize=FS)
    ax1.set_title(f"(a) coverage against $r$, $n = {N_A}$", fontsize=FS + 0.5, loc="left")
    ax1.text(0.43, 0.67, "Gaussian value $2\\Phi(z_\\ast r) - 1$", fontsize=FS, color=GAUSS, ha="left", va="center")
    ax1.text(7.2, 1.0 - a - 0.012, "$1 - \\alpha$", fontsize=FS, color="0.4", ha="right", va="top")
    handles = [Line2D([], [], label=lab, **_style(key, col, mk, ms)) for key, lab, col, mk, ms, _ in GROUPS]
    fig.legend(handles=handles, fontsize=FS, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=4, columnspacing=1.2, handletextpad=0.3, labelspacing=0.3, borderaxespad=0.2)

    # (b), broken axis
    ns = np.array(NS, dtype=float)
    for ax in (top, bot):
        ax.axhline(q16, ls="-", lw=1.2, color=GAUSS, zorder=1)
    for key, _, col, mk, ms, off in GROUPS:
        for p in _parents(key):
            ys = [_cov(rows, p, n, "1/6") for n in NS]
            for ax in (top, bot):
                if key not in LIGHT:
                    ax.plot(ns * off, ys, "-", lw=0.7, color=col, zorder=2)
                ax.plot(ns * off, ys, zorder=3, **_style(key, col, mk, ms))
        lo = [min(_cov(rows, p, n, "1/6") for p in _parents(key)) for n in NS]
        hi = [max(_cov(rows, p, n, "1/6") for p in _parents(key)) for n in NS]
        print(f"(b) {key}: " + ", ".join(f"n={n} {x:.4f}-{y:.4f}" for n, x, y in zip(NS, lo, hi, strict=True)))
    print(f"(b) Gaussian value {q16:.4f}")
    top.set_ylim(0.86, 1.005)
    bot.set_ylim(0.343, 0.38)
    top.spines["bottom"].set_visible(False)
    bot.spines["top"].set_visible(False)
    top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    d = 0.012
    kw = {"transform": top.transAxes, "color": "k", "clip_on": False, "lw": 0.8}
    top.plot((-d, +d), (-d * 1.6, +d * 1.6), **kw)
    kw["transform"] = bot.transAxes
    bot.plot((-d, +d), (1 - d, 1 + d), **kw)
    bot.set_xscale("log")
    bot.set_xticks(ns)
    bot.set_xticklabels([str(n) for n in NS])
    bot.minorticks_off()
    bot.set_xlim(16, 640)
    bot.set_xlabel("sample size $n$", fontsize=FS)
    bot.set_ylabel("coverage at $r = 1/6$", fontsize=FS)
    bot.yaxis.set_label_coords(-0.165, 0.82)
    top.set_title("(b) coverage at $r = 1/6$ against $n$", fontsize=FS + 0.5, loc="left")
    bot.text(600, 0.3445, f"Gaussian value {q16:.3f}", fontsize=FS, color=GAUSS, ha="right", va="bottom")
    for ax in (ax1, top, bot):
        ax.tick_params(which="both", labelsize=FS)
        for s in ("top", "right"):
            if not (ax is bot and s == "top"):
                ax.spines[s].set_visible(False)
    save_pdf(fig, "real_parent_proxy_scale.pdf", dpi=220)


draw_proxy_scale()

# %% [markdown]
# ## Six levels, large samples and long-tailed columns: the tables

# %%
write_table("real_parent_levels.tex", tables.levels_table(CELLS))
write_table("real_parent_large_n.tex", tables.large_table(CELLS))
write_table("real_parent_heavy.tex", tables.heavy_table(CELLS))

# %% [markdown]
# ## Two-dimensional Bellman fibers on real feature pairs
#
# The table gives the largest ellipse departure per feature pair. The figure plots, per configuration,
# the fitted ellipse's major-to-minor axis ratio minus one and the largest absolute budget residual, each
# on a log axis, so a 0.03 percent elongation and a 3 percent one sit in the same frame. Every value is
# read from the stored per-configuration descriptors.

# %%
write_table("two_dimensional_fiber_residuals.tex", tables.fiber_residual_table(SWEEP))

PAIR_ORDER = ["P1_bmi_target", "P2_s1_s2", "P3_s3_s4", "P4_sex_age", "P5_s3_bmi", "P6_cifar_target"]
PAIR_LABEL = {"P1_bmi_target": "bmi / target", "P2_s1_s2": "s1 / s2", "P3_s3_s4": "s3 / s4",
              "P4_sex_age": "sex / age", "P5_s3_bmi": "s3 / bmi", "P6_cifar_target": "CIFAR feat. / target"}
ALPHA_MARK = {0.2: "o", 0.1: "s", 0.05: "^", 0.01: "D"}
DIABETES = "#0072B2"
CIFAR = "#D55E00"


def draw_fiber_sweep() -> None:
    cells = SWEEP["cells"]
    tol = SWEEP.get("root_residual_tol", 1e-9)
    assert tol == 10.0 ** round(math.log10(tol)), tol  # the tolerance label prints it as a power of ten
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "figure.dpi": 200}):
        # drawn at its include width (0.99 of the 6.5 in text width), so its 8-point labels print at 8 points
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.435, 3.0))
        for i, pl in enumerate(PAIR_ORDER):
            sub = [c for c in cells if c["pair_label"] == pl]
            col = CIFAR if pl.startswith("P6") else DIABETES
            for c in sub:
                dev = 100.0 * (c["axis_ratio"] - 1.0)
                ax.plot(i, dev, ALPHA_MARK.get(c["alpha"], "o"), color=col, ms=5.2, mfc="none", mew=1.3)
                ax2.plot(i, abs(c["max_abs_residual"]), ALPHA_MARK.get(c["alpha"], "o"), color=col, ms=5.2,
                         mfc="none", mew=1.3)
        ax.axhline(tables.ELONGATION_LINE_PCT, color="#888888", lw=0.9, ls=(0, (4, 3)))
        ax.annotate("1% — the smallest elongation\nlegible in a drawn boundary", (-0.4, 0.8), fontsize=8,
                    color="#666666", va="top")
        ax.set_yscale("log")
        ax.set_ylabel("best-fit ellipse:\nmajor/minor $-\\,1$  (%)")
        ax2.axhline(tol, color="#888888", lw=0.9, ls=(0, (4, 3)))
        ax2.annotate(rf"tolerance $10^{{{int(round(np.log10(tol)))}}}$", (0.03, tol / 1.6), fontsize=8,
                     color="#666666", va="top")
        ax2.set_yscale("log")
        ax2.set_ylabel(r"$|$budget residual$|$")
        for a in (ax, ax2):
            a.set_xticks(range(len(PAIR_ORDER)))
            a.set_xticklabels([PAIR_LABEL[p] for p in PAIR_ORDER], rotation=32, ha="right", fontsize=8)
            a.set_xlim(-0.5, len(PAIR_ORDER) - 0.5)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
        h_alpha = [plt.Line2D([], [], marker=m, color="#555555", ls="none", ms=5.2, mfc="none", mew=1.3,
                              label=rf"$\alpha={a:g}$") for a, m in ALPHA_MARK.items()]
        h_col = [plt.Line2D([], [], marker="o", color=DIABETES, ls="none", ms=5.2, mfc="none", mew=1.3,
                            label="diabetes pairs"),
                 plt.Line2D([], [], marker="o", color=CIFAR, ls="none", ms=5.2, mfc="none", mew=1.3,
                            label="CIFAR pair")]
        fig.legend(handles=h_col, frameon=False, fontsize=8, ncol=2, loc="lower center",
                   bbox_to_anchor=(0.5, 0.0))
        fig.legend(handles=h_alpha, frameon=False, fontsize=8, ncol=4, loc="lower center",
                   bbox_to_anchor=(0.5, 0.075))
        fig.tight_layout(rect=(0, 0.15, 1, 1))
        save_pdf(fig, "two_dimensional_fiber_sweep.pdf")
    ar = np.array([c["axis_ratio"] for c in cells])
    res = np.array([abs(c["max_abs_residual"]) for c in cells])
    dia = np.array([not c["pair_label"].startswith("P6") for c in cells])
    print(f"diabetes pairs: fitted-ellipse elongation {100 * (ar[dia].min() - 1):.3f}%"
          f" to {100 * (ar[dia].max() - 1):.3f}%  (n={dia.sum()})")
    print(f"CIFAR pair    : fitted-ellipse elongation {100 * (ar[~dia].min() - 1):.2f}%"
          f" to {100 * (ar[~dia].max() - 1):.2f}%  (n={(~dia).sum()})")
    print(f"max |residual| over all {len(cells)} cells: {res.max():.3g} (tolerance {tol:g})")


draw_fiber_sweep()

# %% [markdown]
# ## The numbers

# %%
numbers_helper.record_numbers(put, put_group, {"cells": CELLS, "summary": SUMMARY, "hedged": HEDGED,
                                               "far_rows": FAR_ROWS, "sweep": SWEEP})
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
