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
# # The multi-prior PAC-Bayes bound, the nested thresholds on a generalized linear null, and the geometric pool on real meta-analyses
#
# This notebook draws the figures and records the numbers of three of the paper's evaluation
# sections: "The multi-prior PAC-Bayes bound on a real regression", "The nested thresholds on a
# generalized linear null over two real design matrices" (with the main text's figure of the
# threshold ladder), and "The geometric pool against the Bonferroni intersection on eight real
# meta-analyses". It reads only the stored results in `../results/pac_bayes_glm_pool/`; it runs no
# experiment and needs no GPU. It finishes in under a minute on a CPU.
#
# Figures go to `../figures/pac_bayes_glm_pool/`, saved without a timestamp, so a rerun with the
# versions pinned in `../requirements.txt` writes the same bytes. Every number the paper prints in
# these sections is written to `../results/numbers_pac_bayes_glm_pool.json` at full precision, with
# the words printed just before it (`at`) and the part of the paper that prints it (`_in`), so a
# value counts only where the paper reports it. These sections print no results table.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))
import pac_bayes_glm_pool_numbers as nums  # noqa: E402
from main_figures_style import METHOD_COLOR, METHOD_MARKER  # noqa: E402

TOPIC = "pac_bayes_glm_pool"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/<topic>/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_rows(name: str) -> list[dict]:
    """Stored per-cell rows (JSON lines), in the order the run wrote them."""
    text = (RES / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def save_pdf(fig, name: str) -> None:
    fig.savefig(FIG / name, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote figures/{TOPIC}/{name}")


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
# ## The house style
#
# One visual system for the paper's figures: the Okabe-Ito colour-blind-safe palette, 9-point text,
# no gridlines and embedded TrueType fonts. Each figure is authored at the paper's text width
# (6.5 in) and saved without a tight bounding box, so it is placed at scale 1 and every label prints
# at the size set here.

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
REF = "#555555"  # gray for reference and guide lines
TEXT_WIDTH_IN = 6.5


def apply_style() -> None:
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


# %% [markdown]
# ## The multi-prior PAC-Bayes bound on a real regression
#
# The stored results are the run's summary (the paired intervals of the bound's change with the
# number of priors $W$ and of the regional-minus-exchangeable difference) and its 16 per-cell rows
# (20 replicates each). The only arithmetic is ratios and paired differences of stored bounds and
# risks, and BCa intervals of paired means at fixed seeds for the series the summary does not carry.

# %%
mp_rows = {r["cell_id"]: r for r in load_rows("multiprior_per_cell.jsonl")}
assert len(mp_rows) == 16 and all(r["exit_status"] == "ok" for r in mp_rows.values())
mp_summary = load("multiprior_summary.json")
MP_S = mp_summary["readings"]
WS = (1, 2, 4, 8, 16)
SIGMAS = (0.001, 0.01, 0.03, 0.1, 0.3)
C_EX, C_RG, C_PC, C_CTL = OKABE_ITO["blue"], OKABE_ITO["vermillion"], OKABE_ITO["green"], OKABE_ITO["purple"]


def arr(arm: str, W: int, key: str) -> np.ndarray:
    return np.asarray(mp_rows[f"{arm}:W{W}"]["measurements"][key], dtype=float)


def errbar(ax, xs, m, lo, hi, color, marker, label=None, ls="-"):
    m, lo, hi = map(np.asarray, (m, lo, hi))
    ax.errorbar(xs, m, yerr=[m - lo, hi - m], color=color, marker=marker, ms=4.5, lw=1.2, ls=ls, capsize=2.5,
                elinewidth=1.0, label=label, zorder=3)


def boxes(ax, data: list[np.ndarray], pos: list[float], color: str, width: float) -> None:
    bp = ax.boxplot(data, positions=pos, widths=width, whis=(0, 100), patch_artist=True, manage_ticks=False,
                    medianprops={"color": "black", "lw": 1.1}, whiskerprops={"color": color, "lw": 1.0},
                    capprops={"color": color, "lw": 1.0}, boxprops={"lw": 0.9, "edgecolor": color})
    for b in bp["boxes"]:
        b.set_facecolor(color)
        b.set_alpha(0.45)


apply_style()
r1 = MP_S["R1_bound_vs_W"]["cells"]
fig, axs = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 5.1))
(ax_a, ax_b, ax_c), (ax_d, ax_e, ax_f) = axs

# (a) change from W = 1
for arm, col, mk, off in (("exch", C_EX, "o", 0.9), ("hetero", C_RG, "s", 1.0)):
    p = r1[f"{arm}:tuned"]["paired_vs_W1"]
    m = [0.0] + [p[str(W)]["mean"] for W in WS[1:]]
    lo = [0.0] + [p[str(W)]["ci95"][0] for W in WS[1:]]
    hi = [0.0] + [p[str(W)]["ci95"][1] for W in WS[1:]]
    errbar(ax_a, [W * off for W in WS], m, lo, hi, col, mk)
pc = [(0.0, 0.0, 0.0)] + [nums.paired(arr("pc", W, "tuned_bound"), arr("pc", 1, "tuned_bound"),
                                      nums.SEED_GROWING_REFERENCE + W) for W in WS[1:4]]
s16 = MP_S["PC_positive_control"]
pc.append((-s16["mean"], -s16["ci95"][1], -s16["ci95"][0]))
errbar(ax_a, [W * 1.11 for W in WS], *zip(*pc, strict=True), C_PC, "^")
ax_a.axhline(0.0, color=REF, lw=0.8, ls=":", zorder=1)
ax_a.set_xscale("log", base=2)
ax_a.set_xticks(WS, [str(W) for W in WS])
ax_a.set_xlabel("number of priors $W$")
ax_a.set_ylabel("change in bound from $W = 1$")
ax_a.set_title("(a)", loc="left")

# (b) regional minus exchangeable
r4 = MP_S["R4_strata"]["cells"]
m = [r4[f"W{W}"]["mean"] for W in WS[1:]]
lo = [r4[f"W{W}"]["ci95"][0] for W in WS[1:]]
hi = [r4[f"W{W}"]["ci95"][1] for W in WS[1:]]
errbar(ax_b, list(WS[1:]), m, lo, hi, OKABE_ITO["black"], "D")
ax_b.axhline(0.0, color=REF, lw=0.8, ls=":", zorder=1)
ax_b.set_xscale("log", base=2)
ax_b.set_xticks(WS[1:], [str(W) for W in WS[1:]])
ax_b.set_xlim(1.6, 20)
ax_b.set_xlabel("number of priors $W$")
ax_b.set_ylabel("regional $-$ exchangeable")
ax_b.set_title("(b)", loc="left")

# (c) bound over exact risk, per prior scale
ratio = []
for i in range(len(SIGMAS)):
    v = np.concatenate([np.asarray(r["measurements"]["bound"], float)[:, i] /
                        np.asarray(r["measurements"]["cert_pop"], float)[:, i] for r in mp_rows.values()])
    ratio.append(v)
boxes(ax_c, ratio, list(range(len(SIGMAS))), "#888888", 0.55)
ax_c.axhline(1.0, color=REF, lw=0.9, ls="--", zorder=1)
ax_c.set_yscale("log")
ax_c.set_ylim(0.7, 50)
ax_c.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
ax_c.minorticks_off()
ax_c.set_xticks(range(len(SIGMAS)), [f"{s:g}" for s in SIGMAS], rotation=35)
ax_c.set_xlabel(r"prior scale $\sigma_p$")
ax_c.set_ylabel("bound / exact risk")
ax_c.set_title("(c)", loc="left")

# (d), (e) the chosen weights at the tuned scale
xs = np.arange(len(WS) - 1)
for ax, key in ((ax_d, "tuned_max_abs_alpha_dev"), (ax_e, "tuned_eff_num_priors")):
    boxes(ax, [arr("exch", W, key) for W in WS[1:]], list(xs - 0.19), C_EX, 0.34)
    boxes(ax, [arr("hetero", W, key) for W in WS[1:]], list(xs + 0.19), C_RG, 0.34)
    ax.set_xticks(xs, [str(W) for W in WS[1:]])
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_xlabel("number of priors $W$")
ax_d.axhline(0.02, color=REF, lw=0.9, ls="--", zorder=1)
ax_d.set_ylim(0.0, 0.8)
ax_d.set_ylabel(r"largest $|\alpha_j - 1/W|$")
ax_d.set_title("(d)", loc="left")
ax_e.set_yscale("log", base=2)
ax_e.set_yticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
ax_e.set_ylim(0.85, 20)
ax_e.hlines(list(WS[1:]), xs - 0.42, xs + 0.42, color=REF, lw=1.2, ls="--", zorder=1)
ax_e.set_ylabel("effective number of priors")
ax_e.set_title("(e)", loc="left")

# (f) chosen minus uniform weights, same scale
for arm, col, mk, off in (("exch", C_EX, "o", 0.93), ("hetero", C_RG, "s", 1.07)):
    v = [nums.paired(arr(arm, W, "tuned_bound"), arr(arm, W, "tuned_bound_uniform"),
                     nums.SEED_CHOSEN_MINUS_UNIFORM[arm] + W) for W in WS[1:]]
    errbar(ax_f, [W * off for W in WS[1:]], *zip(*v, strict=True), col, mk)
vc = nums.paired(arr("ctl", 4, "tuned_bound"), arr("ctl", 4, "tuned_bound_uniform"), nums.SEED_CONTROL)
ax_f.errorbar([4.0 * 0.995], [vc[0]], yerr=[[vc[0] - vc[1]], [vc[2] - vc[0]]], color=C_CTL, marker="*", ms=9, ls="none",
              capsize=2.5, elinewidth=1.0, zorder=4)
ax_f.axhline(0.0, color=REF, lw=0.8, ls=":", zorder=1)
ax_f.set_xscale("log", base=2)
ax_f.set_xticks(WS[1:], [str(W) for W in WS[1:]])
ax_f.set_xlim(1.6, 20)
ax_f.set_xlabel("number of priors $W$")
ax_f.set_ylabel("chosen $-$ uniform weights")
ax_f.set_title("(f)", loc="left")

handles = [Line2D([], [], color=C_EX, marker="o", lw=1.2, label="exchangeable priors"),
           Line2D([], [], color=C_RG, marker="s", lw=1.2, label="regional priors"),
           Line2D([], [], color=C_PC, marker="^", lw=1.2, label="reference rows growing with $W$"),
           Line2D([], [], color=C_CTL, marker="*", ms=9, ls="none", label="one prior on permuted targets")]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0),
           handletextpad=0.4, columnspacing=2.0)
fig.tight_layout(rect=(0, 0, 1, 0.915), h_pad=1.2, w_pad=0.9)
save_pdf(fig, "real-multiprior-pac-bayes.pdf")

# %%
nums.multiprior_numbers(mp_rows, mp_summary, put, put_group)

# %% [markdown]
# ## The nested thresholds on a generalized linear null over two real designs
#
# The stored results are the run's 36 per-cell rows: 24 configurations on the breast-cancer and
# cover-type designs and 12 Gaussian-link controls. At breast cancer $(d, n, S) = (10, 1000, 4)$,
# where the defensive sampler does not resolve the mixture rung, the mixture threshold and its
# member's coverage come from the stored estimate under a proposal refitted to the weighted sample.
# The only arithmetic is Wilson intervals of stored coverage counts, the stored paired counts turned
# into a shortfall in points, and pooled sums of those counts.

# %%
glm_rows = load_rows("glm_ladder_per_cell.jsonl")
NOM = 0.95
C_SPENT, C_MIX = METHOD_COLOR["calibrated"], OKABE_ITO["green"]
C_MEAS, C_TAB = OKABE_ITO["vermillion"], OKABE_ITO["orange"]
C_PLUG = OKABE_ITO["purple"]
DESIGNS = (("breast_cancer", "breast cancer"), ("covtype", "cover type"))
MK_DESIGN = {"breast_cancer": "^", "covtype": "v"}

glm_main = [r for r in glm_rows if r["config"]["kind"] == "main" and r["exit_status"] == "ok"]
order = {d: i for i, (d, _) in enumerate(DESIGNS)}
glm_main.sort(key=lambda r: (order[r["config"]["design"]], r["config"]["d"], r["config"]["n"], r["config"]["S"]))
assert len(glm_main) == 24
glm_ctl = [r for r in glm_rows if r["config"]["kind"] == "ctl" and r["exit_status"] == "ok"]
assert len(glm_ctl) == 12
glm_matched = load("glm_matched_proposal.json")


def load_matched() -> dict[str, dict]:
    m = glm_matched
    if not m["matched"]["estimable"]:
        return {}
    cov = m["matched"]["granted_coverage"]
    return {m["cell"]: {"threshold": m["matched"]["mixture_threshold"],
                        "coverage": cov["covered"] / cov["of"]}}


def hier_axis(ax, cells) -> None:
    """S as tick labels, then n under each pair and d under each quadruple, below the axis."""
    x = np.arange(len(cells))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c['config']['S']:.0f}" for c in cells])
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for i in range(0, len(cells), 2):
        ax.text(i + 0.5, -0.17, f"{cells[i]['config']['n']:,}", transform=tr, ha="center", va="top", fontsize=8)
    for i in range(0, len(cells), 4):
        ax.text(i + 1.5, -0.31, f"$d = {cells[i]['config']['d']}$", transform=tr, ha="center", va="top", fontsize=8)
    ax.text(-0.9, -0.03, "$S$", transform=tr, ha="right", va="top", fontsize=8)
    ax.text(-0.9, -0.17, "$n$", transform=tr, ha="right", va="top", fontsize=8)


def separators(ax, n_cells: int) -> None:
    for b in np.arange(3.5, n_cells - 1, 4.0):
        if abs(b - (n_cells / 2 - 0.5)) < 1e-9:
            ax.axvline(b, color=REF, lw=0.9, ls="-", zorder=0)     # design boundary
        else:
            ax.axvline(b, color=REF, lw=0.6, ls=":", zorder=0)     # dimension boundary


# %% [markdown]
# ### The threshold ladder (main text)

# %%
cells = glm_main
x = np.arange(len(cells))
th = [c["measurements"]["thresholds_nats"] for c in cells]
matched = load_matched()
est = [c["measurements"]["ladder"]["granted_rung_estimable"] or c["cell_id"] in matched for c in cells]
spent = np.array([t["spent"] for t in th])
mix = np.array([matched[c["cell_id"]]["threshold"] if c["cell_id"] in matched
                else t["granted_mean"] if e else np.nan for c, t, e in zip(cells, th, est)])
meas = np.array([t["lyj_meas_mean"] for t in th])
tab = np.array([t["lyj_tab"] for t in th])

apply_style()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(TEXT_WIDTH_IN, 5.0), sharex=True,
                               gridspec_kw={"height_ratios": [1.25, 1.0]})
# (a) thresholds
ax1.vlines(x, spent, tab, color=REF, lw=0.7, zorder=1)
ax1.plot(x, tab, "o", ms=4.5, color=C_TAB, zorder=3)
ax1.plot(x, meas, "o", ms=4.5, color=C_MEAS, zorder=3)
ax1.plot(x, mix, "s", ms=4.0, color=C_MIX, zorder=3)
ax1.plot(x, spent, METHOD_MARKER["calibrated"], ms=4.0, color=C_SPENT, zorder=4)
ax1.set_yscale("log")
ax1.set_ylim(0.7, 130)
ax1.set_yticks([1, 2, 5, 10, 20, 50, 100])
ax1.set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
ax1.minorticks_off()
ax1.set_ylabel("threshold on $G_n$ (nats)")
ax1.set_title("(a)", loc="left")
tr = blended_transform_factory(ax1.transData, ax1.transAxes)
for k, (_, lab) in enumerate(DESIGNS):
    ax1.text(6 * (2 * k + 1) - 0.5, 1.02, lab, transform=tr, ha="center", va="bottom", fontsize=9)


# (b) coverage, markers offset within each column
def cov(c, m):
    return c["measurements"]["coverage"][m]["p"]


off = {"tab": -0.33, "mix": -0.11, "spent": 0.11, "plug": 0.33}
ax2.axhline(NOM, color=REF, lw=0.8, ls="--", zorder=1)
ax2.plot(x + off["tab"], [cov(c, "lyj_tab") for c in cells], "o", ms=3.6, color=C_TAB, zorder=3)
ax2.plot(x + off["mix"], [matched[c["cell_id"]]["coverage"] if c["cell_id"] in matched
                          else cov(c, "granted") if e else np.nan for c, e in zip(cells, est)],
         "s", ms=3.4, color=C_MIX, zorder=3)
ax2.plot(x + off["spent"], [cov(c, "spent") for c in cells], METHOD_MARKER["calibrated"], ms=3.6, color=C_SPENT, zorder=4)
pl = [c["measurements"]["coverage"]["plugin"] for c in cells]
p = np.array([e["covered"] / e["R"] for e in pl])
wi = np.array([nums.wilson(e["covered"], e["R"]) for e in pl])
ax2.errorbar(x + off["plug"], p, yerr=[p - wi[:, 0], wi[:, 1] - p], fmt="^", ms=4.0, color=C_PLUG,
             ecolor=C_PLUG, elinewidth=0.8, capsize=0, zorder=4)
ax2.set_ylim(0.86, 1.012)
ax2.set_yticks([0.875, 0.9, 0.925, 0.95, 0.975, 1.0])
ax2.set_ylabel("coverage")
ax2.set_title("(b)", loc="left")
hier_axis(ax2, cells)
for ax in (ax1, ax2):
    ax.set_xlim(-0.6, len(cells) - 0.4)
    separators(ax, len(cells))

handles = [
    Line2D([], [], ls="", marker=METHOD_MARKER["calibrated"], ms=4.0, color=C_SPENT, label="calibrated threshold (oracle)"),
    Line2D([], [], ls="", marker="s", ms=4.0, color=C_MIX, label="mixture threshold"),
    Line2D([], [], ls="", marker="^", ms=4.0, color=C_PLUG, label="calibrated threshold (plug-in)"),
    Line2D([], [], ls="", marker="o", ms=4.5, color=C_MEAS, label="published, measured Lipschitz"),
    Line2D([], [], ls="", marker="o", ms=4.5, color=C_TAB, label="published, tabulated Lipschitz"),
    Line2D([], [], ls="--", lw=0.8, color=REF, label="nominal $1-\\alpha$"),
]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
           handletextpad=0.4, columnspacing=1.2)
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.905))
fig.subplots_adjust(bottom=0.155, hspace=0.18)
save_pdf(fig, "real-glm-threshold-ladder.pdf")

# %% [markdown]
# ### The bootstrap member's shortfall

# %%
apply_style()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.9), gridspec_kw={"width_ratios": [1.15, 1.0]})
gaps, sfs = [], []
for c in cells:
    pp = c["measurements"]["paired_plugin_vs_oracle"]
    e = c["measurements"]["coverage"]["plugin"]
    below = nums.wilson(e["covered"], e["R"])[1] < NOM
    g, s = pp["threshold_gap_nats"], 100 * pp["shortfall"]
    gaps.append(g)
    sfs.append(s)
    ax1.errorbar(g, s, xerr=pp["threshold_gap_se"], yerr=100 * pp["shortfall_se"], fmt="none",
                 ecolor="#BBBBBB", elinewidth=0.7, zorder=1)
    mk = MK_DESIGN[c["config"]["design"]]
    ax1.plot(g, s, mk, ms=5.0, color=C_PLUG, mfc=C_PLUG if below else "white", mew=1.0, zorder=3)
# configurations that print on the same spot are labelled with their count, so no marker is hidden
# (only pairs drawn with the same marker hide each other; an up and a down triangle on one spot stay legible)
xr = (max(gaps) - min(gaps)) or 1.0
yr = (max(sfs) - min(sfs)) or 1.0
designs = [c["config"]["design"] for c in cells]
done = set()
for a in range(len(gaps)):
    if a in done:
        continue
    grp = [b for b in range(len(gaps)) if designs[b] == designs[a]
           and abs(gaps[b] - gaps[a]) < 0.012 * xr and abs(sfs[b] - sfs[a]) < 0.02 * yr]
    done.update(grp)
    if len(grp) > 1:
        # clear of the dotted line at x = 0 and of every marker and error bar, on a white box; the leader leaves the
        # box near its lower right corner, so it meets the markers at an angle and not along their error bars
        ax1.annotate(f"{len(grp)} configurations", (gaps[a], sfs[a]), xytext=(-29, 34), textcoords="offset points",
                     fontsize=8, color="0.25", bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none"},
                     arrowprops={"arrowstyle": "-", "lw": 0.5, "color": "0.4", "shrinkA": 0, "shrinkB": 3,
                                 "relpos": (0.75, 0.0)})
ax1.axhline(0, color=REF, lw=0.7, ls="--", zorder=0)
ax1.axvline(0, color=REF, lw=0.7, ls=":", zorder=0)
ax1.set_xlabel("oracle minus bootstrap threshold (nats)")
ax1.set_ylabel("shortfall (points)")
ax1.set_title("(a)", loc="left")

# (b) boundary split
groups = {"inside": [], "boundary": [], "all": []}
tot = {k: [0, 0, 0] for k in groups}           # n, oracle covered, plug-in covered
for c in cells:
    bs = c["measurements"]["paired_plugin_vs_oracle"]["boundary_split"]
    b, i = bs["theta_hat_on_boundary"], bs["theta_hat_interior"]
    if b["replicates"] >= 50 and i["replicates"] >= 50:
        for key, grp in (("inside", i), ("boundary", b)):
            n, ko, kp = grp["replicates"], grp["oracle"]["covered"], grp["plugin"]["covered"]
            groups[key].append((c, 100 * (ko - kp) / n))
            tot[key][0] += n
            tot[key][1] += ko
            tot[key][2] += kp
    elif i["replicates"] == 0:
        n, ko, kp = b["replicates"], b["oracle"]["covered"], b["plugin"]["covered"]
        groups["all"].append((c, 100 * (ko - kp) / n))
        tot["all"][0] += n
        tot["all"][1] += ko
        tot["all"][2] += kp
xpos = {"inside": 0.0, "boundary": 1.15, "all": 2.45}
# a fixed, even spread within each group (the same offset for a configuration's two paired points),
# so that configurations with equal shortfalls stay visible
spread = {k: np.linspace(-0.3, 0.3, len(v)) if len(v) > 1 else np.zeros(len(v)) for k, v in groups.items()}
for j, ((ci, si), (cb, sb)) in enumerate(zip(groups["inside"], groups["boundary"])):
    ax2.plot([xpos["inside"] + spread["inside"][j], xpos["boundary"] + spread["boundary"][j]], [si, sb],
             color="#CCCCCC", lw=0.7, zorder=1)
for key, lst in groups.items():
    for j, (c, s) in enumerate(lst):
        ax2.plot(xpos[key] + spread[key][j], s, MK_DESIGN[c["config"]["design"]], ms=4.0, color=C_PLUG,
                 mfc="white", mew=1.0, zorder=3)
    n, ko, kp = tot[key]
    pooled = 100 * (ko - kp) / n
    # under the markers, so that a configuration lying at the pooled value stays visible
    ax2.hlines(pooled, xpos[key] - 0.36, xpos[key] + 0.36, color="black", lw=1.6, zorder=2)
ax2.axhline(0, color=REF, lw=0.7, ls="--", zorder=0)
ax2.set_xticks([xpos["inside"], xpos["boundary"], xpos["all"]])
ax2.set_xticklabels(["fit inside\nthe ball", "fit on the\nboundary", "every fit on\nthe boundary"])
ax2.set_xlim(-0.48, 2.9)
ax2.set_ylabel("shortfall (points)")
ax2.set_title("(b)", loc="left")
handles = [Line2D([], [], ls="", marker="^", ms=5.0, color=C_PLUG, mfc="white", mew=1.0, label="breast cancer"),
           Line2D([], [], ls="", marker="v", ms=5.0, color=C_PLUG, mfc="white", mew=1.0, label="cover type"),
           Line2D([], [], ls="", marker="^", ms=5.0, color=C_PLUG, mfc=C_PLUG, mew=1.0,
                  label="interval wholly below $1-\\alpha$")]
# one legend above both panels, off every data region; the markers mean the same in both panels
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
           handletextpad=0.3, columnspacing=1.4)
# each panel keeps its own range: the boundary group reaches 10.6 points, which would crush (a)
ax1.set_ylim(math.floor(min(sfs)) - 1.0, math.ceil(max(sfs)) + 1.0)
ax1.set_yticks(np.arange(2 * math.floor(min(sfs) / 2), math.ceil(max(sfs)) + 1, 2))
allb = [s for k in groups for _, s in groups[k]]
ax2.set_ylim(math.floor(min(allb)) - 1.0, math.ceil(max(allb)) + 1.0)
ax2.set_yticks(np.arange(math.floor(min(allb)) - 1, math.ceil(max(allb)) + 2, 3))
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.9))
save_pdf(fig, "real-glm-plugin-shortfall.pdf")

# %%
nums.glm_numbers(glm_main, glm_ctl, glm_matched, put, put_group)

# %% [markdown]
# ## The geometric pool against the Bonferroni intersection on eight real meta-analyses
#
# The stored results are the run's 219 per-cell rows: 195 ensembles of real studies, 22 two-study
# variance ratios and two control ensembles. The only arithmetic is ratios of stored mean widths, the
# largest study's share of an ensemble's total precision, the effective number of studies, Cochran's
# $Q$ over its degrees of freedom, and the variance ratios of the study pairs within each full
# meta-analysis, all from stored standard errors and stored readouts.

# %%
import itertools  # noqa: E402

sp_rows = load_rows("scalar_pool_per_cell.jsonl")
assert len(sp_rows) == 219 and all(r["exit_status"] == "ok" for r in sp_rows)
sp_settings = load("scalar_pool_settings.json")
sp_ens = [r for r in sp_rows if r["config"]["kind"] in ("full", "sub", "named")]
sp_pairs = sorted((r for r in sp_rows if r["config"]["kind"] == "pair"), key=lambda r: r["measurements"]["variance_ratio"])
assert len(sp_ens) == 195 and len(sp_pairs) == 22
C_UNI, C_IV, C_ISE = OKABE_ITO["black"], OKABE_ITO["blue"], OKABE_ITO["orange"]
C_BAR = "#BBBBBB"
COMP, SHARP = 4.7, 38.0


def prec(r: dict) -> np.ndarray:
    return 1.0 / np.asarray(r["measurements"]["G"]["se"], float) ** 2


def pool(r: dict, a: str) -> dict:
    return r["measurements"]["G"]["pools"][a]


ens, pairs = sp_ens, sp_pairs
pr = np.array([r["measurements"]["ensemble"]["precision_ratio"] for r in ens])
uni = np.array([pool(r, "uniform")["mean_width_over_bonferroni"] for r in ens])
iv = np.array([pool(r, "inverse-variance")["mean_width_over_bonferroni"] for r in ens])
share = np.array([prec(r).max() / prec(r).sum() for r in ens])
neff = np.array([prec(r).sum() ** 2 / (prec(r) ** 2).sum() for r in ens])
ivref = np.array([pool(r, "inverse-variance")["mean_width_over_reference"] for r in ens])
ise = np.array([pool(r, "inverse-sd")["mean_width"] / pool(r, "inverse-variance")["mean_width"] - 1 for r in ens])

vr = np.array([r["measurements"]["variance_ratio"] for r in pairs])
g_uni = np.array([pool(r, "uniform")["mean_width_over_bonferroni"] for r in pairs])
g_iv = np.array([pool(r, "inverse-variance")["mean_width_over_bonferroni"] for r in pairs])
g_lane = np.array([r["measurements"]["G"]["lane_configuration"]["mean_width_ratio"] for r in pairs])
g_ivref = np.array([pool(r, "inverse-variance")["mean_width_over_reference"] for r in pairs])
g_neff = (1 + 1 / vr) ** 2 / (1 + 1 / vr ** 2)
g_isepct = np.array([pool(r, "inverse-sd")["mean_width"] / pool(r, "inverse-variance")["mean_width"] - 1
                     for r in pairs])
cross = nums.crossover(pairs)

full = [r for r in ens if r["config"]["kind"] == "full"]
pair_ratios = np.array([max(a, b) / min(a, b) for r in full
                        for a, b in itertools.combinations(np.asarray(r["measurements"]["G"]["se"]) ** 2, 2)])

both = [r for r in ens if not r["measurements"]["R"]["inverse-variance"]["empty"]
        and not r["measurements"]["R"]["bonferroni-intersection"]["empty"]]
rq = np.array([r["measurements"]["ensemble"]["real_estimates"]["Q"] / (r["measurements"]["ensemble"]["k"] - 1)
               for r in both])
rr = np.array([r["measurements"]["R"]["inverse-variance"]["width"] / r["measurements"]["R"]["bonferroni-intersection"]["width"]
               for r in both])
rk = np.array([r["measurements"]["ensemble"]["k"] for r in both])

apply_style()
fig, axs = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 4.95))
(ax_a, ax_b, ax_c), (ax_d, ax_e, ax_f) = axs

# (a) width ratio against the precision ratio
for xv in (COMP, SHARP):
    ax_a.axvline(xv, color=REF, lw=0.7, ls=":", zorder=0)
ax_a.axhline(1.0, color=REF, lw=0.6, ls="-", zorder=0)
ax_a.plot(pr, uni, "o", ms=3.0, mfc="none", mec=C_UNI, mew=0.7, zorder=2)
ax_a.plot(pr, iv, "^", ms=2.8, color=C_IV, mew=0, zorder=3)
ax_a.set_xscale("log")
ax_a.set_xlim(0.8, 4500)
ax_a.set_ylim(0.5, 1.8)
ax_a.set_xlabel("precision ratio")
ax_a.set_ylabel("width over Bonferroni")
ax_a.set_title("(a)", loc="left")

# (b) the uniform pool against the largest study's share of the precision
ax_b.axhline(1.0, color=REF, lw=0.6, ls="-", zorder=0)
ax_b.plot(share, uni, "o", ms=3.0, mfc="none", mec=C_UNI, mew=0.7, zorder=3)
ax_b.set_xlim(0.0, 1.02)
ax_b.set_ylim(0.5, 1.8)
ax_b.set_xlabel("largest study's share of precision")
ax_b.set_ylabel("width over Bonferroni")
ax_b.set_title("(b)", loc="left")

# (c) two studies, with the real pairs on the right axis
ax_c2 = ax_c.twinx()
edges = np.geomspace(1.0, 3000.0, 25)
counts, _ = np.histogram(np.clip(pair_ratios, 1.0, 3000.0), bins=edges)
ax_c2.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=C_BAR, edgecolor="white", lw=0.3, zorder=0)
ax_c2.set_ylim(0, counts.max() * 2.6)
ax_c2.set_ylabel("pairs of studies", color="#777777")
ax_c2.tick_params(axis="y", colors="#777777")
ax_c.set_zorder(ax_c2.get_zorder() + 1)
ax_c.patch.set_visible(False)
ax_c.axhline(1.0, color=REF, lw=0.6, ls="-", zorder=1)
ax_c.axvline(cross, color=REF, lw=0.7, ls=":", zorder=1)
ax_c.plot(vr, g_lane, lw=1.1, ls=(0, (4, 2)), color=C_UNI, zorder=3)
ax_c.plot(vr, g_uni, "-o", lw=1.1, ms=3.0, mfc="none", mec=C_UNI, color=C_UNI, mew=0.7, zorder=6)
ax_c.plot(vr, g_iv, "-^", lw=1.1, ms=2.8, color=C_IV, zorder=5)
ax_c.set_xscale("log")
ax_c.set_xlim(0.85, 3500)
ax_c.set_ylim(0.84, 1.34)
ax_c.set_xlabel("variance ratio of two studies")
ax_c.set_ylabel("width over Bonferroni")
ax_c.set_title("(c)", loc="left")

# (d) the inverse-variance pool over the pooled statistic, against the effective number of studies
ax_d.axhline(1.0, color=REF, lw=0.6, ls="-", zorder=0)
# the two-study ensembles sit on the grid curve, so the curve is a pale band drawn under the markers
ax_d.plot(g_neff, g_ivref, "-", lw=3.0, color=C_IV, alpha=0.3, solid_capstyle="round", zorder=2)
ax_d.plot(neff, ivref, "^", ms=3.0, color=C_IV, mew=0, zorder=3)
ax_d.set_xscale("log")
ax_d.set_xlim(0.9, 40)
ax_d.set_xticks([1, 2, 5, 10, 20])
ax_d.set_xticklabels(["1", "2", "5", "10", "20"])
ax_d.set_ylim(0.97, 1.68)
ax_d.set_xlabel("effective number of studies")
ax_d.set_ylabel("width over pooled statistic")
ax_d.set_title("(d)", loc="left")

# (e) inverse-SE over inverse-variance, percent
ax_e.axhline(0.0, color=REF, lw=0.6, ls="-", zorder=0)
ax_e.plot(pr, 100 * ise, "D", ms=2.6, color=C_ISE, mew=0, zorder=3)
ax_e.plot(vr, 100 * g_isepct, "-", lw=1.1, color=C_ISE, zorder=2)
ax_e.set_xscale("log")
ax_e.set_xlim(0.8, 4500)
ax_e.set_ylim(-1.9, 0.7)
ax_e.set_xlabel("precision ratio")
ax_e.set_ylabel("width relative to the\ninverse-variance pool (%)")
ax_e.set_title("(e)", loc="left")

# (f) on the real estimates
ax_f.axhline(1.0, color=REF, lw=0.6, ls="-", zorder=0)
ax_f.axvline(1.0, color=REF, lw=0.7, ls=":", zorder=0)
small = rk <= 6
ax_f.plot(rq[~small], rr[~small], "^", ms=3.0, mfc="white", mec=C_IV, mew=0.7, zorder=3)
ax_f.plot(rq[small], rr[small], "^", ms=3.0, color=C_IV, mew=0, zorder=3)
ax_f.set_yscale("log")
ax_f.set_xlim(-0.2, math.ceil(rq.max()) + 0.3)
ax_f.set_ylim(0.4, 8.0)
ax_f.set_yticks([0.5, 1, 2, 4])
ax_f.set_yticklabels(["0.5", "1", "2", "4"])
ax_f.minorticks_off()
ax_f.set_xlabel("Cochran's $Q/(k-1)$, real estimates")
ax_f.set_ylabel("width over Bonferroni,\nreal estimates")
ax_f.set_title("(f)", loc="left")

handles = [
    Line2D([], [], ls="", marker="o", ms=4.0, mfc="none", mec=C_UNI, mew=0.8, label="uniform pool"),
    Line2D([], [], ls="", marker="^", ms=4.0, color=C_IV, label="inverse-variance pool"),
    Line2D([], [], ls="", marker="D", ms=3.4, color=C_ISE, label="inverse-SE pool"),
    Line2D([], [], lw=1.1, ls=(0, (4, 2)), color=C_UNI, label="uniform pool, fixed tilt"),
    Patch(facecolor=C_BAR, edgecolor="none", label="pairs of real studies"),
]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
           handletextpad=0.35, columnspacing=1.4)
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.905), w_pad=0.9, h_pad=1.0)
save_pdf(fig, "real-scalar-pool.pdf")

# %%
nums.scalar_numbers(sp_ens, sp_pairs, sp_settings, put, put_group)

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
