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
# # Calibrated ellipsoids on real clouds, and the sharp Sanov set on real discrete laws
#
# This notebook draws the figures, writes the results tables and records the numbers of three
# evaluation sections of the paper: "The calibrated ellipsoid and the mixture over the mixing vector
# on real multivariate clouds", "The sharp Sanov normalizer at budget saturation on real discrete
# laws" and "Sharp Sanov on real data: the exact relative-entropy set versus DKW". It reads only the
# stored results in `../results/multidimensional_sanov/`; it runs no experiment and needs no GPU. It
# finishes in under a minute on a CPU.
#
# Figures go to `../figures/multidimensional_sanov/`, saved without a timestamp, so a rerun with the
# versions pinned in `../requirements.txt` writes the same bytes. Each table goes to
# `../tables/multidimensional_sanov/` as its `tabular` alone. Every number the paper prints in these
# sections is written to `../results/numbers_multidimensional_sanov.json` at full precision, with the
# words printed just before it (`at`) and the part of the paper that prints it (`_in`), so a value
# counts only where the paper reports it.
#
# The stored results are:
#
# - `multivariate_clouds_and_pairs_cells.jsonl.gz`: one record per configuration of the six real
#   multivariate clouds and the MNIST parent (cloud, dimension $d$, sample size $n$; coverage counts of
#   each construction at three levels, with and without replacement and on a matched Gaussian arm), and
#   per pair configuration of the mixture over the mixing vector (miss counts of the mixture and of each
#   grid-projected allocation, by arm, scale, grid size and level).
# - `multivariate_cloud_mechanism_checks.json`: two values of a separate check on the full standardized
#   clouds, which the per-configuration records do not carry.
# - `discrete_laws_normalizer_slope_cells.jsonl.gz`: one record per real discrete law and sample size,
#   per uniform-law control and per exactly enumerated control, with the measured slopes, values and
#   radii of the closure-defined normalizer at each level.
# - `discrete_laws_exact_set_vs_dkw.json`: per law and sample size, the coverage at the truth and the
#   per-sample base-10 volume ratios of the exact relative-entropy set, the method-of-types balls and the
#   DKW band.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import functools
import gzip
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
TOPIC = "multidimensional_sanov"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

import multidimensional_sanov_clouds as clouds  # noqa: E402
import multidimensional_sanov_slope as slope  # noqa: E402
import multidimensional_sanov_types as types_  # noqa: E402


def load(name: str):
    """One stored result file from ../results/<topic>/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_rows_gz(name: str) -> list[dict]:
    """Stored per-configuration records (gzipped JSON lines), in the order the run wrote them."""
    with gzip.open(RES / name, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh.read().splitlines() if line.strip()]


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


def recorder(stem: str):
    """`put` and `put_group` bound to one section of the paper."""
    return functools.partial(put, stem), functools.partial(put_group, stem)


# %% [markdown]
# ## The calibrated ellipsoid and the mixture over the mixing vector on real multivariate clouds
#
# Three figures, drawn as the paper prints them (each at the 6.5-inch width it prints at, Okabe-Ito
# colors, with a mid gray for MNIST and the independent Gaussian control). Nothing is recomputed except a
# ratio of two stored miss counts, the Wilson interval of a stored coverage, and averages of stored
# fractions. The Gaussian reference curves are the closed forms stored with each configuration.

# %%
matplotlib.rcdefaults()  # the drawing code below was written against Matplotlib's default style

FS = 8
A = "0.05"
CLOUDS = (  # key, label, colour, marker
    ("california", "California housing", "#D55E00", "^"),
    ("diabetes", "diabetes", "#009E73", "D"),
    ("wine", "wine", "#56B4E9", "X"),
    ("breast_cancer", "breast cancer", "#E69F00", "s"),
    ("digits", r"digits ($8 \times 8$)", "#0072B2", "o"),
    ("olivetti", "Olivetti faces", "#CC79A7", "v"),
    ("mnist", "MNIST", "#7F7F7F", "P"),
)
PAIRS = (  # key, label, colour, marker
    ("ca_medinc_aveoccup", "income, occupancy", "#D55E00", "^"),
    ("ca_houseage_medinc", "age, income", "#E69F00", "s"),
    ("diabetes_bmi_target", "BMI, progression", "#009E73", "D"),
    ("olivetti_pair", "Olivetti pair", "#CC79A7", "v"),
    ("control_gauss_indep", "Gaussian control", "#7F7F7F", "P"),
)
FULL = clouds.FULL

cloud_rows = load_rows_gz("multivariate_clouds_and_pairs_cells.jsonl.gz")
ell, ph = clouds.split_rows(cloud_rows)
print(f"{len(ell)} cloud configurations, {len(ph)} pair configurations")


def _wilson(k: int, m: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / m
    den = 1 + z * z / m
    mid = (p + z * z / (2 * m)) / den
    half = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return mid - half, mid + half


def _style(col: str, mk: str, hollow: bool = False) -> dict:
    s = dict(color=col, marker=mk, ms=4.4, mec="0.15", mew=0.5, lw=0.9)
    if hollow:
        s.update(mfc="white", mec=col, mew=0.9)
    return s


def _legend(fig, entries, ncol: int, bottom: float) -> None:
    handles = [Line2D([], [], ls="none", **_style(col, mk)) for _, _, col, mk in entries]
    labels = [lab for _, lab, _, _ in entries]
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=FS, frameon=False,
               handlelength=1.2, columnspacing=1.1, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, bottom, 1, 1))


def _n_for(cloud: str) -> int:
    return 100 if cloud == "mnist" else 200


# %% [markdown]
# Balls at a dimension-free radius: coverage at $\alpha = 0.05$ and $n = 200$ ($n = 100$ on MNIST)
# against $d$, with the Gaussian values $\mathbb{P}(\chi^2_d \le r^2)$ as lines.

# %%
def balls(ell: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.85))
    ax_a, ax_b = axes
    ref_z, ref_1 = {}, {}
    for key, _, col, mk in CLOUDS:
        n = _n_for(key)
        ds = sorted(d for (c, d, nn) in ell if c == key and nn == n)
        pz, p1 = [], []
        for d in ds:
            m = ell[(key, d, n)]["measurements"]
            o = m["arms"]["real_wr"]["oracle"][A]
            pz.append(1 - o["ball_zstar"]["misses"] / o["ball_zstar"]["R"])
            p1.append(1 - o["ball_1side"]["misses"] / o["ball_1side"]["R"])
            ref_z[d] = m["gauss_closed_forms"][A]["oracle"]["ball_zstar"]
            ref_1[d] = m["gauss_closed_forms"][A]["oracle"]["ball_1side"]
        ax_a.plot(ds, pz, ls="none", **_style(col, mk))
        ax_b.plot(ds, p1, ls="none", **_style(col, mk))
        print(f"balls {key} n={n}: d {ds}")
        print(f"   z_* ball coverage {['%.4f' % x for x in pz]}; constant radius {['%.4f' % x for x in p1]}")
    dr = sorted(ref_z)
    ax_a.plot(dr, [ref_z[d] for d in dr], color="black", lw=1.0, zorder=0)
    ax_b.plot(dr, [ref_1[d] for d in dr], color="black", lw=1.0, zorder=0)
    print(f"reference d {dr}")
    print(f"   Gaussian z_* ball {['%.4f' % ref_z[d] for d in dr]}")
    print(f"   Gaussian constant radius {['%.4f' % ref_1[d] for d in dr]}")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel(r"dimension $d$", fontsize=FS)
        ax.set_ylabel(r"coverage at $\alpha = 0.05$", fontsize=FS)
        ax.set_ylim(-0.03, 1.03)
        ax.tick_params(labelsize=FS)
    ax_a.set_title(r"(a) ball of radius $z_\ast(\alpha)$", fontsize=FS + 0.5, loc="left")
    ax_b.set_title(r"(b) ball of radius $\sqrt{2\log(1/\alpha)}$", fontsize=FS + 0.5, loc="left")
    ref = Line2D([], [], color="black", lw=1.0)
    ax_a.legend([ref], ["Gaussian"], fontsize=FS, frameon=False, loc="upper right", handlelength=1.6,
                borderaxespad=0.2)
    _legend(fig, CLOUDS, 4, 0.15)
    save_pdf(fig, "real_multid_balls.pdf")


balls(ell)


# %% [markdown]
# The $\chi^2_d$ threshold with the exact covariance: (a) coverage against $n$ at each cloud's full
# dimension and $\alpha = 0.05$, with Wilson 95% intervals; (b) realized non-coverage against the
# two-moment prediction from the exact variance of the quadratic form, for every configuration and level
# drawn with replacement, hollow where a single row can move the form past the threshold.

# %%
def calibration(ell: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.5, 3.1))
    jit = {"california": 0.9, "diabetes": 0.94, "wine": 0.98, "breast_cancer": 1.02, "digits": 1.06,
           "olivetti": 1.1, "mnist": 1.0}
    for key, _, col, mk in CLOUDS:
        d = FULL[key]
        ns = sorted(nn for (c, dd, nn) in ell if c == key and dd == d)
        x, y, lo, hi = [], [], [], []
        for n in ns:
            e = ell[(key, d, n)]["measurements"]["arms"]["real_wr"]["oracle"][A]["ell_chi2"]
            k, m = e["misses"], e["R"]
            w = _wilson(k, m)
            x.append(n * jit[key])
            y.append(1 - k / m)
            lo.append((1 - k / m) - (1 - w[1]))
            hi.append((1 - w[0]) - (1 - k / m))
        ax_a.errorbar(x, y, yerr=[lo, hi], capsize=1.4, elinewidth=0.7, **_style(col, mk))
        print(f"calibration(a) {key} d={d}: n {ns} coverage {['%.4f' % v for v in y]}")
    ax_a.axhline(0.95, color="0.35", lw=0.8, ls="--", zorder=0)
    ax_a.text(118, 0.800, r"MNIST, $d = 653$", fontsize=FS, ha="left", va="center")
    ax_a.set_xscale("log")
    ax_a.set_xticks([50, 100, 200, 1000])
    ax_a.set_xticklabels(["50", "100", "200", "1000"])
    ax_a.minorticks_off()
    ax_a.set_xlabel(r"sample size $n$", fontsize=FS)
    ax_a.set_ylabel(r"coverage at $\alpha = 0.05$, full dimension", fontsize=FS)
    ax_a.set_title(r"(a) the $\chi^2_d$ threshold with the exact covariance", fontsize=FS + 0.5, loc="left")
    npts, nh = 0, 0
    for key, _, col, mk in CLOUDS:
        for (c, d, n), r in sorted(ell.items()):
            if c != key:
                continue
            m = r["measurements"]
            for a in ("0.1", "0.05", "0.01"):
                e = m["arms"]["real_wr"]["oracle"][a]["ell_chi2"]
                ba = m["substrate"]["by_alpha"][a]
                hollow = ba["pi_B"] >= 0.1 * float(a)
                ax_b.plot([ba["satterthwaite_q"]], [e["misses"] / e["R"]], ls="none",
                          **_style(col, mk, hollow=hollow), alpha=0.9)
                npts += 1
                nh += hollow
    lim = (0.005, 0.32)
    ax_b.plot(lim, lim, color="black", lw=0.8, zorder=0)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(*lim)
    ax_b.set_ylim(*lim)
    ax_b.set_xlabel("non-coverage predicted from the exact variance", fontsize=FS)
    ax_b.set_ylabel("realized non-coverage", fontsize=FS)
    ax_b.set_title("(b) every configuration and level", fontsize=FS + 0.5, loc="left")
    hol = Line2D([], [], ls="none", **_style("0.4", "o", hollow=True))
    ax_b.legend([hol], ["a single row can cross"], fontsize=FS, frameon=False, loc="upper left",
                handlelength=1.0, borderaxespad=0.2)
    for ax in (ax_a, ax_b):
        ax.tick_params(labelsize=FS)
    print(f"calibration(b): {npts} points, {nh} hollow")
    _legend(fig, CLOUDS, 4, 0.15)
    save_pdf(fig, "real_multid_calibration.pdf")


calibration(ell)


# %% [markdown]
# The mixture over the mixing vector: (a) non-coverage of each grid-projected allocation over the
# mixture's, pooled over pairs, sample sizes and scales at $\alpha = 0.05$, against the grid size $N$,
# with the line ratio $= N$; (b) the share of samples whose plug-in grid point differs from the oracle
# allocation's grid point, per pair, averaged over sample sizes and scales.

# %%
def posthoc(ph: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.5, 3.15))
    Ns = (4, 16, 64, 256)
    pooled: dict = {}
    for (pair, n), r in ph.items():
        grp = "control" if r["config"]["is_control"] else "real"
        for arm, ar in r["measurements"]["arms"].items():
            for s, bs in ar["by_scale"].items():
                for N in Ns:
                    e = bs["N"][str(N)]["alpha"][A]
                    p = pooled.setdefault((grp, arm, N), {"mix": 0, "oracle": 0, "plugin": 0, "argmax": 0})
                    for k in p:
                        p[k] += e[k]["misses"]
    # Panel (a) in black and gray: a marker per allocation, a line style per arm.
    alloc_style = {  # allocation: marker, face colour
        "oracle": ("o", "black"),
        "plugin": ("s", "white"),
        "argmax": ("^", "0.6"),
    }
    arm_ls = {"real_wr": "-", "real_wor": "--", "gauss_indep": ":"}
    lines = (  # group, arm, allocation
        ("real", "real_wr", "oracle"),
        ("real", "real_wr", "plugin"),
        ("real", "real_wor", "plugin"),
        ("control", "gauss_indep", "plugin"),
        ("real", "real_wr", "argmax"),
        ("real", "real_wor", "argmax"),
        ("control", "gauss_indep", "argmax"),
    )
    for grp, arm, al in lines:
        y = [pooled[(grp, arm, N)][al] / pooled[(grp, arm, N)]["mix"] for N in Ns]
        mk, face = alloc_style[al]
        top = al == "oracle"  # drawn over the near-coincident control plug-in curve, so both marks stay visible
        ax_a.plot(Ns, y, color="black", ls=arm_ls[arm], marker=mk, ms=3.0 if top else 3.8, mfc=face, mec="black",
                  mew=0.6, lw=0.9, zorder=4 if top else 2)
        print(f"posthoc(a) {grp} {arm} {al}: {['%.3f' % v for v in y]}")
    ax_a.plot(Ns, Ns, color="0.82", lw=2.4, zorder=0, solid_capstyle="butt")
    # The line's label sits low on it, so its box ends well below the top of the axes.
    ax_a.text(8, 8 * 1.35, r"ratio $= N$", fontsize=FS, color="0.4", ha="left", va="bottom", rotation=31)
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.2, 400)
    ax_a.set_xticks(Ns)
    ax_a.set_xticklabels([str(N) for N in Ns])
    ax_a.minorticks_off()
    ax_a.set_xlabel(r"grid size $N$", fontsize=FS)
    ax_a.set_ylabel("non-coverage over the mixture's", fontsize=FS)
    ax_a.set_title(r"(a) grid-projected allocations, $\alpha = 0.05$", fontsize=FS + 0.5, loc="left")
    hs = [Line2D([], [], color="black", lw=0, marker=alloc_style[k][0], ms=4.2, mfc=alloc_style[k][1],
                 mec="black", mew=0.6) for k in ("oracle", "plugin", "argmax")]
    hs += [Line2D([], [], color="black", lw=1.0, ls=arm_ls[k]) for k in ("real_wr", "real_wor", "gauss_indep")]
    labs = ["exact variances", "sample variances", "maximizing grid point", "with replacement",
            "without replacement", "independent Gaussian"]
    ax_a.legend(hs, labs, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=FS, frameon=False,
                handlelength=1.8, columnspacing=1.0)
    pair_style = {  # both California pairs in California's vermillion; the Gaussian control in black
        "ca_medinc_aveoccup": ("#D55E00", "^"),
        "ca_houseage_medinc": ("#D55E00", "s"),
        "diabetes_bmi_target": ("#009E73", "D"),
        "olivetti_pair": ("#CC79A7", "v"),
        "control_gauss_indep": ("black", "P"),
    }
    for key, _, _, _ in PAIRS:
        col, mk = pair_style[key]
        y = []
        for N in Ns:
            vals = []
            for (pair, n), r in ph.items():
                if pair != key:
                    continue
                arm = "gauss_indep" if r["config"]["is_control"] else "real_wr"
                for s, bs in r["measurements"]["arms"][arm]["by_scale"].items():
                    vals.append(bs["N"][str(N)]["plugin_moved_from_oracle_fraction"])
            y.append(sum(vals) / len(vals))
        ax_b.plot(Ns, y, **_style(col, mk))
        print(f"posthoc(b) {key}: {['%.3f' % v for v in y]}")
    ax_b.set_xscale("log")
    ax_b.set_xticks(Ns)
    ax_b.set_xticklabels([str(N) for N in Ns])
    ax_b.minorticks_off()
    ax_b.set_ylim(-0.03, 1.03)
    ax_b.set_xlabel(r"grid size $N$", fontsize=FS)
    ax_b.set_ylabel("share of samples", fontsize=FS)
    ax_b.set_title("(b) plug-in grid point moved", fontsize=FS + 0.5, loc="left")
    hp = [Line2D([], [], **_style(*pair_style[key])) for key, _, _, _ in PAIRS]
    ax_b.legend(hp, [lab for _, lab, _, _ in PAIRS], loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2,
                fontsize=FS, frameon=False, handlelength=1.4, columnspacing=0.9)
    for ax in (ax_a, ax_b):
        ax.tick_params(labelsize=FS)
    fig.tight_layout()
    save_pdf(fig, "real_multid_posthoc.pdf")


posthoc(ph)

# %% [markdown]
# The per-cloud table (each cloud at its full dimension and $\alpha = 0.05$), and the section's numbers.

# %%
write_table("cloud_ellipsoid_full_dimension.tex", clouds.clouds_tabular(ell))
mech = load("multivariate_cloud_mechanism_checks.json")
clouds.record_numbers(*recorder("real-multidimensional-parents"), ell, ph, mech)

# %% [markdown]
# ## The sharp Sanov normalizer at budget saturation on real discrete laws
#
# One figure, drawn in the paper's shared style (authored at the 6.5-inch text width, so every label
# prints at 8 points or more): (a) the relative error of the slope at $s = 1$ for every resolved real-law
# configuration against the expected count of the law's rarest category; (b) the relative error at
# $\alpha = 0.05$ against the sample size, one line per law. The plotted quantity is the stored relative
# error at half-width 1/16; the only arithmetic is the selection of the resolved configurations.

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
REF = "#555555"  # gray for reference lines
TEXT_WIDTH_IN = 6.5


def apply_style() -> None:
    """The paper's shared figure style: every size >= 8 points at the width the figure prints at."""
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


ALPHAS = ["0.2", "0.1", "0.05", "0.01"]
COLOR = {"0.2": OKABE_ITO["sky"], "0.1": OKABE_ITO["orange"], "0.05": OKABE_ITO["blue"],
         "0.01": OKABE_ITO["vermillion"]}
MARK = {"digits": "o", "adult_education": "s", "adult_occupation": "^", "adult_workclass": "D"}
NAME = {"digits": "digit classes", "adult_education": "education", "adult_occupation": "occupation",
        "adult_workclass": "workclass"}
GRAY = "#9A9A9A"
BAR = 0.20

slope_rows = load_rows_gz("discrete_laws_normalizer_slope_cells.jsonl.gz")


def family(label: str) -> str:
    return "digits" if label.startswith("digits") else label


def real_laws(rows: list[dict]) -> list[dict]:
    if len(rows) != 75:
        raise SystemExit("expected 75 stored records")
    real = [r for r in rows if r["config"]["arm"] == "real"]
    if len(real) != 52:
        raise SystemExit("expected 52 real-law records")
    return real


def sanov_slope_figure(rows: list[dict]) -> None:
    real = real_laws(rows)
    apply_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.75), gridspec_kw={"width_ratios": [1.35, 1]})

    n_pts = 0
    for r in real:
        fam = family(r["config"]["label"])
        x = r["config"]["n_p_min"]
        for a in ALPHAS:
            hb = r["measurements"]["by_alpha"][a]["by_h"]["0.0625"]
            if not hb["resolved"]:
                continue
            n_pts += 1
            ax.scatter(x, hb["relerr"], s=16 if fam == "digits" else 22, marker=MARK[fam],
                       facecolor=COLOR[a] if fam == "digits" else "none", edgecolor=COLOR[a],
                       linewidth=0.9, alpha=0.85 if fam == "digits" else 1.0, zorder=3)
    if n_pts != 206:
        raise SystemExit(f"expected 206 resolved configurations, got {n_pts}")
    ax.axhline(BAR, color=REF, linestyle="--", linewidth=0.9, zorder=1)
    ax.text(260, BAR * 1.12, "0.20", color=REF, fontsize=8, va="bottom", ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.008, 300)
    ax.set_ylim(2e-5, 1.0)
    ax.set_xlabel(r"expected count of the rarest category, $n\,p_{\min}$")
    ax.set_ylabel("relative error of the slope at $s = 1$")
    ax.set_title("(a) every resolved configuration", loc="left")
    lev = [Line2D([], [], linestyle="none", marker="o", markersize=5, markerfacecolor=COLOR[a],
                  markeredgecolor=COLOR[a], label=rf"$\alpha = {a}$") for a in ALPHAS]
    ax.legend(handles=lev, loc="lower left", frameon=False, handletextpad=0.2, borderaxespad=0.3,
              labelspacing=0.25)

    ns = [50, 200, 1000, 5000]
    for r_label in sorted({r["config"]["label"] for r in real}):
        ys = []
        for n in ns:
            row = next(r for r in real if r["config"]["label"] == r_label and r["config"]["n"] == n)
            ys.append(row["measurements"]["by_alpha"]["0.05"]["by_h"]["0.0625"]["relerr"])
        fam = family(r_label)
        if fam == "digits":
            bx.plot(ns, ys, color=GRAY, linewidth=0.9, marker="o", markersize=3.2, zorder=2)
        else:
            bx.plot(ns, ys, color="black", linewidth=1.1, marker=MARK[fam], markersize=4.5,
                    markerfacecolor="none", zorder=3)
    bx.axhline(BAR, color=REF, linestyle="--", linewidth=0.9, zorder=1)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xticks(ns)
    bx.set_xticklabels([str(n) for n in ns])
    bx.minorticks_off()
    bx.set_ylim(2e-5, 1.0)
    bx.set_xlim(38, 6500)
    bx.set_xlabel("sample size $n$")
    bx.set_title(r"(b) $\alpha = 0.05$, one line per law", loc="left")
    bx.legend(handles=[Line2D([], [], color=GRAY, marker="o", markersize=3.2, linewidth=0.9, label="digit classes")]
              + [Line2D([], [], color="black", marker=MARK[f], markersize=4.5, markerfacecolor="none",
                        linewidth=1.1, label=NAME[f]) for f in ("adult_education", "adult_occupation",
                                                                 "adult_workclass")],
              loc="lower left", frameon=False, handletextpad=0.3, borderaxespad=0.3, labelspacing=0.25)
    fig.tight_layout(w_pad=1.2)
    y = np.array([r["measurements"]["by_alpha"]["0.05"]["by_h"]["0.0625"]["relerr"] for r in real])
    save_pdf(fig, "real-sanov-slope.pdf")
    print(f"{n_pts} points in (a); alpha = 0.05 relerr {y.min():.2e} to {y.max():.3f}")


matplotlib.rcdefaults()
sanov_slope_figure(slope_rows)

# %% [markdown]
# The section's two tables (the radius gap's departure from its large-$n$ value at $n = 5000$, and the
# counts of configurations in which the closed-form value lies within 0.05), and its numbers.

# %%
write_table("radius_gap_departure.tex", slope.radius_gap_tabular(slope_rows))
write_table("value_within_bar_counts.tex", slope.value_count_tabular(slope_rows))
slope.record_numbers(*recorder("real-sanov-normalizer-slope"), slope_rows)

# %% [markdown]
# ## Sharp Sanov on real data: the exact relative-entropy set versus DKW
#
# One figure: left, the base-10 logarithm of the volume ratio of the exact set to the DKW band against
# $n$ (the median over the samples of each law, with bars from the smallest to the largest value, and
# crosses for the reverse method-of-types ball); right, coverage of the truth by the exact set (filled,
# with 95% Monte-Carlo intervals) and by the DKW band (open). It is drawn at the width it prints at
# (0.99 of the 6.5-inch text width), with every label at 8 points and the key to the data sources
# below the panels.

# %%
NS = [50, 200, 1000, 5000]
types_data = load("discrete_laws_exact_set_vs_dkw.json")
ALPHA = types_data["alpha"]


def render(configs: list[dict]) -> None:
    colors = {"digits": OKABE_ITO["blue"], "adult_education": OKABE_ITO["orange"],
              "adult_occupation": OKABE_ITO["green"], "adult_workclass": OKABE_ITO["purple"]}
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(0.99 * TEXT_WIDTH_IN, 2.8))  # included at 0.99\linewidth
    groups: dict[str, list[dict]] = {}
    for c in configs:
        key = "digits" if c["config"]["dataset"] == "digits" else c["config"]["label"]
        groups.setdefault(key, []).append(c)
    offsets = {"digits": -0.06, "adult_education": -0.02, "adult_occupation": 0.02, "adult_workclass": 0.06}
    for key, cs in groups.items():
        for c in cs:
            n = c["config"]["n"]
            x = math.log10(n) + offsets[key] + (0.004 * (int(c["config"]["label"][-1]) - 4.5)
                                                 if key == "digits" else 0.0)
            sm = c["summary_over_samples"]["log10_ratios"]["sharp_over_dkw"]
            if sm["median"] is not None:
                ax0.errorbar([x], [sm["median"]], yerr=[[sm["median"] - sm["min"]], [sm["max"] - sm["median"]]],
                             fmt="o", ms=3.5, color=colors[key], lw=0.8, capsize=0)
            rv = c["summary_over_samples"]["log10_ratios"]["reverse_mt_kt_over_dkw"]
            if rv["median"] is not None:
                ax0.plot([x], [rv["median"]], marker="x", ms=4, color=colors[key], ls="none", alpha=0.8)
            cv = c["coverage_at_truth"]["sets"]
            ax1.errorbar([x], [cv["sharp"]["coverage"]], yerr=[1.96 * cv["sharp"]["se"]], fmt="o", ms=3.5,
                         color=colors[key], lw=0.8)
            ax1.plot([x], [cv["dkw"]["coverage"]], marker="s", ms=3.5, color=colors[key], ls="none", mfc="none")
        ax0.plot([], [], "o", color=colors[key], label=key.replace("_", " "))
    ax0.plot([], [], "x", color="grey", label="method-of-types reverse ball")
    ax0.axhline(0.0, color="black", lw=0.8)
    ax0.set_xticks([math.log10(n) for n in NS])
    ax0.set_xticklabels([str(n) for n in NS])
    ax0.set_xlabel("sample size $n$", fontsize=FS)
    ax0.set_ylabel(r"$\log_{10}$ volume ratio to the DKW band", fontsize=FS)
    ax0.grid(alpha=0.3)
    ax1.axhline(1 - ALPHA, color="grey", ls=":", lw=0.8)
    ax1.set_xticks([math.log10(n) for n in NS])
    ax1.set_xticklabels([str(n) for n in NS])
    ax1.set_xlabel("sample size $n$", fontsize=FS)
    ax1.set_ylabel("coverage of the truth", fontsize=FS)
    ax1.grid(alpha=0.3)
    for ax in (ax0, ax1):
        ax.tick_params(labelsize=FS)
    handles, labels = ax0.get_legend_handles_labels()  # the key to both panels, below them
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=FS, frameon=False, handlelength=1.0,
               handletextpad=0.4, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_pdf(fig, "exact_set_vs_dkw_band.pdf")


matplotlib.rcdefaults()  # this figure is drawn in Matplotlib's default style, with every label at FS points
render(types_data["configurations"])

# %% [markdown]
# The section's table (the number of the 13 configurations in which the median volume of each
# method-of-types ball exceeds the DKW band's), and its numbers, among them the median and range of the
# volume ratio over the digit classes together that the figure's caption prints.

# %%
write_table("method_of_types_ball_counts.tex", types_.mt_ball_count_tabular(types_data))
types_.record_numbers(*recorder("sharp-sanov-real-data"), types_data)

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
