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
# # The Kelly ledger and the Gaussian-form fiber on eight real columns
#
# This notebook draws the figures, writes the results tables and records the numbers of the
# paper's sections "The Kelly ledger on eight real columns" and "The Gaussian-CGF fiber against
# hedged capital on real columns". It reads only the stored results in
# `../results/real_bounded_mean_followup/`; it runs no experiment and needs no GPU. It finishes in
# about 30 seconds on a CPU.
#
# The stored results are the per-cell records of one run over eight real columns, each a finite
# population rescaled to [0, 1] and drawn i.i.d. with replacement: the ledger's members and their
# competitors at n in {25, 50, 100, 300, 1000}, the comparison of the fiber with hedged capital at
# every n from 20 to 3e5, and the moment-rung ladder at n in {25, 100}. Beside them sit the
# per-path fixed-sample widths of hedged capital from an 800-path re-run on three columns at large
# n, the columns' properties, the paired comparison with the paper's first real-column section, two
# exact miss probabilities of the fiber, and the certificate's threshold surface at v = 0.
#
# Figures go to `../figures/real_bounded_mean_followup/`, saved without a timestamp, so a rerun
# with the versions pinned in `../requirements.txt` writes the same bytes. Each table goes to
# `../tables/real_bounded_mean_followup/` as its `tabular` alone. Every number the paper prints in
# these sections is written to `../results/numbers_real_bounded_mean_followup.json` at full
# precision, with the words printed just before it (`at`) and the part of the paper that prints it
# (`_in`), so a value counts only where the paper reports it. The numbers are computed by
# `real_bounded_mean_followup_numbers.py`, beside this notebook.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import json
import math
import re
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
TOPIC = "real_bounded_mean_followup"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/<topic>/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_rows_gz(name: str) -> list[dict]:
    """Stored per-cell rows (gzipped JSON lines), in the order the run wrote them."""
    with gzip.open(RES / name, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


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


# %% [markdown]
# ## The stored results

# %%
ROWS = {(r["config"]["group"], r["config"]["law"], int(r["config"]["n"])): r
        for r in load_rows_gz("real_columns_per_cell.jsonl.gz")}
SUMMARY = load("real_columns_summary.json")
with gzip.open(RES / "large_sample_fixed_widths.json.gz", "rt", encoding="utf-8") as fh:
    WIDTHS = {k: np.asarray(v, dtype=float) for k, v in json.load(fh).items()}
EXACT_MISS = load("exact_fiber_miss.json")
SURFACE = load("certificate_surface_v0.json")
print(len(ROWS), "per-cell records;", len(WIDTHS), "stored width arrays")

FS = 8
COLUMNS = (  # key, label, colour, marker
    ("ca_houseage", "dwelling age", "#0072B2", "o"),
    ("ca_medinc", "median income", "#E69F00", "s"),
    ("ca_population", "block population", "#D55E00", "^"),
    ("ca_aveoccup", "average occupancy", "#CC79A7", "v"),
    ("diabetes_target", "diabetes target", "#009E73", "D"),
    ("covtype_pool1", "high elevation (binary)", "#7F7F7F", "P"),
    ("wine_malic_acid", "malic acid", "#56B4E9", "X"),
    ("bc_mean_area", "mean nucleus area", "#F0E442", "*"),
)
LARGE = ("ca_houseage", "ca_medinc", "ca_population", "ca_aveoccup", "covtype_pool1")


def _fixed_power(rows: dict) -> dict[str, list[float]]:
    # mean stored per-path width over the stored fiber width, per column, at n = 1e3, 1e4, 1e5, 3e5
    nb = (1000, 10_000, 100_000, 300_000)
    out: dict[str, list[float]] = {}
    for key in sorted({k.rsplit("_", 1)[0] for k in WIDTHS}):
        fiber = [rows[("cmp", key, n)]["measurements"]["large_samples"]["fiber_width"] for n in nb]
        out[key] = [float(np.mean(WIDTHS[f"{key}_{n}"])) / fw for n, fw in zip(nb, fiber, strict=True)]
    return out


def _wilson(p: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def _style(col: str, mk: str, hollow: bool = False) -> dict:
    s = dict(color=col, marker=mk, ms=4.2, mec="0.15", mew=0.5, lw=0.9)
    if hollow:
        s.update(mfc="white", ls=":")
    return s


def _finish(fig, axes, out: str, keys=None) -> None:
    cols = [c for c in COLUMNS if keys is None or c[0] in keys]
    handles = [Line2D([], [], **_style(col, mk)) for _, _, col, mk in cols]
    labels = [lab for _, lab, _, _ in cols]
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=FS, frameon=False,
               handlelength=1.6, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    for ax in axes:
        ax.tick_params(labelsize=FS)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save_pdf(fig, out)


# %% [markdown]
# ## The Kelly ledger: widths at the running maximum and at the final sample
#
# (a) Width of hedged capital's confidence sequence over the Jeffreys mixture's, read at its running
# maximum, against n v0, through n in {25, 50, 100, 300}. (b) Width of hedged capital's fixed-sample
# interval over the mixture's at the final sample, at the Markov threshold (filled) and at the
# threshold calibrated under the column's tilted law (open), n <= 100. (c) Width of the
# flattened-leader plug-in over the mixture's, both at the running maximum.

# %%
def ledger_widths(rows: dict) -> None:
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(6.5, 2.75))
    for key, _, col, mk in COLUMNS:
        nv, ra, rc = [], [], []
        for n in (25, 50, 100, 300):
            r = rows[("led", key, n)]
            e = r["measurements"]["ledger_vs_competitors"]["ratios"]
            nv.append(n * r["config"]["v0"])
            ra.append(e["hc_anytime_over_up_sup_interp"]["ratio"])
            rc.append(e["flat_over_up_sup_interp"]["ratio"])
        ax_a.plot(nv, ra, **_style(col, mk))
        ax_c.plot(nv, rc, **_style(col, mk))
        print(f"ledger(a) {key}: n*v0 {['%.4g' % x for x in nv]} hedgedCS/mixture {['%.4f' % x for x in ra]}")
        print(f"ledger(c) {key}: plug-in/mixture {['%.4f' % x for x in rc]}")
        nb, mk_, ca = [], [], []
        for n in (25, 50, 100):
            r = rows[("led", key, n)]
            h = r["measurements"]["threshold_and_rate"]["levers"]["exact_refined"]["hedged_over"]
            nb.append(n * r["config"]["v0"])
            mk_.append(h["up|markov"]["ratio"])
            ca.append(h["up|calibrated"]["ratio"])
        ax_b.plot(nb, mk_, **_style(col, mk))
        ax_b.plot(nb, ca, **_style(col, mk, hollow=True))
        print(f"ledger(b) {key}: hedged/mixture Markov {['%.4f' % x for x in mk_]} calibrated {['%.4f' % x for x in ca]}")
    for ax in (ax_a, ax_b, ax_c):
        ax.set_xscale("log")
        ax.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)
        ax.set_xlabel(r"$n\,v_0$", fontsize=FS)
    ax_a.set_ylabel("hedged sequence / mixture", fontsize=FS)
    ax_a.set_title(r"(a) running maximum", fontsize=FS + 0.5, loc="left")
    ax_b.set_ylabel("hedged interval / mixture", fontsize=FS)
    ax_b.set_title(r"(b) final sample, $n \leq 100$", fontsize=FS + 0.5, loc="left")
    ax_b.set_yscale("log")
    ax_b.set_yticks([0.75, 1.0, 1.5, 2.0, 3.0])
    ax_b.set_yticklabels(["0.75", "1", "1.5", "2", "3"])
    ax_b.minorticks_off()
    ax_c.set_ylabel("plug-in / mixture", fontsize=FS)
    ax_c.set_title("(c) running maximum", fontsize=FS + 0.5, loc="left")
    leg_b = [Line2D([], [], **_style("black", "o")), Line2D([], [], **_style("black", "o", hollow=True))]
    ax_b.legend(leg_b, ["Markov", "calibrated"], fontsize=FS - 0.5, frameon=False, loc="center left",
                bbox_to_anchor=(0.0, 0.56), handlelength=1.4, borderaxespad=0.2)
    _finish(fig, (ax_a, ax_b, ax_c), "real_ledger_widths.pdf")


ledger_widths(ROWS)


# %% [markdown]
# ## The comparators at three levels
#
# The mixture's width at its running maximum over hedged capital's fixed-sample width at n = 100
# (open) and n = 1000 (filled), against n v0, one panel per level alpha in {0.05, 0.01, 0.001}.

# %%
def ledger_anchor(rows: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.65), sharey=True)
    for ax, a in zip(axes, ("0.05", "0.01", "0.001"), strict=True):
        for key, _, col, mk in COLUMNS:
            nv, rr = [], []
            for n in (100, 1000):
                r = rows[("led", key, n)]
                q = r["measurements"]["three_levels"]["by_alpha"][a]["ratios"]["ledger_over_hc_fixed_interp"]
                nv.append(n * r["config"]["v0"])
                rr.append(q["ratio"])
            ax.plot(nv, rr, **_style(col, mk))
            ax.plot(nv[:1], rr[:1], ls="none", marker=mk, ms=4.2, mfc="white", mec="0.15", mew=0.5)
            print(f"anchor a={a} {key}: n*v0 {['%.4g' % x for x in nv]} mixture/hedged {['%.4f' % x for x in rr]}")
        ax.set_xscale("log")
        ax.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)
        ax.set_xlabel(r"$n\,v_0$", fontsize=FS)
        ax.set_title(rf"$\alpha = {a}$", fontsize=FS + 0.5, loc="left")
    axes[0].set_ylabel("mixture / hedged interval", fontsize=FS)
    leg = [Line2D([], [], ls="none", marker="o", ms=4.2, mfc="white", mec="0.15", mew=0.5),
           Line2D([], [], ls="none", marker="o", ms=4.2, color="black", mec="0.15", mew=0.5)]
    axes[0].legend(leg, [r"$n = 100$", r"$n = 1000$"], fontsize=FS - 0.5, frameon=False, loc="upper left",
                   handlelength=1.0, borderaxespad=0.2)
    _finish(fig, axes, "real_ledger_anchor.pdf")


ledger_anchor(ROWS)

# %% [markdown]
# ## The certificate
#
# For each column read at n = 100: its variance v0, its mean certified variance as a share of v0,
# the share of paths whose certified variance is below the surface's smallest positive variance,
# the coverage of the certified-class member and of the unconditional rule, and the unconditional
# rule's width over the certified-class member's.

# %%
LABEL = {
    "ca_houseage": "Dwelling age",
    "ca_medinc": "Median income",
    "ca_population": "Block population",
    "ca_aveoccup": "Average occupancy",
    "diabetes_target": "Diabetes target",
    "covtype_pool1": "High elevation (binary)",
    "wine_malic_acid": "Malic acid",
    "bc_mean_area": "Mean nucleus area",
}
v_small = SURFACE["v_grid"][0]  # the surface's smallest positive variance
lines = [
    "\\begin{tabular}{lrrrrrr}",
    "\\toprule",
    " & & certified & paths with & \\multicolumn{2}{c}{coverage} & unconditional \\\\",
    "\\cmidrule(lr){5-6}",
    f"Column & $v_0$ & share of $v_0$ & certified $v < {v_small:.2f}$ & certified class & unconditional"
    " & over certified \\\\",
    "\\midrule",
]
for key, *_ in COLUMNS:
    c = ROWS[("led", key, 100)]["measurements"]["certificate"]
    if not c["in_domain"]:
        continue
    mem = c["members"]
    lines.append(
        f"{LABEL[key]} & ${c['v0']:.3f}$ & ${c['certified_over_v0_mean']:.2f}$ & ${c['no_floor_frac']:.3f}$"
        f" & ${mem['certified_class']['coverage']['mean']:.4f}$ & ${mem['unconditional']['coverage']['mean']:.4f}$"
        f" & ${c['uncond_over_cert_interp']['ratio']:.3f}$ \\\\"
    )
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("real_ledger_certificate.tex", "\n".join(lines))

# %% [markdown]
# ## The skewness rung
#
# Width of the mean-and-variance rung over the skewness rung, and of the randomized
# Gaussian-efficient interval over the skewness rung, under the randomized inversion, at n = 25 and
# n = 100.

# %%
lines = [
    "\\begin{tabular}{lrrrr}",
    "\\toprule",
    " & \\multicolumn{2}{c}{second rung / third rung} & \\multicolumn{2}{c}{Gaussian-efficient / third rung} \\\\",
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
    "Column & $n = 25$ & $n = 100$ & $n = 25$ & $n = 100$ \\\\",
    "\\midrule",
]
for key, *_ in COLUMNS:
    r25 = ROWS[("lad", key, 25)]["measurements"]["ratios"]
    r100 = ROWS[("lad", key, 100)]["measurements"]["ratios"]
    lines.append(
        f"{LABEL[key]} & ${r25['r2_over_r3_rand_interp']['ratio']:.4f}$ & ${r100['r2_over_r3_rand_interp']['ratio']:.4f}$"
        f" & ${r25['ge_over_r3_rand_interp']['ratio']:.4f}$ & ${r100['ge_over_r3_rand_interp']['ratio']:.4f}$ \\\\"
    )
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("real_moment_rungs.tex", "\n".join(lines))


# %% [markdown]
# ## The Gaussian-form fiber against hedged capital
#
# (a) Hedged capital's fixed-sample width over the fiber's at the column's standard deviation,
# alpha = 0.05, against n v0, at every sample size from 20 to 3e5. (b) Hedged capital's confidence
# sequence (filled) and fixed-sample interval (open), each over the fiber's width, against n, on the
# five columns with N >= 20,640; on dwelling age, median income and the binary column the
# fixed-sample width is the mean over 800 paths per size (600 at n = 3e5) of the stored per-path
# widths. (c) The fiber's probability of missing the mean over alpha, against alpha, at n = 200,
# with Wilson 95% intervals; average occupancy also at n = 50.

# %%
def fiber_hedged(rows: dict) -> None:
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(6.5, 2.85))
    power = _fixed_power(rows)
    for key, _, col, mk in COLUMNS:
        ns = sorted(n for (g, k, n) in rows if g == "cmp" and k == key)
        nv, ra = [], []
        for n in ns:
            r = rows[("cmp", key, n)]
            nv.append(n * r["config"]["v0"])
            ra.append(r["measurements"]["by_alpha"]["0.05"]["width_over_fiber"]["hedged"]["ratio"])
        ax_a.plot(nv, ra, **_style(col, mk))
        print(f"fiber(a) {key}: n {ns} n*v0 {['%.4g' % x for x in nv]} hedged/fiber {['%.4f' % x for x in ra]}")
        if key in LARGE:
            nb = (1000, 10_000, 100_000, 300_000)
            cs = [rows[("cmp", key, n)]["measurements"]["large_samples"]["anytime"]["width_over_fiber"]["ratio"]
                  for n in nb]
            fx = [rows[("cmp", key, n)]["measurements"]["large_samples"]["hedged"]["width_over_fiber"]["ratio"]
                  for n in nb]
            if key in power:
                fx = power[key]
            ax_b.plot(nb, cs, **_style(col, mk))
            ax_b.plot(nb, fx, **_style(col, mk, hollow=True))
            print(f"fiber(b) {key}: CS/fiber {['%.4f' % x for x in cs]} fixed/fiber {['%.4f' % x for x in fx]}")
    alphas = (0.001, 0.01, 0.025, 0.05, 0.1, 0.2)
    for key, _, col, mk in COLUMNS:
        for n, hollow in ((200, False), (50, True)):
            if n == 50 and key != "ca_aveoccup":
                continue
            y, lo, hi = [], [], []
            for a in alphas:
                cov = rows[("cmp", key, n)]["measurements"]["by_alpha"][f"{a:g}"]["members"]["fiber"]["coverage"]
                wl, wh = _wilson(cov["mean"], cov["paths"])
                miss = (1 - cov["mean"]) / a
                y.append(miss)
                lo.append(max(0.0, miss - (1 - wh) / a))
                hi.append(max(0.0, (1 - wl) / a - miss))
            ax_c.errorbar(alphas, y, yerr=[lo, hi], capsize=1.5, elinewidth=0.7, **_style(col, mk, hollow=hollow))
            print(f"fiber(c) {key} n={n}: miss/alpha {['%.3f' % x for x in y]}")
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_yticks([1, 2, 5, 10, 20])
    ax_a.set_yticklabels(["1", "2", "5", "10", "20"])
    ax_a.minorticks_off()
    ax_a.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)
    ax_a.set_xlabel(r"$n\,v_0$", fontsize=FS)
    ax_a.set_ylabel("hedged interval / fiber", fontsize=FS)
    ax_a.set_title(r"(a) $\alpha = 0.05$", fontsize=FS + 0.5, loc="left")
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_yticks([1, 2, 4, 6])
    ax_b.set_yticklabels(["1", "2", "4", "6"])
    ax_b.minorticks_off()
    ax_b.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)
    ax_b.set_xlabel(r"$n$", fontsize=FS)
    ax_b.set_ylabel("width / fiber", fontsize=FS)
    ax_b.set_title(r"(b) large $n$, $\alpha = 0.05$", fontsize=FS + 0.5, loc="left")
    leg_b = [Line2D([], [], **_style("black", "o")), Line2D([], [], **_style("black", "o", hollow=True))]
    ax_b.legend(leg_b, ["sequence", "fixed sample"], fontsize=FS - 0.5, frameon=False, loc="upper right",
                handlelength=1.4, borderaxespad=0.2)
    ax_c.set_xscale("log")
    ax_c.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)
    ax_c.set_xlabel(r"$\alpha$", fontsize=FS)
    ax_c.set_ylabel(r"miss probability / $\alpha$", fontsize=FS)
    ax_c.set_title(r"(c) fiber, $n = 200$", fontsize=FS + 0.5, loc="left")
    leg_c = [Line2D([], [], **_style("#CC79A7", "v", hollow=True))]
    ax_c.legend(leg_c, [r"$n = 50$"], fontsize=FS - 0.5, frameon=False, loc="upper right",
                handlelength=1.4, borderaxespad=0.2)
    _finish(fig, (ax_a, ax_b, ax_c), "real_fiber_hedged.pdf")


fiber_hedged(ROWS)

# %% [markdown]
# ## The numbers
#
# Every number the two sections print, from the stored results above. Where a sentence states a
# bound ("exceeds", "at least", "within", "below"), the record holds the bound the sentence prints
# beside the measured extremum (see the helper's docstring).

# %%
import real_bounded_mean_followup_numbers as numbers_helper  # noqa: E402

STEM = "real-bounded-mean-followup"
DATA = {
    "rows": ROWS,
    "columns": SUMMARY["columns"],
    "paired": SUMMARY["paired_with_first_section"],
    "widths": WIDTHS,
    "exact_miss": EXACT_MISS,
    "surface": SURFACE,
}
numbers_helper.record_numbers(lambda key, value, at: put(STEM, key, value, at),
                              lambda key, values, at: put_group(STEM, key, values, at), DATA)
# The summary paragraph of the general-observations section reprints the lower edge of the region where the
# plug-in is narrower: an inner `in` names both places (it replaces the group's `_in` for this record).
NUMBERS[STEM]["plugin_narrower_region_lower_edge"]["in"] = [STEM, "bounded-mean-general-observations"]
# "On a sample that misses the column's few extreme rows the sample standard deviation is near": the standard
# deviation, in units of the column's, of the average-occupancy rows at or below 5 sd (the rows such a sample
# draws from), read from the stored text that reports them.
FAR_ROWS = (ROOT / "results" / "real_parent_followup" / "average_occupancy_far_rows.txt").read_text(encoding="utf-8")
near_rows = re.search(r"rows at or below 5 sd: mean ([-0-9.]+), sd ([0-9.]+)", FAR_ROWS)
put(STEM, "near_rows_sd_over_column_sd", float(near_rows.group(2)), "the sample standard deviation is near")

(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
