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
# # Bounded-mean intervals on real columns, and the two heavy-tailed real substrates
#
# This notebook draws the figures, writes the results tables and records the numbers of the
# paper's sections "The bounded-mean members on eight real columns", "A heavy-tailed real
# substrate: range- and variance-based intervals against the calibrated threshold" and "The real
# substrate of the comparison figure". It also draws the comparison figure of the main text:
# coverage against width on four substrates, and the volume ratio against dimension. It reads only
# the stored results in `../results/real_bounded_mean/`; it runs no experiment and needs no GPU.
# It finishes in a few seconds on a CPU.
#
# Figures go to `../figures/real_bounded_mean/`, saved without a timestamp, so a rerun with the
# versions pinned in `../requirements.txt` writes the same bytes. Each table goes to
# `../tables/real_bounded_mean/` as its `tabular` alone. Every number the paper prints in these
# sections is written to `../results/numbers_real_bounded_mean.json` at full precision, with the
# words printed just before it (`at`) and the part of the paper that prints it (`_in`), so a value
# counts only where the paper reports it.
#
# The stored inputs:
#
# - `eight_columns_per_configuration.jsonl`: one row per configuration (eight real columns, four
#   sample sizes). Each column is a finite population rescaled to [0, 1] and sampled with
#   replacement. A row holds the widths and coverages of the Gaussian-efficient interval and of the
#   mixture-statistic members (`twopt_reg_int` is the surrogate-threshold member at the regularized
#   variance, `twopt_plugin_int` at the raw sample variance, `twopt_oracle_int` at the true
#   variance, `oracle_const` at the column's own quantile, `floor` at the two-point bound, `markov`
#   at the Markov threshold, `cond` at the certificate-conditioned threshold), their ratios, the
#   extremal two-point bet (at n <= 100), the symmetrized certified threshold against hedged
#   capital (at n <= 100), the quantiles in nats and per-configuration diagnostics.
# - `eight_columns_populations.json`: each column's size, mean, variance, skewness and number of
#   distinct values, and the run's level and path counts.
# - `household_occupancy_comparison.json` and `block_population_comparison.json`: the calibrated
#   threshold, the Markov threshold and the range- and variance-based intervals on the two
#   heavy-tailed California-housing columns, at n = 40, 100, 400 and 1000, with the controls on the
#   cumulant generating function.
# - `comparison_panels.json`: the comparison figure's three synthetic substrates, the two members
#   measured on the real substrate's first evaluation draw, and the dimension panel.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
from main_figures_style import METHOD_COLOR, METHOD_LABEL  # noqa: E402

TOPIC = "real_bounded_mean"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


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
    """The largest d-decimal number at or below x: how the paper prints a lower bound ("at least")."""
    return math.floor(x * 10**d) / 10**d


def ceil_to(x: float, d: int) -> float:
    """The smallest d-decimal number at or above x: how the paper prints an upper bound ("at most")."""
    return math.ceil(x * 10**d) / 10**d


# %% [markdown]
# ## The bounded-mean members on eight real columns
#
# The three figures of this section, drawn from the per-configuration rows. Nothing is recomputed
# except ratios of the stored mean widths, the Wilson interval of a stored coverage, and the
# reciprocal of a stored 95% band. Each figure is drawn at the width it prints at (6.5 in), so its
# 8-point labels print at 8 points. Okabe-Ito colours, with a mid grey for the eighth column.

# %%
FS = 8
NS = (25, 100, 300, 1000)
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
ROWS = {(r["config"]["law"], r["config"]["n"]): r for r in load_rows("eight_columns_per_configuration.jsonl")}
assert len(ROWS) == 32 and all(r["exit_status"] == "ok" for r in ROWS.values())


def _wilson_upper(p: float, n: int, z: float = 1.959963984540054) -> float:
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid + half


def _style(col: str, mk: str, hollow: bool = False) -> dict:
    s = dict(color=col, marker=mk, ms=4.6, mec="0.15", mew=0.5, lw=0.9)
    if hollow:
        s.update(mfc="white", ls=":")
    return s


def _finish(fig, axes, out: str) -> None:
    handles = [Line2D([], [], **_style(col, mk)) for _, _, col, mk in COLUMNS]
    labels = [lab for _, lab, _, _ in COLUMNS]
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=FS, frameon=False,
               handlelength=1.6, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    for ax in axes:
        ax.tick_params(labelsize=FS)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save_pdf(fig, out)


def widths(rows: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.5, 3.05))
    for key, _, col, mk in COLUMNS:
        nv, ra = [], []
        for n in NS:
            r = rows[(key, n)]
            m = r["measurements"]
            nv.append(n * r["config"]["v0"])
            ra.append(m["gaussian_efficient"]["rand"]["width"]["mean"]
                      / m["members"]["twopt_reg_int"]["width_interp"]["mean"])
            cov = m["members"]["twopt_reg_int"]["coverage"]
            if _wilson_upper(cov["mean"], cov["paths"]) < 0.95:
                ax_a.plot([nv[-1]], [ra[-1]], "o", ms=10.5, mfc="none", mec="black", mew=1.0, zorder=5)
                print(f"widths(a) ring: {key}:{n} n*v0 {nv[-1]:.4g} GE/member {ra[-1]:.4f}")
        ax_a.plot(nv, ra, **_style(col, mk))
        print(f"widths(a) {key}: n*v0 {['%.4g' % x for x in nv]} GE/member {['%.4f' % x for x in ra]}")
        nv_b, rb, lo, hi = [], [], [], []
        for n in (25, 100):
            r = rows[(key, n)]
            q = r["measurements"]["ratios"]["ge_grid_over_extremal_rand_interp"]
            nv_b.append(n * r["config"]["v0"])
            rb.append(q["ratio"])
            lo.append(q["ratio"] - q["band95"][0])
            hi.append(q["band95"][1] - q["ratio"])
        ax_b.errorbar(nv_b, rb, yerr=[lo, hi], capsize=1.5, elinewidth=0.7, **_style(col, mk))
        print(f"widths(b) {key}: n*v0 {['%.4g' % x for x in nv_b]} GE/extremal {['%.4f' % x for x in rb]}")
    for ax in (ax_a, ax_b):
        ax.set_xscale("log")
        ax.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)
        ax.set_xlabel(r"$n\,v_0$", fontsize=FS)
    ax_a.set_ylabel("Gaussian-efficient width / member width", fontsize=FS)
    ax_a.set_title("(a) surrogate-threshold member", fontsize=FS + 0.5, loc="left")
    ax_b.set_ylabel("Gaussian-efficient width / bet width", fontsize=FS)
    ax_b.set_title(r"(b) extremal two-point bet, $n \leq 100$", fontsize=FS + 0.5, loc="left")
    ring = Line2D([], [], ls="none", marker="o", ms=8, mfc="none", mec="black", mew=1.0)
    ax_a.legend([ring], ["Wilson interval below 0.95"], fontsize=FS, frameon=False, loc="upper right",
                handlelength=1.0, borderaxespad=0.2)
    _finish(fig, (ax_a, ax_b), "real_bounded_mean_widths.pdf")


def certify(rows: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.5, 3.05))
    for key, _, col, mk in COLUMNS:
        nv, rf, rm, cf, cc = [], [], [], [], []
        for n in NS:
            r = rows[(key, n)]
            m = r["measurements"]
            w_ge = m["gaussian_efficient"]["rand"]["width"]["mean"]
            w_mem = m["members"]["twopt_reg_int"]["width_interp"]["mean"]
            nv.append(n * r["config"]["v0"])
            rf.append(m["members"]["floor"]["width_interp"]["mean"] / w_ge)
            rm.append(m["members"]["markov"]["width_interp"]["mean"] / w_ge)
            cf.append(m["members"]["floor"]["width_interp"]["mean"] / w_mem)
            cc.append(m["members"]["cond"]["width_interp"]["mean"] / w_mem)
        ax_a.plot(nv, rf, **_style(col, mk))
        ax_a.plot(nv, rm, **_style(col, mk, hollow=True))
        ax_b.plot([n / 1.07 for n in NS], cf, **_style(col, mk))
        ax_b.plot([n * 1.07 for n in NS], cc, **_style(col, mk, hollow=True))
        print(f"certify {key}: bound/GE {['%.4f' % x for x in rf]} Markov/GE {['%.4f' % x for x in rm]}"
              f" bound/member {['%.4f' % x for x in cf]} conditioned/member {['%.4f' % x for x in cc]}")
    for ax in (ax_a, ax_b):
        ax.set_xscale("log")
        ax.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)
    ax_a.set_xlabel(r"$n\,v_0$", fontsize=FS)
    ax_a.set_ylabel("width / Gaussian-efficient width", fontsize=FS)
    ax_a.set_title("(a) members with the guarantee", fontsize=FS + 0.5, loc="left")
    ax_a.set_ylim(0.95, 2.22)
    ax_b.set_xlabel(r"sample size $n$", fontsize=FS)
    ax_b.set_xticks(NS)
    ax_b.set_xticklabels([str(n) for n in NS])
    ax_b.minorticks_off()
    ax_b.set_ylabel("width / surrogate member's width", fontsize=FS)
    ax_b.set_title("(b) certifying the surrogate", fontsize=FS + 0.5, loc="left")
    ax_b.set_ylim(0.95, 3.1)
    filled = Line2D([], [], **_style("0.3", "o"))
    hollow = Line2D([], [], **_style("0.3", "o", hollow=True))
    ax_a.legend([filled, hollow], ["two-point bound", "Markov threshold"], fontsize=FS, frameon=False,
                loc="upper right", handlelength=1.6, borderaxespad=0.2)
    ax_b.legend([filled, hollow], ["two-point bound", "certificate-conditioned"], fontsize=FS, frameon=False,
                loc="upper left", handlelength=1.6, borderaxespad=0.2)
    _finish(fig, (ax_a, ax_b), "real_bounded_mean_certify.pdf")


def payoff(rows: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.5, 3.05))
    for key, _, col, mk in COLUMNS:
        v0 = rows[(key, 25)]["config"]["v0"]
        for n, hollow in ((25, False), (100, True)):
            s = rows[(key, n)]["measurements"]["certified"]["symmetrized"]
            if s["in_domain"]:
                ax_a.plot([v0], [s["hedged_over_certified_interp"]["ratio"]], **_style(col, mk, hollow=hollow))
                print(f"payoff(a) {key}:{n} v0 {v0:.4g} hedged/certified {s['hedged_over_certified_interp']['ratio']:.4f}")
        q = [rows[(key, n)]["measurements"]["nats"]["q_true"] for n in NS]
        f = [rows[(key, n)]["measurements"]["nats"]["floor_at_m0"] for n in NS]
        ax_b.plot(NS, q, **_style(col, mk))
        ax_b.plot(NS, f, **{**_style(col, mk, hollow=True), "ls": "--"})
        print(f"payoff(b) {key}: own quantile {['%.3f' % x for x in q]} two-point bound {['%.3f' % x for x in f]}")
    for n, ls in ((25, "-"), (100, ":")):
        pts = sorted((rows[(k, n)]["config"]["v0"], rows[(k, n)]["measurements"]["certified"]["symmetrized"])
                     for k, *_ in COLUMNS)
        pts = [(v, s["hedged_over_certified_interp"]["ratio"]) for v, s in pts if s["in_domain"]]
        ax_a.plot([p[0] for p in pts], [p[1] for p in pts], color="0.82", lw=0.7, ls=ls, zorder=0)
    ax_a.set_xscale("log")
    ax_a.set_xticks([0.02, 0.05, 0.1, 0.15])
    ax_a.set_xticklabels(["0.02", "0.05", "0.1", "0.15"])
    ax_a.minorticks_off()
    ax_a.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)
    ax_a.set_xlabel(r"column variance $v_0$", fontsize=FS)
    ax_a.set_ylabel("hedged-capital width / certified width", fontsize=FS)
    ax_a.set_title("(a) certified threshold, symmetrized", fontsize=FS + 0.5, loc="left")
    ax_b.set_xscale("log")
    ax_b.set_xticks(NS)
    ax_b.set_xticklabels([str(n) for n in NS])
    ax_b.minorticks_off()
    ax_b.set_xlabel(r"sample size $n$", fontsize=FS)
    ax_b.set_ylabel(r"$0.95$-quantile at the column mean (nats)", fontsize=FS)
    ax_b.set_title("(b) quantiles at the column mean", fontsize=FS + 0.5, loc="left")
    ax_b.set_ylim(-2.0, 2.6)
    f25 = Line2D([], [], **_style("0.3", "o"))
    f100 = Line2D([], [], **_style("0.3", "o", hollow=True))
    ax_a.legend([f25, f100], [r"$n = 25$", r"$n = 100$"], fontsize=FS, frameon=False, loc="upper right",
                handlelength=1.6, borderaxespad=0.2)
    own = Line2D([], [], **_style("0.3", "o"))
    bound = Line2D([], [], **{**_style("0.3", "o", hollow=True), "ls": "--"})
    ax_b.legend([own, bound], ["column's own quantile", "two-point bound"], fontsize=FS, frameon=False,
                loc="upper right", bbox_to_anchor=(1.0, 0.76), handlelength=1.6, borderaxespad=0.2)
    _finish(fig, (ax_a, ax_b), "real_bounded_mean_payoff.pdf")


widths(ROWS)
certify(ROWS)
payoff(ROWS)

# %% [markdown]
# ### The two tables
#
# The populations table gives each column's size, mean, variance, skewness, number of distinct
# values, and the distance of its largest value (1 after rescaling) above the mean in standard
# deviations. The second table gives, on the two heavy-tailed columns, the coverage of the
# surrogate-threshold member at the regularized, the raw and the true variance, of the member read
# at the column's own quantile and of the randomized Gaussian-efficient interval; the member's
# coverage split by whether a sample contains a value above the column's 99.9th percentile; and
# the surrogate quantile at the true variance minus the column's own, in nats.

# %%
NAMES = {"ca_houseage": "Dwelling age", "ca_medinc": "Median income", "ca_population": "Block population",
         "ca_aveoccup": "Average occupancy", "diabetes_target": "Diabetes target",
         "covtype_pool1": "High elevation (binary)", "wine_malic_acid": "Malic acid",
         "bc_mean_area": "Mean nucleus area"}
POPS = load("eight_columns_populations.json")


def _thousands(k: int) -> str:
    return f"${k:,}$".replace(",", "{,}")


def _variance_cell(x: float) -> str:
    if x < 1e-3:
        e = math.floor(math.log10(x))
        return f"${x / 10 ** e:.2f}\\times10^{{{e}}}$"
    return f"${x:.4f}$" if x < 0.01 else f"${x:.3f}$"


body = []
for key, *_ in COLUMNS:
    c = POPS["columns"][key]
    assert c["m0"] == ROWS[(key, 25)]["config"]["m0"] and c["v0"] == ROWS[(key, 25)]["config"]["v0"]
    up = (1 - c["m0"]) / math.sqrt(c["v0"])
    sk = c["skewness"]
    cells = [NAMES[key], _thousands(c["N"]), f"${c['m0']:.4f}$", _variance_cell(c["v0"]),
             f"${sk:.1f}$" if abs(sk) >= 10 else f"${sk:.2f}$", _thousands(c["distinct_values"]),
             f"${up:.1f}$" if up >= 10 else f"${up:.2f}$"]
    body.append(" & ".join(cells) + " \\\\")
write_table("real_bounded_mean_columns.tex", "\n".join(
    ["\\begin{tabular}{lrrrrrr}", "\\toprule",
     "Column & $N$ & $m_0$ & $v_0$ & skewness & distinct values & largest value \\\\",
     "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]))


def _f3(v: float) -> str:
    return f"${v:.3f}$"


body = []
for key in ("ca_population", "ca_aveoccup"):
    for n in NS:
        x = ROWS[(key, n)]["measurements"]
        mem, d = x["members"], x["diagnostics"]
        cells = [NAMES[key] if n == 25 else "", f"${n}$",
                 _f3(mem["twopt_reg_int"]["coverage"]["mean"]), _f3(mem["twopt_plugin_int"]["coverage"]["mean"]),
                 _f3(mem["twopt_oracle_int"]["coverage"]["mean"]), _f3(mem["oracle_const"]["coverage"]["mean"]),
                 _f3(x["gaussian_efficient"]["rand"]["coverage"]["mean"]),
                 _f3(d["reg_coverage_with_rare"]), _f3(d["reg_coverage_without_rare"]),
                 f"${x['nats']['sur_minus_true']:+.2f}$"]
        body.append(" & ".join(cells) + " \\\\")
write_table("real_bounded_mean_heavy_tailed_coverage.tex", "\n".join(
    ["\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
     " & & \\multicolumn{3}{c}{surrogate member} & column's & Gaussian- & "
     "\\multicolumn{2}{c}{member, sample with} & \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){8-9}",
     "Column & $n$ & regularized & raw & true $v_0$ & quantile & efficient & a rare value & none & gap \\\\",
     "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]))

# %% [markdown]
# ### The numbers of the section
#
# Each printed number is computed here from the rows. A few sentences state a bound ("at least",
# "at most", "within"); there the paper prints the measured value rounded in the bound's direction,
# and the record holds both the measured value and that rounded bound. The level, the nominal
# coverage, the quantile level and the certificate's level are the run's settings; the range of
# means of the certified grids and the rare-value percentile are settings of the run that the
# stored rows do not carry, and are written here as literals.

# %%
S = "real-bounded-mean"
LAWS = [k for k, *_ in COLUMNS]
HEAVY = ("ca_population", "ca_aveoccup")
SIX = [a for a in LAWS if a not in HEAVY]
K = [(a, n) for n in NS for a in LAWS]


def meas(k):
    return ROWS[k]["measurements"]


def width(k, arm):
    return meas(k)["members"][arm]["width_interp"]["mean"]


def width_hull(k, arm):
    return meas(k)["members"][arm]["width_hull"]["mean"]


def ge_width(k):
    return meas(k)["gaussian_efficient"]["rand"]["width"]["mean"]


def v0_of(k):
    return ROWS[k]["config"]["v0"]


def coverage(k, arm="twopt_reg_int"):
    return meas(k)["members"][arm]["coverage"]


ALPHA = ROWS[K[0]]["config"]["alpha"]
assert all(ROWS[k]["config"]["alpha"] == ALPHA for k in K)
ratio = {k: ge_width(k) / width(k, "twopt_reg_int") for k in K}
small = [k for k in K if k[1] * v0_of(k) < 3]
large = [k for k in K if k[1] * v0_of(k) > 3]
under = [k for k in K if _wilson_upper(coverage(k)["mean"], coverage(k)["paths"]) < 1 - ALPHA]
assert len(small) == 15 and len(large) == 17 and len(under) == 5

# Substrate.
put(S, "largest_sample_to_population_ratio", max(k[1] / ROWS[k]["config"]["N"] for k in K),
    at="the ratio $n/N$ reaches")
put(S, "level", ALPHA, at="at $\\alpha =")
hull_gap = [1 - width_hull(k, "twopt_reg_int") / width(k, "twopt_reg_int") for k in large]
put_group(S, "unrefined_hull_understatement_percent", {"low": 100 * min(hull_gap), "high": 100 * max(hull_gap)},
          at="would understate the surrogate member's width by")
put(S, "lattice_member_coverage_max_abs_z",
    max(abs(meas(("covtype_pool1", n))["controls"]["lattice_coverage_z"]) for n in NS),
    at="its monte carlo coverage lies within")

# The surrogate threshold against the Gaussian-efficient interval, and the widths figure.
put_group(S, "member_width_factor_small_nv", {"low": min(ratio[k] for k in small), "high": max(ratio[k] for k in small)},
          at="by width factors of")
put(S, "member_gap_large_nv_max_percent", 100 * max(abs(ratio[k] - 1) for k in large),
    at="where $n v_0 > 3$ the two agree to within")
put(S, "interval_level", 0.95, at=["has its wilson", "and $n = 100$, with"])  # the 95% Wilson interval and bands
put(S, "nominal_coverage", 1 - ALPHA, at=["interval wholly below", "nominal coverage is"])

# Coverage on the heavy-tailed columns, and the caption of the second table.
put_group(S, "member_coverage_six_columns", {"low": min(coverage(k)["mean"] for k in K if k[0] in SIX),
                                             "high": max(coverage(k)["mean"] for k in K if k[0] in SIX)},
          at="average occupancy the member covers between")
put(S, "member_coverage_minimum", min(coverage(k)["mean"] for k in under), at="eight configurations, down to")
put(S, "quantile_level", 1 - ALPHA,
    at=["the member read at the column's own", "over the same range the column's own", "(b) each column's own"])
oracle_heavy = [coverage(k, "oracle_const")["mean"] for k in K if k[0] in HEAVY]
put_group(S, "column_quantile_coverage_heavy", {"low": min(oracle_heavy), "high": max(oracle_heavy)},
          at="of the statistic covers between")
put(S, "rare_value_percentile", 99.9, at="a value above the column's")  # the run's rare-value quantile, 0.999


# The Monte Carlo standard errors of the second table's coverages, for its caption: the stored standard
# error of each coverage over a configuration's paths, and sqrt(p(1 - p) / m) for each of the two split
# coverages p over the m paths in its part (the stored share of paths with a rare value, times the count).
def _table_coverage_se(k) -> tuple[list[float], list[float]]:
    x = meas(k)
    full = [x["members"][arm]["coverage"]["se"]
            for arm in ("twopt_reg_int", "twopt_plugin_int", "twopt_oracle_int", "oracle_const")]
    full.append(x["gaussian_efficient"]["rand"]["coverage"]["se"])
    paths, d = coverage(k)["paths"], x["diagnostics"]
    rare = round(d["rare_value_frac"] * paths)
    assert abs(d["rare_value_frac"] * paths - rare) < 1e-9 and 0 < rare < paths, (k, rare)
    split = [math.sqrt(p * (1 - p) / m) for p, m in ((d["reg_coverage_with_rare"], rare),
                                                    (d["reg_coverage_without_rare"], paths - rare))]
    return full, split


table_se = {k: _table_coverage_se(k) for k in K if k[0] in HEAVY}
se_n300 = max(s for k, (full, _) in table_se.items() if k[1] <= 300 for s in full)
se_n1000 = max(s for k, (full, _) in table_se.items() if k[1] == 1000 for s in full)
se_split = max(s for _, split in table_se.values() for s in split)
put_group(S, "heavy_table_coverage_standard_error",
          {"n_le_300_max": se_n300, "n_le_300_three_decimal_upper_bound": ceil_to(se_n300, 3),
           "n1000_max": se_n1000, "n1000_three_decimal_upper_bound": ceil_to(se_n1000, 3)},
          at="standard error of a coverage is at most")
put_group(S, "heavy_table_split_coverage_standard_error",
          {"max": se_split, "three_decimal_upper_bound": ceil_to(se_split, 3)},
          at="which rest on fewer samples, it is at most")
occ = meas(("ca_aveoccup", 1000))
put(S, "occupancy_n1000_coverage_with_rare_value", occ["diagnostics"]["reg_coverage_with_rare"],
    at="at $n = 1000$ the member covers")
put(S, "occupancy_n1000_coverage_without_rare_value", occ["diagnostics"]["reg_coverage_without_rare"],
    at="on those samples and")
c_occ = ROWS[("ca_aveoccup", 25)]["config"]
# The two-point law with its lower atom at 0, matched to mean m0 and variance v0, has its upper atom at
# m0 + v0 / m0, which lies sqrt(v0) / m0 standard deviations above the mean.
put(S, "two_point_upper_atom_in_sd", math.sqrt(c_occ["v0"]) / c_occ["m0"], at="places its upper atom")
put_group(S, "occupancy_surrogate_gap_n300_n1000",
          {f"n{n}": -meas(("ca_aveoccup", n))["nats"]["sur_minus_true"] for n in (300, 1000)},
          at="its quantile sits")
assert all(0.25 / (n + 1) > ROWS[("ca_population", n)]["config"]["v0"] for n in (25, 100))
put_group(S, "population_regularized_gap",
          {f"n{n}": -meas(("ca_population", n))["nats"]["plugin_minus_true"] for n in (25, 100, 300)},
          at="the regularized threshold then sits")
put(S, "occupancy_n1000_raw_variance_coverage", occ["members"]["twopt_plugin_int"]["coverage"]["mean"],
    at="below nominal in two of them, to")
gap_max = max(abs(meas(k)["nats"]["sur_minus_true"]) for k in K if k[1] >= 100)
put_group(S, "surrogate_gap_n100_plus", {"max_abs": gap_max, "two_decimal_upper_bound": ceil_to(gap_max, 2)},
          at="at the true variance lies within")
s4 = {k: meas(k)["ratios"]["reg_over_oracle_const_interp"]["ratio"] for k in K}
s4_out = [k for k in K if not 0.95 <= s4[k] <= 1.25]
assert len(s4_out) == 4 and all(k in under for k in s4_out)
put_group(S, "member_over_column_quantile_width", {"low": min(s4[k] for k in K if k not in s4_out),
                                                   "high": max(s4[k] for k in K if k not in s4_out)},
          at="the member's width lies between")
put_group(S, "member_over_column_quantile_width_undercovering", {"low": min(s4[k] for k in s4_out),
                                                                 "high": max(s4[k] for k in s4_out)},
          at="that under-cover, where it is")

# The cost of certifying the surrogate.
prem = {k: width(k, "floor") / width(k, "twopt_reg_int") for k in K}
put_group(S, "floor_premium_six_columns", {"low": min(prem[k] for k in K if k[0] in SIX),
                                           "high": max(prem[k] for k in K if k[0] in SIX)},
          at="the floor's intervals are")
put(S, "floor_premium_maximum", max(prem.values()), at="the factor reaches")
put(S, "floor_coverage_heavy_minimum", min(coverage(k, "floor")["mean"] for k in K if k[0] in HEAVY),
    at="the floor covers at least")
med = {n: st.median(prem[k] for k in K if k[1] == n) for n in NS}
assert all(med[a] < med[b] for a, b in zip(NS, NS[1:]))
put_group(S, "floor_premium_median", {"n25": med[25], "n1000": med[1000]}, at="grows with the horizon, from")
excess = 100 * (min(width(k, "floor") / ge_width(k) for k in K) - 1)
put_group(S, "floor_over_ge_excess_percent", {"minimum": excess, "one_decimal_lower_bound": floor_to(excess, 1)},
          at="by at least")
put(S, "certificate_level", ROWS[K[0]]["config"]["alpha_cert"], at="a split of the level, with")
cond1000 = [width((a, 1000), "cond") / width((a, 1000), "twopt_reg_int") for a in SIX]
put_group(S, "conditioned_over_member_n1000", {"low": min(cond1000), "high": max(cond1000)},
          at="the conditioned interval is")
share = {k: (width(k, "floor") - width(k, "cond")) / (width(k, "floor") - width(k, "twopt_reg_int")) for k in K}
msh = {n: st.median(share[k] for k in K if k[1] == n) for n in NS}
put_group(S, "premium_share_recovered_median", {"n100": msh[100], "n1000": msh[1000]},
          at="the premium it recovers is")
mk = [width(k, "markov") / ge_width(k) for k in K]
put_group(S, "markov_over_ge", {"low": min(mk), "high": max(mk)}, at="widest in every configuration, at")

# The cost of one call.
nvs = [k[1] * v0_of(k) for k in K]
put_group(S, "nv_range", {"low": min(nvs), "high": max(nvs)}, at="over $n v_0$ from")
pool = {k: {"markov": width(k, "markov"), "floor": width(k, "floor"), "ge": ge_width(k)} for k in K}
best = {k: min(v.values()) for k, v in pool.items()}
assert all(best[k] == pool[k]["ge"] for k in K)
reg_markov = [pool[k]["markov"] / best[k] for k in K]
reg_floor = [pool[k]["floor"] / best[k] for k in K]
put_group(S, "markov_default_regret", {"worst": max(reg_markov), "median": st.median(reg_markov)},
          at="the markov threshold costs")
put_group(S, "certified_default_regret",
          {"worst": max(reg_floor), "median": st.median(reg_floor),
           "worst_two_decimal_lower_bound": floor_to(max(reg_floor), 2),
           "median_two_decimal_lower_bound": floor_to(st.median(reg_floor), 2)},
          at="a certified member costs at least")


def pct_narrower(r: float) -> float:
    """Percent by which the second width is below the first, from the ratio first / second."""
    return 100 * (1 - 1 / r)


ext = {(a, n): meas((a, n))["ratios"]["ge_grid_over_extremal_rand_interp"]["ratio"] for a in LAWS for n in (25, 100)}
put_group(S, "extremal_margin_binary_percent",
          {f"n{n}": pct_narrower(ext[("covtype_pool1", n)]) for n in (25, 100)}, at="on the binary column, by")
heavy_ext = [pct_narrower(ext[k]) for k in (("ca_population", 25), ("ca_aveoccup", 25), ("ca_aveoccup", 100))]
put_group(S, "extremal_margin_heavy_percent", {"low": min(heavy_ext), "high": max(heavy_ext)},
          at="columns it is narrower by")
eb = meas(("ca_population", 100))["extremal_bet"]
put_group(S, "population_n100_lower_edge_percent", {"extremal": 100 * eb["extremal_rand"]["edge_lo_frac"],
                                                    "gaussian_efficient_grid": 100 * eb["ge_grid_rand"]["edge_lo_frac"]},
          at="grid of candidate means on")
others = [abs(pct_narrower(ext[(a, n)])) for a in SIX if a != "covtype_pool1" for n in (25, 100)]
put(S, "extremal_gap_other_columns_max_percent", max(others), at="other five columns the two agree to within")
worst = max(1 / min(1.0, min(v["ratio"] for v in meas(k)["enlarged_pool"]["over_ge"].values())) for k in K)
band = meas(("covtype_pool1", 25))["enlarged_pool"]["over_ge"]["extremal_rand"]
assert abs(worst - 1 / band["ratio"]) < 1e-12
put_group(S, "ge_worst_regret_enlarged_pool", {"ratio": worst, "band_level": 0.95}, at="worst-case width ratio is")
put_group(S, "ge_worst_regret_band", {"low": 1 / band["band95"][1], "high": 1 / band["band95"][0]}, at="\\%$ band")
lattice = {n: meas(("covtype_pool1", n))["ratios"]["lattice_exact_over_ge_rand_interp"]["ratio"] for n in NS}
put(S, "lattice_margin_n25_percent", 100 * (1 - lattice[25]), at="on the binary column at $n = 25$, by")
put(S, "lattice_excess_max_percent", 100 * (max(lattice[n] for n in (100, 300, 1000)) - 1),
    at="wider, the largest excess being")
cu = [meas((a, n))["extremal_bet"]["extremal_rand"]["coverage_exact_in_u"]["mean"] for a in LAWS for n in (25, 100)]
put_group(S, "extremal_randomized_coverage", {"low": min(cu), "high": max(cu)},
          at="the randomized extremal bet covers between")
dc = [meas((a, 25))["extremal_bet"]["extremal_det"]["coverage"]["mean"] for a in LAWS if a != "covtype_pool1"]
put_group(S, "extremal_deterministic_coverage_n25", {"low": min(dc), "high": max(dc)},
          at="deterministic inversion the extremal bet covers")

# The certified threshold against hedged capital.
# The symmetrized certified grids cover means in [0.05, 0.95], a setting of the run.
put_group(S, "certified_grid_mean_range", {"low": 0.05, "high": 0.95}, at="set for means in")
put_group(S, "heavy_column_means", {"block_population": ROWS[("ca_population", 25)]["config"]["m0"],
                                    "average_occupancy": ROWS[("ca_aveoccup", 25)]["config"]["m0"]},
          at="average occupancy, with means")
sym = {k: meas(k)["certified"]["symmetrized"] for k in K if k[1] in (25, 100)}
read = {k: s for k, s in sym.items() if s["in_domain"]}
r25 = [s["hedged_over_certified_interp"]["ratio"] for k, s in read.items() if k[1] == 25]
assert len(r25) == 5 and min(r25) > 1
put_group(S, "hedged_over_certified_n25", {"low": min(r25), "high": max(r25)},
          at="all five columns read, by factors of")
put_group(S, "hedged_over_certified_n100_lowest_variance",
          {a: read[(a, 100)]["hedged_over_certified_interp"]["ratio"] for a in ("ca_medinc", "bc_mean_area")},
          at="lowest variance read, by factors of")
l100 = [1 / s["hedged_over_certified_interp"]["ratio"] for k, s in read.items()
        if k[1] == 100 and s["hedged_over_certified_interp"]["ratio"] < 1]
assert len(l100) == 4
put_group(S, "certified_over_hedged_n100_others", {"low": min(l100), "high": max(l100)},
          at="on the other four, by factors of")
cv = [s["coverage_hull"]["mean"] for s in read.values()]
put_group(S, "certified_coverage", {"low": min(cv), "high": max(cv)}, at="the certified intervals cover between")
moves = [max(meas((a, n))["nats"]["floor_at_m0"] for n in NS) - min(meas((a, n))["nats"]["floor_at_m0"] for n in NS)
         for a in LAWS]
put_group(S, "floor_movement_at_mean", {"max": max(moves), "three_decimal_upper_bound": ceil_to(max(moves), 3)},
          at="floor moves by at most")
falls = [meas((a, 25))["nats"]["q_true"] - meas((a, 1000))["nats"]["q_true"] for a in LAWS]
put_group(S, "own_quantile_fall", {"low": min(falls), "high": max(falls)}, at="of the statistic falls by")

# %% [markdown]
# ## A heavy-tailed real substrate: range- and variance-based intervals against the calibrated threshold
#
# The average-household-occupancy column of the California-housing data, as a fully observed finite
# population drawn from with replacement, at n = 40, 100, 400 and 1000.

# %%
S2 = "heavy-tailed-real-substrate"
H = load("household_occupancy_comparison.json")
hs, hw, hc = H["substrate"], H["sweep_n"], H["controls"]
CAL, MAR = "Calibrated threshold", "Markov threshold"
WALD, CAT = "Wald (Gaussian CGF)", "Catoni (true variance)"
H_HEDGED = "Hedged capital (WSR, true range)"
H_RANGE = ("Hoeffding (range bound)", "Emp. Bernstein (var+range)", "PrPl-EB (WSR, true range)", H_HEDGED)
UNIT = "width_over_calibrated_threshold"
assert H["panel_a_row"] == hw["40"]


def hv(n: int, member: str, field: str) -> float:
    return hw[str(n)][member][field]


d40 = hw["40"]["_diagnostics"]
put(S2, "population_mean", hs["mean"], at="values with mean")
put(S2, "population_median", hs["median"], at=", median")
put(S2, "population_sd", hs["sd"], at=[", standard deviation", "to the standard deviation,"])
put(S2, "population_skewness", hs["skewness"], at=", skewness")
put(S2, "population_kurtosis", hs["kurtosis"], at="and kurtosis")
put(S2, "level", H["alpha"], at="horizon $n = 40$, with")
put(S2, "calibrated_coverage_n40", hv(40, CAL, "coverage"), at="replications, the calibrated-threshold member covers")
put_group(S2, "calibrated_radii_n40", {"upper": d40["calibrated_radius_upper"], "lower": d40["calibrated_radius_lower"]},
          at="its radii,")
put_group(S2, "markov_n40", {"coverage": hv(40, MAR, "coverage"), "width_over_calibrated": hv(40, MAR, UNIT)},
          at="evaluation replicates. the markov-threshold member covers")
put(S2, "markov_radius_upper_n40", d40["markov_radius_upper"], at="with an upper radius of")
put(S2, "markov_radius_lower_n40", d40["markov_radius_lower"], at="against a lower radius of")
put(S2, "markov_radius_ratio_n40", d40["markov_asymmetry_ratio"], at="a ratio of")
put(S2, "population_minimum", hs["min"], at="bounded below at")
put_group(S2, "wald_n40", {"coverage": hv(40, WALD, "coverage"), "width_over_calibrated": hv(40, WALD, UNIT)},
          at="above. wald covers")
put(S2, "range_based_coverage_n40", min(hv(40, m, "coverage") for m in H_RANGE), at="true range covers at")
put_group(S2, "catoni_n40", {"coverage": hv(40, CAT, "coverage"), "width_over_calibrated": hv(40, CAT, UNIT)},
          at="catoni's interval at the population variance covers at")
LATER = (100, 400, 1000)
put_group(S2, "catoni_over_markov", {"n40": hv(40, CAT, "width_over_markov_threshold"),
                                     **{f"n{n}": hv(n, CAT, "width_over_markov_threshold") for n in LATER}},
          at="calibrated width, which is")
put_group(S2, "calibrated_coverage_later", {f"n{n}": hv(n, CAL, "coverage") for n in LATER},
          at="and $1000$ the calibrated-threshold member covers")
put_group(S2, "markov_coverage_later", {f"n{n}": hv(n, MAR, "coverage") for n in LATER},
          at="and the markov-threshold member covers")
put_group(S2, "markov_over_calibrated_later", {f"n{n}": hv(n, MAR, UNIT) for n in LATER}, at="0.995$ and $0.996$ at")
put_group(S2, "wald_coverage_later", {f"n{n}": hv(n, WALD, "coverage") for n in LATER},
          at="times its width. wald covers")
put_group(S2, "wald_over_calibrated_n400_n1000", {f"n{n}": hv(n, WALD, UNIT) for n in (400, 1000)},
          at="narrower than the calibrated-threshold member, at")
put(S2, "range_based_coverage_later", min(hv(n, m, "coverage") for m in H_RANGE for n in LATER),
    at="the range-based intervals cover")
# "At no less than 8.0 times": the smallest ratio, rounded down at one decimal (a lower bound), with the
# extremum beside it.
range_min = min(hv(n, m, UNIT) for m in H_RANGE for n in LATER)
put_group(S2, "range_based_over_calibrated_minimum", {"value": floor_to(range_min, 1), "extremum": range_min},
          at="at no less than")
put_group(S2, "range_based_over_calibrated_n1000", {"hedged_capital": hv(1000, H_HEDGED, UNIT),
                                                    "hoeffding": hv(1000, "Hoeffding (range bound)", UNIT)},
          at="hedged capital falls to")
put(S2, "catoni_coverage_later_minimum", min(hv(n, CAT, "coverage") for n in LATER), at="catoni's interval covers at")
put_group(S2, "catoni_over_calibrated_later", {f"n{n}": hv(n, CAT, UNIT) for n in LATER}, at="or more at")
deriv = hc["cgf_derivatives_at_zero"]
put(S2, "cgf_first_derivative_at_zero", deriv["Lambda_prime_at_0"], at="\\lambda'(0) =")
put(S2, "cgf_second_derivative_relative_error", deriv["rel_err_second_derivative"], at="to a relative error of")
ladder = hc["gaussian_closed_form_radius"]["shrinkage_ladder"]
put_group(S2, "gaussian_radius_residual", {"smallest_population": ladder[0]["rel_diff_vs_closed_form"],
                                           "largest_population": ladder[-1]["rel_diff_vs_closed_form"]},
          at="a residual that falls from")
put_group(S2, "gaussian_ladder_population_sizes", {"smallest": ladder[0]["n_pop"], "largest": ladder[-1]["n_pop"]},
          at="as the population grows from")
tails = hc["monte_carlo_tail_probabilities"]
put_group(S2, "tail_probabilities", {"upper": tails["P_upper_exceeds_radius"], "lower": tails["P_lower_exceeds_radius"]},
          at="the two tail probabilities gives")
put(S2, "chernoff_bound_per_tail", tails["chernoff_bound_per_tail"], at="against the chernoff bound of")
put(S2, "markov_coverage_n40_against_level", hv(40, MAR, "coverage"),
    at="that gap is why the markov-threshold member covers")
put(S2, "nominal_coverage", 1 - H["alpha"], at="where its level is")

# %% [markdown]
# ## The real substrate of the comparison figure
#
# The block-population column of the California-housing data, under the same protocol, and the
# comparison figure itself: coverage against width at n = 40 on the real substrate and three
# synthetic controls, and the log volume ratio of the calibrated ellipsoid to the Bonferroni box
# against dimension.

# %%
S3 = "headline-real-substrate"
P = load("block_population_comparison.json")
C = load("comparison_panels.json")
ps, pw, pc = P["substrate"], P["sweep_n"], P["controls"]
SPENT, GRANTED = "Exact (budget spent)", "Exact (budget granted)"
P_HEDGED, P_PRPL = "Hedged capital (WSR Thm 3)", "PrPl-EB (WSR Thm 2)"
P_RANGE = ("Hoeffding (range bound)", "Emp. Bernstein (var+range)", P_PRPL, P_HEDGED)
GE_BET = "GE-betting (Martinez-Taboada & Ramdas)"
assert P["panel_a_row"] == pw["40"]
HORIZONS = (40, 100, 400, 1000)


def pv(n: int, member: str, field: str) -> float:
    return pw[str(n)][member][field]


p40 = pw["40"]["_diagnostics"]
w_unit = pv(40, SPENT, "width")
extra = C["real_substrate_extra"]
put(S3, "population_mean", ps["mean"], at="per block group, with mean")
put(S3, "population_sd", ps["sd"], at=[", standard deviation", "to its standard deviation,"])
put(S3, "population_skewness", ps["skewness"], at=", skewness")
put(S3, "population_kurtosis", ps["kurtosis"], at="and kurtosis")
put(S3, "level", P["alpha"], at="horizon $n = 40$, with")
put(S3, "calibrated_coverage_n40", pv(40, SPENT, "coverage"), at="replications, the calibrated-threshold member covers")
put(S3, "nominal_coverage", 1 - P["alpha"], at=["against a nominal", "where its level is"])
put_group(S3, "calibrated_radii_n40", {"upper": p40["spent_radius_upper"], "lower": p40["spent_radius_lower"]},
          at="its radii are")
put_group(S3, "wald_n40", {"coverage": pv(40, "Wald (Gaussian CGF)", "coverage"),
                           "width_over_calibrated": pv(40, "Wald (Gaussian CGF)", UNIT)},
          at="construction did. wald covers")
put(S3, "range_based_coverage_n40", min(pv(40, m, "coverage") for m in P_RANGE), at="range covers at")
put(S3, "hoeffding_over_calibrated_n40", pv(40, "Hoeffding (range bound)", UNIT), at="far wider: hoeffding at")
put(S3, "maurer_pontil_over_calibrated_n40", pv(40, "Emp. Bernstein (var+range)", UNIT),
    at="clipped to the population's support at")
put_group(S3, "betting_literature_over_calibrated_n40", {"predictable_plug_in": pv(40, P_PRPL, UNIT),
                                                         "hedged_capital": pv(40, P_HEDGED, UNIT)},
          at="hedged-capital intervals of")
put_group(S3, "gaussian_efficient_betting_n40", {"coverage": extra[GE_BET]["coverage"],
                                                 "width_over_calibrated": extra[GE_BET]["width"] / w_unit},
          at="betting interval of")
put_group(S3, "catoni_n40", {"coverage": extra["Catoni (true variance)"]["coverage"],
                             "width_over_calibrated": extra["Catoni (true variance)"]["width"] / w_unit},
          at="the population variance covers")
put_group(S3, "calibrated_coverage_by_horizon", {f"n{n}": pv(n, SPENT, "coverage") for n in HORIZONS},
          at="and $1000$ the member covers")
put_group(S3, "wald_coverage_n40_n1000", {f"n{n}": pv(n, "Wald (Gaussian CGF)", "coverage") for n in (40, 1000)},
          at="wald recovers slowly from")
# Wald's width in units of the member's at the two horizons where its coverage is not resolved below nominal.
put_group(S3, "wald_over_calibrated_n400_n1000", {f"n{n}": pv(n, "Wald (Gaussian CGF)", UNIT) for n in (400, 1000)},
          at="where its width is $")
put_group(S3, "hedged_over_calibrated_by_horizon", {f"n{n}": pv(n, P_HEDGED, UNIT) for n in HORIZONS},
          at="is the narrowest, at")
# "With coverage 0.9948 or more": the smallest coverage, rounded down at four decimals (a lower bound),
# with the extremum beside it.
hedged_cov_min = min(pv(n, P_HEDGED, "coverage") for n in HORIZONS)
put_group(S3, "hedged_coverage_minimum", {"value": floor_to(hedged_cov_min, 4), "extremum": hedged_cov_min},
          at="times the width with coverage")
put_group(S3, "markov_radii_n40", {"upper": p40["granted_radius_upper"], "lower": p40["granted_radius_lower"]},
          at="gives radii of")
put(S3, "markov_over_calibrated_n40", pv(40, GRANTED, UNIT), at=", a width")
put(S3, "markov_over_calibrated_n1000", pv(1000, GRANTED, UNIT), at="falling to")
markov_cov = [pv(n, GRANTED, "coverage") for n in HORIZONS]
put_group(S3, "markov_coverage_range", {"low": min(markov_cov), "high": max(markov_cov)},
          at="$n = 1000$, at coverage")
# On the Gaussian substrate both thresholds have closed forms: the Markov threshold's radius is
# sqrt(2 log(2/alpha) / n) and the calibrated threshold's is the normal quantile z_{1 - alpha/2} / sqrt(n),
# so their width ratio is sqrt(2 log(2/alpha)) / z_{1 - alpha/2}. The stored closed-form radii agree.
a = P["alpha"]
gauss_ratio = math.sqrt(2 * math.log(2 / a)) / NormalDist().inv_cdf(1 - a / 2)
stored = pc["gaussian_closed_form_radius"]["closed_form_radius"] / C["controls"]["gaussian_spent_radius_closed_form"]
assert abs(gauss_ratio - stored) < 1e-9, (gauss_ratio, stored)
put(S3, "gaussian_markov_over_calibrated", gauss_ratio, at="larger here than the")
put(S3, "range_over_sd", ps["range"] / ps["sd"], at="a factor of")
pderiv = pc["cgf_derivatives_at_zero"]
put(S3, "cgf_first_derivative_at_zero", pderiv["Lambda_prime_at_0"], at="exactly and")
put(S3, "cgf_second_derivative_relative_error", pderiv["rel_err_second_derivative"], at="to a relative error of")
pladder = pc["gaussian_closed_form_radius"]["shrinkage_ladder"]
put_group(S3, "gaussian_radius_residual", {"smallest_population": pladder[0]["rel_diff_vs_closed_form"],
                                           "largest_population": pladder[-1]["rel_diff_vs_closed_form"]},
          at="a residual that falls from")
put_group(S3, "gaussian_ladder_population_sizes", {"smallest": pladder[0]["n_pop"], "largest": pladder[-1]["n_pop"]},
          at="as the population grows from")
ptails = pc["monte_carlo_tail_probabilities"]
put_group(S3, "tail_probabilities", {"upper": ptails["P_upper_exceeds_radius"], "lower": ptails["P_lower_exceeds_radius"]},
          at="draws gives")
put(S3, "chernoff_bound_per_tail", ptails["chernoff_bound_per_tail"], at="against the chernoff bound of")
put(S3, "markov_coverage_n40", pv(40, GRANTED, "coverage"), at="that gap is why the markov-threshold member covers")

# %% [markdown]
# ### The comparison figure
#
# (a) Coverage against width at n = 40, each width over the calibrated-threshold member's on its
# substrate: the real block-population substrate at full opacity and the three synthetic substrates
# as faded controls. The real substrate's Catoni and Gaussian-efficient betting members were
# measured on its first evaluation draw. The Markov-threshold member is measured but not drawn.
# (b) The log volume ratio of the calibrated confidence ellipsoid to the Bonferroni box against the
# dimension. The figure is drawn at the width it prints at (6.5 in).

# %%
EXACT_SPENT = "Exact (budget spent)"
EXACT_GRANTED = "Exact (budget granted)"
HEDGED = "Hedged capital (WSR Thm 3)"
CATONI = "Catoni (true variance)"
GE = "GE-betting (Martinez-Taboada & Ramdas)"
OKABE_ITO = {
    EXACT_SPENT: METHOD_COLOR["calibrated"],
    EXACT_GRANTED: "#666666",
    "Wald (Gaussian CGF)": METHOD_COLOR["wald"],
    "Hoeffding (range bound)": METHOD_COLOR["hoeffding"],
    "Emp. Bernstein (var+range)": METHOD_COLOR["maurer_pontil"],
    "PrPl-EB (WSR Thm 2)": METHOD_COLOR["prpl_eb"],
    HEDGED: METHOD_COLOR["hedged"],
    GE: METHOD_COLOR["ge"],
    CATONI: METHOD_COLOR["catoni"],
}
# Displayed names (legend). Keys stay the names the stored results are keyed by.
DISPLAY = {
    EXACT_SPENT: "Calibrated threshold",
    EXACT_GRANTED: "Markov threshold",
    "Wald (Gaussian CGF)": "Wald",
    "Hoeffding (range bound)": "Hoeffding",
    "Emp. Bernstein (var+range)": "Emp. Bernstein",
    "PrPl-EB (WSR Thm 2)": METHOD_LABEL["prpl_eb"],
    HEDGED: "Hedged capital",
    GE: "GE-betting",
    CATONI: "Catoni",
}
# Fill patterns distinguish similarly light methods without changing substrate marker shapes.
MEMBER_FILL = {"Emp. Bernstein (var+range)": "left", "PrPl-EB (WSR Thm 2)": "top"}
WIDTH_UNIT = EXACT_SPENT
# The Markov-threshold member is measured on every substrate but not drawn.
PLOTTED = {m: c for m, c in OKABE_ITO.items() if m != EXACT_GRANTED}
MARKERS = {"Gaussian": "o", "Bernoulli(0.08)": "s", "Skewed mixture": "^"}
REAL_SUBSTRATE = "Heavy-tailed real"
SUBSTRATE_MARKERS = {**MARKERS, REAL_SUBSTRATE: "D"}
# The real substrate leads panel (a); the three synthetic substrates are drawn lighter as controls.
CONTROL_ALPHA = 0.4
SUBSTRATE_LABELS = {
    REAL_SUBSTRATE: "Real: block population",
    "Gaussian": "Gaussian (control)",
    "Bernoulli(0.08)": "Bernoulli(0.08) (control)",
    "Skewed mixture": "Skewed mixture (control)",
}


def merge_real_substrate(panel_a: dict, real_row: dict, real_extra: dict) -> dict:
    """The three synthetic substrates plus the real one: its stored members and the two measured on its draw."""
    merged = dict(panel_a)
    merged[REAL_SUBSTRATE] = {k: v for k, v in real_row.items() if not k.startswith("_")}
    for m, rec in real_extra.items():
        merged[REAL_SUBSTRATE][m] = rec
    return merged


def render(panel_a, n_a, dims, logratio, name: str, alpha) -> None:
    # Authored at the printed text width (6.5 in) and saved without a tight bbox, so the page is
    # exactly the figsize and every point size below is the size the reader sees.
    rc = {
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "savefig.bbox": None,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(rc):
        fig, (ax0, ax1) = plt.subplots(
            1, 2, figsize=(6.5, 3.35), gridspec_kw={"width_ratios": [1.42, 1.0]}
        )

        # Panel (a): coverage x width. Shade the invalid (under-coverage) region.
        ax0.axvspan(-1.0, 1 - alpha, color="#D55E00", alpha=0.07, zorder=0)
        ax0.axvline(1 - alpha, color="#555555", lw=1.0, ls="--", zorder=1)
        ax0.text(1 - alpha - 0.004, 0.02, "under-covers", ha="right", va="bottom",
                 fontsize=8, color="#D55E00", transform=ax0.get_xaxis_transform())
        # The real substrate is drawn last (on top) and at full opacity; the controls fade.
        order = sorted(panel_a, key=lambda s: s == REAL_SUBSTRATE)
        for s in order:
            mk = SUBSTRATE_MARKERS.get(s, "o")
            fade = 1.0 if s == REAL_SUBSTRATE else CONTROL_ALPHA
            # width normalized within substrate to the calibrated-threshold width (=1)
            wexact = panel_a[s][WIDTH_UNIT]["width"]
            # Reversed so the calibrated-threshold member draws last and stays visible: on the
            # Gaussian substrate it and Wald are the same interval, so one of the two markers is
            # necessarily hidden and it should be the baseline.
            for m, col in reversed(list(PLOTTED.items())):
                if m not in panel_a[s]:
                    continue  # member does not apply on this substrate
                c = panel_a[s][m]["coverage"]
                w = panel_a[s][m]["width"] / wexact
                ci = panel_a[s][m].get("coverage_ci")
                if ci is not None:
                    ax0.errorbar(c, w, xerr=[[c - ci[0]], [ci[1] - c]], fmt="none",
                                 ecolor=col, elinewidth=0.9, capsize=0, alpha=0.7 * fade, zorder=3)
                if m == EXACT_SPENT:
                    ax0.scatter(c, w, marker=mk, s=62, facecolor="none", edgecolor=col,
                                linewidth=1.4, zorder=5, alpha=fade)
                elif m == CATONI:
                    # Hollow and on top: Catoni's width is about 1.55 calibrated widths on all three
                    # substrates it runs on, at coverage 0.998-1.000, and the Bernoulli PrPl-EB marker
                    # sits at the same place, so filled markers hide three of the four points.
                    ax0.scatter(c, w, marker=mk, s=58, facecolor="none", edgecolor=col,
                                linewidth=1.3, zorder=6, alpha=fade)
                elif m in MEMBER_FILL:
                    ax0.plot(c, w, marker=mk, linestyle="none", ms=7.3, fillstyle=MEMBER_FILL[m],
                             mfc=col, mfcalt="white", mec=col, mew=0.8, zorder=4, alpha=fade)
                else:
                    ax0.scatter(c, w, marker=mk, s=54, facecolor=col, edgecolor="white",
                                linewidth=0.6, zorder=4, alpha=fade)
        ax0.axhline(1.0, color="#000000", lw=0.7, ls=":", zorder=2)
        ax0.set_xlabel(f"empirical coverage (target $1-\\alpha={1-alpha:g}$)")
        ax0.set_ylabel("interval width  (/ calibrated-threshold width)")
        cov_all = [panel_a[s][m]["coverage"] for s in panel_a for m in PLOTTED if m in panel_a[s]]
        ax0.set_xlim(min(0.80, min(cov_all) - 0.02), 1.012)
        ax0.set_xticks([t for t in (0.80, 0.85, 0.90, 0.95, 1.00) if t >= ax0.get_xlim()[0]])
        ax0.set_yscale("log")
        wr = [panel_a[s][m]["width"] / panel_a[s][WIDTH_UNIT]["width"]
              for s in panel_a for m in PLOTTED if m in panel_a[s]]
        if max(wr) > 9.5 or min(wr) < 0.55:
            ax0.set_yticks([0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32])
            ax0.set_yticklabels(["0.05", "0.1", "0.25", "0.5", "1", "2", "4", "8", "16", "32"])
            ax0.set_ylim(min(wr) * 0.72, max(wr) * 1.45)
        else:
            ax0.set_yticks([0.5, 1, 2, 4, 8])
            ax0.set_yticklabels(["0.5", "1", "2", "4", "8"])
            ax0.set_ylim(0.55, 9.5)
        ax0.set_title(f"(a) coverage against width ($n={n_a}$)", fontsize=9)
        mh = [plt.Line2D([], [], marker="o", ls="", fillstyle=MEMBER_FILL.get(m, "full"),
                         mfc=("none" if m in (EXACT_SPENT, CATONI) else c), mfcalt="white",
                         mec=(c if m in (EXACT_SPENT, CATONI) or m in MEMBER_FILL else "white"),
                         mew=(1.4 if m == EXACT_SPENT else (1.3 if m == CATONI else 0.6)), ms=7,
                         label=DISPLAY.get(m, m))
              for m, c in PLOTTED.items()]
        sh = [plt.Line2D([], [], marker=SUBSTRATE_MARKERS.get(s, "o"), ls="", mfc="#888888",
                         mec="white", ms=7, alpha=(1.0 if s == REAL_SUBSTRATE else CONTROL_ALPHA),
                         label=SUBSTRATE_LABELS.get(s, s))
              for s in sorted(panel_a, key=lambda s: s != REAL_SUBSTRATE)]
        # Both legends are stacked in the empty left column: every member that covers sits at
        # coverage near 1 (the right edge), at widths up to ~20 on the real substrate, and the
        # under-covering members sit at widths near or below 1.
        leg1 = ax0.legend(handles=mh, fontsize=8, loc="upper left", framealpha=0.9,
                          handletextpad=0.2, borderpad=0.3, labelspacing=0.3)
        ax0.add_artist(leg1)
        fig.canvas.draw()  # the method legend's measured extent anchors the substrate legend
        bb = leg1.get_window_extent().transformed(ax0.transAxes.inverted())
        ax0.legend(handles=sh, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, bb.y0 - 0.01),
                   framealpha=0.9, handletextpad=0.2, borderpad=0.3, labelspacing=0.3)

        # Panel (b): log volume ratio vs dimension.
        ax1.plot(dims, logratio, marker="o", ms=4.5, color="#000000", lw=1.6)
        ax1.fill_between(dims, logratio, 0, color="#0072B2", alpha=0.10)
        ax1.axhline(0.0, color="#999999", lw=0.8, ls="--")
        ax1.set_xlabel("dimension $d$")
        ax1.set_ylabel("log volume ratio, calibrated / Bonferroni")
        ax1.set_title("(b) super-exponentially smaller in $d$", fontsize=9)
        fig.tight_layout()
        save_pdf(fig, name)  # no bbox_inches: page == figsize, so scale is 1.000


merged = merge_real_substrate(C["panel_a"], P["panel_a_row"], C["real_substrate_extra"])
render(merged, C["n"], C["panel_b"]["dims"], C["panel_b"]["log_vol_ratio"], "headline-dominance.pdf", C["alpha"])

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
