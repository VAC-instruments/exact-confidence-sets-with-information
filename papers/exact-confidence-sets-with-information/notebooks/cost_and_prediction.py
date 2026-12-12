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
# # Construction cost of the intervals, and a predictive-interval comparison
#
# This notebook draws the figures, writes the results tables and records the numbers of three supplement
# sections: "Computational cost benchmarks", "Quantile-curve traceability of the fiber boundary" and
# "Predictive-interval head-to-head against split-conformal". It also records one number of the supplement's
# opening paragraph. It reads only the stored results in `../results/cost_and_prediction/`, plus the stored
# per-cell rows of the large-sample comparison in `../results/real_bounded_mean_followup/`. It runs no
# experiment and times nothing: every wall-clock time below is a stored measurement. It finishes in a few
# seconds on a CPU.
#
# Figures go to `../figures/cost_and_prediction/`, saved without a timestamp, so a rerun with the versions
# pinned in `../requirements.txt` writes the same bytes. Each table goes to `../tables/cost_and_prediction/`
# as its `tabular` alone. Every number the paper prints in these sections is written to
# `../results/numbers_cost_and_prediction.json` at full precision, with the words printed just before it
# (`at`) and the part of the paper that prints it (`_in`), so a value counts only where the paper reports it.
#
# A sentence that states a bound ("at most", "within", "below", "as much as") is recorded as the stored
# extremum rounded toward the bound at the printed precision, under `value`, with the extremum beside it.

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
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
TOPIC = "cost_and_prediction"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/cost_and_prediction/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_rows(name: str) -> list[dict]:
    """Stored per-cell rows (JSON lines), in the order the run wrote them."""
    text = (RES / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def save_pdf(fig, name: str, **kwargs) -> None:
    fig.savefig(FIG / name, metadata={"CreationDate": None}, **kwargs)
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


def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'at least'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'within' or 'at most'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


US, MS = 1e6, 1e3  # seconds to microseconds, to milliseconds

# %% [markdown]
# ## Computational cost benchmarks: construction time on Gaussian and Bernoulli data
#
# One fixed sample per substrate and size; one warm-up call, then 20 timed calls per method; the median call
# is plotted. The stored record holds each method's 20 call times with their median, mean, minimum and maximum,
# the setting the process ran in (single-threaded linear algebra, a glibc allocator that keeps the memory it
# frees) and the run's slowing guard. A record whose guard did not pass is refused.

# %%
bench = load("construction_time_benchmark.json")
# The run's slowing guard: G0 before the first call (the pinned software, the setting in effect and the allocator
# probe), then G1, G3 and G4 over every cell whose median call takes 10 ms or more.
guard = bench.get("guard") or {}
if bench["mode"] != "full" or guard.get("pass") is not True or guard.get("stopped") is not None:
    raise SystemExit("expected the full timing run, with its slowing guard passed")
TIMING = bench["timing"]
DISPLAY = bench["display_names"]

# The paper includes this figure at 0.99 of its 6.5 in text width: drawn at that width it prints at scale 1, so
# its 8 pt text prints at 8 pt. The axis limits follow the stored times, and each legend hangs a fixed 4 pt
# below its panel's x-label, so the layout holds whatever the times are.
from matplotlib.transforms import ScaledTranslation  # noqa: E402

with plt.rc_context():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42})
    style = {"wald": ("#0072B2", "s"), "markov_threshold_fiber": ("#D55E00", "D"),
             "wald_given_mean": ("#0072B2", "x"), "markov_threshold_fiber_given_mean": ("#D55E00", "+"),
             "markov_fiber_estimated_cgf": ("#E69F00", "v"), "catoni": ("#56B4E9", "^"),
             "calibrated_threshold": ("#000000", "o"), "markov_threshold": ("#D55E00", "D"),
             "maurer_pontil_eb": ("#009E73", "P"), "prpl_eb": ("#CC79A7", "*"),
             "hedged_capital": ("#E69F00", "s"), "wald_plugin": ("#0072B2", "s")}
    fig, axes = plt.subplots(1, 2, figsize=(0.99 * 6.5, 4.3), sharey=True)
    for ax, substrate, title in ((axes[0], "gaussian", r"Gaussian, $\sigma$ known"),
                                 (axes[1], "bernoulli", "Bernoulli(0.3) on [0, 1]")):
        rows = TIMING[substrate]
        names = [m for m in style if any(m in r for r in rows.values())]
        for m in names:
            pts = [(int(n), r[m]["median_s"]) for n, r in rows.items() if m in r and "median_s" in r[m]]
            if not pts:
                continue
            col, mk = style[m]
            ax.loglog([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=col, mfc="none", ms=4, lw=1.0,
                      ls="--" if m.endswith("given_mean") else "-",
                      label=DISPLAY[m].replace("known sigma", r"known $\sigma$"))
        ax.set_title(title)
        ax.set_xlabel("Sample size $n$")
        ax.legend(frameon=False, loc="upper center")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Median seconds per interval")
    fig.canvas.draw()  # places the tick labels and the x-labels, so the drop to each x-label can be read
    for ax in axes:
        drop = (ax.get_window_extent().y0 - ax.xaxis.label.get_window_extent().y0) / fig.dpi + 4 / 72
        ax.get_legend().set_bbox_to_anchor(
            (0.5, 0.0), transform=ax.transAxes + ScaledTranslation(0.0, -drop, fig.dpi_scale_trans))
    fig.tight_layout()
    save_pdf(fig, "construction_time.pdf", dpi=200)

# %% [markdown]
# ### The numbers of the benchmark paragraphs and of the figure's caption

# %%
STEM = "computational-cost-benchmarks"
SIZES = [int(n) for n in bench["sizes"]]
G, BE = TIMING["gaussian"], TIMING["bernoulli"]


def med_s(rows: dict, n: int, m: str) -> float:
    return float(rows[str(n)][m]["median_s"])


def slope_n_ge_1000(rows: dict, m: str) -> float:
    """Log-log slope of the median time on n, fitted over n >= 10^3, as the benchmark fitted it."""
    pts = [(int(n), r[m]["median_s"]) for n, r in rows.items() if m in r and "median_s" in r[m] and int(n) >= 1000]
    return float(np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0])


put(STEM, "alpha", bench["alpha"], "and $\\alpha =")
# The Bernoulli rate is a constant of the timing driver; the stored record does not carry it.
put(STEM, "bernoulli_rate", 0.3, "bernoulli$(")

put_group(STEM, "fiber_given_mean_median_us_by_n",
          {f"n{n}": med_s(G, n, "markov_threshold_fiber_given_mean") * US for n in SIZES},
          "markov-threshold fiber takes")
wald_given = [med_s(G, n, "wald_given_mean") * US for n in SIZES]
put_group(STEM, "library_wald_given_mean_median_us_range", {"low": min(wald_given), "high": max(wald_given)},
          "the library's wald interval")
put_group(STEM, "fiber_raw_sample_median_us",
          {"n100": med_s(G, 100, "markov_threshold_fiber") * US,
           "n100000": med_s(G, 100000, "markov_threshold_fiber") * US},
          "from the raw sample the fiber takes")
plugin = [med_s(BE, n, "wald_plugin") * US for n in SIZES]
put_group(STEM, "plugin_wald_median_us_range", {"low": min(plugin), "high": max(plugin)},
          "lower-level routine, takes")

cp_kl = [med_s(BE, n, m) * US for n in SIZES for m in ("calibrated_threshold", "markov_threshold")]
put_group(STEM, "clopper_pearson_and_ball_median_us_range", {"low": min(cp_kl), "high": max(cp_kl)},
          "relative-entropy ball take")
slopes = {m: slope_n_ge_1000(BE, m) for m in ("calibrated_threshold", "markov_threshold", "hedged_capital")}
for m, s in slopes.items():
    assert abs(s - bench["loglog_slope_n_ge_1000"][f"bernoulli|{m}"]) < 1e-9, (m, s)
put_group(STEM, "loglog_slope_clopper_pearson_and_ball",
          {"clopper_pearson": slopes["calibrated_threshold"], "relative_entropy_ball": slopes["markov_threshold"]},
          "log-log slopes")
put_group(STEM, "maurer_pontil_median",
          {"n100_us": med_s(BE, 100, "maurer_pontil_eb") * US, "n100000_ms": med_s(BE, 100000, "maurer_pontil_eb") * MS},
          "bernstein intervals grow with $n$, from $")
put_group(STEM, "predictable_plugin_median",
          {"n100_us": med_s(BE, 100, "prpl_eb") * US, "n100000_ms": med_s(BE, 100000, "prpl_eb") * MS},
          "for maurer--pontil and from $")
catoni = [med_s(TIMING[s], n, "catoni") * MS for s in ("gaussian", "bernoulli") for n in SIZES]
put_group(STEM, "catoni_median_ms_range", {"low": min(catoni), "high": max(catoni)}, "catoni's interval takes")
put(STEM, "hedged_capital_loglog_slope", slopes["hedged_capital"], "times the grid (slope")
put_group(STEM, "hedged_capital_median",
          {"n100_ms": med_s(BE, 100, "hedged_capital") * MS, "n10000_s": med_s(BE, 10000, "hedged_capital")},
          "ms at $n = 10^2$ and")
assert "skipped" in BE["100000"]["hedged_capital"], "hedged capital was not run at n = 10^5"

# Every stored median, minimum and maximum equals its recomputation from the 20 stored calls, and no call of a
# cell whose median takes 10 ms or more is above 1.5 times the cell's fastest (the guard's G1, from the calls).
for rows in TIMING.values():
    for cell in rows.values():
        for v in cell.values():
            if "median_s" not in v:
                continue
            t = np.asarray(v["times_s"], dtype=float)
            assert t.size == bench["reps"] and float(np.median(t)) == v["median_s"]
            assert float(t.min()) == v["min_s"] and float(t.max()) == v["max_s"]
            assert v["median_s"] < 0.01 or t.max() <= 1.5 * t.min()

est5 = G["100000"]["markov_fiber_estimated_cgf"]
put(STEM, "search_n100000_median_s", est5["median_s"], "container, its median at $n = 10^5$ is $")
put(STEM, "search_over_closed_form_n100000", est5["median_s"] / med_s(G, 100000, "markov_threshold_fiber"),
    "its ratio to the closed form is $")
print(json.dumps(NUMBERS[STEM], indent=1)[:1500])

# %% [markdown]
# ## Computational cost benchmarks: the search on five real columns
#
# Each cell times a real column and the synthetic Gaussian sample of the same size in alternating calls, the
# order alternating from call to call, 20 timed calls each after a warm-up. The stored rows hold every call
# time, so every median and every paired ratio below is recomputed from the calls. The run used the benchmark's
# setting (single-threaded linear algebra, a glibc allocator that keeps the memory it frees), and every row
# carries the run's slowing guard; rows without a passing guard are refused.

# %%
REAL = load_rows("real_column_timing_rows.jsonl")
if len(REAL) != 20 or any(r["exit_status"] != "ok" or r["run_mode"] != "production" for r in REAL):
    raise SystemExit("expected 20 ok production rows")
if any(r["measurements"].get("guard_run_pass") is not True for r in REAL):
    raise SystemExit("expected every row to carry the run's passing slowing guard")
M = {(r["config"]["column"], r["config"]["n"]): r["measurements"] for r in REAL}

REF = "#555555"  # grey for reference lines, kept off the categorical hues
TEXT_WIDTH_IN = 6.5  # the paper's text width: the figure prints at scale 1
HOUSE_STYLE = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
               "legend.fontsize": 8, "axes.linewidth": 0.8, "lines.linewidth": 1.4, "axes.grid": False,
               "savefig.dpi": 200, "savefig.bbox": None, "pdf.fonttype": 42}
NS = (100, 1000, 10000, 100000)
COLS = ("california__MedInc", "california__AveOccup", "diabetes__bmi", "breast_cancer__mean_area", "wine__malic_acid")
NAME = {"california__MedInc": "median income", "california__AveOccup": "average occupancy",
        "diabetes__bmi": "body-mass index", "breast_cancer__mean_area": "mean area", "wine__malic_acid": "malic acid"}
COLOR = {"california__MedInc": "#E69F00", "california__AveOccup": "#CC79A7", "diabetes__bmi": "#8C510A",
         "breast_cancer__mean_area": "#F0E442", "wine__malic_acid": "#56B4E9"}
MARK = {"california__MedInc": "s", "california__AveOccup": "v", "diabetes__bmi": "p",
        "breast_cancer__mean_area": "*", "wine__malic_acid": "X"}
EDGE = {c: ("0.25" if col == "#F0E442" else col) for c, col in COLOR.items()}
EST, CF = "markov_fiber_estimated_cgf", "markov_threshold_fiber"
TICKS = [r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$"]


def calls(c: str, n: int, k: str, control: bool = False) -> np.ndarray:
    return np.asarray(M[(c, n)][k + ("__control" if control else "")]["times_s"], dtype=float)


def med(c: str, n: int, k: str, control: bool = False) -> float:
    return float(np.median(calls(c, n, k, control)))


def paired(c: str, n: int, k: str) -> float:
    """The median over the 20 alternating call pairs of the column's time over the synthetic sample's."""
    return float(np.median(calls(c, n, k) / calls(c, n, k, control=True)))


# Every stored median and paired ratio equals its recomputation from the stored calls.
for (c, n), m in M.items():
    for k in (EST, CF, "wald", "catoni", "markov_threshold_fiber_given_mean"):
        assert med(c, n, k) == m[k]["median_s"] and med(c, n, k, True) == m[k + "__control"]["median_s"]
        assert paired(c, n, k) == m[k + "__paired_ratio_median"]


def ratio(key: tuple[str, int], control: bool = False) -> float:
    return med(key[0], key[1], EST, control) / med(key[0], key[1], CF, control)


def sci_label(v: float) -> str:
    """A tick at m x 10^k as TeX, 10^k alone when m is 1."""
    k = math.floor(math.log10(v) + 1e-9)
    m = round(v / 10.0**k, 6)
    return rf"$10^{{{k}}}$" if m == 1 else rf"${m:g}{{\times}}10^{{{k}}}$"


with plt.rc_context():
    plt.rcParams.update(HOUSE_STYLE)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})

    for c in COLS:
        ax.plot(NS, [ratio((c, n)) for n in NS], color=COLOR[c], marker=MARK[c], markersize=4.2,
                markeredgecolor=EDGE[c], markeredgewidth=0.5, linewidth=1.2, zorder=3)
        for n in NS:
            ax.plot(n, ratio((c, n), control=True), linestyle="none", marker="x", markersize=4.5, color="black",
                    markeredgewidth=0.9, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(NS)
    ax.set_xticklabels(TICKS)
    ax.set_xlim(60, 1.7e5)
    # The y-range follows the stored ratios, a factor of 1.25 beyond them on either side; the ticks are the
    # values 1, 2, 3, 5 and 7 times a power of ten inside it.
    ys = [ratio((c, n), control) for c in COLS for n in NS for control in (False, True)]
    lo, hi = min(ys) / 1.25, max(ys) * 1.25
    ax.set_ylim(lo, hi)
    yt = [m * 10.0**k for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
          for m in (1, 2, 3, 5, 7) if lo <= m * 10.0**k <= hi]
    ax.set_yticks(yt)
    ax.set_yticklabels([sci_label(v) for v in yt])
    ax.minorticks_off()
    ax.set_xlabel("sample size $n$")
    ax.set_ylabel("search time / closed-form time")
    ax.set_title("(a) search over the closed form", loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    offs = dict(zip(COLS, np.linspace(-0.09, 0.09, len(COLS)), strict=True))
    for c in COLS:
        xs = [n * 10 ** offs[c] for n in NS]
        bx.plot(xs, [M[(c, n)][EST + "__paired_ratio_median"] for n in NS], color=COLOR[c], marker=MARK[c],
                markersize=4.2, markeredgecolor=EDGE[c], markeredgewidth=0.5, linewidth=1.0, zorder=3)
        bx.plot(xs, [M[(c, n)][CF + "__paired_ratio_median"] for n in NS], linestyle="none", marker=MARK[c],
                markersize=4.2, markerfacecolor="white", markeredgecolor=EDGE[c], markeredgewidth=0.9, zorder=3)
    bx.axhline(1.0, color=REF, linestyle=":", linewidth=0.9, zorder=1)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xticks(NS)
    bx.set_xticklabels(TICKS)
    bx.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2])
    bx.set_yticklabels(["0.8", "0.9", "1.0", "1.1", "1.2"])
    bx.minorticks_off()
    bx.set_xlim(60, 1.7e5)
    bx.set_ylim(0.78, 1.25)
    assert all(0.78 < M[(c, n)][k + "__paired_ratio_median"] < 1.25 for c in COLS for n in NS for k in (EST, CF))
    bx.set_xlabel("sample size $n$")
    bx.set_ylabel("column time / synthetic time")
    bx.set_title("(b) paired calls, median ratio", loc="left")
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)

    handles = [Line2D([], [], color=COLOR[c], marker=MARK[c], markersize=4.2, markeredgecolor=EDGE[c],
                      markeredgewidth=0.5, linewidth=1.2, label=NAME[c]) for c in COLS]
    handles += [Line2D([], [], color="black", marker="x", markersize=4.5, linestyle="none", markeredgewidth=0.9,
                       label="synthetic Gaussian"),
                Line2D([], [], color=REF, marker="o", markersize=4.2, linestyle="none", markerfacecolor=REF,
                       label="(b) search"),
                Line2D([], [], color=REF, marker="o", markersize=4.2, linestyle="none", markerfacecolor="white",
                       label="(b) closed form")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, handletextpad=0.4, columnspacing=1.2,
               borderaxespad=0.2)
    fig.tight_layout(rect=(0, 0.115, 1, 1), w_pad=1.6)
    save_pdf(fig, "real-column-search-time.pdf")

# %% [markdown]
# ### The numbers of the real-column paragraphs
#
# The populations are the five columns the samples were drawn from; the stored rows' column scale equals the
# population standard deviation recomputed here.

# %%
with gzip.open(RES / "real_column_populations.json.gz", "rt", encoding="utf-8") as fh:
    pops = json.load(fh)
POP = {c: np.asarray(pops[c], dtype=float) for c in COLS}
for c in COLS:
    sd = float(POP[c].std())
    assert abs(M[(c, 100)]["column_sd"] - sd) < 1e-9 * sd, c

allc = [(c, n) for c in COLS for n in NS]

r20 = [ratio(k) for k in allc]
put_group(STEM, "search_over_closed_form_range", {"low": min(r20), "high": max(r20)}, "the fiber then takes")
# The synthetic Gaussian sample timed beside the columns in this container, at n = 10^5.
r_syn5 = [ratio((c, 100000), True) for c in COLS]
put_group(STEM, "search_over_closed_form_synthetic_n100000_range", {"low": min(r_syn5), "high": max(r_syn5)},
          "from the raw sample over the four sizes, and")
pr = [paired(c, n, EST) for c, n in allc]
put_group(STEM, "paired_search_ratio_all_cells_range", {"low": min(pr), "high": max(pr)}, "generating function takes")

skew = {c: float(((POP[c] - POP[c].mean()) ** 3).mean() / POP[c].std() ** 3) for c in COLS}
assert max(skew, key=skew.get) == "california__AveOccup"
put_group(STEM, "population_skewness_range", {"low": min(skew.values()), "high": max(skew.values())},
          "population skewness runs from")
put_group(STEM, "population_rows", {c: POP[c].size for c in COLS},
          ["occupancy ($n =", "index ($n =", "area ($n =", "acid ($n ="])
draws = [100000 / POP[c].size for c in COLS]
put_group(STEM, "draws_per_row_n100000_range", {"low": min(draws), "high": max(draws)}, "each row is drawn about")

cf_paired = [paired(c, n, CF) for c, n in allc]
assert max(abs(x - 1.0) for x in cf_paired) < 0.01  # "within one percent", as a paired ratio
cf100 = [med(c, 100, CF) * US for c in COLS] + [med(c, 100, CF, True) * US for c in COLS]
put_group(STEM, "closed_form_n100_median_us_range", {"low": min(cf100), "high": max(cf100)},
          "in this container it takes")
cf5 = [med(c, 100000, CF) * US for c in COLS] + [med(c, 100000, CF, True) * US for c in COLS]
put_group(STEM, "closed_form_n100000_median_us_range", {"low": min(cf5), "high": max(cf5)},
          "\\mu$s at $n = 10^2$ and $")
iqr = []
for c in COLS:
    t = calls(c, 100, CF)
    q = np.percentile(t, [25, 75])
    iqr.append(100.0 * (q[1] - q[0]) / float(np.median(t)))
put_group(STEM, "closed_form_n100_iqr_over_median_pct_range", {"low": min(iqr), "high": max(iqr)},
          "on a column there spread by")
# "At n = 10^2 the closed form takes within 0.4 percent of its time on the synthetic sample": the largest distance
# of a column's paired closed-form ratio from one at n = 10^2, in percent, rounded up at one decimal.
dev100 = 100.0 * max(abs(paired(c, 100, CF) - 1.0) for c in COLS)
assert dev100 < min(iqr), (dev100, min(iqr))  # "so that difference is within the noise of a single call"
put_group(STEM, "closed_form_n100_paired_deviation_pct_bound", {"value": ceil_to(dev100, 1), "extremum": dev100},
          "the closed form takes within")
s100 = [med(c, 100, EST) for c in COLS]
put_group(STEM, "search_n100_median_s_range", {"low": min(s100), "high": max(s100)}, "the search takes")
a5 = [med(c, 100000, EST) for c in COLS]
put_group(STEM, "search_n100000_median_s_range", {"low": min(a5), "high": max(a5)}, "on every column and")
r_small = [ratio((c, n), control) for c in COLS for n in (100, 1000) for control in (False, True)]
put_group(STEM, "search_over_closed_form_n100_n1000_range", {"low": min(r_small), "high": max(r_small)},
          "its time is about")

cnt = {c: sum(M[(c, 100000)]["estimated_cgf_evaluations"].values()) for c in COLS}
cnt_ctl = {c: sum(M[(c, 100000)]["estimated_cgf_evaluations__control"].values()) for c in COLS}
assert len(set(cnt_ctl.values())) == 1
put(STEM, "synthetic_evaluations_n100000", next(iter(cnt_ctl.values())), "times the synthetic sample's")
cr = [cnt[c] / cnt_ctl[c] for c in COLS]
put_group(STEM, "evaluations_column_over_synthetic_n100000_range", {"low": min(cr), "high": max(cr)},
          "a column needs")
p5 = [paired(c, 100000, EST) for c in COLS]
put_group(STEM, "paired_search_ratio_n100000_range", {"low": min(p5), "high": max(p5)}, "its time there is")
most = max(cnt, key=cnt.get)
assert most == "california__AveOccup"
assert max(sum(M[k]["estimated_cgf_evaluations"].values()) for k in allc) == cnt[most]
put(STEM, "most_evaluations_n100000", cnt[most], "needs the most evaluations (")
put(STEM, "average_occupancy_paired_search_ratio_n100000", paired(most, 100000, EST),
    "evaluations ($2{,}181$) and takes")
# "The spread between columns follows the count of evaluations": over the 20 cells, the log of a column's count
# over the synthetic sample's against the log of its paired search ratio.
log_count = [np.log(sum(M[k]["estimated_cgf_evaluations"].values())
                    / sum(M[k]["estimated_cgf_evaluations__control"].values())) for k in allc]
log_time = [np.log(x) for x in pr]
count_time_corr = float(np.corrcoef(log_count, log_time)[0, 1])
assert count_time_corr > 0.9, count_time_corr
put(STEM, "evaluation_count_and_paired_search_log_correlation", count_time_corr, "follows the count of evaluations")

ln = np.log([1000, 10000, 100000])
sl_col = {c: float(np.polyfit(ln, np.log([med(c, n, EST) for n in NS[1:]]), 1)[0]) for c in COLS}
sl_ctl = {c: float(np.polyfit(ln, np.log([med(c, n, EST, True) for n in NS[1:]]), 1)[0]) for c in COLS}
put_group(STEM, "search_loglog_slope_range", {"low": min(sl_col.values()), "high": max(sl_col.values())},
          "the search's time is")
put_group(STEM, "synthetic_loglog_slope_by_column", sl_ctl, "timed with those columns it is")

# The run's slowing guard, recomputed from the stored calls. In every cell, no call of a member whose median call
# on that sample takes 10 ms or more is above 1.5 times that member's fastest call there (G1); at each size the
# synthetic sample's search median varies across the five cells by a factor of at most 1.10 (G2).
for (c, n), m in M.items():
    assert m["guard_G1"]["pass"] and m["guard_G4"]["pass"], (c, n)
    for k in (EST, CF, "wald", "catoni", "markov_threshold_fiber_given_mean"):
        for control in (False, True):
            t = calls(c, n, k, control)
            assert float(np.median(t)) < 0.01 or t.max() <= 1.5 * t.min(), (c, n, k, control)
for n in NS:
    ctl = [med(c, n, EST, True) for c in COLS]
    assert max(ctl) <= 1.10 * min(ctl), n
print(json.dumps(NUMBERS[STEM], indent=1)[-2500:])

# %% [markdown]
# ## Quantile-curve traceability of the fiber boundary
#
# The stored record holds the implicit-function trace (method A) and the grid of root-finds (method B) at the
# 50 levels of the grid, the trace's native steps, and the two methods' wall-clock times at the two grid sizes.
# The method A curve is drawn through its stored values at the 50 grid levels (the run drew its dense output at
# 400 levels; those values were not stored). The closed-form reference is evaluated on 400 levels.

# %%
QSTEM = "quantile-curve-traceability-fiber-boundary"
qc = load("quantile_curve_trace.json")
x_bar, N_DATA, SIGMA, SEED = qc["x_bar"], qc["n_data"], qc["sigma"], qc["seed"]
ALPHA_MIN, ALPHA_MAX, N_GRID = qc["alpha_min"], qc["alpha_max"], qc["n_grid"]
alpha_grid = np.asarray(qc["alpha_grid"], dtype=float)
theta_A_at_grid = np.asarray(qc["method_A"]["theta_plus_at_grid"], dtype=float)
theta_B_at_grid = np.asarray(qc["method_B"]["theta_plus_at_grid"], dtype=float)
trajectory_A = qc["trajectory"]
OKABE_ITO = {"orange": "#E69F00", "skyblue": "#56B4E9", "bluishgreen": "#009E73", "yellow": "#F0E442",
             "blue": "#0072B2", "vermillion": "#D55E00", "reddishpurple": "#CC79A7", "black": "#000000"}


def theta_plus_closed(alpha: float) -> float:
    """theta^+(alpha) = x_bar + sigma * sqrt(2 log(1/alpha) / n), the Gaussian closed form."""
    return x_bar + SIGMA * float(np.sqrt(2.0 * np.log(1.0 / alpha) / N_DATA))


def partial_theta_g(theta: float) -> float:
    """partial g / partial theta = - n (x_bar - theta) / sigma^2."""
    return -N_DATA * (x_bar - theta) / SIGMA**2


# The paper includes this figure at 0.95 of its 6.5 in text width (6.175 in). Drawn 6.1 in wide it prints at
# scale 1.012, so its 8 pt text prints at 8.1 pt; markers and lines are sized for that scale. Each legend sits
# in its panel's lower left, where no curve runs, and the panels draw no grid, so no line runs under a legend.
# Alpha is the miscoverage level, so the axes read "level alpha".
with plt.rc_context():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.8))
    ax1 = axes[0]
    ax1.plot(alpha_grid, theta_A_at_grid - x_bar, color=OKABE_ITO["vermillion"], lw=0.9,
             label="Method A (trace)")
    ax1.plot(alpha_grid, theta_B_at_grid - x_bar, marker="o", ls="", ms=2.6, color=OKABE_ITO["blue"],
             label=f"Method B (grid, $K={N_GRID}$)", markerfacecolor="none", markeredgewidth=0.6)
    alpha_dense = np.logspace(np.log10(ALPHA_MIN), np.log10(ALPHA_MAX), 400)
    ax1.plot(alpha_dense, np.array([theta_plus_closed(a) for a in alpha_dense]) - x_bar,
             color=OKABE_ITO["black"], lw=0.35, ls="--", alpha=0.5, label="closed form")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"level $\alpha$")
    ax1.set_ylabel(r"Boundary $\theta^+(\alpha) - \bar X_n$")
    ax1.legend(frameon=False, loc="lower left")

    ax2 = axes[1]
    p_theta_grid = np.array([partial_theta_g(float(t)) for t in theta_A_at_grid])
    ax2.plot(alpha_grid, p_theta_grid, color=OKABE_ITO["bluishgreen"], lw=0.8,
             label=r"$\partial_\theta g$ (closed form)")
    ax2.plot(trajectory_A["alpha"], trajectory_A["partial_theta_g"], marker="s", ms=2.3, ls="",
             color=OKABE_ITO["orange"], label="ODE step Jacobians", markerfacecolor="none", markeredgewidth=0.6)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    # The y-axis spans less than a decade, where matplotlib would label minor ticks as 2x10^1 and 3x10^1:
    # plain labels at round values inside the axis instead.
    lo, hi = ax2.get_ylim()
    yt = [m * 10.0**k for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
          for m in (1, 1.5, 2, 3, 5, 7) if lo <= m * 10.0**k <= hi]
    ax2.set_yticks(yt, [f"{v:g}" for v in yt])
    ax2.tick_params(axis="y", which="minor", left=False, labelleft=False)
    ax2.set_xlabel(r"level $\alpha$")
    ax2.set_ylabel(r"$\partial_\theta g$")
    ax2.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    save_pdf(fig, "quantile_curve.pdf")

# %%
wall_A = qc["method_A"]["wall_clock_seconds"]
wall_B = qc["method_B"]["wall_clock_seconds"]
h = qc["headline"]
assert h["wall_clock_A_trace"] == wall_A and h["wall_clock_A"] == wall_A and h["wall_clock_B"] == wall_B
eval_large, wall_B_large = h["wall_clock_A_eval_large"], h["wall_clock_B_large"]
total_large = wall_A + eval_large
assert total_large == h["wall_clock_A_total_large"]
speed_small, speed_large = wall_B / wall_A, wall_B_large / total_large
assert speed_small == h["speedup_B_over_A_K50"] and speed_large == h["speedup_B_over_A_large"]

walltime = "\n".join([
    r"\begin{tabular}{lrrr}",
    r"\toprule",
    r"                    & Method~A (ms)~$\downarrow$ & Method~B (ms)~$\downarrow$ & speedup B/A \\",
    r"\midrule",
    rf"$K = {N_GRID}$            &  ${wall_A * MS:.2f}$       &  ${wall_B * MS:.2f}$       &  ${speed_small:.2f}\times$  \\",
    rf"$K = {h['K_large']}$          &  ${total_large * MS:.2f}$ (${wall_A * MS:.2f}$ trace $+$ ${eval_large * MS:.2f}$ eval)"
    rf" &  ${wall_B_large * MS:.1f}$ &  ${speed_large:.1f}\times$ \\",
    r"\bottomrule",
    r"\end{tabular}",
])
write_table("quantile_curve_walltime.tex", walltime)

put(QSTEM, "alpha_sweep_upper_end", ALPHA_MAX, "the sweep covers")
assert trajectory_A["alpha_0"] == ALPHA_MAX
put(QSTEM, "anchor_level", trajectory_A["alpha_0"], "\\alpha_0=")
put(QSTEM, "grid_over_trace_speedup_large_grid", speed_large,
    ["the dense-output trace is", "the implicit-function trace runs"])
put(QSTEM, "trace_over_grid_time_small_grid", wall_A / wall_B, "grid method a is $\\sim")
put(QSTEM, "trace_native_steps", trajectory_A["n_steps"], "the rk45 trace takes")
print(json.dumps(NUMBERS[QSTEM], indent=1))

# %% [markdown]
# ## Predictive-interval head-to-head against split-conformal
#
# Thirty-six configurations: two datasets, three regimes, two training-set sizes and three nominal levels. Each
# stored configuration carries the two methods' coverage with its BCa bootstrap interval, their mean widths and
# the calibration residuals' standard deviation.
#
# A coverage is resolved below nominal when its BCa interval lies wholly below the nominal level. The count of
# such configurations prints in this section and again in the main text's related work, so its record names
# both files.

# %%
PSTEM = "predictive-interval-head-to-head"
MAIN_TEXT = "confidence_with_information_submission"  # the stem of the main text
bench_pi = load("predictive_interval_cells.json")
cells = bench_pi["rows"]
assert len(cells) == 36
A_HEAD = 0.1  # the figure's nominal level: the middle level of the grid


def pick(ds: str, reg: str) -> dict:
    """The configuration at the largest training-set size of a dataset and regime, at the level A_HEAD."""
    cand = [r for r in cells if r["dataset"] == ds and r["regime"] == reg and abs(r["alpha"] - A_HEAD) < 1e-9]
    return max(cand, key=lambda r: r["n_train"])


# The paper includes this figure at 0.98 of its 6.5 in text width (6.37 in): drawn at that width it prints at
# scale 1, so its 8 pt text prints at 8 pt. Each coverage is printed beside its marker on the outer side, and
# each width above its bar. A coverage within 0.03 of the nominal level moves to the side of the dashed line
# it lies on, so the line never crosses its digits. The headroom of the width panels follows the tallest bar.
C_EX, C_SC = OKABE_ITO["vermillion"], OKABE_ITO["blue"]
with plt.rc_context():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "axes.grid": False, "pdf.fonttype": 42})
    datasets = sorted({r["dataset"] for r in cells})
    regimes = ["iid", "covshift", "heavytail"]
    reg_label = {"iid": "exchangeable", "covshift": "covariate shift", "heavytail": "heavy tail"}
    ds_label = {"diabetes": "diabetes", "california_housing": "California-housing"}
    fig, axes = plt.subplots(2, len(datasets), figsize=(6.37, 4.4), squeeze=False)
    for j, ds in enumerate(datasets):
        picks = {reg: pick(ds, reg) for reg in regimes}
        xs = np.arange(len(regimes))

        axc = axes[0, j]
        for sgn, m, col, fmt in ((-1, "mci", C_EX, "o"), (+1, "conf", C_SC, "s")):
            v = [picks[r][f"cov_{m}"] for r in regimes]
            lo = [picks[r][f"cov_{m}_ci"][0] for r in regimes]
            hi = [picks[r][f"cov_{m}_ci"][1] for r in regimes]
            err = np.array([[a - b for a, b in zip(v, lo, strict=True)], [b - a for a, b in zip(v, hi, strict=True)]])
            axc.errorbar(xs + sgn * 0.09, v, yerr=err, fmt=fmt, color=col, capsize=3, lw=1.4)
            for x, val in zip(xs + sgn * 0.09, v, strict=True):
                va, dy = "center", 0.0
                if abs(val - (1 - A_HEAD)) < 0.03:
                    va, dy = ("bottom", 1.5) if val > (1 - A_HEAD) + 0.005 else ("top", -3.0)
                axc.annotate(f"{val:.2f}", (x, val), xytext=(sgn * 6.0, dy), textcoords="offset points",
                             ha="left" if sgn > 0 else "right", va=va, fontsize=8, color=col)
        axc.axhline(1 - A_HEAD, color=OKABE_ITO["black"], ls="--", lw=0.9, zorder=0)
        axc.set_xticks(xs)
        axc.set_xticklabels([reg_label[r] for r in regimes])
        axc.set_ylim(0.5, 1.07)
        axc.set_xlim(-0.5, 2.5)
        if j == 0:
            axc.set_ylabel("marginal predictive coverage")
        axc.set_title(ds_label[ds])

        axw = axes[1, j]
        w_mci = [picks[r]["width_mci"] if np.isfinite(picks[r]["width_mci"]) else np.nan for r in regimes]
        w_conf = [picks[r]["width_conf"] if np.isfinite(picks[r]["width_conf"]) else np.nan for r in regimes]
        b1 = axw.bar(xs - 0.17, w_mci, width=0.32, color=C_EX, alpha=0.9)
        b2 = axw.bar(xs + 0.17, w_conf, width=0.32, color=C_SC, alpha=0.9)
        for bars, vals in ((b1, w_mci), (b2, w_conf)):
            for rect, val in zip(bars, vals, strict=True):
                if np.isfinite(val):
                    axw.annotate(f"{val:.2f}", (rect.get_x() + rect.get_width() / 2, val), xytext=(0, 2.0),
                                 textcoords="offset points", ha="center", va="bottom", fontsize=8)
        axw.set_xticks(xs)
        axw.set_xticklabels([reg_label[r] for r in regimes])
        axw.set_xlim(-0.5, 2.5)
        axw.set_ylim(0, max(x for x in w_mci + w_conf if np.isfinite(x)) * 1.18)
        if j == 0:
            axw.set_ylabel("mean interval width")
    handles = [Line2D([], [], marker="o", color=C_EX, lw=1.4, ls="", label="exact radius"),
               Line2D([], [], marker="s", color=C_SC, lw=1.4, ls="", label="split-conformal"),
               Line2D([], [], color=OKABE_ITO["black"], ls="--", lw=0.9, label=f"nominal {1 - A_HEAD:.2f}")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save_pdf(fig, "coverage_width.pdf")

# %%
nominal = pick("diabetes", "iid")["nominal_cov"]
exch = [r for r in cells if r["regime"] == "iid"]
nonexch = [r for r in cells if r["regime"] != "iid"]
assert len(exch) == 12 and len(nonexch) == 24
put_group(PSTEM, "nominal_levels_alpha", {f"level_{i + 1}": a for i, a in enumerate(bench_pi["alpha_grid"])},
          "three nominal levels")
dev = max(abs(r["cov_conf"] - r["nominal_cov"]) for r in exch)
put_group(PSTEM, "split_conformal_exchangeable_deviation_bound", {"value": ceil_to(dev, 2), "extremum": dev},
          "covers within")
assert all(r["cov_mci"] > r["nominal_cov"] for r in exch)  # the exact radius over-covers under exchangeability
ratios = sorted(r["width_ratio_mci_over_conf"] for r in exch)
put_group(PSTEM, "width_ratio_exchangeable_range",
          {"low": ratios[0], "high": ratios[-2], "remaining_configuration": ratios[-1]}, "interval is between")
widest = max(exch, key=lambda r: r["width_ratio_mci_over_conf"])
put(PSTEM, "widest_configuration_residual_sd", widest["sigma_hat_cal"], "residuals have standard deviation")
# "13.7 against 0.59 to 0.80 in the other 11": the other exchangeable configurations, whose smallest and
# largest residual standard deviations the sentence prints at nearest rounding.
others_sd = [r["sigma_hat_cal"] for r in exch if r is not widest]
assert len(others_sd) == 11
put_group(PSTEM, "residual_sd_other_exchangeable_range", {"low": min(others_sd), "high": max(others_sd)},
          "$13.7$ against")
short_shift = max(r["nominal_cov"] - r["cov_conf"] for r in cells if r["regime"] == "covshift")
short_heavy = max(r["nominal_cov"] - r["cov_conf"] for r in cells if r["regime"] == "heavytail")
# "its largest shortfall below nominal is 0.20 on the shifted regime and 0.33 on the heavy-tailed one": the
# sentence states the two extremes themselves, so each is recorded as the extremum, read at nearest rounding.
put(PSTEM, "split_conformal_largest_shortfall_shifted", short_shift, "its largest shortfall below nominal is $")
put(PSTEM, "split_conformal_largest_shortfall_heavy_tail", short_heavy, "on the shifted regime and")
short_exact = max(r["nominal_cov"] - r["cov_mci"] for r in nonexch)
put_group(PSTEM, "exact_radius_shortfall_bound", {"value": ceil_to(short_exact, 2), "extremum": short_exact},
          "falls at most")
assert all(r["cov_mci"] > r["cov_conf"] for r in nonexch)  # the higher coverage in all 24 configurations
# "resolved below nominal in 23 of the 24 configurations", in this section and in the main text's related
# work: split-conformal's coverage whose BCa interval lies wholly below nominal.
resolved_below = [r for r in nonexch if r["cov_conf_ci"][1] < r["nominal_cov"]]
assert len(resolved_below) == 23  # the one left is a shifted configuration whose interval reaches nominal
put_group(PSTEM, "split_conformal_resolved_below_nominal_count",
          {"count": len(resolved_below), "configurations": len(nonexch)}, "is resolved below nominal in $",
          within=(MAIN_TEXT,))
assert all(r["width_conf"] < r["width_mci"] for r in exch)  # split-conformal narrower in every exchangeable one
put(PSTEM, "nominal_coverage", nominal, "at nominal level")
put(PSTEM, "figure_level", A_HEAD, "($\\alpha =")
assert A_HEAD == bench_pi["alpha_grid"][1]


def half_widths(ds: str) -> list[float]:
    """Half the length of the BCa interval of every coverage error bar of the figure, for one dataset."""
    out = []
    for reg in ("iid", "covshift", "heavytail"):
        r = pick(ds, reg)
        for m in ("mci", "conf"):
            lo, hi = r[f"cov_{m}_ci"]
            out.append((hi - lo) / 2.0)
    return out


hw_d, hw_c = max(half_widths("diabetes")), max(half_widths("california_housing"))
put_group(PSTEM, "diabetes_coverage_interval_half_width_bound", {"value": ceil_to(hw_d, 2), "extremum": hw_d},
          "has half-width below")
put_group(PSTEM, "california_coverage_interval_half_width_bound", {"value": ceil_to(hw_c, 2), "extremum": hw_c},
          "test set) and below")
print(json.dumps(NUMBERS[PSTEM], indent=1))

# %% [markdown]
# ## The supplement's opening paragraph
#
# The large-sample comparison runs on the columns with the most rows; its largest sample size is read from the
# stored per-cell rows of that comparison.

# %%
ASTEM = "confidence_with_information_eval"
large_rows_path = ROOT / "results" / "real_bounded_mean_followup" / "real_columns_per_cell.jsonl.gz"
with gzip.open(large_rows_path, "rt", encoding="utf-8") as fh:
    large_rows = [json.loads(line) for line in fh if line.strip()]
cmp_rows = [r for r in large_rows if r["config"].get("group") == "cmp"]
n_max = max(int(r["config"]["n"]) for r in cmp_rows)
assert len({r["config"]["law"] for r in cmp_rows if int(r["config"]["n"]) == n_max}) == 5
put(ASTEM, "large_sample_comparison_largest_n", n_max, "five real columns out to $n =")
print(json.dumps(NUMBERS[ASTEM], indent=1))

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
