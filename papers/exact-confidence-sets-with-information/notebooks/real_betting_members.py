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
# # The betting-side members on eight real columns, and off-policy value on two real tables
#
# This notebook draws the figures, writes the results table and records the numbers of the
# paper's sections "The betting-side members on eight real columns" and "Off-policy value on two
# real tables", and draws the main text's off-policy figure. It reads only the stored results in
# `../results/real_betting_members/`; it runs no experiment and needs no GPU. It finishes in about
# ten seconds on a CPU.
#
# Figures go to `../figures/real_betting_members/`, saved without a timestamp, so a rerun with the
# versions pinned in `../requirements.txt` writes the same bytes. The table goes to
# `../tables/real_betting_members/` as its `tabular` alone. Every number the paper prints in these
# sections is written to `../results/numbers_real_betting_members.json` at full precision, with the
# words printed just before it (`at`) and the part of the paper that prints it (`_in`), so a value
# counts only where the paper reports it.
#
# The stored results are the per-configuration rows of the run (one row per column and sample size
# for the betting members and the composition, one per table, target and sample size for the
# off-policy rows), the mean width of the randomized extremal two-point bet on its own paths, the
# grids of candidate means of the recorded threshold tables, and two reads made on the redrawn paths
# of the run: the binary column's lower end and the fall on average occupancy at n = 100.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import json
import math
import re
import statistics
from pathlib import Path

import matplotlib
import numpy as np  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
from main_figures_style import METHOD_COLOR, METHOD_LABEL  # noqa: E402

TOPIC = "real_betting_members"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/<topic>/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_rows_gz(name: str) -> list[dict]:
    """Stored per-configuration rows (gzipped JSON lines), in the order the run wrote them."""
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
ROWS = {r["cell_id"]: r for r in load_rows_gz("betting_members_per_cell.jsonl.gz")}
EXTREMAL = {(e["column"], e["n"]): e for e in load("extremal_bet_widths.json")["rows"]}
GRIDS = load("threshold_table_mean_grids.json")["grids"]
MECH = (RES / "binary_column_mechanism_reads.txt").read_text(encoding="utf-8")
ROUTES = (RES / "failing_reading_routes.txt").read_text(encoding="utf-8")
assert all(r["exit_status"] == "ok" for r in ROWS.values())
print(len(ROWS), "rows;", len(EXTREMAL), "extremal-bet widths;", len(GRIDS), "threshold-table grids")

# %% [markdown]
# ## Figure styles
#
# Every panel with sample size on its x-axis spreads the eight columns side by side around each n
# in a fixed order (and, where a panel carries two series per column, the pair side by side), so no
# marker covers another; the x-axis is the sample size alone. Each figure is drawn at the width it
# prints at (6.5 in), so its 8-point labels print at 8 points.

# %%
FS = 8
COLUMNS = (  # key, label, colour, marker (the same as the bounded-mean section's figures)
    ("ca_houseage", "dwelling age", "#0072B2", "o"),
    ("ca_medinc", "median income", "#E69F00", "s"),
    ("ca_population", "block population", "#D55E00", "^"),
    ("ca_aveoccup", "average occupancy", "#CC79A7", "v"),
    ("diabetes_target", "diabetes target", "#009E73", "D"),
    ("covtype_pool1", "high elevation (binary)", "#7F7F7F", "P"),
    ("wine_malic_acid", "malic acid", "#56B4E9", "X"),
    ("bc_mean_area", "mean nucleus area", "#F0E442", "*"),
)
MEMBERS = ("composition", "hedged", "prpl_eb", "maurer_pontil", "hoeffding")
# keyed to the main text's tail-regime figure (hedged capital black, PrPl-EB sky blue, Maurer-Pontil pink,
# Hoeffding orange), so no color carries two roles across the main-text figures; the composition, absent
# there, is grey
MEMBER_COLOR = {"composition": "#7F7F7F",
                **{m: METHOD_COLOR[m] for m in MEMBERS if m != "composition"}}
MEMBER_MARK = {"composition": "o", "hedged": "D", "prpl_eb": "s", "maurer_pontil": "^", "hoeffding": "v"}
MEMBER_LABEL = {"composition": "composition", "hedged": "hedged capital",
                "prpl_eb": METHOD_LABEL["prpl_eb"],
                "maurer_pontil": "Maurer–Pontil", "hoeffding": "Hoeffding"}
COL_STEP = 0.032       # decades between neighbouring columns within an n group
PAIR_STEP = 0.010      # decades between the two series of one column


def _x(n: float, k: int, j: int = 0, pairs: int = 1, step: float = COL_STEP, pair: float = PAIR_STEP) -> float:
    """Sample size n spread by column index k (0..7) and, for paired series, by j in {0, 1}."""
    off = (k - 3.5) * step
    if pairs == 2:
        off += (j - 0.5) * pair
    return n * 10 ** off


def _style(col: str, mk: str, hollow: bool = False) -> dict:
    s = dict(color=col, marker=mk, ms=3.8, mec="0.15", mew=0.5, lw=0.8)
    if hollow:
        s.update(mfc="white", ls=":")
    return s


def _ref(ax) -> None:
    ax.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)


def _logy(ax, ticks, lim) -> None:
    ax.set_yscale("log")
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="minor", length=0)
    ax.set_ylim(*lim)


def _nx(ax, ns, lim) -> None:
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlim(*lim)
    ax.set_xlabel(r"$n$", fontsize=FS)


def _finish(fig, axes, out: str, bottom: float = 0.16, extra=None) -> None:
    handles = [Line2D([], [], **_style(col, mk)) for _, _, col, mk in COLUMNS]
    labels = [lab for _, lab, _, _ in COLUMNS]
    y0 = 0.0
    if extra:
        fig.legend([h for h, _ in extra], [lab for _, lab in extra], loc="lower center", ncol=len(extra),
                   fontsize=FS, frameon=False, handlelength=1.6, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
        y0 = 0.055
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=FS, frameon=False,
               handlelength=1.6, columnspacing=1.2, bbox_to_anchor=(0.5, y0))
    for ax in axes:
        ax.tick_params(labelsize=FS)
    fig.tight_layout(rect=(0, bottom, 1, 1))
    save_pdf(fig, out)


def _fill_handles(line=True) -> list:
    keys = []
    for hollow in (False, True):
        st = _style("black", "o", hollow=hollow)
        if not line:
            st = {k: v for k, v in st.items() if k not in ("ls", "lw")}
            st["ls"] = "none"
        keys.append(Line2D([], [], **st))
    return keys


# %% [markdown]
# ## The matched ledger and the Kelly cap
#
# (a) Width of hedged capital over the width of the two-horse ledger on hedged capital's
# horizon-tuned rate clipped at the full admissible range, both read at the final sample,
# n in {25, 50, 100}, alpha = 0.05. (b) The same ratio with both read at their running maxima,
# n in {25, 50, 100, 1000}. (c) Width of hedged capital over the Kelly-capped member's, both at
# their running maxima, at n = 100 and 1000, alpha = 0.05 (filled) and alpha = 0.001 (open).

# %%
def ledger(rows: dict) -> None:
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(6.5, 3.3))
    for k, (key, _, col, mk) in enumerate(COLUMNS):
        ns = (25, 50, 100)
        ra = [rows[f"led:{key}:{n}"]["measurements"]["ratios"]["hedged_end_over_tk99_end|a0.05|interp"]["ratio"]
              for n in ns]
        ax_a.plot([_x(n, k) for n in ns], ra, **_style(col, mk))
        print(f"ledger(a) {key}: hedged/full-range at the final sample, n {ns}: {['%.4f' % x for x in ra]}")
        nb = (25, 50, 100, 1000)
        rb = [rows[f"led:{key}:{n}"]["measurements"]["ratios"]["hedged_rm_over_tk99_sup|a0.05|interp"]["ratio"]
              for n in nb]
        ax_b.plot([_x(n, k, step=0.07 if n == 1000 else COL_STEP) for n in nb], rb, **_style(col, mk))
        print(f"ledger(b) {key}: hedged/full-range at the running maxima, n {nb}: {['%.4f' % x for x in rb]}")
        for j, (a, hollow) in enumerate((("0.05", False), ("0.001", True))):
            nc = (100, 1000)
            rc = [rows[f"led:{key}:{n}"]["measurements"]["ratios"][f"hedged_rm_over_kcap_sup|a{a}|interp"]["ratio"]
                  for n in nc]
            ax_c.plot([_x(n, k, j, 2, step=0.075, pair=0.03) for n in nc], rc, **_style(col, mk, hollow=hollow))
            print(f"ledger(c) {key} alpha={a}: hedged/Kelly-capped, n {nc}: {['%.4f' % x for x in rc]}")
    _nx(ax_a, (25, 50, 100), (17, 150))
    _nx(ax_b, (25, 50, 100, 1000), (17, 1900))
    _nx(ax_c, (100, 1000), (48, 2100))
    for ax in (ax_a, ax_b, ax_c):
        _ref(ax)
        _logy(ax, [0.9, 1.0, 1.2, 1.5, 1.8], (0.83, 1.95))
    ax_a.set_ylabel("hedged capital / matched ledger", fontsize=FS)
    ax_a.set_title("(a) final sample", fontsize=FS, loc="left")
    ax_b.set_ylabel("hedged capital / matched ledger", fontsize=FS)
    ax_b.set_title("(b) running maximum", fontsize=FS, loc="left")
    ax_c.set_ylabel("hedged capital / Kelly-capped", fontsize=FS)
    ax_c.set_title("(c) Kelly cap", fontsize=FS, loc="left")
    fk = _fill_handles()
    _finish(fig, (ax_a, ax_b, ax_c), "real_betting_ledger.pdf", bottom=0.2,
            extra=[(fk[0], r"(c) $\alpha = 0.05$"), (fk[1], r"(c) $\alpha = 0.001$")])


ledger(ROWS)

# %% [markdown]
# ## The adaptive rates
#
# Width of each adaptive member over hedged capital's, both at their running maxima, n in
# {25, 50, 100}, alpha = 0.05: (a) the growth-adaptive schedule, (b) the wealth-lower-bound
# schedule, c = 1/2 filled and c = 3/4 open, (c) the near-optimality rate truncated to the
# admissible range.

# %%
def adaptive(rows: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.3), sharey=True)
    ns = (25, 50, 100)
    for ax, names, title in zip(axes, (("agrapa50", "agrapa75"), ("lbow50", "lbow75"), ("sr_trunc",)),
                                ("(a) growth-adaptive", "(b) wealth lower bound", "(c) near-optimality, truncated"),
                                strict=True):
        for k, (key, _, col, mk) in enumerate(COLUMNS):
            for j, name in enumerate(names):
                rr = [rows[f"led:{key}:{n}"]["measurements"]["ratios"][f"{name}_over_hedged_rm|a0.05|interp"]["ratio"]
                      for n in ns]
                ax.plot([_x(n, k, j, len(names), pair=0.016) for n in ns], rr, **_style(col, mk, hollow=(j == 1)))
                print(f"adaptive {name} {key}: member/hedged, n {ns}: {['%.4f' % x for x in rr]}")
        _ref(ax)
        _nx(ax, ns, (17, 150))
        ax.set_title(title, fontsize=FS, loc="left")
        _logy(ax, [0.7, 0.8, 0.9, 1.0, 1.1, 1.2], (0.67, 1.27))
    axes[0].set_ylabel("member / hedged capital", fontsize=FS)
    fk = _fill_handles()
    _finish(fig, axes, "real_betting_adaptive.pdf", bottom=0.2,
            extra=[(fk[0], r"(a, b) $c = 1/2$"), (fk[1], r"(a, b) $c = 3/4$")])


adaptive(ROWS)

# %% [markdown]
# ## The composition, the Gaussian-efficient interval and the certified thresholds
#
# (a) Width of hedged capital over the composition's, alpha = 0.05, n in {25, 100, 300, 1000};
# filled where the column is read (at least 90 percent of the composition's intervals inside the
# tables' range of means), open where it is not. (b) Width of the randomized (filled) and
# deterministic (open) Gaussian-efficient interval over the composition's, on the same paths.
# (c) At n = 100, the deterministic calibration's width over the certified member's, for the
# Gaussian-efficient statistic and for target recalculation, on the columns read.

# %%
def composition(rows: dict) -> None:
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(6.5, 3.3),
                                           gridspec_kw={"width_ratios": [1.0, 1.0, 0.9]})
    ns = (25, 100, 300, 1000)
    for k, (key, _, col, mk) in enumerate(COLUMNS):
        ms = [rows[f"comp:{key}:{n}"]["measurements"] for n in ns]
        ra = [m["ratios"]["hedged_over_composition|a0.05|interp"]["ratio"] for m in ms]
        read = [m["domain_touch_frac"]["composition|a0.05"] <= 0.10 for m in ms]
        xs = [_x(n, k, step=0.045) for n in ns]
        ax_a.plot(xs, ra, color=col, lw=0.8, zorder=1)
        bare = {kk: v for kk, v in _style(col, mk).items() if kk not in ("ls", "lw")}
        for x, y, rd in zip(xs, ra, read, strict=True):
            ax_a.plot([x], [y], ls="none", **({**bare, "mfc": "white"} if not rd else bare), zorder=3)
        print(f"comp(a) {key}: hedged/composition, n {ns}: {['%.4f' % x for x in ra]}, read {read}")
        for j, (name, hollow) in enumerate((("ge_rand", False), ("ge_det", True))):
            rb = [m["ratios"][f"{name}_over_composition|interp"]["ratio"] for m in ms]
            ax_b.plot([_x(n, k, j, 2, step=0.045, pair=0.016) for n in ns], rb, **_style(col, mk, hollow=hollow))
            print(f"comp(b) {key}: {name}/composition, n {ns}: {['%.4f' % x for x in rb]}")
        m100 = rows[f"comp:{key}:100"]["measurements"]
        for g, (kind, tag) in enumerate((("ge", "certified_ge"), ("star", "certified_star"))):
            if m100["domain_touch_frac"][tag] <= 0.10:
                r = m100["ratios"][f"{kind}_det_grid_over_certified_{kind}|interp"]["ratio"]
                ax_c.plot([g + (k - 3.5) * 0.075], [r], ls="none", **bare)
                print(f"comp(c) {key}: {kind} deterministic/certified at n = 100: {r:.4f}")
    _nx(ax_a, ns, (15, 1700))
    _nx(ax_b, ns, (15, 1700))
    _ref(ax_a)
    _ref(ax_b)
    _ref(ax_c)
    ax_a.set_ylabel("hedged capital / composition", fontsize=FS)
    ax_a.set_title(r"(a) $\alpha = 0.05$", fontsize=FS, loc="left")
    _logy(ax_a, [1.0, 1.1, 1.2, 1.3, 1.4], (0.97, 1.47))
    ax_b.set_ylabel("Gaussian-efficient / composition", fontsize=FS)
    ax_b.set_title("(b) on the same paths", fontsize=FS, loc="left")
    _logy(ax_b, [0.4, 0.6, 0.8, 1.0], (0.39, 1.12))
    ax_c.set_xlim(-0.55, 1.55)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Gaussian-\nefficient", "target re-\ncalculation"])
    ax_c.set_ylabel("deterministic / certified", fontsize=FS)
    ax_c.set_title(r"(c) $n = 100$", fontsize=FS, loc="left")
    _logy(ax_c, [1.0, 1.1, 1.2, 1.3], (0.98, 1.32))
    fa = _fill_handles(line=False)
    fb = _fill_handles()
    _finish(fig, (ax_a, ax_b, ax_c), "real_betting_composition.pdf", bottom=0.2,
            extra=[(fa[0], "(a) read"), (fa[1], "(a) outside the range"), (fb[0], "(b) randomized"),
                   (fb[1], "(b) deterministic")])


composition(ROWS)

# %% [markdown]
# ## Off-policy value: the main text's figure
#
# (a) Mean interval width on the policy-value scale against the logged sample size, cover type,
# overlap w_max = 7/3: five members, inverse-propensity (solid) and doubly robust with the
# cross-fit per-action outcome model (dashed); the narrowest pairing at each n is ringed.
# (b) Doubly robust width over inverse-propensity width per member at w_max = 7/3, cover type
# (filled) and digits (open). (c) Width of each member over hedged capital's in all 32
# configurations (two tables, two overlaps, four estimands, two horizons).

# %%
def ope(rows: dict) -> None:
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(6.5, 3.2), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
    ns = (100, 1000)
    mdodge = {m: (i - 2) * 0.075 for i, m in enumerate(MEMBERS)}
    est = {"ips": "-", "dr_mean": "--"}
    widths = {}
    for m in MEMBERS:
        for j, (e, ls) in enumerate(est.items()):
            ys = [rows[f"ope:covtype:A:{n}"]["measurements"]["estimands"][e][m]["width_psi"]["mean"] for n in ns]
            widths[(m, e)] = ys
            xs = [n * 10 ** (mdodge[m] + (j - 0.5) * 0.026) for n in ns]
            ax_a.plot(xs, ys, ls=ls, marker=MEMBER_MARK[m], color=MEMBER_COLOR[m], lw=1.3, ms=4.2,
                      mfc=MEMBER_COLOR[m], mec=MEMBER_COLOR[m], mew=0.9)
            print(f"ope(a) covtype A {m} {e}: widths {['%.4f' % y for y in ys]}")
    for i, n in enumerate(ns):
        (m_b, e_b) = min(widths, key=lambda me: widths[me][i])
        y = widths[(m_b, e_b)][i]
        j = list(est).index(e_b)
        x = n * 10 ** (mdodge[m_b] + (j - 0.5) * 0.026)
        ax_a.plot([x], [y], marker="o", ms=11, mfc="none", mec="black", mew=0.9, ls="none", zorder=5)
        print(f"ope(a) narrowest pairing at n = {n}: {e_b} under {m_b}, width {y:.4f}")
    ax_a.set_xscale("log")
    ax_a.set_xticks(ns)
    ax_a.set_xticklabels([str(n) for n in ns])
    ax_a.xaxis.set_minor_formatter(NullFormatter())
    ax_a.tick_params(axis="x", which="minor", length=0)
    ax_a.set_xlim(52, 2050)
    _logy(ax_a, [0.05, 0.1, 0.2, 0.5, 1.0, 1.5], (0.042, 2.1))
    ax_a.set_xlabel(r"logged sample size $n$", fontsize=FS)
    ax_a.set_ylabel("mean width (policy-value scale)", fontsize=FS)
    ax_a.set_title("(a) cover type", fontsize=FS, loc="left")
    rdodge = {m: (i - 2) * 0.12 for i, m in enumerate(MEMBERS)}
    for m in MEMBERS:
        for j, tb in enumerate(("covtype", "digits")):
            rr = [rows[f"ope:{tb}:A:{n}"]["measurements"]["dr_over_ips"][f"dr_mean|{m}"]["ratio"] for n in ns]
            xs = [n * 10 ** (rdodge[m] + (j - 0.5) * 0.065) for n in ns]
            ax_b.plot(xs, rr, ls="-", marker=MEMBER_MARK[m], color=MEMBER_COLOR[m], lw=1.3, ms=4.2,
                      mfc=MEMBER_COLOR[m] if j == 0 else "white", mec=MEMBER_COLOR[m], mew=0.9)
            print(f"ope(b) {tb} A {m}: DR/IPS, n {ns}: {['%.4f' % x for x in rr]}")
    ax_b.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)
    ax_b.set_xscale("log")
    ax_b.set_xticks(ns)
    ax_b.set_xticklabels([str(n) for n in ns])
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.tick_params(axis="x", which="minor", length=0)
    ax_b.set_xlim(48, 2150)
    _logy(ax_b, [0.8, 1.0, 1.5, 2.0, 2.5], (0.76, 2.9))
    ax_b.set_xlabel(r"logged sample size $n$", fontsize=FS)
    ax_b.set_ylabel("doubly robust / inverse-propensity", fontsize=FS)
    ax_b.set_title("(b) both tables", fontsize=FS, loc="left")
    allr = []
    for i, m in enumerate(("composition", "prpl_eb", "maurer_pontil", "hoeffding")):
        vals = []
        for tb in ("covtype", "digits"):
            for tg in ("A", "B"):
                for n in ns:
                    E = rows[f"ope:{tb}:{tg}:{n}"]["measurements"]["estimands"]
                    for e in ("ips", "dr_null", "dr_mean", "dr_model"):
                        vals.append(E[e][m]["width_psi"]["mean"] / E[e]["hedged"]["width_psi"]["mean"])
        allr.append((m, min(vals), max(vals)))
        offs = [((q % 8) - 3.5) * 0.045 for q in range(len(vals))]
        ax_c.plot([i + o for o in offs], vals, ls="none", marker=MEMBER_MARK[m], color=MEMBER_COLOR[m], ms=3.2,
                  mec="0.15", mew=0.4)
        print(f"ope(c) {m}/hedged over the 32 configurations: {min(vals):.4f} to {max(vals):.4f}")
    ax_c.axhline(1.0, color="0.35", lw=0.8, ls="--", zorder=0)
    ax_c.set_xlim(-0.5, 3.5)
    ax_c.set_xticks([0, 1, 2, 3])
    ax_c.set_xticklabels(["comp.", "PrPl", "M–P", "Hoeff."])
    _logy(ax_c, [1, 2, 5, 10], (0.85, 12.5))
    ax_c.set_ylabel("width / hedged capital", fontsize=FS)
    ax_c.set_title("(c) all 32 configurations", fontsize=FS, loc="left")
    for ax in (ax_a, ax_b, ax_c):
        ax.tick_params(labelsize=FS)
    member_h = [Line2D([], [], color=MEMBER_COLOR[m], lw=1.3, marker=MEMBER_MARK[m], ms=4.2, label=MEMBER_LABEL[m])
                for m in MEMBERS]
    key_h = [Line2D([], [], color="0.35", lw=1.3, ls="-", label="inverse-propensity (a)"),
             Line2D([], [], color="0.35", lw=1.3, ls="--", label="doubly robust (a)"),
             Line2D([], [], color="0.35", ls="none", marker="o", ms=4.2, label="cover type (b)"),
             Line2D([], [], color="0.35", ls="none", marker="o", ms=4.2, mfc="white", label="digits (b)")]
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.legend(handles=member_h, loc="lower center", ncol=3, fontsize=FS, frameon=False,
               bbox_to_anchor=(0.5, 0.062), handlelength=1.8, columnspacing=1.2)
    fig.legend(handles=key_h, loc="lower center", ncol=4, fontsize=FS, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.4, columnspacing=1.4)
    save_pdf(fig, "real_ope_crossover.pdf")


ope(ROWS)

# %% [markdown]
# ## The off-policy widths table
#
# Mean width on the policy-value scale at w_max = 7/3 and alpha = 0.05, for the inverse-propensity
# variable (IPS) and the doubly robust variable with the cross-fit per-action model (DR) and with
# the held-out classifier (DR, classifier). In each row the narrowest of the three estimands at each
# n is set in bold.

# %%
TABLE_N = (100, 1000)
TABLE_MEMBERS = (("composition", "composition"), ("hedged", "hedged capital"),
                 ("prpl_eb", "plug-in empirical Bernstein"), ("maurer_pontil", "Maurer--Pontil"),
                 ("hoeffding", "Hoeffding"))
TABLE_ESTIMANDS = ("ips", "dr_mean", "dr_model")
lines = [
    r"\begin{tabular}{llrrrrrr}",
    r"\toprule",
    rf" & & \multicolumn{{3}}{{c}}{{$n = {TABLE_N[0]}$}} & \multicolumn{{3}}{{c}}{{$n = {TABLE_N[1]}$}} \\",
    r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
    r"Table & Member & IPS & DR & DR, classifier & IPS & DR & DR, classifier \\",
    r"\midrule",
]
for tb, tlab in (("covtype", "Cover type"), ("digits", "Digits")):
    for i, (m, mlab) in enumerate(TABLE_MEMBERS):
        cells = []
        for n in TABLE_N:
            E = ROWS[f"ope:{tb}:A:{n}"]["measurements"]["estimands"]
            w = [E[e][m]["width_psi"]["mean"] for e in TABLE_ESTIMANDS]
            j = min(range(3), key=lambda q: w[q])
            cells += [(f"\\textbf{{{x:.3f}}}" if q == j else f"{x:.3f}") for q, x in enumerate(w)]
        lines.append(f"{tlab if i == 0 else ''} & {mlab} & " + " & ".join(cells) + r" \\")
    if tb == "covtype":
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}"]
write_table("real_ope_widths.tex", "\n".join(lines))

# %% [markdown]
# ## The numbers
#
# Each printed number is recorded from the stored rows: a ratio of widths, a coverage, a range of
# them over the configurations a sentence names, or a median. A sentence that states a bound ("within
# 1.2 percent", "at most", "above") records the extremum it bounds and the bound at the printed
# precision, rounded outward. Settings printed as decimals (the levels, the range of the recorded
# tables, the routine's grid step, the targets' weights) are read from the stored configuration;
# the full-range clip, which the rows name but do not store as a number, is written here. The two
# reads made on the redrawn paths (the binary column's lower end; the paired standard error of the fall
# on average occupancy and the ratio of upper ends on a sample at zero) are read from their stored
# text at the precision it prints.

# %%
STEM = "real-betting-members"
BINARY = "covtype_pool1"  # the binary column (cover type above the median elevation)
LAWS = [key for key, *_ in COLUMNS]
CLASS = {c: ROWS[f"led:{c}:25"]["config"]["class"] for c in LAWS}
HIGH = [c for c in LAWS if CLASS[c] == "high"]  # the four columns of highest variance
LOWER = [c for c in LAWS if CLASS[c] != "high"]  # the four columns of lower variance
MID = [c for c in LAWS if CLASS[c] == "mid"]
LOW = [c for c in LAWS if CLASS[c] == "low"]  # the two columns of lowest variance
SIX = HIGH + MID  # the six columns with the larger variances
CONT = [c for c in LAWS if c != BINARY]
CONT_HIGH = [c for c in HIGH if c != BINARY]
V0 = {c: ROWS[f"led:{c}:25"]["config"]["v0"] for c in LAWS}
ALPHAS = ROWS[f"led:{LAWS[0]}:100"]["config"]["alphas"]
SMALL_N = (25, 50, 100)
LED_N = (25, 50, 100, 1000)
COMP_N = (25, 100, 300, 1000)


def M(uid: str) -> dict:
    return ROWS[uid]["measurements"]


def ratio(uid: str, key: str) -> float:
    return M(uid)["ratios"][key]["ratio"]


def cover(uid: str, member: str, exact: bool = False) -> float:
    rec = M(uid)["members"][member]
    return (rec["coverage_exact_in_u"] if exact else rec["coverage"])["mean"]


def ratios_like(uid: str, *names: str) -> list[float]:
    """Every interpolated-width ratio of a row whose name is one of ``names``, at every level stored."""
    out = []
    for k, rec in M(uid)["ratios"].items():
        if k.endswith("|interp") and k.split("|")[0] in names:
            out.append(rec["ratio"])
    return out


def is_read(col: str, n: int, key: str) -> bool:
    """A column is read where at least 90 percent of the member's intervals stay inside the tables' range."""
    return M(f"comp:{col}:{n}")["in_domain"][key]


def span(vals) -> dict:
    vals = list(vals)
    assert vals
    return {"low": min(vals), "high": max(vals)}


def ceil_to(x: float, d: int) -> float:
    """The smallest number at ``d`` decimals not below ``x``: the printed form of an upper bound."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def floor_to(x: float, d: int) -> float:
    """The largest number at ``d`` decimals not above ``x``: the printed form of a lower bound."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def a_key(a: float) -> str:
    return f"a{a}"


# The substrate.
put_group(STEM, "levels", {f"alpha_{i}": a for i, a in enumerate(ALPHAS)}, "alpha")
put(STEM, "largest_sample_over_population",
    max(M(u)["diagnostics"]["n_over_N"] for u in ROWS if ROWS[u]["config"]["group"] in ("led", "comp")),
    "$n/N$ reaches")
v0_high = min(V0[c] for c in HIGH)
put_group(STEM, "v0_highest_variance_columns", {"smallest": v0_high, "bound": floor_to(v0_high, 2)},
          "each with $v_0$ above")
put_group(STEM, "v0_middle_columns", {c: V0[c] for c in MID}, "mean nucleus area have $v_0$ near")
put_group(STEM, "v0_lowest_columns", {c: V0[c] for c in LOW}, "lowest variance, have $v_0$ of")
grid_lo = min(min(g) for g in GRIDS.values())
grid_hi = max(max(g) for g in GRIDS.values())
assert all(min(g) == grid_lo and max(g) == grid_hi for g in GRIDS.values())
put_group(STEM, "threshold_tables_range_of_means", {"lowest": grid_lo, "highest": grid_hi},
          "recorded for candidate means in")
steps = {M(f"led:{c}:{n}")["controls"]["ship_hedged"]["routine_step"] for c in LAWS for n in LED_N}
assert len(steps) == 1
put(STEM, "published_routine_grid_step", steps.pop(), "grid step of")

# The matched ledger against hedged capital.
KAPPA_FULL = 0.99  # setting: the run's full-range clip (kappa); the stored rows carry it only in the member's name, tk99
put_group(STEM, "full_range_clip", {"clip": KAPPA_FULL, "lower_coefficient": -KAPPA_FULL},
          ["and clips at", "of the full range,"])
LEDGER = ("hedged_end_over_tk99_end", "hedged_rm_over_tk99_sup")
excess = max(1 / r - 1 for c in CONT for n in LED_N for r in ratios_like(f"led:{c}:{n}", *LEDGER)) * 100
put_group(STEM, "ledger_excess_over_hedged_pct_continuous", {"max": excess, "bound": ceil_to(excess, 1)},
          "narrower than hedged capital or within")
put(STEM, "ledger_excess_factor_binary_small_n",
    max(1 / r for n in SMALL_N for r in ratios_like(f"led:{BINARY}:{n}", *LEDGER)), "by factors up to")
A05 = a_key(ALPHAS[0])
put_group(STEM, "hedged_over_ledger_lower_variance_small_n",
          span(ratio(f"led:{c}:{n}", f"{k}|{A05}|interp") for c in LOWER for n in SMALL_N for k in LEDGER),
          "lower variance hedged capital's width is")
put_group(STEM, "hedged_over_ledger_continuous_high_n25",
          span(ratio(f"led:{c}:25", f"{k}|{A05}|interp") for c in CONT_HIGH for k in LEDGER),
          "the diabetes target and malic acid it is")
put_group(STEM, "hedged_over_ledger_running_maxima_continuous_high_n100",
          span(ratio(f"led:{c}:100", f"hedged_rm_over_tk99_sup|{A05}|interp") for c in CONT_HIGH),
          "grows. at $n = 100$ it is")
put_group(STEM, "hedged_over_ledger_final_sample_continuous_high_n100",
          span(ratio(f"led:{c}:100", f"hedged_end_over_tk99_end|{A05}|interp") for c in CONT_HIGH),
          "at the running maxima and")
put_group(STEM, "hedged_over_ledger_final_sample_binary_small_n",
          span(ratio(f"led:{BINARY}:{n}", f"hedged_end_over_tk99_end|{A05}|interp") for n in SMALL_N),
          "there its width is")
put_group(STEM, "hedged_over_ledger_running_maxima_binary_small_n",
          span(ratio(f"led:{BINARY}:{n}", f"hedged_rm_over_tk99_sup|{A05}|interp") for n in SMALL_N),
          "matched ledger's at the final sample and")

# The binary column's lower end (read on the redrawn paths; the stored read prints two decimals).
peak, kelly = {}, {}
for n, share, pk, kl in re.findall(
    r"n=(\d+): paths where the up-side rate passes the half-range clip at the full-range member's lower end: "
    r"([\d.]+); median largest up-side rate there ([\d.]+) against a median per-null Kelly bet ([\d.]+);", MECH):
    peak[f"n{n}"] = float(pk)
    kelly[f"n{n}"] = float(kl)
assert set(peak) == {"n25", "n50", "n100"}
put_group(STEM, "binary_lower_end_median_peak_rate", {k: peak[k] for k in ("n100", "n25")}, "its median peak,")
put_group(STEM, "binary_lower_end_median_log_optimal_bet", {k: kelly[k] for k in ("n100", "n25")},
          "against that null, a median")

end_over_sup = {c: [ratio(f"led:{c}:{n}", f"tk99_end_over_tk99_sup|{A05}|interp") for n in SMALL_N] for c in LAWS}
assert min(min(v) for v in end_over_sup.values()) >= 1.0  # the running maximum is never the wider reading
put_group(STEM, "ledger_final_over_running_max_highest", span(x for c in HIGH for x in end_over_sup[c]),
          "narrower than the final sample by factors of")
low_max = max(x for c in LOW for x in end_over_sup[c])
put_group(STEM, "ledger_final_over_running_max_lowest", {"max": low_max, "bound": ceil_to(low_max, 3)},
          "highest variance and by at most")
put_group(STEM, "ledger_final_sample_coverage",
          span(cover(f"led:{c}:{n}", f"tk99_end|{A05}") for c in LAWS for n in SMALL_N),
          "the matched ledger covers between")
put_group(STEM, "ledger_running_max_coverage",
          span(cover(f"led:{c}:{n}", f"tk99_sup|{A05}") for c in LAWS for n in SMALL_N),
          "at the final sample and between")
put_group(STEM, "hedged_coverage_small_n",
          span(cover(f"led:{c}:{n}", f"{m}|{A05}") for c in LAWS for n in SMALL_N for m in ("hedged_end", "hedged_rm")),
          "at its running maximum. hedged capital covers between")

# The full-range member at larger samples and tighter levels (running maxima).
RM = "hedged_rm_over_tk99_sup"
dev = max(abs(r - 1) for c in SIX for r in ratios_like(f"led:{c}:1000", RM)) * 100
put_group(STEM, "full_range_n1000_deviation_pct_six_columns", {"max": dev, "bound": ceil_to(dev, 1)},
          "running maxima agree within")
v0_six = min(V0[c] for c in SIX)
assert max(V0[c] for c in LOW) < floor_to(v0_six, 2)
put_group(STEM, "v0_six_columns", {"smallest": v0_six, "bound": floor_to(v0_six, 2)}, "the six columns with $v_0$ above")
# The summary paragraph of the general-observations section reprints this bound: an inner `in` names both
# places (it replaces the group's `_in` for this record).
NUMBERS[STEM]["v0_six_columns"]["in"] = [STEM, "bounded-mean-general-observations"]
put_group(STEM, "hedged_over_full_range_lowest_columns",
          span(r for c in LOW for n in (100, 1000) for r in ratios_like(f"led:{c}:{n}", RM)),
          "two columns of lowest variance hedged capital's width is")
occ = "ca_aveoccup"
fall_hi = ratio(f"led:{occ}:100", f"{RM}|{a_key(ALPHAS[0])}|interp")
fall_lo = ratio(f"led:{occ}:100", f"{RM}|{a_key(ALPHAS[-1])}|interp")
put_group(STEM, "average_occupancy_n100_ratio_by_level", {"alpha_0.05": fall_hi, "alpha_0.001": fall_lo},
          ["the ratio falls, from", "0.05$ to"])
put(STEM, "average_occupancy_n100_fall", fall_hi - fall_lo, "that fall of")
m_pair = re.search(r"C3 paired: ratio\(0\.001\) - ratio\(0\.05\) = ([-\d.]+), paired delta-method se ([\d.]+)", ROUTES)
assert abs(float(m_pair.group(1)) + (fall_hi - fall_lo)) < 5e-5  # the paired read agrees with the rows
put(STEM, "average_occupancy_n100_fall_paired_se", float(m_pair.group(2)), "paired standard error of")
zero = dict(re.findall(r"alpha=([\d.]+): closed-form upper ends [\d.]+ / [\d.]+ -> ratio [\d.]+; "
                       r"inverted on the zero path [\d.]+ / [\d.]+ -> ([\d.]+)", ROUTES))
put_group(STEM, "zero_sample_upper_end_ratio", {"alpha_0.05": float(zero["0.05"]), "alpha_0.001": float(zero["0.001"])},
          "ratio of upper ends falls from")
put_group(STEM, "hedged_over_full_range_binary_n100", span(ratios_like(f"led:{BINARY}:100", RM)),
          "100$ hedged capital's width is")
dev_b = max(abs(r - 1) for r in ratios_like(f"led:{BINARY}:1000", RM)) * 100
put_group(STEM, "full_range_binary_n1000_deviation_pct", {"max": dev_b, "bound": ceil_to(dev_b, 2)},
          "the two agree within")

# The Kelly cap.
KC = "hedged_rm_over_kcap_sup"
put_group(STEM, "hedged_over_kelly_cap_highest",
          span(r for c in HIGH for n in (100, 1000) for r in ratios_like(f"led:{c}:{n}", KC)),
          "24 configurations, with hedged capital's width at")
put_group(STEM, "hedged_over_kelly_cap_middle_n100", span(r for c in MID for r in ratios_like(f"led:{c}:100", KC)),
          "hedged capital at $n = 100$, by factors of")
put_group(STEM, "hedged_over_kelly_cap_middle_n1000", span(r for c in MID for r in ratios_like(f"led:{c}:1000", KC)),
          "it is wider there, with hedged capital's width at")
put_group(STEM, "hedged_over_kelly_cap_lowest",
          span(r for c in LOW for n in (100, 1000) for r in ratios_like(f"led:{c}:{n}", KC)),
          "narrower at both sizes, by factors of")

# The adaptive rates (n <= 100, every level stored).
def adaptive_ratios(name: str, cols, ns=SMALL_N) -> list[float]:
    return [r for c in cols for n in ns for r in ratios_like(f"led:{c}:{n}", f"{name}_over_hedged_rm")]


put_group(STEM, "wealth_lower_bound_and_near_optimality_over_hedged_highest",
          span(r for name in ("lbow50", "lbow75", "sr_trunc") for r in adaptive_ratios(name, HIGH)),
          "configurations each, by factors of")
put_group(STEM, "growth_adaptive_half_over_hedged_n25",
          span(ratio(f"led:{c}:25", f"agrapa50_over_hedged_rm|{A05}|interp") for c in CONT_HIGH),
          "malic acid. its width there is")
put_group(STEM, "growth_adaptive_three_quarters_over_hedged_n25",
          span(ratio(f"led:{c}:25", f"agrapa75_over_hedged_rm|{A05}|interp") for c in CONT_HIGH),
          "hedged capital's at $c = 1/2$ and")
more = [rec["ratio"] for c in HIGH for n in (50, 100) for k, rec in M(f"led:{c}:{n}")["ratios"].items()
        if k.startswith("agrapa75_over_hedged_rm|") and k.endswith("|interp") and rec["band95"][1] < 1.0]
assert len(more) == 5
put(STEM, "growth_adaptive_three_quarters_more_configurations_lowest", min(more), "down to")
put_group(STEM, "growth_adaptive_three_quarters_over_hedged_lower_variance", span(adaptive_ratios("agrapa75", LOWER)),
          "configurations at $c = 3/4$, at")

# The composition against hedged capital.
def comp_ratio(c: str, n: int, a: float) -> float:
    return ratio(f"comp:{c}:{n}", f"hedged_over_composition|{a_key(a)}|interp")


def comp_read(n: int, a: float) -> list[str]:
    return [c for c in LAWS if is_read(c, n, f"composition|{a_key(a)}")]


med = {n: statistics.median(comp_ratio(c, n, ALPHAS[0]) for c in comp_read(n, ALPHAS[0])) for n in COMP_N}
put_group(STEM, "hedged_over_composition_median", {"n25": med[25], "n1000": med[1000]},
          "hedged capital over the composition, falls from")
put_group(STEM, "hedged_over_composition_n100", span(comp_ratio(c, 100, ALPHAS[0]) for c in comp_read(100, ALPHAS[0])),
          "at $n = 100$ the ratio is")
put_group(STEM, "hedged_over_composition_tighter_levels",
          span(comp_ratio(c, 100, a) for a in ALPHAS[1:] for c in comp_read(100, a)), "}$ it is")
put_group(STEM, "hedged_over_composition_from_n300",
          span(comp_ratio(c, n, ALPHAS[0]) for n in (300, 1000) for c in comp_read(n, ALPHAS[0])),
          "from $n = 300$ it lies between")
put_group(STEM, "composition_coverage_read",
          span(cover(f"comp:{c}:{n}", f"composition|{A05}") for n in COMP_N for c in comp_read(n, ALPHAS[0])),
          "the composition covers between")
put_group(STEM, "hedged_coverage_n100_read", span(cover(f"comp:{c}:100", f"hedged|{A05}") for c in comp_read(100, ALPHAS[0])),
          "100$ hedged capital covers between")
put_group(STEM, "composition_coverage_n100_read",
          span(cover(f"comp:{c}:100", f"composition|{A05}") for c in comp_read(100, ALPHAS[0])),
          "on the same columns, against")
put(STEM, "composition_coverage_alpha_0.01_lowest",
    min(cover(f"comp:{c}:100", f"composition|{a_key(ALPHAS[1])}") for c in comp_read(100, ALPHAS[1])),
    "the composition covers at least")
binary_from_100 = [comp_ratio(BINARY, n, a) for n in (100, 300, 1000) for a in ALPHAS
                   if f"composition|{a_key(a)}" in M(f"comp:{BINARY}:{n}")["in_domain"] and BINARY in comp_read(n, a)]
put_group(STEM, "hedged_over_composition_binary_from_n100", span(binary_from_100),
          "narrower from $n = 100$, by factors of")

# The composition against the Gaussian-efficient interval.
ALLC = [(c, n) for c in LAWS for n in COMP_N]
put_group(STEM, "ge_randomized_over_composition",
          span(ratio(f"comp:{c}:{n}", "ge_rand_over_composition|interp") for c, n in ALLC),
          "including those outside the range, at")
put_group(STEM, "ge_deterministic_over_composition_n25_highest",
          span(ratio(f"comp:{c}:25", "ge_det_over_composition|interp") for c in HIGH),
          "highest variance, by factors of")
assert {(c, n) for c, n in ALLC if ratio(f"comp:{c}:{n}", "ge_det_over_composition|interp") >= 1} == \
    {(c, 25) for c in HIGH} | {(BINARY, 100)}
tie = M(f"comp:{BINARY}:100")["ratios"]["ge_det_over_composition|interp"]
put(STEM, "ge_deterministic_over_composition_binary_n100", tie["ratio"], "the two tie, at a ratio of")
put_group(STEM, "ge_deterministic_over_composition_binary_n100_band", {"low": tie["band95"][0], "high": tie["band95"][1]},
          "band of")
zs = [(rec["ratio"] - rec["band95"][0]) / rec["se"] for u in ROWS for rec in M(u).get("ratios", {}).values()
      if rec.get("se", 0) > 1e-9 and "band95" in rec]
z = statistics.median(zs)
assert max(abs(x - z) for x in zs) < 1e-6
put_group(STEM, "band_level", {"level": math.erf(z / math.sqrt(2.0))}, ["with a", "with its"])
put_group(STEM, "ge_deterministic_over_composition_from_n300",
          span(ratio(f"comp:{c}:{n}", "ge_det_over_composition|interp") for c in LAWS for n in (300, 1000)),
          "narrower on every column, at")
put_group(STEM, "ge_deterministic_coverage", span(cover(f"comp:{c}:{n}", "ge_det") for c, n in ALLC),
          "the deterministic calibration covers between")
put_group(STEM, "ge_randomized_coverage_exact", span(cover(f"comp:{c}:{n}", "ge_rand", exact=True) for c, n in ALLC),
          "the randomized calibration covers between")
ext_read, ext_out = [], []
for (c, n), e in EXTREMAL.items():
    r = e["extremal_rand_width_interp"]["mean"] / M(f"comp:{c}:{n}")["extremal_bet_join"]["width_interp"]["mean"]
    (ext_read if is_read(c, n, f"composition|{A05}") else ext_out).append(r)
put_group(STEM, "extremal_bet_over_composition_read", span(ext_read), "under the randomized inversion is")
put(STEM, "extremal_bet_over_composition_outside_lowest", min(ext_out), "outside the range it falls to")

# The certified thresholds on the two betting statistics.
def cert_read(n: int, tag: str) -> list[str]:
    return [c for c in LAWS if is_read(c, n, tag)]


put_group(STEM, "ge_deterministic_over_certified_n100",
          span(ratio(f"comp:{c}:100", "ge_det_grid_over_certified_ge|interp") for c in cert_read(100, "certified_ge")),
          "the deterministic gaussian-efficient interval is")
cmed = {n: statistics.median(ratio(f"comp:{c}:{n}", "ge_det_grid_over_certified_ge|interp")
                             for c in cert_read(n, "certified_ge")) for n in (100, 300, 1000)}
put_group(STEM, "ge_deterministic_over_certified_median", {f"n{n}": v for n, v in cmed.items()},
          "the median ratio falls from")
put_group(STEM, "ge_randomized_over_certified",
          span(ratio(f"comp:{c}:{n}", "ge_rand_grid_over_certified_ge|interp")
               for n in (100, 300, 1000) for c in cert_read(n, "certified_ge")),
          "on every column read at every size, at")
put_group(STEM, "certified_ge_coverage_read",
          span(cover(f"comp:{c}:{n}", "certified_ge") for n in (100, 300, 1000) for c in cert_read(n, "certified_ge")),
          "the certified member covers between")
SR = cert_read(100, "certified_star")
put_group(STEM, "star_deterministic_over_certified_n100",
          span(ratio(f"comp:{c}:100", "star_det_grid_over_certified_star|interp") for c in SR),
          "recalculation at $n = 100$ the deterministic calibration is")
dev_s = max(abs(ratio(f"comp:{c}:100", "star_rand_grid_over_certified_star|interp") - 1) for c in SR) * 100
put_group(STEM, "star_randomized_vs_certified_n100_deviation_pct", {"max": dev_s, "bound": ceil_to(dev_s, 1)},
          "the randomized calibration comes within")
put_group(STEM, "certified_star_coverage_read", span(cover(f"comp:{c}:100", "certified_star") for c in SR),
          "the certified recalculating member covers between")

# Target recalculation against the composition.
put_group(STEM, "star_deterministic_over_composition_n25",
          span(ratio(f"comp:{c}:25", "star_det_over_composition|interp") for c in comp_read(25, ALPHAS[0])),
          "column read at $n = 25$, by factors of")
put_group(STEM, "star_deterministic_coverage", span(cover(f"comp:{c}:{n}", "star_det") for c, n in ALLC),
          "deterministic target recalculation covers between")
put_group(STEM, "star_randomized_coverage_exact", span(cover(f"comp:{c}:{n}", "star_rand", exact=True) for c, n in ALLC),
          "the randomized calibration covers between")

# Off-policy value on two real tables.
TABLES = ("covtype", "digits")
OPE_N = (100, 1000)
MEMBERS_ALL = ("composition", "hedged", "prpl_eb", "maurer_pontil", "hoeffding")
ESTIMANDS = ROWS["ope:covtype:A:100"]["config"]["estimands"]
CONFIGS = [(tb, tg, n) for tb in TABLES for tg in ("A", "B") for n in OPE_N]


def W(tb: str, tg: str, n: int, e: str, m: str) -> float:
    return M(f"ope:{tb}:{tg}:{n}")["estimands"][e][m]["width_psi"]["mean"]


first_label = ROWS["ope:covtype:A:100"]["config"]["target_label"]
second_label = ROWS["ope:covtype:B:100"]["config"]["target_label"]
assert all(ROWS[f"ope:{tb}:A:{n}"]["config"]["target_label"] == first_label for tb in TABLES for n in OPE_N)
assert all(ROWS[f"ope:{tb}:B:{n}"]["config"]["target_label"] == second_label for tb in TABLES for n in OPE_N)
put(STEM, "first_target_weight_on_label", float(re.match(r"target ([\d.]+) on the classifier label", first_label).group(1)),
    "the target policy puts")
w_b, w_a = re.match(r"target ([\d.]+) mu \+ ([\d.]+) pi_A", second_label).groups()
put_group(STEM, "second_target_weights", {"behavior": float(w_b), "first_target": float(w_a)},
          ["a second target,", "times the behavior policy plus"])
put_group(STEM, "second_target_attained_w_max", {tb: M(f"ope:{tb}:B:100")["policy"]["w_max_attained"] for tb in TABLES},
          "the first target, has")
put_group(STEM, "classifier_accuracy_pct", {tb: 100 * M(f"ope:{tb}:A:100")["policy"]["accuracy_target"] for tb in TABLES},
          ["the classifier labels", "of the cover-type population and"])
put(STEM, "covtype_sample_over_population_max", max(M(f"ope:covtype:{tg}:{n}")["policy"]["n_over_N"]
                                                    for tg in ("A", "B") for n in OPE_N), "$n/N$ is at most")
put(STEM, "digits_sample_over_population_max", max(M(f"ope:digits:{tg}:{n}")["policy"]["n_over_N"]
                                                   for tg in ("A", "B") for n in OPE_N), "cover-type table and reaches")
put_group(STEM, "plug_in_eb_over_hedged_32",
          span(W(*cfg, e, "prpl_eb") / W(*cfg, e, "hedged") for cfg in CONFIGS for e in ESTIMANDS),
          "empirical-bernstein interval is")
put_group(STEM, "composition_over_hedged_32",
          span(W(*cfg, e, "composition") / W(*cfg, e, "hedged") for cfg in CONFIGS for e in ESTIMANDS),
          "interval on every replicate, at")
put_group(STEM, "ope_coverage_160",
          span(M(f"ope:{tb}:{tg}:{n}")["estimands"][e][m]["coverage"]["mean"]
               for tb, tg, n in CONFIGS for e in ESTIMANDS for m in MEMBERS_ALL),
          "coverage runs from")
put(STEM, "ope_nominal_coverage", 1.0 - ROWS["ope:covtype:A:100"]["config"]["alpha"], "no coverage lies below")


def dr_ips(tb: str, n: int, e: str, m: str) -> float:
    return M(f"ope:{tb}:A:{n}")["dr_over_ips"][f"{e}|{m}"]["ratio"]


put_group(STEM, "cross_fit_dr_over_ips_composition_n100", {tb: dr_ips(tb, 100, "dr_mean", "composition") for tb in TABLES},
          "with the cross-fit model is")
put_group(STEM, "cross_fit_dr_over_ips_composition_n1000", {tb: dr_ips(tb, 1000, "dr_mean", "composition") for tb in TABLES},
          "digits tables. at $n = 1000$ it is")
put_group(STEM, "classifier_dr_over_ips_composition",
          {f"{tb}_n{n}": dr_ips(tb, n, "dr_model", "composition") for n in OPE_N for tb in TABLES},
          "outcome model the two ratios move from")
put_group(STEM, "cross_fit_dr_over_ips_eb_and_mp_n1000",
          span(dr_ips(tb, 1000, "dr_mean", m) for tb in TABLES for m in ("prpl_eb", "maurer_pontil")),
          "ratios stay above one at")
put_group(STEM, "hoeffding_ips_over_composition_cross_fit_dr_n1000",
          {tb: W(tb, "A", 1000, "ips", "hoeffding") / W(tb, "A", 1000, "dr_mean", "composition") for tb in TABLES},
          "the inverse-propensity interval under hoeffding is")
put_group(STEM, "hoeffding_over_composition_cross_fit_dr",
          {f"{tb}_n{n}": W(tb, "A", n, "dr_mean", "hoeffding") / W(tb, "A", n, "dr_mean", "composition")
           for n in OPE_N for tb in TABLES},
          ["hoeffding's width grows from", "composition's at $n = 100$ to"])
put_group(STEM, "composition_dr_width_n1000_no_model_and_cross_fit",
          {f"{tb}_{e}": W(tb, "A", 1000, e, "composition") for e in ("dr_null", "dr_mean") for tb in TABLES},
          "1000$ its width is")
put_group(STEM, "composition_dr_width_n1000_classifier", {tb: W(tb, "A", 1000, "dr_model", "composition") for tb in TABLES},
          "the held-out classifier narrows it to")
# The widths table: the largest standard error of a mean width it prints, over every table, member,
# estimand and horizon of the table, and the bound the caption prints.
se_table = max(M(f"ope:{tb}:A:{n}")["estimands"][e][m]["width_psi"]["se"]
               for tb in TABLES for n in TABLE_N for m, _ in TABLE_MEMBERS for e in TABLE_ESTIMANDS)
put_group(STEM, "ope_widths_table_se_max", {"max": se_table, "bound": ceil_to(se_table, 4)},
          "each mean width is at most")

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
