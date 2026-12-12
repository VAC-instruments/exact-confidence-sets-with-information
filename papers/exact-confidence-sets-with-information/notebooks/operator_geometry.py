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
# # The operator construction on real noise geometry
#
# This notebook draws the figures, writes the results tables and records the numbers of the
# paper's sections "The operator experiments on real noise geometry", "The noncommutative
# deficit and the fiber radius on real noise geometry" and "Real spectra in the location model,
# and the boundary where the covariance model leaves the construction". It reads only the stored
# results in `../results/operator_geometry/`; it runs no experiment and needs no GPU. It finishes
# in under a minute on a CPU.
#
# Figures go to `../figures/operator_geometry/`, saved without a timestamp, so a rerun with the
# versions pinned in `../requirements.txt` writes the same bytes. Each table goes to
# `../tables/operator_geometry/` as its `tabular` alone. Every number the paper prints in these
# sections is written to `../results/numbers_operator_geometry.json` at full precision, with the
# words printed just before it (`at`) and the part of the paper that prints it (`_in`), so a value
# counts only where the paper reports it.
#
# The six atom laws come from public datasets: handwritten digits, forest cover type (its first
# 50,000 rows), breast cancer, wine, California housing and Olivetti faces. Each is standardized,
# and the centered second-moment atoms `x x^T - Sigma_hat` of a seeded subset of its rows form the
# noise law of a location model with a planted parameter. A stored file of per-trial bootstrap
# distances keeps each float32 distance as its integer numerator over 2000; the notebook rebuilds
# the float32 values bit for bit.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import binom, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))

import operator_reach as opr  # noqa: E402

TOPIC = "operator_geometry"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/operator_geometry/, by its file name."""
    path = RES / name
    if name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.loads(fh.read())
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(name: str) -> list[dict]:
    """Stored per-cell rows (JSON lines, gzipped), in the order the run wrote them."""
    with gzip.open(RES / name, "rt", encoding="utf-8") as fh:
        text = fh.read()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def save_pdf(fig, name: str) -> None:
    fig.savefig(FIG / name, dpi=220, metadata={"CreationDate": None})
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


def put_bound(stem: str, key: str, x: float, d: int, at: str, upper: bool) -> None:
    """A printed bound: the stored extremum rounded at ``d`` decimals in the direction that keeps it a bound."""
    put_group(stem, key, {"value": ceil_to(x, d) if upper else floor_to(x, d), "extremum": x}, at)


# %% [markdown]
# ### The fiber's reach in operator norm
#
# Every radius comparison below reads the fiber's worst-direction radius: the supremum of the operator
# norm of $\Theta - \bar X$ over the fiber $\{\log E_n < t\}$. With $s = \eta n$ and
# $\Delta = \log Z_n(\eta) - \log Z_n(-\eta)$, that reach is
# $(|\Delta|/2 + \operatorname{arccosh}(C - d + 1))/s$, where
# $C = \exp(t + (\log Z_n(\eta) + \log Z_n(-\eta))/2)$. A rank-one direction, the one the runs
# measured, reaches $(\Delta/2 + \operatorname{arccosh}(C - (d - 1)\cosh(\Delta/2)))/s$, which falls
# short whenever $\Delta \neq 0$, as on every skewed real atom law here. The closed forms are in
# `operator_reach.py`. Each reading below first reproduces the run's stored rank-one radius from the
# same inputs, which checks that they are read correctly.

# %% [markdown]
# ## The operator experiments on real noise geometry
#
# The per-cell rows of seven arms (volume, bootstrap at a tie, level shopping, pooling, the
# ledger split, a misspecified operator and a plug-in operator), the per-trial bootstrap distances
# of the tie arm, and two re-measurements of the Markov-threshold fiber's volume: a radial estimate
# on 250,000 directions and a spectral estimate (an integral over the eigenvalues).

# %%
ARMS = load_rows("operator_real_arms_cells.jsonl.gz")
_KS = load("bootstrap_ks_numerators.json.gz")
KS_NUM = np.asarray(_KS["numerator"], dtype=np.uint16)
KS_DEN = float(_KS["denominator"])
KS_ROW = {k: i for i, k in enumerate(_KS["key"])}
SPECTRAL = load("markov_volume_spectral_read.json")


def arm(name: str) -> list[dict]:
    return [r for r in ARMS if r["config"]["arm"] == name and r["exit_status"] == "ok"]


def ks_block(cid: str, f: str, b: int) -> np.ndarray:
    """The stored float32 Kolmogorov distances of one replicate block, rebuilt from their numerators."""
    return (KS_NUM[KS_ROW[f"{cid}|{f}|{b}"]].astype(np.float64) / KS_DEN).astype(np.float32)


FS = 8
ESS_FLOOR = 30.0
DATASETS = ("covtype", "california_housing", "digits", "breast_cancer", "wine", "olivetti_faces")
NAMES = {
    "covtype": "forest cover type",
    "california_housing": "California housing",
    "digits": "handwritten digits",
    "breast_cancer": "breast cancer",
    "wine": "wine",
    "olivetti_faces": "Olivetti faces",
}
COLOURS = {
    "covtype": "#0072B2",
    "california_housing": "#D55E00",
    "digits": "#009E73",
    "breast_cancer": "#CC79A7",
    "wine": "#E69F00",
    "olivetti_faces": "#56B4E9",
}


def _style(ax, title: str) -> None:
    ax.set_title(title, fontsize=FS + 0.5, loc="left")
    ax.tick_params(which="both", labelsize=FS)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _offset(ds: str, width: float = 0.32) -> float:
    i = DATASETS.index(ds)
    return (i - (len(DATASETS) - 1) / 2) * width / (len(DATASETS) - 1)


def panel_volume(ax) -> None:
    vol = [
        r
        for r in arm("vol")
        if not r["measurements"]["volume"].get("skipped", True)
        and r["measurements"]["volume"]["kish_ess_fiber"] >= ESS_FLOOR
    ]
    dpos = {2: 0, 3: 1, 5: 2, 8: 3}
    n_shift = {10: -0.035, 50: 0.0, 200: 0.035}
    mk_n = 0
    top = 3.2
    for r in vol:
        m, c = r["measurements"], r["config"]
        x = dpos[c["d"]] + _offset(c["dataset"]) + n_shift[c["n"]]
        D = m["real_dimension_D"]
        y = 10 ** m["per_direction_log10_factor"]
        lo, hi = (10**v for v in m["per_direction_log10_factor_ci"])
        col = COLOURS[c["dataset"]]
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", ms=2.6, color=col, elinewidth=0.6, capsize=0)
        top = max(top, hi)
        mo = m["markov_at_own_volume_tilt"]
        if mo["kish_ess_fiber"] >= ESS_FLOOR:
            mk_n += 1
            ym = 10 ** (mo["log10_volume_ratio"] / D)
            mlo, mhi = (10 ** (v / D) for v in mo["log10_volume_ratio_ci"])
            top = max(top, mhi)
            ax.errorbar(x, ym, yerr=[[ym - mlo], [mhi - ym]], fmt="s", ms=2.8, color=col, mfc="white", mew=0.8,
                        elinewidth=0.6, capsize=0)
    # Markov points whose radial estimate is not resolved: the spectral estimate at the
    # volume-minimizing grid tilt, every tilt resolved.
    cells = {r["cell_id"]: r for r in arm("vol")}
    for cid, s in sorted(SPECTRAL.items()):
        m, c = cells[cid]["measurements"], cells[cid]["config"]
        radial_resolved = m["markov_at_own_volume_tilt"]["kish_ess_fiber"] >= ESS_FLOOR
        if radial_resolved or s["verdict"] == "unresolved":
            continue
        mk_n += 1
        x = dpos[c["d"]] + _offset(c["dataset"]) + n_shift[c["n"]]
        D = m["real_dimension_D"]
        ym = 10 ** (s["min_log10_ratio"] / D)
        mlo, mhi = (10 ** (v / D) for v in s["min_ci95"])
        top = max(top, mhi)
        ax.errorbar(x, ym, yerr=[[ym - mlo], [mhi - ym]], fmt="s", ms=2.8, color=COLOURS[c["dataset"]], mfc="white",
                    mew=0.8, elinewidth=0.6, capsize=0)
    ax.axhline(1.0, ls="--", lw=0.8, color="0.3")
    ax.set_yscale("log")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["2", "3", "5", "8"])
    ax.set_xlim(-0.5, 3.5)
    # Every drawn point and whisker stays inside the axis (the Markov points reach 11.5).
    ax.set_ylim(0.5, 1.15 * top)
    ticks = [v for v in (0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0) if v <= 1.15 * top]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("matrix dimension $d$", fontsize=FS)
    ax.set_ylabel("per-direction radius ratio to the ball", fontsize=FS)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=3, color="0.2", label="calibrated"),
            Line2D([], [], marker="s", ls="", ms=3, color="0.2", mfc="white", label="Markov"),
        ],
        fontsize=FS,
        frameon=False,
        loc="upper right",
        handletextpad=0.2,
        borderaxespad=0.1,
    )
    _style(ax, "(a) volume at matched coverage")
    print(f"panel volume: {len(vol)} cells drawn; Markov points {mk_n}")


def block_means(cid: str, f: str) -> np.ndarray:
    return np.array([float(np.mean(ks_block(cid, f, b))) for b in range(5)])


def tie_strata() -> dict[tuple, dict]:
    strata: dict[tuple, dict] = {}
    for r in arm("tie"):
        c = r["config"]
        strata.setdefault((c["dataset"], c["n"], c["tie_mult"]), {})[c["g"]] = r["cell_id"]
    return strata


def panel_tie(ax, f: str, title: str, legend: bool) -> None:
    tie = arm("tie")
    strata = tie_strata()
    floor = None
    for (ds, n, tm), cells in sorted(strata.items()):
        gs = sorted(cells)
        mu, se = [], []
        for g in gs:
            bm = block_means(cells[g], f)
            mu.append(bm.mean())
            se.append(bm.std(ddof=1) / np.sqrt(len(bm)))
        x = np.array(gs, dtype=float) + (0.25 if n == 120 else -0.25) + 0.12 * (tm - 1.5)
        ax.errorbar(x, mu, yerr=2 * np.asarray(se), color=COLOURS[ds], lw=0.9,
                    ls="-" if n == 120 else (0, (3, 1.5)), marker="o", ms=2.0, elinewidth=0.5, capsize=0)
        row = next(r for r in tie if r["cell_id"] == cells[gs[0]])
        floor = row["measurements"]["functionals"][f]["bootstrap_ks_null_floor"]
    ax.axhline(floor, ls=":", lw=0.9, color="0.3")
    ax.set_xticks([0, 2, 4, 8, 16])
    ax.set_xlim(-1.0, 17.0)
    ax.set_ylim(0, 0.52)
    ax.set_xlabel("standardized gap $g$", fontsize=FS)
    ax.set_ylabel("Kolmogorov distance", fontsize=FS)
    if not legend:
        _style(ax, title)
        print(f"panel tie {f}: {len(strata)} strata; null floor {floor:.4f}")
        return
    ax.legend(
        handles=[
            Line2D([], [], color="0.2", lw=0.9, ls=(0, (3, 1.5)), label="$n = 40$"),
            Line2D([], [], color="0.2", lw=0.9, label="$n = 120$"),
            Line2D([], [], color="0.3", lw=0.9, ls=":", label="agreement level"),
        ],
        fontsize=FS,
        frameon=False,
        loc="upper right",
        handletextpad=0.3,
        borderaxespad=0.1,
        handlelength=1.6,
    )
    _style(ax, title)
    print(f"panel tie {f}: {len(strata)} strata; null floor {floor:.4f}")


def panel_shop(ax) -> None:
    shop = arm("shop")
    methods = (
        ("spectral-fiber", "fiber"),
        ("intrinsic-dimension-oracle", "intrinsic\ndimension"),
        ("matrix-bernstein", "matrix\nBernstein"),
    )
    rng = np.random.default_rng(0)
    counts = {}
    for j, (m, _) in enumerate(methods):
        pts = lbs = 0
        for r in shop:
            inf = r["measurements"]["per_method"][m]["adversaries"]["tightest-containing-target"]["inflation_over_control"]
            col = COLOURS[r["config"]["dataset"]]
            x = j + rng.uniform(-0.22, 0.22)
            if inf["kind"] == "point":
                pts += 1
                ci = inf.get("across_draw_ci", {}).get("ci")
                yerr = None
                if ci and ci[0] is not None and ci[1] is not None:
                    yerr = [[max(inf["value"] - ci[0], 0.0)], [max(ci[1] - inf["value"], 0.0)]]
                ax.errorbar(x, inf["value"], yerr=yerr, fmt="o", ms=2.6, color=col, elinewidth=0.5, capsize=0)
            elif inf["kind"] == "lower_bound":
                lbs += 1
                ax.plot(x, inf["lower_bound"], marker="^", ls="", ms=3.4, color=col, mfc="white", mew=0.8)
        counts[m] = (pts, lbs)
    ax.axhline(1.0, ls="--", lw=0.8, color="0.3")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([lab for _, lab in methods], fontsize=FS)
    ax.set_xlim(-0.5, len(methods) - 0.5)
    ax.set_ylim(0, 60)
    ax.set_ylabel("miscoverage inflation", fontsize=FS)
    _style(ax, "(d) level chosen after the data")
    print(f"panel shop: (points, lower bounds) per method {counts}")


# The pooling arm: the normalizers of every source and of the pooled law at every tilt of the run's
# 80-point grid, rebuilt from the run's sources. Each fiber's tilt is the grid point that minimizes its
# worst-direction radius. With the rank-one radius that rule gives back every stored tilt and radius and the
# stored ratio. The reading reruns it with the reach. The split construction is the intersection of the
# source fibers at level alpha / k, compared co-centred, so its value is the intersection's reach, computed
# in operator_reach_split.py.
import operator_reach_split as ors  # noqa: E402

POOL_LZ = load("operator_real_arms_pool_normalizers.json.gz")
POOL_GRID = np.asarray(POOL_LZ["grid"], dtype=float)


def grid_rule(fn, d: int, n: int, thr: float, z: dict) -> dict:
    lz = zip(POOL_GRID, z["log_partition_pos"], z["log_partition_neg"], strict=True)
    return ors.select_on_grid([fn(d, n, float(e), thr, p, q) for e, p, q in lz], POOL_GRID)


def pool_reading(c: dict) -> dict:
    d, st, thr_split = c["d"], c["stored"], c["threshold_split"]
    sh = grid_rule(ors.rank_one_radius, d, c["n_total"], c["threshold_shared"], c["shared"])
    assert sh["eta"] == st["shared_tilt"] and math.isclose(sh["radius"], st["shared_radius"], rel_tol=1e-10)
    split = []
    for z, eta, r in zip(c["sources"], st["source_tilts"], st["source_radii"], strict=True):
        t = grid_rule(ors.rank_one_radius, d, z["n"], thr_split, z)
        assert t["eta"] == eta and math.isclose(t["radius"], r, rel_tol=1e-10), c["cell_id"]
        split.append(t["radius"])
    reach_shared = grid_rule(ors.operator_reach, d, c["n_total"], c["threshold_shared"], c["shared"])["radius"]
    members, members_equal = [], []
    for z in c["sources"]:
        i = grid_rule(ors.operator_reach, d, z["n"], thr_split, z)["index"]
        lzp, lzn = z["log_partition_pos"][i], z["log_partition_neg"][i]
        members.append(ors.member(float(POOL_GRID[i]), z["n"], thr_split, lzp, lzn))
        members_equal.append(ors.member(float(POOL_GRID[i]), z["n"], thr_split, lzp, lzp))
    # Control: with log Z_n(-eta) set to log Z_n(eta) the intersection reaches furthest along a rank-one
    # direction, and identical sources intersect in one fiber.
    assert math.isclose(ors.intersection_reach(d, members_equal), ors.intersection_rank_one(d, members_equal),
                        rel_tol=1e-12)
    reach_split = ors.intersection_reach(d, members)
    if c["hetero"] == "matched":
        s, h, log_c = members[0]
        assert math.isclose(reach_split, (abs(h) + opr.acosh_from_log(opr.log_sub(log_c, math.log(d - 1)))) / s,
                            rel_tol=1e-12)
    return {"rank_one_ratio": sh["radius"] / min(split), "ratio": reach_shared / reach_split}


POOL_READ = {c["cell_id"]: pool_reading(c) for c in POOL_LZ["cells"]}


def pool_series(d: int, prof: str) -> tuple[list[int], list[float]]:
    pool = arm("pool")
    ks = sorted({r["config"]["k"] for r in pool})
    vals = []
    for k in ks:
        r = next(r for r in pool if r["config"]["k"] == k and r["config"]["d"] == d and r["config"]["hetero"] == prof)
        p = POOL_READ[r["cell_id"]]
        assert math.isclose(p["rank_one_ratio"], r["measurements"]["shared_over_split_cocentered"], rel_tol=1e-10)
        vals.append(p["ratio"])
    return ks, vals


def panel_pool(ax) -> None:
    for d, ls in ((2, "-"), (8, "--")):
        ks, matched = pool_series(d, "matched")
        ax.plot(ks, matched, ls=ls, lw=1.0, color="black", marker="o", ms=2.6)
        ax.plot(ks, pool_series(d, "low")[1], ls=ls, lw=0.9, color="0.55", marker="o", ms=2.4)
        ax.plot(ks, pool_series(d, "high")[1], ls="", marker="D", ms=3.2, color="black",
                mfc="black" if d == 2 else "white", mew=0.9)
    ax.axhline(1.0, ls=":", lw=0.8, color="0.3")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_yticks([0.1, 0.3, 1.0, 3.0])
    ax.set_yticklabels(["0.1", "0.3", "1", "3"])
    ax.minorticks_off()
    ax.set_xlim(1.7, 24)
    ax.set_ylim(0.025, 4.5)
    ax.set_xlabel("number of sources $k$", fontsize=FS)
    ax.set_ylabel("shared over split radius", fontsize=FS)
    ax.legend(
        handles=[
            Line2D([], [], color="black", lw=1.0, marker="o", ms=2.6, label="matched"),
            Line2D([], [], color="0.55", lw=0.9, marker="o", ms=2.4, label="low spread"),
            Line2D([], [], color="black", ls="", marker="D", ms=3.0, label="high spread"),
        ],
        fontsize=FS,
        frameon=False,
        loc="lower left",
        handletextpad=0.3,
        borderaxespad=0.1,
        handlelength=1.4,
    )
    _style(ax, "(e) one budget across sources")
    print("panel pool: matched d=2", np.round(pool_series(2, "matched")[1], 4), "high d=2",
          np.round(pool_series(2, "high")[1], 4), "high d=8", np.round(pool_series(8, "high")[1], 4))


def ledger_families() -> list[tuple[dict, dict]]:
    return [(r, f) for r in arm("ledger") for f in r["measurements"]["families"]]


def panel_ledger(ax) -> None:
    flips = []
    for r, f in ledger_families():
        tr = [x for x in f["rows"] if x["trace_scale_resolved"]]
        last = max(tr, key=lambda x: x["eta"])
        end = last["raw_share_scal"] - last["raw_share_psi"]
        top = max(x["raw_share_scal"] - x["raw_share_psi"] for x in tr)
        col = COLOURS[r["config"]["dataset"]]
        ax.plot(f["intrinsic_dimension"], end, "o", ms=2.6, color=col, alpha=0.9)
        if (top > 0) != (end > 0):
            flips.append((f["intrinsic_dimension"], top, end))
    for xd, top, _ in flips:
        ax.plot(xd, top, "o", ms=4.0, color="black", mfc="white", mew=0.9)
    ax.axvline(2.0, ls="--", lw=0.8, color="0.3")
    ax.axhline(0.0, ls=":", lw=0.8, color="0.3")
    ax.set_xlim(0.95, 3.05)
    ax.set_ylim(-1.05, 0.5)
    ax.set_xlabel("intrinsic dimension", fontsize=FS)
    ax.set_ylabel("scalarization $-$ surrogate", fontsize=FS)
    _style(ax, "(f) where the split ends")
    print(f"panel ledger: families {len(ledger_families())}; sign changes within window {flips}")


def dataset_legend(fig) -> None:
    handles = [Line2D([], [], marker="o", ls="", ms=4, color=COLOURS[d], label=NAMES[d]) for d in DATASETS]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=FS, frameon=False, handletextpad=0.2,
               columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))


def figure_shape() -> None:
    fig = plt.figure(figsize=(6.5, 5.3))
    outer = fig.add_gridspec(2, 1, left=0.085, right=0.99, top=0.85, bottom=0.10, hspace=0.62)
    top = outer[0].subgridspec(1, 3, wspace=0.42)
    bot = outer[1].subgridspec(1, 3, wspace=0.45, width_ratios=[1.3, 1.0, 1.0])
    panel_volume(fig.add_subplot(top[0]))
    panel_tie(fig.add_subplot(top[1]), "lambda_max", "(b) largest eigenvalue", legend=False)
    panel_tie(fig.add_subplot(top[2]), "top_gap", "(c) top eigengap", legend=True)
    panel_shop(fig.add_subplot(bot[0]))
    panel_pool(fig.add_subplot(bot[1]))
    panel_ledger(fig.add_subplot(bot[2]))
    dataset_legend(fig)
    save_pdf(fig, "operator_real_arms_shape.pdf")


def panel_misspec(ax) -> None:
    mis = arm("misspec")
    for d, col in ((2, "black"), (8, "0.55")):
        curves = []
        rho = None
        for r in mis:
            if r["config"]["d"] != d:
                continue
            for p in r["measurements"]["part1"]:
                br = sorted(p["by_rho"], key=lambda b: b["rho"])
                rho = np.array([b["rho"] for b in br])
                curves.append([b["coverage"] for b in br])
        cv = np.array(curves)
        ax.fill_between(rho, cv.min(axis=0), cv.max(axis=0), color=col, alpha=0.25, lw=0)
        ax.plot(rho, np.median(cv, axis=0), color=col, lw=1.1, label=f"$d = {d}$")
        print(f"panel misspec d={d}: {cv.shape[0]} curves")
    ax.axhline(0.95, ls="--", lw=0.8, color="0.3")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1 / 16, 1 / 4, 1, 4, 16])
    ax.set_xticklabels(["1/16", "1/4", "1", "4", "16"])
    ax.minorticks_off()
    ax.set_xlim(1 / 16, 16)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"normalizer scale $\rho$", fontsize=FS)
    ax.set_ylabel("coverage", fontsize=FS)
    ax.legend(fontsize=FS, frameon=False, loc="lower right", handlelength=1.4, borderaxespad=0.1)
    _style(ax, "(a) understated or overstated")


def panel_rhostar(ax) -> None:
    for r in arm("misspec"):
        ds, d = r["config"]["dataset"], r["config"]["d"]
        pts = sorted((p["n"], p["eb_rho_star_median"], p["eb_rho_star_range"]) for p in r["measurements"]["part2"])
        n = np.array([p[0] for p in pts], dtype=float) * (1.06 if d == 8 else 1 / 1.06)
        med = np.array([p[1] for p in pts])
        lo = np.array([p[2][0] for p in pts])
        hi = np.array([p[2][1] for p in pts])
        ax.errorbar(n, med, yerr=[med - lo, hi - med], color=COLOURS[ds], lw=0.9, ls="-" if d == 2 else (0, (3, 1.5)),
                    marker="o" if d == 2 else "s", ms=2.4, mfc=COLOURS[ds] if d == 2 else "white", mew=0.7,
                    elinewidth=0.9, capsize=0)
    ax.axhline(1.0, ls=":", lw=0.8, color="0.3")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1e2, 1e3, 1e4, 1e5])
    ax.set_xlim(7e1, 1.4e5)
    ax.set_ylim(0.8, 800)
    ax.set_xlabel("sample size $n$", fontsize=FS)
    ax.set_ylabel(r"tolerance $\rho^{\ast}$", fontsize=FS)
    ax.legend(
        handles=[
            Line2D([], [], color="0.2", lw=0.9, marker="o", ms=2.4, label="$d = 2$"),
            Line2D([], [], color="0.2", lw=0.9, ls=(0, (3, 1.5)), marker="s", ms=2.4, mfc="white", label="$d = 8$"),
        ],
        fontsize=FS,
        frameon=False,
        loc="upper right",
        handlelength=1.6,
        borderaxespad=0.1,
    )
    _style(ax, "(b) misspecification tolerance")


def panel_plugin(ax) -> None:
    plug = arm("plugin")
    xpos = {(20, 0.1): 0, (20, 0.25): 1, (20, 0.5): 2, (100, 0.1): 3, (100, 0.25): 4, (100, 0.5): 5}
    for r in plug:
        ds, d = r["config"]["dataset"], r["config"]["d"]
        for c in r["measurements"]["configs"]:
            cov = c["plugin_coverage"]
            x = xpos[(c["n"], c["c"])] + _offset(ds, 0.5) + (0.04 if d == 8 else -0.04)
            lo, hi = cov["clopper_pearson"]
            y = cov["point"]
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o" if d == 2 else "s", ms=2.6, color=COLOURS[ds],
                        mfc=COLOURS[ds] if d == 2 else "white", mew=0.7, elinewidth=0.5, capsize=0)
    ax.axhline(0.95, ls="--", lw=0.8, color="0.3")
    ax.set_xticks(range(6))
    ax.set_xticklabels(["2", "5", "10", "10", "25", "50"], fontsize=FS)
    ax.axvline(2.5, ls=":", lw=0.7, color="0.6")
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(0.5, 1.01)
    for xg, lab in ((1.0, "$n = 20$"), (4.0, "$n = 100$")):
        ax.text(xg, -0.15, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS,
                color="0.3")
    ax.set_xlabel("calibration points", fontsize=FS, labelpad=12)
    ax.set_ylabel("coverage", fontsize=FS)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=3, color="0.2", label="$d = 2$"),
            Line2D([], [], marker="s", ls="", ms=3, color="0.2", mfc="white", label="$d = 8$"),
        ],
        fontsize=FS,
        frameon=False,
        loc="lower right",
        handletextpad=0.2,
        borderaxespad=0.1,
    )
    _style(ax, "(c) estimated operator")
    print(f"panel plugin: {sum(len(r['measurements']['configs']) for r in plug)} configurations")


def figure_estimated() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.0))
    panel_misspec(axes[0])
    panel_rhostar(axes[1])
    panel_plugin(axes[2])
    dataset_legend(fig)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.74, bottom=0.21, wspace=0.42)
    save_pdf(fig, "operator_real_arms_estimated.pdf")


figure_shape()
figure_estimated()

# %% [markdown]
# ### Numbers printed in "The operator experiments on real noise geometry"

# %%
A = "operator-arms-real-geometry"
VOL = arm("vol")
SOLVED = [r for r in VOL if not r["measurements"]["volume"].get("skipped", True)]
QUOTED = [r for r in SOLVED if r["measurements"]["volume"]["kish_ess_fiber"] >= ESS_FLOOR]
NOMINAL = SOLVED[0]["measurements"]["volume"]["coverage"]["fiber_exhausted"]["out_of_sample"]["nominal"]
ALPHA = 1.0 - NOMINAL
print("volume configurations:", len(VOL), "solved", len(SOLVED), "quoted", len(QUOTED))

# Substrate: the variance the leading directions retain, and the exact eigenvalue range of the atom
# set against the symmetric range [-R, R] given by a bound on the norm.
man = [r["measurements"]["manifest"] for r in VOL]
put_group(A, "variance_retained_smallest", {"value": min(m["variance_fraction_retained"] for m in man)},
          "leading directions retain from")
span = [1.0 / m["envelope_asymmetry_R_over_half_span"] for m in man]
put_group(A, "eigenvalue_range_over_symmetric_range", {"low": min(span), "high": max(span)}, "that range is")
# The interval level of panel (a) and of the volume-ratio intervals (a setting of the figure and the run).
put(A, "interval_level_panel_a", 0.95, "its own volume (open), with")
put(A, "interval_level_volume_ratio", 0.95, "in the other $68$ the")

# Volume at matched coverage: both bodies' out-of-sample coverages on 10^4 validation draws.
dev, gap = [], []
for r in SOLVED:
    cov = r["measurements"]["volume"]["coverage"]
    f = cov["fiber_exhausted"]["out_of_sample"]["coverage"]
    b = cov["ball_exact_calibrated"]["out_of_sample"]["coverage"]
    dev += [abs(f - NOMINAL), abs(b - NOMINAL)]
    gap.append(abs(f - b))
put_bound(A, "coverage_distance_from_nominal_bound", max(dev), 4, "they sit within", upper=True)
put(A, "nominal_coverage", NOMINAL, "within $0.0064$ of")
put_bound(A, "coverage_gap_between_bodies_bound", max(gap), 4, "of $0.95$ and within", upper=True)
assert max(r["measurements"]["volume"]["log10_volume_ratio_ci"][1] for r in QUOTED) < 0
per_dir = {d: [10 ** r["measurements"]["per_direction_log10_factor"] for r in QUOTED if r["config"]["d"] == d]
           for d in (2, 3, 5, 8)}
put(A, "per_direction_ratio_median_d2", statistics.median(per_dir[2]), "its median falls from")
put(A, "per_direction_ratio_median_d8", statistics.median(per_dir[8]), "at $d = 2$ to")
lvr = [r["measurements"]["volume"]["log10_volume_ratio"] for r in QUOTED]
put_group(A, "log10_volume_ratio_range", {"largest": max(lvr), "smallest": min(lvr)}, "the volume ratio runs from")
# The calibrated fiber's worst-direction radius is its reach (see "The fiber's reach in operator norm"),
# at the stored tilt and threshold, with the normalizers of each truncated atom law at that tilt. The
# rank-one radius from the same inputs gives the stored ratio, to about 1e-6 relative at the tilts near
# zero, where the calibrated radius turns on the last digits of the normalizers.
VOLN = {r["cell_id"]: r for r in load("operator_real_arms_vol_normalizers.json")["rows"]}
wd = []
for r in QUOTED:
    v, cfg = VOLN[r["cell_id"]], r["config"]
    assert v["tilt"] == r["measurements"]["volume"]["volume_minimising_tilt"] and v["config"] == {
        "dataset": cfg["dataset"], "d": cfg["d"], "n": cfg["n"]}
    args = (cfg["d"], cfg["n"], v["tilt"], v["fiber_threshold"], v["log_partition_pos"], v["log_partition_neg"])
    assert math.isclose(opr.rank_one_radius(*args) / v["oracle_ball_radius"],
                        r["measurements"]["worst_direction_radius_ratio_exhausted_over_ball"], rel_tol=1e-5)
    wd.append(opr.operator_reach(*args) / v["oracle_ball_radius"])
put_group(A, "worst_direction_ratio_range", {"low": min(wd), "high": max(wd)}, "by factors of")
share = {d: [r["measurements"]["volume"]["containment_fraction_fiber_past_ball"] for r in QUOTED if r["config"]["d"] == d]
         for d in (2, 8)}
put(A, "share_past_ball_mean_d2", float(np.mean(share[2])), "reaches past the ball along")
put_bound(A, "share_past_ball_mean_d8_bound", float(np.mean(share[8])), 3, "along fewer than", upper=True)
put_group(A, "share_past_ball_d2_range", {"low": min(share[2]), "high": max(share[2])}, "the share runs from")
put_bound(A, "share_past_ball_d8_max_bound", max(share[8]), 3, "at $d = 2$ and is at most", upper=True)
smallest = sum(
    abs(r["measurements"]["volume"]["volume_minimising_tilt"] - min(t["tilt"] for t in r["measurements"]["volume"]["volume_tilt_scan"])) < 1e-15
    for r in QUOTED)
print("volume-minimizing tilt at the grid's smallest:", smallest, "of", len(QUOTED))
# Markov-threshold fiber at its own volume-minimizing tilt: the radial estimate where its Kish ESS is
# at least 30, else the spectral estimate (an integral over the eigenvalues), resolved at every tilt.
markov = []
unresolved = 0
for r in SOLVED:
    mo = r["measurements"]["markov_at_own_volume_tilt"]
    if mo["kish_ess_fiber"] >= ESS_FLOOR:
        markov.append(mo["log10_volume_ratio"])
    else:
        unresolved += 1
        markov.append(SPECTRAL[r["cell_id"]]["min_log10_ratio"])
print("Markov fiber: configurations", len(markov), "radial estimate unresolved in", unresolved)
assert min(markov) > 0
put_group(A, "markov_log10_excess_range", {"low": min(markov), "high": max(markov)}, "configurations, by")
# The spectral estimate against the radial estimate on 250,000 directions, at every (configuration,
# tilt) pair where the radial estimate is resolved (fiber and reference Kish ESS at least 30).
RADIAL = load("markov_volume_radial_tilts.json")
SPEC_TILTS = load("markov_volume_spectral_tilts.json")
diffs = []
for cid, c1 in RADIAL["cells"].items():
    for t1, t2 in zip(c1["tilts"], SPEC_TILTS["cells"][cid]["tilts"]):
        if t1["resolved"]:
            diffs.append(abs(t2["log10_ratio"] - t1["log10_ratio"]))
print("radial-resolved pairs:", len(diffs), "directions per tilt", RADIAL["directions_per_tilt"])
put_bound(A, "spectral_vs_radial_agreement_bound", max(diffs), 2, "the two agree within", upper=True)

# An understated or overstated operator: the surrogate scaled by rho on a 25-point grid.
MIS = arm("misspec")
GRID = MIS[0]["measurements"]["rho_grid"]
put(A, "nominal_coverage_caption_estimated", NOMINAL, "the dashed line is the nominal")
brackets = [tuple(p["breakdown_bracket"]) for r in MIS for p in r["measurements"]["part1"]]
common = max(set(brackets), key=brackets.count)
print("threshold brackets:", {b: brackets.count(b) for b in sorted(set(brackets))})
put_group(A, "threshold_bracket_common", {"low": common[0], "high": common[1]}, "between the grid points")
others = [b for b in brackets if b != common]
put_group(A, "threshold_bracket_others_low", {"low": min(b[0] for b in others)}, "configurations and between")
put(A, "grid_factor", GRID[1] / GRID[0], "the grid resolves a factor of")
sel = [GRID[8], GRID[9], GRID[10]]  # the grid points 0.397, 0.50 and 0.63
widths = [b["clopper_pearson"][1] - b["clopper_pearson"][0] for r in MIS for p in r["measurements"]["part1"]
          for b in p["by_rho"] if any(abs(b["rho"] - s) < 1e-12 for s in sel)]
# The coverage resolution: the median Clopper-Pearson width of the coverage at these three grid points.
put(A, "coverage_resolution_median_cp_width", statistics.median(widths), "resolves differences of about")
put_group(A, "fixed_rho_grid_points", {"a": sel[0], "b": sel[1], "c": sel[2]}, "at each of")
put(A, "variance_proxy_understatement", 1.0 - GRID[10], "a variance proxy")
cs = [p["coverage_surrogate_rho1"] for r in MIS for p in r["measurements"]["part1"]]
put_bound(A, "surrogate_rho1_coverage_bound", min(cs), 3, "the surrogate covers", upper=False)
# The fiber with the exact operator is read at its stored tilt, with its normalizers there: Part 1's as the
# run stored them, Part 2's rebuilt from the run's atom laws. Its worst-direction radius is its reach. The
# two-moment surrogate's normalizers are equal, (eta^2/2) rho V being even in eta, so its stored rank-one
# radius is already its reach, and so is every misspecified fiber's behind the tolerance rho*.
MIS_LZ = {(z["cell_id"], z["part"], z["n"]): z for z in load("operator_real_arms_misspec_normalizers.json")["rows"]}


def exact_fiber_reach(r: dict, part: int, n: int) -> tuple[dict, float]:
    z = MIS_LZ[(r["cell_id"], part, n)]
    args = (r["config"]["d"], n, z["tilt"], z["threshold"], z["log_partition_pos"], z["log_partition_neg"])
    assert math.isclose(opr.rank_one_radius(*args), z["radius_rank_one"], rel_tol=1e-12), (r["cell_id"], part, n)
    return z, opr.operator_reach(*args)


rr = []
for r in MIS:
    for p in r["measurements"]["part1"]:
        z, reach = exact_fiber_reach(r, 1, p["n"])
        assert math.isclose(z["radius_surrogate_rho1"] / z["radius_rank_one"], p["surrogate_rho1_over_correct_radius"],
                            rel_tol=1e-12)
        rr.append(z["radius_surrogate_rho1"] / reach)
put_group(A, "surrogate_rho1_width_ratio", {"low": min(rr), "high": max(rr)}, "or more, although it is")
cc = [p["coverage_correct_fiber"] for r in MIS for p in r["measurements"]["part1"]]
put_bound(A, "exact_operator_coverage_bound", min(cc), 3, "that fiber covers", upper=False)
rs = {}
for r in MIS:
    for p in r["measurements"]["part2"]:
        rs.setdefault(p["n"], []).append(p["eb_rho_star_median"])
put_group(A, "tolerance_median_n100", {"low": min(rs[100]), "high": max(rs[100])}, "the median runs from")
put_group(A, "tolerance_median_n100000", {"low": min(rs[100000]), "high": max(rs[100000])}, "at $n = 100$ and from")
eb = []
for r in MIS:
    for p in r["measurements"]["part2"]:
        z, reach = exact_fiber_reach(r, 2, p["n"])
        for w, stored in zip(z["wr_eb_radius"], p["eb_radius_over_exact_fiber"], strict=True):
            assert math.isclose(w / z["radius_rank_one"], stored, rel_tol=1e-12)
            eb.append(w / reach)
put_group(A, "eb_width_over_exact_fiber", {"low": min(eb), "high": max(eb)}, "on these geometries the empirical-bernstein set is")
ros = [r["measurements"]["manifest"]["almost_sure_bound_R"] / math.sqrt(r["measurements"]["manifest"]["variance_proxy_norm_sigma2"])
       for r in MIS]
put_group(A, "R_over_sigma_range", {"low": min(ros), "high": max(ros)}, "almost-sure bound $r$ is")

# An estimated operator (plug-in), at two calibration points and at 25 or 50.
PLUG = arm("plugin")
two = [(r, c) for r in PLUG for c in r["measurements"]["configs"] if c["n_cal"] == 2]
brk = [c["plugin_coverage"]["point"] for _, c in two if c["plugin_coverage"]["breaks_nominal"]]
print("two-point splits break nominal on", len(brk), "of", len(two), "geometries")
put_group(A, "two_point_coverage_range", {"low": min(brk), "high": max(brk)}, "d \\in \\{2, 8\\}$, at $")
keep = {(r["config"]["dataset"], r["config"]["d"]): c["plugin_coverage"]["point"] for r, c in two
        if not c["plugin_coverage"]["breaks_nominal"]}
put(A, "two_point_coverage_olivetti_d8", keep[("olivetti_faces", 8)], "and wine at $d = 8$, at")
put(A, "two_point_coverage_wine_d8", keep[("wine", 8)], "at $0.94$ and")
print("degenerate two-point splits:", sum(c["n_degenerate_calibration_splits"] for _, c in two), "of",
      sum(c["n_trials"] for _, c in two))
rel = [c["almost_sure_bound_relative_error"] for _, c in two]
put_group(A, "two_point_bound_shortfall_range", {"low": min(rel), "high": max(rel)}, "short of the true one by")
miss = [c["plugin_coverage"]["point"] for r in PLUG for c in r["measurements"]["configs"]
        if c["n_cal"] >= 25 and c["plugin_coverage"]["breaks_nominal"]]
print("misses with 25 or 50 calibration points:", len(miss))
put_group(A, "large_split_miss_coverage_range", {"low": min(miss), "high": max(miss)}, "at coverage")
rho_cov, rho_err = {}, {}
for frac in (0.1, 0.25, 0.5):
    xs, ys, es = [], [], []
    for r in PLUG:
        m = r["measurements"]["manifest"]
        ros_ = m["almost_sure_bound_R"] / math.sqrt(m["variance_proxy_norm_sigma2"])
        for c in r["measurements"]["configs"]:
            if c["n"] == 100 and abs(c["c"] - frac) < 1e-12:
                xs.append(ros_)
                ys.append(c["plugin_coverage"]["point"])
                es.append(c["almost_sure_bound_relative_error"])
    rho_cov[frac] = float(spearmanr(xs, ys).statistic)
    rho_err[frac] = float(spearmanr(xs, es).statistic)
print("Spearman of plug-in coverage with R/sigma at n = 100:", rho_cov, "of the bound's error:", rho_err)
put_group(A, "spearman_coverage_vs_R_over_sigma", {"high": max(rho_cov.values()), "low": min(rho_cov.values())},
          "spearman correlations from")
put(A, "spearman_bound_error_vs_R_over_sigma_25_points", rho_err[0.25], "at correlation")
tc = [c["true_operator_coverage"] for r in PLUG for c in r["measurements"]["configs"]]
put_bound(A, "true_operator_coverage_bound", min(tc), 3, "on the same inference split covers", upper=False)
covering = [(r, c) for r in PLUG for c in r["measurements"]["configs"] if not c["plugin_coverage"]["breaks_nominal"]]
print("plug-in fiber covers at nominal in", len(covering), "configurations")
# The plug-in fiber's radius is the mean over the trials of its worst-direction radius, now its reach, each
# trial at its stored tilt with the normalizers of its calibration split's Bessel residuals there (rebuilt
# from the run's trial streams). The competitors are norm balls; their stored mean radii are read as they are.
PLUG_LZ = {(z["cell_id"], z["n"], z["c"]): z for z in load("operator_real_arms_plugin_normalizers.json.gz")["configs"]}
COMPETITORS = ("matrix-bernstein-plugin", "mtr-oracle-plugin", "wr-eb", "wr-eb-full-sample", "mtr-eb",
               "mtr-eb-full-sample")
ratio = {m: [] for m in COMPETITORS}
for r, c in covering:
    z = PLUG_LZ[(r["cell_id"], c["n"], c["c"])]
    trials = zip(z["trials"]["tilt"], z["trials"]["log_partition_pos"], z["trials"]["log_partition_neg"], strict=True)
    args = [(r["config"]["d"], z["n_inf"], e, z["threshold"], p, q) for e, p, q in trials]
    rank_one = float(np.mean([opr.rank_one_radius(*a) for a in args]))
    assert math.isclose(rank_one, z["radius_mean_rank_one"], rel_tol=1e-10), (r["cell_id"], c["n"], c["c"])
    reach = float(np.mean([opr.operator_reach(*a) for a in args]))
    for m in COMPETITORS:
        if m in c["radius_ratio_to_plugin_fiber"]:
            assert math.isclose(z["competitor_radius_mean"][m] / rank_one, c["radius_ratio_to_plugin_fiber"][m],
                                rel_tol=1e-10)
        ratio[m].append(z["competitor_radius_mean"][m] / reach)
# Narrower than every variance-estimating competitor measured, in every one of these configurations.
assert min(min(v) for v in ratio.values()) > 1.0
put(A, "plugin_narrower_than_every_competitor_count",
    sum(all(ratio[m][i] > 1.0 for m in COMPETITORS) for i in range(len(covering))), "not resolved below nominal, in")
print("smallest competitor-to-fiber ratio:", {m: round(min(v), 4) for m, v in ratio.items()})
put_group(A, "plugin_matrix_bernstein_width", {"low": min(ratio["matrix-bernstein-plugin"]),
                                               "high": max(ratio["matrix-bernstein-plugin"])}, "with plug-in inputs is")
put_group(A, "plugin_eb_width_all_n", {"low": min(ratio["wr-eb-full-sample"]), "high": max(ratio["wr-eb-full-sample"])},
          "as wide. the empirical-bernstein set is")
put_group(A, "plugin_eb_width_inference_split", {"low": min(ratio["wr-eb"]), "high": max(ratio["wr-eb"])},
          "observations and")

# Intervals at a degenerate top eigenvalue (the tie arm).
TIE = arm("tie")
rep = [b["expected_repeated_atoms_per_sample"] for r in TIE for b in r["measurements"]["per_block"]]
put_group(A, "repeated_atoms_range", {"low": min(rep), "high": max(rep)}, "samples repeat")
low = min(r["measurements"]["functionals"][f]["methods"][m]["coverage_pooled"]
          for r in TIE for f in ("lambda_max", "top_gap") for m in ("fiber", "ball_exact", "ball_wreb"))
put(A, "lowest_pooled_coverage", low, "with the lowest pooled coverage at")
STRATA = tie_strata()
ks_at = {f: {key: {g: float(block_means(cid, f).mean()) for g, cid in cells.items()} for key, cells in STRATA.items()}
         for f in ("lambda_max", "top_gap")}
lam0 = [v[0.0] for v in ks_at["lambda_max"].values()]
gap0 = [v[0.0] for v in ks_at["top_gap"].values()]
put_group(A, "ks_at_tie_lambda_max", {"low": min(lam0), "high": max(lam0)}, "at the tie it is")
put_group(A, "ks_at_tie_gap", {"low": min(gap0), "high": max(gap0)}, "$0.39$ for")
by_id = {r["cell_id"]: r for r in TIE}
d16, ref16 = [], []
for key, cells in STRATA.items():
    ref = by_id[cells[16.0]]["measurements"]["smooth_reference_ks"]
    d16.append(abs(ks_at["lambda_max"][key][16.0] - ref))
    ref16.append(ref)
put_bound(A, "ks_minus_smooth_reference_at_g16_bound", max(d16), 4, "x u$ to within", upper=True)
put_group(A, "smooth_reference_ks_range", {"low": min(ref16), "high": max(ref16)}, "that reference distance is")
put(A, "ks_agreement_level", TIE[0]["measurements"]["functionals"]["lambda_max"]["bootstrap_ks_null_floor"], "above the")
pct0 = [by_id[c[0.0]]["measurements"]["functionals"]["top_gap"]["methods"]["boot_pct"]["coverage_pooled"] for c in STRATA.values()]
bas0 = [by_id[c[0.0]]["measurements"]["functionals"]["top_gap"]["methods"]["boot_basic"]["coverage_pooled"] for c in STRATA.values()]
put(A, "percentile_gap_coverage_at_tie", max(pct0), "for the gap covers")
put_group(A, "basic_gap_coverage_at_tie", {"low": min(bas0), "high": max(bas0)}, "and the basic interval")
cn = [by_id[c[0.0]]["measurements"]["centered_norm_ks"] / by_id[c[16.0]]["measurements"]["centered_norm_ks"] for c in STRATA.values()]
put_bound(A, "centered_norm_tie_ratio_bound", max(cn), 3, "at a tie is at most", upper=True)

# The level chosen after seeing the data.
SHOP = arm("shop")
# The selection rule's level grid (a setting of the run): 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2.
LEVELS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
put_group(A, "level_grid_ends", {"low": LEVELS[0], "high": LEVELS[-1]}, "tightest level on the grid")
put(A, "fixed_level", ALPHA, "at the fixed level")
GUAR = ("spectral-fiber", "intrinsic-dimension-oracle", "matrix-bernstein", "sharp-empirical-bernstein",
        "intrinsic-dimension-empirical")


def inflation(r, m):
    return r["measurements"]["per_method"][m]["adversaries"]["tightest-containing-target"]["inflation_over_control"]


fib = [inflation(r, "spectral-fiber")["value"] for r in SHOP]
assert all(inflation(r, "spectral-fiber")["kind"] == "point" for r in SHOP)
put_group(A, "fiber_inflation_range", {"low": min(fib), "high": max(fib)}, "it ranges from")
put(A, "fiber_inflation_median", statistics.median(fib), "with median")
smaller = []
for r in SHOP:
    f = inflation(r, "spectral-fiber")["value"]
    comp = [inflation(r, m)["value"] for m in GUAR[1:] if inflation(r, m)["kind"] == "point"]
    if any(v < f for v in comp):
        smaller.append(comp)
print("configurations where a competitor's resolved inflation is smaller:", len(smaller))
put_group(A, "competitor_inflation_where_smaller", {"low": min(min(c) for c in smaller), "high": max(max(c) for c in smaller)},
          "their inflation then reads")
after = [r["measurements"]["per_method"][m]["adversaries"]["tightest-containing-target"]["miscoverage"] for r in SHOP for m in GUAR]
put_bound(A, "guaranteed_miscoverage_after_rule_bound", max(after), 4, "realized miscoverage at most", upper=True)
ball_fixed = [r["measurements"]["per_method"]["calibrated-ball"]["adversaries"]["honest-control"]["miscoverage"] for r in SHOP]
ball_after = [r["measurements"]["per_method"]["calibrated-ball"]["adversaries"]["tightest-containing-target"]["miscoverage"] for r in SHOP]
put_group(A, "calibrated_ball_miss_fixed_level", {"low": min(ball_fixed), "high": max(ball_fixed)}, "no guarantee, misses")
# Printed as "after the rule its largest miss rate is 0.112": the stored largest value is recorded.
put(A, "calibrated_ball_miss_after_rule_largest", max(ball_after), "its largest miss rate is")
ev = [d["mean_evalue"] for r in SHOP for d in r["measurements"]["draws"]]
print("e-value draws:", len(ev))
put(A, "largest_mean_evalue", max(ev), "the largest being")

# A shared budget across sources: the shared fiber's reach over the reach of the split construction's
# intersection, each fiber at the grid tilt that minimizes its own reach (see pool_reading above).
POOL = arm("pool")
ks2, m2 = pool_series(2, "matched")
_, m8 = pool_series(8, "matched")
put_group(A, "matched_ratio_k2", {"d2": m2[ks2.index(2)], "d8": m8[ks2.index(2)]}, "at both dimensions, from")
put_group(A, "matched_ratio_k20", {"d2": m2[ks2.index(20)], "d8": m8[ks2.index(20)]}, "at $k = 2$ to")
put_bound(A, "threshold_gap_error_bound", max(r["measurements"]["threshold_gap_error"] for r in POOL), 16,
          "above the shared one, to", upper=True)
lowv = pool_series(2, "low")[1] + pool_series(8, "low")[1]
put_group(A, "low_spread_ratio_range", {"low": min(lowv), "high": max(lowv)}, "stays below one, at")
highv = pool_series(2, "high")[1] + pool_series(8, "high")[1]
vsr = [r["measurements"]["variance_scale_ratio"] for r in POOL if r["config"]["hetero"] == "high"]
print("high-spread ensembles:", len(highv), "sharing loses in", sum(v > 1 for v in highv), "variance-scale ratios",
      min(vsr), max(vsr))
put(A, "high_spread_loss_count", sum(v > 1 for v in highv), "sharing loses in")
put_bound(A, "high_spread_loss_factor_bound", max(highv), 1, "radius factors up to", upper=True)
naive = [v for r in POOL for k, v in r["measurements"]["miscoverage"].items() if "naive" in k]
print("naive-pooling rows:", len(naive))
put_bound(A, "naive_pooling_miscoverage_bound", max(naive), 4, "with miscoverage at most", upper=True)

# The split of the slack ledger's gap: 108 families of real atoms, the law of S_n enumerated exactly.
FAM = ledger_families()
tr = [x for _, f in FAM for x in f["rows"] if x["trace_scale_resolved"]]
assert all(x["raw_share_nc"] <= min(x["raw_share_psi"], x["raw_share_scal"]) for x in tr)
print("families:", len(FAM), "trace-resolved rows:", len(tr))
put(A, "deficit_share_median", statistics.median(x["raw_share_nc"] for x in tr), "its median share is")
put(A, "deficit_share_largest", max(x["raw_share_nc"] for x in tr), "and its largest")
put(A, "surrogate_largest_fraction", sum(x["raw_share_psi"] >= max(x["raw_share_nc"], x["raw_share_scal"]) for x in tr) / len(tr),
    "the surrogate is the largest at")
assert all(x["nat_share_psi"] >= max(x["nat_share_nc"], x["nat_share_scal"]) for x in tr)
put(A, "nat_scale_deficit_smallest_fraction",
    sum(x["nat_share_nc"] <= min(x["nat_share_psi"], x["nat_share_scal"]) for x in tr) / len(tr),
    "with the deficit the smallest at")
put_bound(A, "large_tilt_relative_deviation_bound", max(f["large_tilt"]["relative_deviation"] for _, f in FAM), 10,
          "to within", upper=True)
ends_above = sum(
    (max((x for x in f["rows"] if x["trace_scale_resolved"]), key=lambda x: x["eta"])["raw_share_scal"]
     > max((x for x in f["rows"] if x["trace_scale_resolved"]), key=lambda x: x["eta"])["raw_share_psi"]) for _, f in FAM)
print("families where the scalarization ends above the surrogate:", ends_above,
      "with intrinsic dimension above 2:", sum(f["intrinsic_dimension"] > 2 for _, f in FAM))
for r, f in FAM:
    trs = [x for x in f["rows"] if x["trace_scale_resolved"]]
    last = max(trs, key=lambda x: x["eta"])
    top = max(x["raw_share_scal"] - x["raw_share_psi"] for x in trs)
    if (top > 0) != (last["raw_share_scal"] - last["raw_share_psi"] > 0):
        lead = [x["eta"] for x in trs if x["raw_share_scal"] > x["raw_share_psi"]]
        print("sign change within the window:", r["config"]["dataset"], "d", f["d"], "K", f["K"], "n", f["n"])
        put(A, "flip_family_intrinsic_dimension", f["intrinsic_dimension"], "with intrinsic dimension")
        put_group(A, "flip_family_lead_tilts", {"low": min(lead), "high": max(lead)}, "leads over tilts")
        put_bound(A, "flip_family_lead_bound", top, 3, "by up to", upper=True)
        put(A, "flip_family_limiting_share_difference", 2 * f["large_tilt"]["predicted_raw_share_psi"] - 1,
            "the limiting shares differ by")
put_bound(A, "small_tilt_surrogate_share_bound", min(f["small_tilt_raw_share_psi"] for _, f in FAM), 2,
          "the surrogate takes at least", upper=False)

# %% [markdown]
# ## The noncommutative deficit and the fiber radius on real noise geometry
#
# Per-cell rows of the deficit arm (30 pairs of atoms at every dataset and projection dimension,
# each read at four operator scales and at five positions on a rotation path, and the deficit at
# the fiber's own tilt), and of the two radius arms (the real atom laws, and bounded sign noise on
# their measured spectra). The 95% BCa intervals over pairs are read as the run stored them; every
# point value is recomputed here from the rows. The medians of the first table also carry a 95%
# distribution-free interval, from the order statistics of their pairs, computed here. Two stored re-runs
# complete the rows: the radius arm's refine with the plain fiber's reach as its objective, and the
# normalizers at every grid tilt of the deficit arm's tilt rule.

# %%
L = "real-operator-slack-ledger"
LED = load_rows("slack_ledger_cells.jsonl.gz")
IV = load("slack_ledger_intervals.json")
SCALES = tuple(float(s) for s in IV["spearman_index_vs_deficit_by_scale"])  # 0.5, 1, 2, 3
REF = SCALES.index(2.0)  # the reference operator scale
REAL = 4  # the real pair is the last position on the rotation path (0, 1/4, 1/2, 3/4, 1)
ORDER = ("digits", "covtype", "breast_cancer", "wine", "california_housing", "olivetti_faces")
LABEL = {"digits": "Handwritten digits", "covtype": "Forest cover type", "breast_cancer": "Breast cancer",
         "wine": "Wine", "california_housing": "California housing", "olivetti_faces": "Olivetti faces"}
GT = [r for r in LED if r["config"]["arm"] == "gt" and r["exit_status"] == "ok"]
GAMMA = np.array([p["gamma_nc"] for r in GT for p in r["measurements"]["pairs"]])  # pair x position x scale
INDEX = np.array([p["commutator_index"] for r in GT for p in r["measurements"]["pairs"]])  # pair x position
PAIR_DS = np.array([r["config"]["dataset"] for r in GT for _ in r["measurements"]["pairs"]])
real = GAMMA[:, REAL, :]
idx = INDEX[:, REAL]
print("real pairs:", real.shape[0], "commuting counterparts' largest |deficit|:", float(np.abs(GAMMA[:, 0, :]).max()))


def sig(x: float, s: int = 2, carry: bool = True) -> str:
    """``x`` at ``s`` significant figures; with carry=False the decimals follow the unrounded magnitude."""
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    dec = s - 1 - e
    if carry and math.floor(math.log10(abs(round(x, dec)))) > e:
        dec -= 1
    return f"{round(x, dec):.{max(dec, 0)}f}"


def sci(x: float, s: int = 2) -> str:
    e = math.floor(math.log10(abs(x)))
    m = round(x / 10**e, s - 1)
    if m >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{s - 1}f} \\times 10^{{{e}}}"


def small(x: float, carry: bool = True) -> str:
    """A deficit as the tables print it: two significant figures, in scientific form below 0.001."""
    return sci(x) if abs(x) < 1e-3 else sig(x, 2, carry)


def count(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


# Table: the median and largest deficit by dataset and operator scale.
lines = [
    "\\begin{tabular}{lrrrrrrr}",
    "\\toprule",
    " & & \\multicolumn{4}{c}{Median deficit (nats) at scale $s$} & \\multicolumn{2}{c}{Largest (nats)} \\\\",
    "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}",
    "Dataset & Pairs & " + " & ".join(f"${s:g}$" for s in SCALES) + " & $s = 2$ & $s = 3$ \\\\",
    "\\midrule",
]


def scale_row(name: str, sel: np.ndarray) -> str:
    g = real[sel]
    med = [small(float(np.median(g[:, i]))) for i in range(len(SCALES))]
    big = [f"{float(g[:, i].max()):.2f}" for i in (REF, SCALES.index(3.0))]
    return f"{name} & ${count(int(sel.sum()))}$ & " + " & ".join(f"${v}$" for v in med + big) + " \\\\"


lines.append(scale_row("All six", np.ones(len(real), dtype=bool)))
lines.append("\\midrule")
for ds in ORDER:
    lines.append(scale_row(LABEL[ds], PAIR_DS == ds))
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("deficit_by_operator_scale.tex", "\n".join(lines))
# The caption bounds the sampling error of each median in that table by its 95% distribution-free
# interval over the pairs: the order statistics x_(j) and x_(N+1-j), with j the largest index whose
# coverage P(j <= B <= N - j), B ~ Binomial(N, 1/2), is at least 0.95. It prints the largest factor by
# which an end of an interval departs from its median, over the four scales, for the six datasets
# together and for each dataset alone.
MEDIAN_INTERVAL_LEVEL = 0.95


def median_interval(x: np.ndarray) -> tuple[float, float]:
    x = np.sort(x)
    n = len(x)
    j = 1
    while j < n // 2 and binom.cdf(n - j - 1, n, 0.5) - binom.cdf(j, n, 0.5) >= MEDIAN_INTERVAL_LEVEL:
        j += 1
    return float(x[j - 1]), float(x[n - j])


def interval_factor(name: str, sel: np.ndarray) -> float:
    out = []
    for i, s in enumerate(SCALES):
        g = real[sel, i]
        med = float(np.median(g))
        lo, hi = median_interval(g)
        assert 0.0 < lo <= med <= hi, (name, s, lo, med, hi)
        out.append(max(med / lo, hi / med))
        print(f"  median interval, {name}, s = {s:g}: {med:.4g} in [{lo:.4g}, {hi:.4g}] ({int(sel.sum())} pairs)")
    return max(out)


MEDIAN_FACTOR_ALL = interval_factor("All six", np.ones(len(real), dtype=bool))
MEDIAN_FACTOR_ONE = max(interval_factor(LABEL[ds], PAIR_DS == ds) for ds in ORDER)
print(f"each median's 95% interval lies within a factor of {MEDIAN_FACTOR_ALL:.4f} of it for the six datasets "
      f"together and {MEDIAN_FACTOR_ONE:.4f} for each dataset")

# Table: the deficit at s = 2 by fifth of the commutator index, and along the rotation path.
edges = np.quantile(idx, [0.2, 0.4, 0.6, 0.8])
fifth = np.searchsorted(edges, idx, side="right")
bounds = [float(idx.min())] + [float(e) for e in edges] + [float(idx.max())]
fifth_med = [float(np.median(real[fifth == b, REF])) for b in range(5)]
fifth_ci = {0: IV["smallest_fifth_median_at_scale_2"], 4: IV["largest_fifth_median_at_scale_2"]}
for b, ci in fifth_ci.items():
    assert abs(ci[0] - fifth_med[b]) < 1e-15 * max(1.0, abs(ci[0])), (b, ci, fifth_med[b])


def ends(lo: float, hi: float) -> str:
    return f"$[{sig(lo, 3)}, {sig(hi, 3)}]$"


def idx_text(x: float) -> str:
    return f"{x:.3f}" if x < 0.01 else f"{x:.2f}"


lines = [
    "\\begin{tabular}{lrrrr}",
    "\\toprule",
    " & Commutator index & Pairs & Median deficit (nats) & $95\\%$ interval \\\\",
    "\\midrule",
    "\\multicolumn{5}{l}{Real pairs, by fifth of the index} \\\\",
]
for b, name in enumerate(("Smallest fifth", "Second fifth", "Third fifth", "Fourth fifth", "Largest fifth")):
    ci = ends(*fifth_ci[b][1:]) if b in fifth_ci else "--"
    lines.append(f"{name} & ${idx_text(bounds[b])}$ to ${idx_text(bounds[b + 1])}$ & ${count(int((fifth == b).sum()))}$ "
                 f"& ${sig(fifth_med[b])}$ & {ci} \\\\")
lines += ["\\midrule", "\\multicolumn{5}{l}{Rotation path, by position (median index)} \\\\"]
path_med_index = [float(np.median(INDEX[:, t])) for t in range(5)]
path_med = [float(np.median(GAMMA[:, t, REF])) for t in range(5)]
for t, (name, key) in enumerate(zip(("Commuting counterpart", "One quarter", "One half", "Three quarters", "Real pair"),
                                    ("0", "0.25", "0.5", "0.75", "1"))):
    ci = IV["median_by_dial_position_at_scale_2"][key]
    assert abs(ci[0] - path_med[t]) < 1e-15, (key, ci, path_med[t])
    zero = abs(path_med[t]) < 1e-12
    mi = "0" if abs(path_med_index[t]) < 1e-9 else f"{path_med_index[t]:.2f}"
    lines.append(f"{name} & ${mi}$ & ${count(len(INDEX))}$ & ${'0' if zero else sig(path_med[t])}$ & "
                 f"{'--' if zero else ends(ci[1], ci[2])} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("deficit_by_commutator_index.tex", "\n".join(lines))

# Table: the deficit at the fiber's own tilt (c = 1), by dataset, sample size and kind of pair.
series: dict[tuple, dict] = {}
for r in GT:
    for t in r["measurements"]["tilt"]:
        ci1 = t["c"].index(1.0)
        for kind in ("atom_pairs", "sum_pairs"):
            s = series.setdefault((r["config"]["dataset"], t["n"], kind), {"g": [], "norm": []})
            s["g"] += t[kind]["gamma_nc"][ci1]
            s["norm"] += t[kind]["norm"][ci1]
NS = sorted({k[1] for k in series})
# The fiber operates at the tilt its radius rule selects on a 24-point grid, for each law and each n. The
# run's rule minimized the radius along a rank-one direction; the fiber's worst-direction radius is its
# reach (see "The fiber's reach in operator norm"). The normalizers log Z_n(+-eta) at every grid tilt are
# stored with each operating tilt. On them the two rules select the same grid tilt, the stored eta_op, in
# all 102 cases, so the deficits stand as the run stored them. Each eta_op is the tilt of those deficits:
# an atom pair's stored norm at c is c eta_op times the larger operator norm of its two atoms.
OPT = load("slack_ledger_operating_tilt_grid.json")
assert OPT["threshold"] == math.log(1 / 0.05)
GT_BY_ID = {r["cell_id"]: r for r in GT}
assert sorted(GT_BY_ID) == sorted(row["cell_id"] for row in OPT["rows"])
for row in OPT["rows"]:
    tilts = {t["n"]: t for t in GT_BY_ID[row["cell_id"]]["measurements"]["tilt"]}
    assert sorted(tilts) == sorted(x["n"] for x in row["by_n"])
    for x in row["by_n"]:
        z = list(zip(row["grid"], x["log_Z_pos"], x["log_Z_neg"]))
        rank_one = [opr.rank_one_radius(row["d"], x["n"], e, OPT["threshold"], zp, zn) for e, zp, zn in z]
        reach = [opr.operator_reach(row["d"], x["n"], e, OPT["threshold"], zp, zn) for e, zp, zn in z]
        assert row["grid"][int(np.argmin(rank_one))] == x["eta_op"] == row["grid"][int(np.argmin(reach))]
        t = tilts[x["n"]]
        for ci, cm in enumerate(t["c"]):
            assert all(math.isclose(v, cm * x["eta_op"] * m, rel_tol=1e-12)
                       for v, m in zip(t["atom_pairs"]["norm"][ci], row["pair_max_norm"]))
print("operating tilts the reach selects as the rank-one radius did:", sum(len(row["by_n"]) for row in OPT["rows"]))
lines = [
    "\\begin{tabular}{lrrrrrrr}",
    "\\toprule",
    " & & \\multicolumn{3}{c}{Atom pairs} & \\multicolumn{3}{c}{Sum pairs} \\\\",
    "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
    "Dataset & $n$ & Median & Largest & $\\eta\\lVert W\\rVert$ & Median & Largest & $\\eta\\lVert S_{n-1}\\rVert$ \\\\",
    "\\midrule",
]
for ds in ORDER:
    for j, n in enumerate(NS):
        cells = []
        for kind in ("atom_pairs", "sum_pairs"):
            s = series[(ds, n, kind)]
            cells += [small(float(np.median(s["g"])), carry=False), small(max(s["g"]), carry=False),
                      sig(float(np.median(s["norm"])), 2, carry=False)]
        lines.append(f"{LABEL[ds] if j == 0 else ''} & ${count(n)}$ & " + " & ".join(f"${c}$" for c in cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("deficit_at_operating_tilt.tex", "\n".join(lines))

# Tables: the worst-direction radius against the intrinsic-dimension bound, under the real atom laws
# and under bounded sign noise on their measured spectra.
LAW = {r["config"]["dataset"]: {c["n"]: c for c in r["measurements"]["configs"]} for r in LED
       if r["config"]["arm"] == "radius_law" and r["exit_status"] == "ok"}
SPEC = {r["config"]["dataset"]: {c["n"]: c for c in r["measurements"]["configs"]} for r in LED
        if r["config"]["arm"] == "radius_spec" and r["exit_status"] == "ok"}
RN = sorted(next(iter(LAW.values())))
# The plain fiber's worst-direction radius is its reach (see "The fiber's reach in operator norm"). The run
# refined the plain fiber's tilt by the larger of its two rank-one radii. The reach's refined tilt comes from
# a re-run of the arm's refine with the reach as its objective (slack_ledger_reach_refined.json): the run's
# 24-point grid, the bounded search between the grid minimizer's neighbours, the run's tolerance. That
# re-run first reproduces the run's refined tilt and rank-one radius. The reach's grid minimizer is the
# run's in all 18 configurations, so the grid-tilt column stands. The shifted fiber's radius is its reach
# already: its statistic sum_j (cosh(eta s_j) - 1) is smallest at fixed ||S_n|| with the spectrum in one
# eigenvalue. Under sign noise the signs are balanced in each coordinate, so the two normalizers agree to
# rounding and the rank-one radius is the reach.
LAW_D = {r["config"]["dataset"]: len(r["measurements"]["variance_spectrum"]) for r in LED
         if r["config"]["arm"] == "radius_law" and r["exit_status"] == "ok"}
SPEC_D = {r["config"]["dataset"]: len(r["measurements"]["spectrum"]) for r in LED
          if r["config"]["arm"] == "radius_spec" and r["exit_status"] == "ok"}
RRF = load("slack_ledger_reach_refined.json")
RR = {(x["dataset"], x["n"]): x for x in RRF["configs"]}
assert sorted(RR) == sorted((ds, n) for ds, by_n in LAW.items() for n in by_n)
for ds, by_n in LAW.items():
    for c in by_n.values():
        pr, x = c["plain_refined"], RR[(ds, c["n"])]
        y, thr, bound = x["reach_refined"], RRF["threshold"], x["bound_intrinsic"]
        # The re-run reproduces the run's grid tilt, refined tilt, rank-one radius, bound and intrinsic
        # dimension, and its reach at the run's refined tilt is the one that follows from the stored row.
        assert x["d"] == LAW_D[ds] and thr == math.log(1 / 0.05) and x["grid_eta"] == c["plain_grid"]["eta"]
        assert x["rank_one_refined"]["eta"] == pr["eta"] and x["rank_one_refined"]["radius"] == pr["radius"]
        assert math.isclose(bound, pr["radius"] / c["ratio_plain_bound_refined"], rel_tol=1e-12)
        assert math.isclose(x["phi_refined_radius"], c["ratio_phi_bound_refined"] * bound, rel_tol=1e-12)
        assert x["log_intrinsic_dimension"] == c["log_intrinsic_dimension"]
        reach_run = opr.reach_from_rank_one(LAW_D[ds], c["n"], pr["eta"], pr["radius"],
                                            c["normalizer_asymmetry_at_plain_tilt"])
        assert math.isclose(x["rank_one_refined"]["reach"], reach_run, rel_tol=1e-12)
        # The reach at its refined tilt, from the normalizers there, lies inside the run's bracket, above the
        # rank-one radius and at or below the reach at the run's refined tilt.
        reach = opr.operator_reach(LAW_D[ds], c["n"], y["eta"], thr, y["log_Z_pos"], y["log_Z_neg"])
        assert math.isclose(reach, y["reach"], rel_tol=1e-12) and x["bracket"][0] < y["eta"] < x["bracket"][1]
        assert pr["radius"] < reach <= reach_run
        c["eta_plain_reach_tilt"] = y["eta"]
        c["normalizer_asymmetry_at_plain_reach_tilt"] = abs(y["log_Z_pos"] - y["log_Z_neg"])
        c["gamma_dim_at_plain_reach_tilt"] = y["gamma_dim"]
        c["ratio_plain_bound_reach"] = reach / bound
        c["ratio_phi_plain_reach"] = x["phi_refined_radius"] / reach
for ds, by_n in SPEC.items():
    for c in by_n.values():
        pr = c["plain_refined"]
        assert c["normalizer_asymmetry_at_plain_tilt"] < 1e-12
        reach = opr.reach_from_rank_one(SPEC_D[ds], c["n"], pr["eta"], pr["radius"],
                                        c["normalizer_asymmetry_at_plain_tilt"])
        assert math.isclose(reach, pr["radius"], rel_tol=1e-12)


def acct(c: dict, tilt: str) -> float:
    return c[f"gamma_dim_at_plain_{tilt}_tilt"] - c["log_intrinsic_dimension"]


hdr = "$\\Gamma_{\\dim} - \\log(\\operatorname{Tr}V/\\lVert V\\rVert)$"
lines = [
    "\\begin{tabular}{lrrrrrr}",
    "\\toprule",
    f" & & \\multicolumn{{3}}{{c}}{{Radius ratio}} & \\multicolumn{{2}}{{c}}{{{hdr}}} \\\\",
    "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
    "Dataset & $n$ & Plain/bound & Shifted/bound & Shifted/plain & Grid tilt & Refined tilt \\\\",
    "\\midrule",
]
for ds in ORDER:
    for j, n in enumerate(RN):
        c = LAW[ds][n]
        vals = [f"{c['ratio_plain_bound_reach']:.3f}", f"{c['ratio_phi_bound_refined']:.3f}",
                f"{c['ratio_phi_plain_reach']:.3f}", f"{acct(c, 'grid'):+.2f}", f"{acct(c, 'reach'):+.2f}"]
        lines.append(f"{LABEL[ds] if j == 0 else ''} & ${count(n)}$ & " + " & ".join(f"${v}$" for v in vals) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("radius_under_real_atom_laws.tex", "\n".join(lines))
lines = [
    "\\begin{tabular}{lrrrrrr}",
    "\\toprule",
    " & & \\multicolumn{2}{c}{Plain/bound} & & & \\\\",
    "\\cmidrule(lr){3-4}",
    f"Dataset & $n$ & Grid tilt & Refined tilt & Shifted/bound & Shifted/plain & {hdr} \\\\",
    "\\midrule",
]
for ds in ORDER:
    for j, n in enumerate(RN):
        c = SPEC[ds][n]
        vals = [f"{c['ratio_plain_bound_grid']:.3f}", f"{c['ratio_plain_bound_refined']:.3f}",
                f"{c['ratio_phi_bound_refined']:.3f}", f"{c['ratio_phi_plain_refined']:.3f}", f"{acct(c, 'refined'):+.2f}"]
        lines.append(f"{LABEL[ds] if j == 0 else ''} & ${count(n)}$ & " + " & ".join(f"${v}$" for v in vals) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("radius_under_sign_noise.tex", "\n".join(lines))

# %% [markdown]
# ### Numbers printed in "The noncommutative deficit and the fiber radius on real noise geometry"

# %%
put(L, "median_deficit_scale_2", float(np.median(real[:, REF])), "operator scale $2$ its median is")
# The run's registered "small" deficit at s = 2: a median of at most 0.05 nats, a maximum of at most 0.5.
SMALL_MEDIAN, SMALL_MAX = 0.05, 0.5
print("pairs above", SMALL_MAX, "nats at s = 2:", int((real[:, REF] > SMALL_MAX).sum()))
put(L, "registered_small_max_intro", SMALL_MAX, "of the $1{,}020$ pairs exceed")
at_tilt_all = {kind: [g for (ds, n, k), s in series.items() if k == kind for g in s["g"]] for kind in ("atom_pairs", "sum_pairs")}
put(L, "largest_deficit_at_operating_tilt_intro", max(at_tilt_all["sum_pairs"]), "own tilt the largest deficit is")
put(L, "variance_retained_smallest", min(r["measurements"]["variance_fraction_retained"] for r in GT),
    "the projections retain from")
# The exponents of a pair are drawn uniformly from [0.2, 1.5] (the run's sampling range).
EXPONENTS = (0.2, 1.5)
put_group(L, "exponent_range", {"low": EXPONENTS[0], "high": EXPONENTS[1]}, "drawn uniformly from")
put_group(L, "operator_scales", {"smallest": SCALES[0]}, "read at the operator scales")
put_bound(L, "smallest_real_deficit_bound", float(real.min()), 10, "on every real pair it is at least", upper=False)
assert all(np.all(np.diff(real[k]) > 0) for k in range(len(real)))
put(L, "scale_low_disjoint", SCALES[0], "bca intervals over pairs at $s =")
put(L, "scale_low_ratio", SCALES[0], "the deficits at $s = 3$ and at $s =")
print("median over pairs of the ratio between s = 3 and s = 0.5:", float(np.median(real[:, 3] / real[:, 0])))
put(L, "median_deficit_scale_2_again", float(np.median(real[:, REF])), "$s = 2$ the median is")
ci_real = IV["median_by_dial_position_at_scale_2"]["1"]
put_group(L, "median_deficit_scale_2_interval", {"low": ci_real[1], "high": ci_real[2]}, "$0.018$ nats, with interval")
put(L, "registered_small_median", SMALL_MEDIAN, "a median of at most")
put(L, "registered_small_max", SMALL_MAX, "a maximum of at most")
put(L, "registered_small_max_exceeded", SMALL_MAX, "does not. five pairs exceed")
top5 = np.argsort(real[:, REF])[-5:]
put(L, "largest_deficit_scale_2", float(real[:, REF].max()), "the largest is")
put_group(L, "top_five_index_range", {"low": float(idx[top5].min()), "high": float(idx[top5].max())}, "commutator indices from")
put(L, "median_index_real_pairs", float(np.median(idx)), "against a median of")
put(L, "largest_deficit_scale_3", float(real[:, SCALES.index(3.0)].max()), "$s = 3$ the largest deficit is")
put_group(L, "exponent_range_caption", {"low": EXPONENTS[0], "high": EXPONENTS[1]}, "exponents drawn from")
put_group(L, "index_range", {"low": float(idx.min()), "high": float(idx.max())}, "over the real pairs it ranges from")
put(L, "index_median", float(np.median(idx)), "with median")
sp = [float(spearmanr(idx, real[:, i]).statistic) for i in range(len(SCALES))]
put_group(L, "spearman_index_deficit", {"low": min(sp), "high": max(sp)}, "rank correlation lies between")
bca_low = min(v[1] for v in IV["spearman_index_vs_deficit_by_scale"].values())
put_bound(L, "spearman_bca_lower_end_bound", bca_low, 2, "bca interval above", upper=False)
put(L, "largest_fifth_median", fifth_med[4], "the largest index has a median deficit of")
put_group(L, "largest_fifth_interval", {"low": fifth_ci[4][1], "high": fifth_ci[4][2]}, "$0.058$ nats, with interval")
put(L, "smallest_fifth_median", fifth_med[0], "the smallest index has")
put_group(L, "smallest_fifth_interval", {"low": fifth_ci[0][1], "high": fifth_ci[0][2]}, "$0.0017$ nats, with interval")
# The caption of the table of medians by scale (the order-statistic intervals above).
put(L, "median_interval_level", MEDIAN_INTERVAL_LEVEL, "each median's $")
put_bound(L, "median_interval_factor_all_six", MEDIAN_FACTOR_ALL, 1, "of its pairs, lies within a factor of $",
          upper=True)
put_bound(L, "median_interval_factor_each_dataset", MEDIAN_FACTOR_ONE, 1, "together and within a factor of $",
          upper=True)
put(L, "path_median_index_middle", path_med_index[2], "the middle of the path, at")
put(L, "path_median_index_real", path_med_index[REAL], "at the real pair it is")
print("index rises at every step on", int(sum(np.all(np.diff(INDEX[k]) > 0) for k in range(len(INDEX)))), "pairs")
put(L, "path_median_deficit_middle", path_med[2], "peaks at the same position, at")
put(L, "path_median_deficit_real", path_med[REAL], "nats, against")
same, positive = [], []
for i in range(len(SCALES)):
    a = INDEX[:, 1:]
    b = GAMMA[:, 1:, i]
    same.append(float(np.mean([list(np.argsort(a[k])) == list(np.argsort(b[k])) for k in range(len(a))])))
    positive.append(float(np.mean([spearmanr(a[k], b[k]).statistic > 0 for k in range(len(a))])))
print("positions ordered alike, by scale:", same, "positive rank correlation, by scale:", positive)
put(L, "path_same_order_fraction_scale_2", same[REF], "alike on")
put(L, "path_positive_correlation_fraction_scale_2", positive[REF], "is positive on")
put_bound(L, "path_positive_correlation_fraction_all_scales_bound", min(positive), 2, "positive on at least", upper=False)
C_MULT = GT[0]["measurements"]["tilt"][0]["c"]
put_group(L, "tilt_multiples", {"a": C_MULT[0], "b": C_MULT[1]}, "the median deficit increases with")
increasing = 0
for r in GT:
    for t in r["measurements"]["tilt"]:
        for kind in ("atom_pairs", "sum_pairs"):
            meds = [float(np.median(v)) for v in t[kind]["gamma_nc"]]
            increasing += all(meds[i + 1] > meds[i] for i in range(len(meds) - 1))
print("series increasing in c:", increasing)
put(L, "operating_tilt_median_atom_pairs", float(np.median(at_tilt_all["atom_pairs"])), "$c = 1$ its median is")
put(L, "operating_tilt_median_sum_pairs", float(np.median(at_tilt_all["sum_pairs"])), "nats on atom pairs and")
put_group(L, "operating_tilt_largest", {"atom": max(at_tilt_all["atom_pairs"]), "sum": max(at_tilt_all["sum_pairs"])},
          "the largest values are")
norm_sum = [float(np.median(s["norm"])) for k, s in series.items() if k[2] == "sum_pairs"]
norm_atom = [float(np.median(s["norm"])) for k, s in series.items() if k[2] == "atom_pairs"]
put_group(L, "sum_norm_range", {"low": min(norm_sum), "high": max(norm_sum)}, "median operator norms")
put_group(L, "atom_norm_range", {"low": min(norm_atom), "high": max(norm_atom)}, "of an atom pair sits at")
put(L, "largest_deficit_at_operating_tilt_caption", max(at_tilt_all["sum_pairs"]), "the largest deficit on real pairs is")
SPECTRA = load("real_spectra_results.json.gz")
put(L, "alpha", SPECTRA["alpha"], "a dataset and a sample size")
law = [c for ds in ORDER for c in LAW[ds].values()]
spec = [c for ds in ORDER for c in SPEC[ds].values()]
pb = [c["ratio_plain_bound_reach"] for c in law]
put_group(L, "real_law_plain_ratio_range", {"low": min(pb), "high": max(pb)}, "configurations, with ratios from")
# The accounting at the plain fiber's refined tilt, the tilt that minimizes its reach.
larger = [acct(c, "reach") for c in law if acct(c, "reach") > 0]
print("real laws: accounting predicts the side in", len(law) - len(larger), "of", len(law), "; the entropic functional",
      "is the larger at", [(ds, n) for ds in ORDER for n, c in sorted(LAW[ds].items()) if acct(c, "reach") > 0])
put_group(L, "real_law_entropic_excess_range", {"low": min(larger), "high": max(larger)}, "the entropic functional is the larger, by")
cv = LAW["covtype"][200]
put(L, "covtype_n200_grid_accounting", acct(cv, "grid"), "the entropic functional exceeds")
put(L, "covtype_n200_refined_over_grid_tilt", cv["eta_plain_reach_tilt"] / cv["plain_grid"]["eta"],
    "at the refined tilt,")
put(L, "covtype_n200_refined_accounting", acct(cv, "reach"), "the difference is")
put_bound(L, "real_law_shifted_ratio_bound", max(c["ratio_phi_bound_refined"] for c in law), 2,
          "shifted fiber's radius is below", upper=True)
sp_law = [c["ratio_phi_plain_reach"] for c in law]
put_group(L, "real_law_shifted_over_plain_range", {"low": min(sp_law), "high": max(sp_law)}, "the plain radius in all $18$, at")
asym = [c["normalizer_asymmetry_at_plain_reach_tilt"] for c in law]
put_group(L, "real_law_normalizer_asymmetry_range", {"low": min(asym), "high": max(asym)}, "their two normalizers differ by")
ch = LAW["california_housing"][50]
assert ch["phi_refined"]["grid_edge"]
trv = sum(next(r for r in LED if r["config"]["arm"] == "radius_law" and r["config"]["dataset"] == "california_housing")
          ["measurements"]["variance_spectrum"])
limit = math.sqrt(trv / (SPECTRA["alpha"] * 50))
put_bound(L, "california_n50_shifted_radius_from_limit_bound", abs(ch["phi_refined"]["radius"] / limit - 1), 4,
          "there it is within", upper=True)
pbs = [c["ratio_plain_bound_refined"] for c in spec]
put_group(L, "sign_noise_plain_ratio_range", {"low": min(pbs), "high": max(pbs)}, "configurations, with ratios from")
assert all(acct(c, "refined") < 0 for c in spec)
put_bound(L, "sign_noise_shifted_ratio_bound", max(c["ratio_phi_bound_refined"] for c in spec), 2,
          "the shifted radius is below", upper=True)
sps = [c["ratio_phi_plain_refined"] for c in spec]
put_group(L, "sign_noise_shifted_over_plain_range", {"low": min(sps), "high": max(sps)}, "$0.97$. it is")
eta_grid = spec[0]["grid_eta"]
put(L, "sign_noise_tilt_grid_factor", eta_grid[1] / eta_grid[0], "stepping by a factor of")
grid_above = [c["ratio_plain_bound_grid"] - 1 for c in spec if c["ratio_plain_bound_grid"] > 1]
print("sign noise: plain radius above the bound on the grid in", len(grid_above), "of", len(spec))
# Printed as "the largest excess being 2.8%" and "by up to 13.0%": the stored largest values are recorded.
put(L, "sign_noise_grid_excess_largest", max(grid_above), "configurations, the largest excess being")
put(L, "sign_noise_grid_overstatement_largest",
    max(c["plain_grid"]["radius"] / c["plain_refined"]["radius"] - 1 for c in spec),
    "its value at the refined tilt by up to")

# %% [markdown]
# ## Real spectra in the location model, and the boundary where the covariance model leaves the construction
#
# The panel of 36 configurations (six datasets, three sample sizes, two planted parameters) with
# the radii of the fiber and of its competitors, the volume comparison on the one dataset whose
# reference weights pass the effective-sample-size gate, and the Gaussian covariance sweep.

# %%
R = "real-spectra-location-model-boundary"
MAN = {d["name"]: d for d in SPECTRA["dataset_manifest"]}
CELLS = SPECTRA["cells"]
PANEL = [c for c in CELLS if c["arm"] == 1 and "volume" not in c["cell_id"]]
print("panel configurations:", len(PANEL))
sr = [d["stable_rank_atom_set"] for d in MAN.values()]
put_group(R, "stable_rank_range", {"low": min(sr), "high": max(sr)}, "stable ranks from")
put(R, "stable_rank_ratio_d64", MAN["digits"]["stable_rank_atom_set"] / MAN["olivetti_faces"]["stable_rank_atom_set"],
    "differ by a factor of")
print("eigendirections dropped:", {k: d["eigendirections_dropped"] for k, d in MAN.items()})


# Each fiber's worst-direction radius is its reach (see "The fiber's reach in operator norm"), read from
# the run's five batches per configuration at the stored tilt. Each reading first reproduces the stored
# rank-one radii and the stored intervals of the calibrated fiber and of the ball.
PB = {c["cell_id"]: c for c in load("real_spectra_per_batch.json.gz")["cells"]}
assert sorted(PB) == sorted(c["cell_id"] for c in PANEL)
REACH: dict[str, dict] = {}
for c in PANEL:
    b, rad = PB[c["cell_id"]], c["measurements"]["radius"]
    assert b["tilt_eta"] == c["measurements"]["tilt_eta"] and b["threshold_markov"] == math.log(1 / SPECTRA["alpha"])
    x = opr.per_batch_reach(b)
    assert x["rank_one"]["fiber_exhausted"] == rad["fiber_exhausted"] and x["oracle_ball_exact"] == rad["oracle_ball_exact"]
    assert math.isclose(x["rank_one"]["fiber_markov"], rad["fiber_markov"], rel_tol=1e-12)
    REACH[c["cell_id"]] = x["reach"] | {k: x[k] for k in ("fiber_exhausted_interval", "oracle_ball_exact_interval")}
for key in ("fiber_exhausted", "fiber_markov"):
    over = [REACH[c["cell_id"]][key] / c["measurements"]["radius"][key] for c in PANEL]
    print(f"{key}: reach over the rank-one radius from {min(over):.6f} to {max(over):.6f}")


def radius(c: dict, key: str) -> float:
    """A set's worst-direction radius: the reach for the two fibers, the stored radius for the norm balls."""
    return REACH[c["cell_id"]][key] if key in ("fiber_markov", "fiber_exhausted") else c["measurements"]["radius"][key]


def factors(base: str, comp: str) -> list[float]:
    return [radius(c, comp) / radius(c, base) for c in PANEL]


COMP = ("wang_ramdas_eb", "mtr_empirical", "matrix_bernstein_historical", "mtr_oracle")
med = {k: statistics.median(factors("fiber_exhausted", k)) for k in COMP + ("fiber_markov",)}
assert all(min(factors("fiber_exhausted", k)) > 1 for k in COMP + ("fiber_markov",))
print("largest factor over the fiber:", max(max(factors("fiber_exhausted", k)) for k in COMP))
put(R, "fiber_factor_sharp_eb", med["wang_ramdas_eb"], "by a median factor of")
put(R, "fiber_factor_empirical_intdim", med["mtr_empirical"], "intrinsic-dimension set by")
put(R, "fiber_factor_matrix_bernstein", med["matrix_bernstein_historical"], "than matrix bernstein by")
put(R, "fiber_factor_oracle_intdim", med["mtr_oracle"], "oracle intrinsic-dimension set by")
put(R, "fiber_factor_markov_sibling", med["fiber_markov"], "markov-threshold sibling by")
put(R, "fiber_factor_largest", max(max(factors("fiber_exhausted", k)) for k in COMP), "with the largest factors reaching")
ball = factors("fiber_exhausted", "oracle_ball_exact")
print("oracle ball narrower in", sum(b < 1 for b in ball), "of", len(ball))
# "smaller than the fiber's in 35 of the 36 configurations, by a median of": the median margin over those 35.
narrower = [1 - b for b in ball if b < 1]
assert (len(narrower), len(ball)) == (35, 36)
put(R, "ball_margin_median", statistics.median(narrower), "by a median of")
put(R, "ball_margin_largest", 1 - min(ball), "by as much as")
mk = [statistics.median(factors("fiber_markov", k)) for k in COMP]
assert all(min(factors("fiber_markov", k)) > 1 for k in COMP)
put_group(R, "markov_fiber_factors", dict(zip(("sharp_eb", "empirical_intdim", "matrix_bernstein", "oracle_intdim"), mk)),
          "by median factors of")
# "Each of its margins widens as n falls, in every dataset": at each dataset and planted parameter, the
# Markov-threshold fiber's factor over each competitor grows from n = 1000 to n = 200 to n = 50.
by_cfg = {(c["config"]["dataset"], c["config"]["theta"], c["config"]["n_sub"]): c for c in PANEL}
PANEL_NS = sorted({c["config"]["n_sub"] for c in PANEL})
assert all(radius(by_cfg[(ds, th, n0)], k) / radius(by_cfg[(ds, th, n0)], "fiber_markov")
           > radius(by_cfg[(ds, th, n1)], k) / radius(by_cfg[(ds, th, n1)], "fiber_markov")
           for ds, th, _ in by_cfg for k in COMP for n0, n1 in zip(PANEL_NS, PANEL_NS[1:]))

# Printed in the main text's experiments: both fibers are narrower than the four competitors in all 36
# configurations; the ball is narrower than the calibrated-threshold fiber in its worst direction in 35;
# in the other the two radii are not resolved apart, their 95% intervals over the five batches overlapping.
EXP = "experiments-operator-panel"
NUMBERS[EXP] = {"_in": "sec:experiments"}


def overlap(a: list[float], b: list[float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


both = sum(all(radius(c, k) > max(radius(c, "fiber_exhausted"), radius(c, "fiber_markov")) for k in COMP) for c in PANEL)
put_group(EXP, "fiber_narrower_than_competitors_count", {"count": both, "configurations": len(PANEL)},
          "given their constants exactly, in all $")
put_group(EXP, "ball_narrower_than_calibrated_fiber_count", {"count": len(narrower), "configurations": len(ball)},
          "than the calibrated-threshold fiber in $")
other = [c for c, x in zip(PANEL, ball) if x >= 1]
ivs = {c["cell_id"]: (REACH[c["cell_id"]]["fiber_exhausted_interval"], REACH[c["cell_id"]]["oracle_ball_exact_interval"])
       for c in PANEL}
assert all(overlap(*ivs[c["cell_id"]]) for c in other)
print("ball not narrower, intervals overlapping:", [c["cell_id"] for c in other])
print("ball narrower with the two intervals apart:", sum(not overlap(*ivs[c["cell_id"]]) for c, x in zip(PANEL, ball) if x < 1),
      "of", len(narrower))
put_group(EXP, "radii_not_resolved_apart_count", {"count": len(other)}, "in the other")
mb = [c["measurements"]["matrix_bernstein_unspent_nats"] for c in PANEL if c["config"]["d_effective"] >= 13]
put_bound(R, "matrix_bernstein_margin_bound", min(mb), 2, "leaves a margin of at least", upper=False)
cov = [c["measurements"]["coverage_fiber_exhausted"] for c in PANEL]
pts = [c["point"] for c in cov]
put_group(R, "fiber_coverage_range", {"low": min(pts), "high": max(pts)}, "fiber ranges over")
mean_cov = float(np.mean(pts))
# Standard error of the mean coverage: each configuration's binomial variance, doubled for the
# threshold estimated from a held-out half (the stored variance factor), over the 36 configurations.
se = math.sqrt(sum(c["variance_factor"] * c["point"] * (1 - c["point"]) / c["n_trials"] for c in cov)) / len(cov)
put(R, "fiber_coverage_mean", mean_cov, "with a mean of")
put(R, "nominal_coverage", 1 - SPECTRA["alpha"], "against the nominal")
put(R, "coverage_shortfall_in_standard_errors", (1 - SPECTRA["alpha"] - mean_cov) / se, "which sits")
put(R, "coverage_shortfall_resolution_two_se", 2 * se, "a systematic shortfall of")
put_bound(R, "normalizer_separation_bound", max(c["measurements"]["log_partition_asymmetry_nats"] for c in PANEL), 2,
          "differ by up to", upper=True)
VOLC = [c for c in CELLS if c["arm"] == 1 and "volume" in c["cell_id"]]
skipped = [c["measurements"]["reference_kish_ess_precheck"] for c in VOLC if c["measurements"]["skipped"]]
put_group(R, "skipped_reference_ess_range", {"low": min(skipped), "high": max(skipped)}, "at effective sizes between")
v = next(c for c in VOLC if not c["measurements"]["skipped"])
vm = v["measurements"]
print("admitted dataset:", v["config"]["dataset"], "reference ESS before and after the solve:",
      vm["reference_kish_ess_precheck"], vm["reference_kish_ess_realized"])
put(R, "volume_log10_ratio", vm["log10_volume_ratio"], "the fiber's volume is")
put_group(R, "volume_log10_ratio_interval", {"low": vm["log10_volume_ratio_ci"][0], "high": vm["log10_volume_ratio_ci"][1]},
          "with interval")
scan = [t for t in vm["volume_tilt_scan"] if t["tilt"] <= vm["volume_minimising_tilt"]]
scan_vals = [t["log10_volume_ratio"] for t in scan]
put_group(R, "volume_tilt_scan_range", {"low": min(scan_vals), "high": max(scan_vals)}, "reads between")
put(R, "volume_tilt_span_decades", math.log10(vm["volume_minimising_tilt"] / min(t["tilt"] for t in scan)), "a tilt span of")
match = vm["coverage"]["match"]
put(R, "validation_coverage_fiber", match["fiber_exhausted_out_of_sample"], "giving")
put(R, "validation_coverage_ball", match["ball_out_of_sample"], "for the fiber and")
put(R, "validation_coverage_gap", match["absolute_gap"], "a gap of")
put(R, "validation_coverage_gap_se", match["gap_standard_error"], "a gap standard error of")
put(R, "calibration_sample_coverage", vm["coverage"]["fiber_in_sample"], "calibration-sample coverage of")
dv = MAN[v["config"]["dataset"]]["d_effective"]
D_REAL = dv * (dv + 1) // 2
per_dir = 10 ** (vm["log10_volume_ratio"] / D_REAL)
print("real dimensions of the parameter:", D_REAL)
put(R, "volume_log10_ratio_again", vm["log10_volume_ratio"], "so a volume ratio of")
put(R, "typical_per_direction_ratio", per_dir, "per-direction radius ratio of")
put(R, "typical_per_direction_factor", 1 / per_dir, "a factor of")
put(R, "largest_per_direction_ratio", vm["max_radius_ratio"], "largest per-direction ratio of")
ER = {c["config"]["dataset"]: c["measurements"] for c in PANEL if c["config"]["n_sub"] == 200 and c["config"]["theta"] == "zero"}
put(R, "entropic_dimension_faces", ER["olivetti_faces"]["entropic_effective_dimension"], "the face dataset returns")
put(R, "entropic_dimension_digits", ER["digits"]["entropic_effective_dimension"], "and the digit dataset")
put_group(R, "stable_rank_over_entropic", {
    "faces": MAN["olivetti_faces"]["stable_rank_atom_set"] / ER["olivetti_faces"]["entropic_effective_dimension"],
    "digits": MAN["digits"]["stable_rank_atom_set"] / ER["digits"]["entropic_effective_dimension"]}, "the entropic value sits")
put_group(R, "stable_ranks_d64", {"faces": MAN["olivetti_faces"]["stable_rank_atom_set"],
                                  "digits": MAN["digits"]["stable_rank_atom_set"]}, "stable ranks of")
put_group(R, "operating_tilts", {"faces": ER["olivetti_faces"]["tilt_eta"], "digits": ER["digits"]["tilt_eta"]},
          "over the tilt grid places at")
tight = [c["measurements"]["gamma_dim"] / math.log(c["measurements"]["entropic_effective_dimension"]) for c in PANEL
         if c["config"]["theta"] == "zero"]
print("Gamma_dim over its entropy bound: configurations", len(tight))
put(R, "gamma_dim_over_entropy_median", statistics.median(tight), "sits at a median")
put_group(R, "gamma_dim_over_entropy_range", {"low": min(tight), "high": max(tight)}, "entropy bound")
# Four or more agreements of six from independent fair coin flips.
put(R, "coin_flip_probability", sum(math.comb(6, k) for k in (4, 5, 6)) / 2**6, "from independent coin flips")


def power_law_gap(beta: float, d: int, s: float) -> float:
    """Gamma_dim(s lam) - log(Tr lam / max lam) for the power law lam_j = j^-beta, j = 1..d, scaled to max 1."""
    lam = np.arange(1, d + 1, dtype=float) ** (-beta)
    lam = lam / lam.max()
    a = s * lam
    return float(logsumexp(a) - a.max() - np.log(lam.sum() / lam.max()))


above = {}
for ds in ("digits", "breast_cancer"):
    m = next(c["measurements"] for c in PANEL if c["config"]["dataset"] == ds and c["config"]["n_sub"] == 200
             and c["config"]["theta"] == "zero")
    g = MAN[ds]
    s_op = 200 * m["tilt_eta"] ** 2 * g["variance_proxy_norm_sigma2"] / 2  # the operating scale n eta^2 sigma2 / 2
    root = brentq(power_law_gap, 1e-6, 12.0, args=(g["d_effective"], s_op), xtol=1e-13)
    above[ds] = g["fitted_decay_exponent"] - root
    print(ds, "operating scale", s_op, "crossover exponent", root, "fitted exponent", g["fitted_decay_exponent"])
put_group(R, "fitted_exponent_above_crossover", above, "whose fitted exponents sit")
A2 = [c for c in CELLS if c["arm"] == 2]
print("Gaussian configurations:", len(A2))
put(R, "tilt_limit_relative_gap", max(c["measurements"]["relative_gap_to_analytic"] for c in A2), "with a relative gap of")
put(R, "tilt_grid_resolution", max(c["measurements"]["grid_relative_resolution"] for c in A2), "a grid resolution of")
rb = [(c["config"], c["measurements"]["roy_bose"]) for c in A2]
print("Roy-Bose set exists:", sum(x["exists"] for _, x in rb), "of", len(rb))
nd = [x["implied_loewner_upper_factor"] for cfg, x in rb if cfg["n"] == cfg["d"]]
put(R, "loewner_upper_factor_largest_n_eq_d", max(nd), "upper factors as large as")
put(R, "relative_half_width_median_n_2d",
    statistics.median(x["relative_half_width"] for cfg, x in rb if cfg["n"] == 2 * cfg["d"]), "relative half-width has median")
put(R, "relative_half_width_median_n_10d",
    statistics.median(x["relative_half_width"] for cfg, x in rb if cfg["n"] == 10 * cfg["d"]), "where the median half-width is")

# %% [markdown]
# ### The Markov-threshold set and the master bound at the radius-minimizing tilt
#
# The same 36 configurations, read at the grid tilt that minimizes the fiber's radius: the
# Markov-threshold set's coverage, and the Monte Carlo mean of the e-value with its standard
# error. A configuration resolves the mean when three standard errors fall below the stored
# material excess.

# %%
MB = load("real_spectra_markov_coverage_and_evalue.json")
MB_CELLS = [c for c in MB["cells"] if c["arm"] == 1]
assert len(MB_CELLS) == len(PANEL) == 36 and {c["config"]["alpha"] for c in MB_CELLS} == {MB["alpha"]}
# The rows belong to the panel above: the same configurations, at the same tilts.
mb_tilt = {c["cell_id"]: c["measurements"]["tilt_eta"] for c in PANEL}
assert all(mb_tilt[c["cell_id"]] == c["measurements"]["tilt_eta"] for c in MB_CELLS)
mb_alpha = MB["alpha"]
mb_cov = [c["measurements"]["coverage"]["fiber_markov"]["point"] for c in MB_CELLS]
mb_test = [c["measurements"]["evalue_mean_test"] for c in MB_CELLS]
mb_deficit = [1 - t["mean"] for t in mb_test]
mb_resolved = [t["resolvable"] for t in mb_test]
assert all(r == (3 * t["standard_error"] < t["material_excess"]) for r, t in zip(mb_resolved, mb_test))
print("configurations that resolve the mean:", sum(mb_resolved), "of", len(MB_CELLS))

# Printed in "The exact operator confidence set".
OC = "operator-coverage-at-radius-tilt"
NUMBERS[OC] = {"_in": "app:dev-operators"}
put_bound(OC, "markov_threshold_coverage_bound", min(mb_cov), 3,
          "the Markov-threshold set's coverage is at least $", upper=False)
put(OC, "alpha", mb_alpha, "at $\\alpha =")
# The master-bound slack alpha (1 - E[E_n]) as a share of the coverage in excess of 1 - alpha, less
# the deficit, over the configurations with a resolved mean.
mb_share_above = [mb_alpha * x / (p - (1 - mb_alpha)) - x
                  for p, x, r in zip(mb_cov, mb_deficit, mb_resolved) if r]
put_bound(OC, "master_bound_share_above_deficit_bound", max(mb_share_above), 3,
          "accounted for by the master-bound slack is at most $", upper=True)

# Printed in "The measured record of the ledger".
OL = "operator-master-bound-deficit"
NUMBERS[OL] = {"_in": "app:op-ledger-detail"}
mb_kept = [x for x, r in zip(mb_deficit, mb_resolved) if r]
mb_se_kept = [t["standard_error"] for t in mb_test if t["resolvable"]]
assert max(mb_se_kept) < min(t["standard_error"] for t in mb_test if not t["resolvable"])
put(OL, "deficit_median", statistics.median(mb_kept), "has median $")
put(OL, "resolved_configurations", len(mb_kept), "The median is taken over the $")
put_bound(OL, "resolved_standard_error_bound", max(mb_se_kept), 4,
          "configurations whose Monte Carlo standard error is at most $", upper=True)
put_bound(OL, "deficit_cover_type_california_bound",
          max(x for c, x in zip(MB_CELLS, mb_deficit) if c["config"]["dataset"] in ("covtype", "california_housing")),
          2, "The master-bound deficit stays below $", upper=True)
mb_n = max(c["config"]["n_sub"] for c in MB_CELLS)
put(OL, "deficit_olivetti_faces_largest_n",
    max(x for c, x in zip(MB_CELLS, mb_deficit)
        if c["config"]["dataset"] == "olivetti_faces" and c["config"]["n_sub"] == mb_n),
    "California housing and reaches $")
put(OL, "largest_sample_size", mb_n, "on the Olivetti faces at $n =")

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
