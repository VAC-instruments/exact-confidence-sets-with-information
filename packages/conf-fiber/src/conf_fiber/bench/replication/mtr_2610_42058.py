"""Reproduce Tables 1 and 2 of Ramdas and Martinez-Taboada (2026), arXiv:2610.42058.

Table 1 compares the reported interval (eq. 2.21, the
registered ``mtr-ci``) with the full-sample Chernoff interval at the full
level. The design: six laws with mean zero and proxy ``s = 1``; ``n`` in
{100, 300, 1000, 3000, 10000}; 5000 samples per (law, n); the three levels on
the same samples; seed 2026102801. The paper prints the n = 1000 and
n = 10000 rows.

Table 2 compares the LIL sequence (eq. 3.9,
``mtr-cs``) with the normal-mixture baseline (``normal-mixture-cs``). The
design: 2000 paths through n = 10000 for N(0, sigma^2) and for the two-point
law on {-sigma, sigma}, sigma in {1/2, 1}, s = 1. The paper prints width
ratios for the Gaussian designs and counts the paths that ever missed the
mean. It states no seed; this script uses the Table 1 seed unless told
otherwise.

Data are drawn exactly as :func:`conf_fiber.bench.run` draws them for the same
seed, and every set comes from a registered method. Samples are processed in
blocks, which bounds memory and leaves every draw unchanged.

Usage::

    python -m conf_fiber.bench.replication.mtr_2610_42058 --out mtr_2610_42058.json
    python -m conf_fiber.bench.replication.mtr_2610_42058 --out smoke.json \\
        --samples 50 --sizes 100 300 1000 --paths 50 --horizon 1000
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..laws import Law, get_law, two_point_law
from ..methods.mtr_unbounded import mtr_ci_branches, pilot_statistics
from ..registry import get_method
from ..runner import _rng

__all__ = [
    "LEVELS",
    "SEED",
    "TABLE1_LAWS",
    "TABLE1_PRINTED",
    "TABLE2_PRINTED",
    "main",
    "report",
    "table1",
    "table2",
    "table2_designs",
]

SOURCE = (
    "Ramdas and Martinez-Taboada (2026), Variance-adaptive Chernoff bounds: nonasymptotically valid, "
    "asymptotically sharp confidence sets for unbounded means, arXiv:2610.42058"
)
SEED = 2026102801
LEVELS = (0.10, 0.05, 0.01)
TABLE1_SIZES = (100, 300, 1000, 3000, 10000)
TABLE2_TIMES = (100, 1000, 10000)
_ENTRIES = 4_000_000  # observations held in memory per block

#: The six laws of Table 1, by registered name, with their standard deviations.
TABLE1_LAWS = {
    "gaussian-0.25-s1": 0.25,
    "gaussian-0.5-s1": 0.5,
    "gaussian-1-s1": 1.0,
    "two-point-pm0.5-s1": 0.5,
    "uniform-sd0.5-s1": 0.5,
    "shifted-bernoulli-0.1-s1": 0.6,
}

#: Table 1 as printed: mean width over full-sample Chernoff width at levels 0.10, 0.05, 0.01.
TABLE1_PRINTED = {
    "gaussian-0.25-s1": {1000: (0.630, 0.637, 0.654), 10000: (0.468, 0.469, 0.476)},
    "gaussian-0.5-s1": {1000: (0.767, 0.768, 0.776), 10000: (0.650, 0.646, 0.644)},
    "gaussian-1-s1": {1000: (1.189, 1.179, 1.169), 10000: (1.140, 1.123, 1.102)},
    "two-point-pm0.5-s1": {1000: (0.765, 0.766, 0.775), 10000: (0.650, 0.647, 0.645)},
    "uniform-sd0.5-s1": {1000: (0.765, 0.767, 0.775), 10000: (0.650, 0.647, 0.644)},
    "shifted-bernoulli-0.1-s1": {1000: (0.845, 0.844, 0.849), 10000: (0.738, 0.731, 0.725)},
}

#: Statements printed beside Table 1, over all 90 cells of the design.
TABLE1_STATED = {
    "ratio_range_at_n100": (0.969, 1.408),
    "smallest_coverage": {"0.1": 0.9946, "0.05": 0.9972, "0.01": 0.9998},
    "heat_branch_selected": 0,
    "evaluated_intervals": 450000,
    "largest_ratio_se_below": 0.00085,
}

#: Table 2 as printed, for the Gaussian designs: mean half-width over normal-mixture
#: half-width at n = 100, 1000, 10000. The two-point ratios differ by at most 0.001.
TABLE2_PRINTED = {
    (0.5, 0.10): (0.976, 0.641, 0.484),
    (0.5, 0.05): (1.016, 0.667, 0.497),
    (0.5, 0.01): (1.105, 0.723, 0.526),
    (1.0, 0.10): (1.220, 0.990, 0.849),
    (1.0, 0.05): (1.244, 0.996, 0.880),
    (1.0, 0.01): (1.305, 1.018, 0.950),
}

#: Paths of 2000 that ever missed the mean through n = 10000, at levels 0.10, 0.05, 0.01:
#: (proposed sequence, normal mixture). For sigma = 1/2 the paper states at most three misses
#: for the proposed sequence across the levels and none for the normal mixture.
TABLE2_MISSES_PRINTED = {
    ("gaussian", 1.0): ((43, 15, 1), (129, 61, 12)),
    ("two-point", 1.0): ((50, 24, 4), (100, 54, 14)),
}
TABLE2_STATED = {"sigma_half_most_misses_proposed": 3, "sigma_half_misses_normal_mixture": 0,
                 "largest_gaussian_ratio_se_below": 0.0011}


def table2_designs() -> list[tuple[str, float, Law]]:
    """The four Table 2 designs as ``(family, sigma, law)``, each with proxy ``s = 1``."""
    return [
        ("gaussian", 0.5, get_law("gaussian-0.5-s1")),
        ("two-point", 0.5, get_law("two-point-pm0.5-s1")),
        ("gaussian", 1.0, get_law("gaussian-1-s1")),
        ("two-point", 1.0, two_point_law(-1.0, 1.0, 0.5, name="two-point-pm1-s1", proxy=1.0)),
    ]


def _rows_per_block(width: int, block: int | None) -> int:
    return int(block) if block else max(1, _ENTRIES // max(1, width))


def table1(
    *,
    samples: int = 5000,
    sizes: Sequence[int] = TABLE1_SIZES,
    levels: Sequence[float] = LEVELS,
    seed: int = SEED,
    laws: Sequence[str] | dict[str, float] = TABLE1_LAWS,
    block: int | None = None,
) -> list[dict[str, Any]]:
    """Mean width of ``mtr-ci`` over the full-sample Chernoff width, one cell per (law, n, level).

    Parameters
    ----------
    samples : int
        Samples per (law, n); the paper used 5000.
    sizes : sequence of int
    levels : sequence of float
        Error levels, all evaluated on the same samples.
    seed : int
        Data are drawn as :func:`conf_fiber.bench.run` draws them with this seed.
    laws : sequence of str
        Registered law names, each with a sub-Gaussian proxy.
    block : int, optional
        Samples per block; the default keeps about four million observations in memory.

    Returns
    -------
    list of dict
        Per cell: the mean width and its ratio to Chernoff with a Monte Carlo standard
        error, the coverage, how often the heat branch set the radius, and the printed
        value where the paper prints one.
    """
    method = get_method("mtr-ci")
    cells = []
    for name in laws:
        law = get_law(name)
        ctx = law.context()
        s = float(law.proxy)
        for n in sizes:
            rng = _rng(seed, "data", law.name, int(n))
            rows = _rows_per_block(int(n), block)
            widths: dict[float, list[np.ndarray]] = {a: [] for a in levels}
            covered = dict.fromkeys(levels, 0)
            heat = dict.fromkeys(levels, 0)
            done = 0
            while done < samples:
                x = law.sample(rng, min(rows, samples - done), int(n))
                stats = pilot_statistics(x) if n >= 4 else None
                for a in levels:
                    lo, hi = method.interval(x, a, ctx)
                    widths[a].append(hi - lo)
                    covered[a] += int(np.count_nonzero((lo <= law.mean) & (law.mean <= hi)))
                    if stats is not None:
                        r_q, r_h = mtr_ci_branches(stats[0], stats[2], int(n), s, a)
                        heat[a] += int(np.count_nonzero(r_h < r_q))
                done += x.shape[0]
            for a in levels:
                w = np.concatenate(widths[a])
                ratio = w / (2.0 * s * math.sqrt(2.0 * math.log(2.0 / a) / n))
                printed = TABLE1_PRINTED.get(name, {}).get(int(n))
                level_index = LEVELS.index(a) if a in LEVELS else None
                p = printed[level_index] if (printed and level_index is not None) else None
                se = float(ratio.std(ddof=1) / math.sqrt(ratio.size)) if ratio.size > 1 else None
                cells.append({
                    "law": name, "sigma": TABLE1_LAWS.get(name, law.sigma), "n": int(n), "alpha": float(a),
                    "reps": int(w.size), "mean_width": float(w.mean()), "ratio": float(ratio.mean()),
                    "ratio_se": se, "covered": covered[a], "coverage": covered[a] / w.size,
                    "heat_selected": heat[a] if n >= 4 else None, "printed": p,
                    "diff_in_se": (float(ratio.mean()) - p) / se if (p is not None and se) else None,
                })
    return cells


def table2(
    *,
    paths: int = 2000,
    horizon: int = 10000,
    levels: Sequence[float] = LEVELS,
    seed: int = SEED,
    checkpoints: Sequence[int] = TABLE2_TIMES,
    designs: Sequence[tuple[str, float, Law]] | None = None,
    block: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Width ratios of ``mtr-cs`` to ``normal-mixture-cs`` and the paths each ever missed.

    Parameters
    ----------
    paths : int
        Paths per design; the paper used 2000.
    horizon : int
        Every path is followed at every time through ``horizon``.
    levels : sequence of float
    seed : int
        Data are drawn as :func:`conf_fiber.bench.run` draws them with this seed.
    checkpoints : sequence of int
        Times at which the width ratio is reported; those beyond ``horizon`` are dropped.
    designs : sequence of (family, sigma, law), optional
        Default: :func:`table2_designs`.
    block : int, optional
        Paths per block; the default keeps about four million observations in memory.

    Returns
    -------
    dict
        ``"cells"``: one row per (design, level, checkpoint) with the ratio of mean
        half-widths, its Monte Carlo standard error and the printed value.
        ``"misses"``: one row per (design, level) with the paths that ever left each
        sequence through ``horizon``.
    """
    seq, mix = get_method("mtr-cs"), get_method("normal-mixture-cs")
    times = [int(t) for t in checkpoints if 1 <= t <= horizon]
    cols = [t - 1 for t in times]
    cells, misses = [], []
    for family, sigma, law in designs if designs is not None else table2_designs():
        ctx = law.context(horizon=int(horizon))
        rng = _rng(seed, "data", law.name, int(horizon))
        rows = _rows_per_block(int(horizon), block)
        half: dict[float, list[np.ndarray]] = {a: [] for a in levels}
        mix_half: dict[float, np.ndarray] = {}
        missed = {a: [0, 0] for a in levels}
        done = 0
        while done < paths:
            x = law.sample(rng, min(rows, paths - done), int(horizon))
            for a in levels:
                lo, hi = seq.sequence(x, a, ctx)
                half[a].append((hi - lo)[:, cols] / 2.0)
                missed[a][0] += int(np.count_nonzero(np.any((lo > law.mean) | (hi < law.mean), axis=1)))
                lo, hi = mix.sequence(x, a, ctx)
                mix_half[a] = (hi - lo)[0, cols] / 2.0  # the same on every path
                missed[a][1] += int(np.count_nonzero(np.any((lo > law.mean) | (hi < law.mean), axis=1)))
            done += x.shape[0]
        for a in levels:
            h = np.concatenate(half[a])
            printed = TABLE2_PRINTED.get((float(sigma), float(a)))
            for c, t in enumerate(times):
                ref = mix_half[a][c]
                ratio = float(h[:, c].mean() / ref)
                se = float(h[:, c].std(ddof=1) / math.sqrt(h.shape[0]) / ref) if h.shape[0] > 1 else None
                p = printed[TABLE2_TIMES.index(t)] if (printed and t in TABLE2_TIMES) else None
                gauss = p is not None and se and family == "gaussian"
                cells.append({
                    "family": family, "sigma": float(sigma), "law": law.name, "alpha": float(a), "t": t,
                    "paths": int(h.shape[0]), "mean_halfwidth": float(h[:, c].mean()),
                    "normal_mixture_halfwidth": float(ref), "ratio": ratio, "ratio_se": se,
                    "printed_gaussian": p, "diff_in_se": (ratio - p) / se if gauss else None,
                })
            pm = TABLE2_MISSES_PRINTED.get((family, float(sigma)))
            k = LEVELS.index(a) if a in LEVELS else None
            misses.append({
                "family": family, "sigma": float(sigma), "law": law.name, "alpha": float(a),
                "paths": int(paths), "horizon": int(horizon),
                "mtr_cs_missed": missed[a][0], "normal_mixture_missed": missed[a][1],
                "printed_mtr_cs": pm[0][k] if (pm and k is not None) else None,
                "printed_normal_mixture": pm[1][k] if (pm and k is not None) else None,
            })
    return {"cells": cells, "misses": misses}


def _summary1(cells: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    at100 = [c["ratio"] for c in cells if c["n"] == 100]
    if at100:
        out["ratio_range_at_n100"] = (min(at100), max(at100))
    out["smallest_coverage"] = {
        f"{a:g}": min(c["coverage"] for c in cells if c["alpha"] == a)
        for a in sorted({c["alpha"] for c in cells})
    }
    heat = [c["heat_selected"] for c in cells if c["heat_selected"] is not None]
    out["heat_branch_selected"] = int(sum(heat))
    out["evaluated_intervals"] = int(sum(c["reps"] for c in cells))
    ses = [c["ratio_se"] for c in cells if c["ratio_se"] is not None]
    out["largest_ratio_se"] = max(ses) if ses else None
    return out


def report(result: dict[str, Any]) -> str:
    """A plain-text comparison of a replication with the printed tables.

    Parameters
    ----------
    result : dict
        As written by :func:`main`.

    Returns
    -------
    str
    """
    lines = [f"Replication of {result['source']}", ""]
    if "table1" in result:
        t1 = result["table1"]
        samples = t1["config"]["samples"]
        lines.append(f"Table 1: mtr-ci mean width / full-sample Chernoff width ({samples} samples)")
        for n in sorted({c["n"] for c in t1["cells"]}):
            lines.append(f"  n = {n}")
            for name in dict.fromkeys(c["law"] for c in t1["cells"]):
                row = [c for c in t1["cells"] if c["law"] == name and c["n"] == n]
                row.sort(key=lambda c: -c["alpha"])
                parts = []
                for c in row:
                    se = f"{c['ratio_se']:.4f}" if c["ratio_se"] is not None else "-"
                    pr = f" printed {c['printed']:.3f}" if c["printed"] is not None else ""
                    parts.append(f"{1 - c['alpha']:.0%}: {c['ratio']:.4f} ({se}){pr}")
                lines.append(f"    {name:26s} " + " | ".join(parts))
        lines.append(f"  summary: {json.dumps(t1['summary'])}")
        lines.append(f"  stated:  {json.dumps(TABLE1_STATED)}")
        lines.append("")
    if "table2" in result:
        t2 = result["table2"]
        cfg = t2["config"]
        lines.append(f"Table 2: mtr-cs mean half-width / normal-mixture half-width ({cfg['paths']} paths, "
                     f"horizon {cfg['horizon']})")
        for c in t2["cells"]:
            se = f"{c['ratio_se']:.4f}" if c["ratio_se"] is not None else "-"
            pg = c["printed_gaussian"]
            pr = f" printed (Gaussian) {pg:.3f}" if pg is not None else ""
            lines.append(f"    {c['family']:9s} sigma={c['sigma']:<4g} {1 - c['alpha']:.0%} t={c['t']:<6d} "
                         f"{c['ratio']:.4f} ({se}){pr}")
        lines.append("  paths that ever missed the mean (mtr-cs, normal mixture):")
        for m in t2["misses"]:
            pr = ""
            if m["printed_mtr_cs"] is not None:
                pr = f"  printed ({m['printed_mtr_cs']}, {m['printed_normal_mixture']}) of 2000 through 10000"
            lines.append(f"    {m['family']:9s} sigma={m['sigma']:<4g} {1 - m['alpha']:.0%}: "
                         f"({m['mtr_cs_missed']}, {m['normal_mixture_missed']}) of {m['paths']}{pr}")
        lines.append(f"  stated:  {json.dumps(TABLE2_STATED)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the replication and write its results as JSON; see the module docstring."""
    ap = argparse.ArgumentParser(
        prog="python -m conf_fiber.bench.replication.mtr_2610_42058",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out", required=True, help="path of the JSON results file")
    ap.add_argument("--tables", nargs="*", type=int, choices=[1, 2], default=[1, 2])
    ap.add_argument("--samples", type=int, default=5000, help="Table 1 samples per (law, n)")
    ap.add_argument("--sizes", nargs="*", type=int, default=list(TABLE1_SIZES), help="Table 1 sample sizes")
    ap.add_argument("--paths", type=int, default=2000, help="Table 2 paths per design")
    ap.add_argument("--horizon", type=int, default=10000, help="Table 2 horizon")
    ap.add_argument("--levels", nargs="*", type=float, default=list(LEVELS))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--table2-seed", type=int, default=None, help="default: --seed (the paper states none)")
    ap.add_argument("--block", type=int, default=None, help="rows per block (default: about 4e6 entries)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    result: dict[str, Any] = {"source": SOURCE, "levels": args.levels}
    if 1 in args.tables:
        cells = table1(
            samples=args.samples, sizes=args.sizes, levels=args.levels, seed=args.seed, block=args.block
        )
        result["table1"] = {
            "config": {"samples": args.samples, "sizes": args.sizes, "seed": args.seed, "laws": TABLE1_LAWS,
                       "method": "mtr-ci", "baseline": "full-sample Chernoff, 2 s sqrt(2 log(2/alpha)/n)"},
            "cells": cells, "summary": _summary1(cells), "stated": TABLE1_STATED,
        }
    if 2 in args.tables:
        seed2 = args.seed if args.table2_seed is None else args.table2_seed
        out2 = table2(
            paths=args.paths, horizon=args.horizon, levels=args.levels, seed=seed2, block=args.block
        )
        result["table2"] = {
            "config": {"paths": args.paths, "horizon": args.horizon, "seed": seed2,
                       "methods": ["mtr-cs", "normal-mixture-cs"]},
            **out2, "stated": TABLE2_STATED,
        }
    result["wall_s"] = time.perf_counter() - t0
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(report(result))
    print(f"\nwrote {path} in {result['wall_s']:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
