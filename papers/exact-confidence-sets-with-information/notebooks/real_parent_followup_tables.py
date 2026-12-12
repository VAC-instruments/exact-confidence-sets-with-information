"""The results tables of the sections on eight real columns and on two-dimensional fibers on real feature pairs.

Each function takes the stored results (as loaded by the notebook) and returns one table's `tabular`
environment as text: the column specification, every rule, header and row. Each number is formatted
from the stored value at the precision the paper prints. A value that is an exact ratio of stored counts
(a Monte Carlo miss count over its paths) is formatted from that exact ratio, rounding half up; any other
value is formatted from its full-precision float, rounding half up on its shortest decimal spelling.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

from scipy import stats

FINE = "ca_aveoccup_p32768"  # average occupancy on its 32,768-point lattice
COLUMNS = (
    ("ca_houseage", "Dwelling age"),
    ("ca_medinc", "Median income"),
    ("ca_population", "Block population"),
    ("ca_aveoccup", "Average occupancy"),
    ("diabetes_target", "Diabetes target"),
    ("bc_mean_area", "Mean nucleus area"),
    ("wine_malic_acid", "Malic acid"),
    ("sp500_logret", "S\\&P~500 returns"),
)
CONTROL = ("control_gauss", "Gaussian control")
HEAVY_COLUMNS = (
    ("ca_population", "Block population"),
    ("ca_aveoccup", "Average occupancy"),
    ("ca_medinc", "Median income"),
    ("bc_mean_area", "Mean nucleus area"),
    ("sp500_logret", "S\\&P~500 returns"),
)
ELONGATION_LINE_PCT = 1.0  # the figure's reference line: the smallest elongation legible in a drawn boundary
SMALL_N = (20, 50, 100, 200, 500)
LARGE_N = (1000, 5000)
HEAVY_N = (50, 100, 500)
P_CATONI = ("p_catoni_ci_p1.25", "p_catoni_ci_p1.5", "p_catoni_cs_p1.25", "p_catoni_cs_p1.5")
PAIR_LABELS = (
    ("P1_bmi_target", "$P_1$ \\texttt{bmi $\\times$ target}"),
    ("P2_s1_s2", "$P_2$ \\texttt{s1 $\\times$ s2}"),
    ("P3_s3_s4", "$P_3$ \\texttt{s3 $\\times$ s4}"),
    ("P4_sex_age", "$P_4$ \\texttt{sex $\\times$ age}"),
    ("P5_s3_bmi", "$P_5$ \\texttt{s3 $\\times$ bmi}"),
    ("P6_cifar_target", "$P_6$ \\texttt{cifar\\_feature $\\times$ target}"),
)


def primary(parent: str, kind: str, n: int) -> str:
    """Average occupancy is read on its 32,768-point lattice wherever that lattice was run (n <= 1000)."""
    if parent == "ca_aveoccup" and (kind == "levels" or n == 1000):
        return FINE
    return parent


def levels_block(cells: dict, parent: str, n: int, raw: bool = False) -> dict:
    p = parent if raw else primary(parent, "levels", n)
    return cells[f"levels:{p}:{n}"]["measurements"]["alphas"]


def large_block(cells: dict, parent: str, n: int, raw: bool = False) -> dict:
    p = parent if raw else primary(parent, "largen", n)
    return cells[f"largen:{p}:{n}"]["measurements"]["alphas"]


def heavy_arms(cells: dict, parent: str, n: int) -> dict:
    return cells[f"heavy:{parent}:{n}"]["measurements"]["arms"]


def count_ratio(misses: int, reps: int) -> Fraction:
    """A Monte Carlo miss rate, exact."""
    return Fraction(int(misses), int(reps))


def coverage_exact(arm: dict) -> Fraction:
    """A stored Monte Carlo coverage as the exact fraction of its paths that covered."""
    return 1 - count_ratio(arm["misses"], arm["reps"])


def fmt(v, d: int) -> str:
    """``v`` at ``d`` decimals, rounding half up (an exact Fraction exactly; a float on its shortest spelling)."""
    if isinstance(v, Fraction):
        x = Decimal(v.numerator) / Decimal(v.denominator)
    else:
        x = Decimal(repr(float(v)))
    q = x.quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return format(q, "f")


def fmt_ratio(v) -> str:
    """The levels table's spelling: three decimals, one decimal from 10 upward."""
    return fmt(v, 1) if v >= 10 else fmt(v, 3)


def fmt_plugin(v) -> str:
    """The large-sample table's plug-in column: two decimals, one decimal from 10 upward."""
    return fmt(v, 1) if v >= 10 else fmt(v, 2)


def alpha_label(a: float) -> str:
    return f"{a:g}"


def gaussian_miss_ratio(z: float, alpha: float) -> float:
    """2 Phi(-z) / alpha, the miss probability of xbar +/- z sigma / sqrt(n) on a Gaussian, over the level."""
    return float(2.0 * stats.norm.sf(z) / alpha)


# ---------------------------------------------------------------- six levels
def levels_largest_ratio(cells: dict, parent: str, alpha_key: str) -> float:
    """Largest q / alpha of the Gaussian-CGF fiber over n from 20 to 500, and n in {1000, 5000} at the large-n levels."""
    a = float(alpha_key)
    vals = [levels_block(cells, parent, n)[alpha_key]["members"]["gauss_zstar"]["q"] / a for n in SMALL_N]
    for n in LARGE_N:
        blk = large_block(cells, parent, n)
        if alpha_key in blk:
            vals.append(blk[alpha_key]["members"]["gauss_zstar"]["q"] / a)
    return max(vals)


def levels_table(cells: dict) -> str:
    keys = sorted(levels_block(cells, "ca_houseage", 20), key=float, reverse=True)
    z = {k: levels_block(cells, "ca_houseage", 20)[k]["z_star"] for k in keys}
    head = "Column & " + " & ".join(
        f"$\\alpha = {alpha_label(float(k))}$" if i == 0 else f"${alpha_label(float(k))}$" for i, k in enumerate(keys)
    )
    lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule", head + " \\\\", "\\midrule"]
    for parent, label in COLUMNS:
        cells_txt = " & ".join(f"${fmt_ratio(levels_largest_ratio(cells, parent, k))}$" for k in keys)
        lines.append(f"{label:18s} & {cells_txt} \\\\")
    lines.append("\\midrule")
    parent, label = CONTROL
    cells_txt = " & ".join(f"${fmt_ratio(levels_largest_ratio(cells, parent, k))}$" for k in keys)
    lines.append(f"{label:18s} & {cells_txt} \\\\")
    cells_txt = " & ".join(f"${fmt_ratio(gaussian_miss_ratio(z[k], float(k)))}$" for k in keys)
    lines.append(f"{'Gaussian':18s} & {cells_txt} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- large samples
def large_ratio_range(cells: dict, parent: str, n: int, raw: bool = False) -> tuple[float, float]:
    blk = large_block(cells, parent, n, raw=raw)
    v = [blk[a]["one_sided"][t]["ratio_exact_over_asymp"] for a in blk for t in ("up", "dn")]
    return min(v), max(v)


def large_lead_max(cells: dict, parent: str, n: int) -> float:
    blk = large_block(cells, parent, n)
    return max(blk[a]["members"]["lead_term"]["q"] / float(a) for a in blk)


def large_plugin_max(cells: dict, parent: str, n: int) -> Fraction:
    blk = large_block(cells, parent, n)
    return max(count_ratio(blk[a]["plugin_lead_term"]["misses"], blk[a]["plugin_lead_term"]["reps"]) / Fraction(a)
               for a in blk)


def _range_cell(lo: float, hi: float) -> str:
    a, b = fmt(lo, 3), fmt(hi, 3)
    return f"${a}$" if a == b else f"${a}$--${b}$"


def large_table(cells: dict) -> str:
    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{$n = 1000$} & \\multicolumn{3}{c}{$n = 5000$} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
        "Column & ratio & at $\\sigma$ & at $s$ & ratio & at $\\sigma$ & at $s$ \\\\",
        "\\midrule",
    ]

    def row(parent: str, label: str) -> str:
        parts = []
        for n in LARGE_N:
            lo, hi = large_ratio_range(cells, parent, n)
            parts += [_range_cell(lo, hi), f"${fmt(large_lead_max(cells, parent, n), 3)}$",
                      f"${fmt_plugin(large_plugin_max(cells, parent, n))}$"]
        return f"{label:18s} & " + " & ".join(parts) + " \\\\"

    for parent, label in COLUMNS:
        lines.append(row(parent, label))
    lines.append("\\midrule")
    lines.append(row(*CONTROL))
    # The Gaussian row: on a Gaussian the exact radius is the leading term, so the ratio is exactly one,
    # and the leading-term interval at sigma misses with probability 2 Phi(-z~) at z~ = sqrt(2 log(1/alpha)).
    blk = large_block(cells, "ca_houseage", 1000)
    gauss_lead = max(gaussian_miss_ratio(blk[a]["z_tilde"], float(a)) for a in blk)
    one = 1
    lines.append(f"{'Gaussian':18s} & ${one}$ & ${fmt(gauss_lead, 3)}$ &  & ${one}$ & ${fmt(gauss_lead, 3)}$ &  \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- long-tailed columns
def heavy_table(cells: dict) -> str:
    lines = [
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{fiber at $s$} & \\multicolumn{2}{c}{lowest coverage} & "
        "\\multicolumn{4}{c}{width at $n = 500$} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-10}",
        "Column & $n = 50$ & $100$ & $500$ & $3s$ & $p$-Catoni & $s$ & $3s$ & fixed $n$ & sequence \\\\",
        "\\midrule",
    ]

    def row(parent: str, label: str) -> str:
        fs = [coverage_exact(heavy_arms(cells, parent, n)["fiber_sigma_hat"]) for n in HEAVY_N]
        f3 = min(coverage_exact(heavy_arms(cells, parent, n)["fiber_3sigma_hat"]) for n in HEAVY_N)
        pc = min(coverage_exact(heavy_arms(cells, parent, n)[k]) for n in HEAVY_N for k in P_CATONI)
        w = heavy_arms(cells, parent, 500)
        widths = [w[k]["median_width_over_oracle_fiber"]
                  for k in ("fiber_sigma_hat", "fiber_3sigma_hat", "p_catoni_ci_p1.5", "p_catoni_cs_p1.5")]
        parts = [f"${fmt(x, 3)}$" for x in fs] + [f"${fmt(f3, 4)}$", f"${fmt(pc, 4)}$"]
        parts += [f"${fmt(x, 2)}$" for x in widths]
        return f"{label:18s} & " + " & ".join(parts) + " \\\\"

    for parent, label in HEAVY_COLUMNS:
        lines.append(row(parent, label))
    lines.append("\\midrule")
    lines.append(row(*CONTROL))
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- two-dimensional fibers
def sci(v: float, exp: int, d: int) -> str:
    return f"{fmt(v / 10.0**exp, d)} \\times 10^{{{exp}}}"


def fiber_residual_table(sweep: dict) -> str:
    cells = sweep["cells"]
    lines = [
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Pair & cells & max $\\eta_{\\mathrm{ellipse}}$ \\\\",
        "\\midrule",
    ]
    for key, label in PAIR_LABELS:
        sub = [c for c in cells if c["pair_label"] == key]
        lines.append(f"{label:37s} & ${len(sub)}$ & ${sci(max(c['eta_ellipse_max'] for c in sub), -3, 2)}$ \\\\")
    lines.append("\\midrule")
    lines.append(f"{'all':37s} & ${len(cells)}$ & ${sci(max(c['eta_ellipse_max'] for c in cells), -3, 2)}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"
