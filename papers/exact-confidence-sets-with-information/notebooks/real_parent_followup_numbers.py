"""The numbers printed in the sections on eight real columns and on two-dimensional fibers on real feature pairs.

`record_numbers(put, put_group, data)` computes every number those sections print from the stored
results and hands each one to the notebook's `put(stem, key, value, at)` / `put_group(stem, key, values,
at)`, with the words printed just before it (`at`). It reads nothing from disk and writes nothing.

Each number is one of: a measurement (an aggregate over the stored per-cell records); a setting (a level,
an order or a threshold read from the stored configuration, or a literal whose source is named beside
it); a closed form computed here. Where the text states a bound ("at most", "at least", "within", "up
to", "under"), the recorded value is the measured extremum rounded toward the bound at the printed
precision (`floor_to`, `ceil_to`), with the extremum itself recorded beside it as `extremum`. Where a
printed bound is false at full precision, only the extremum is recorded. A range the text reports by
its ends ("from a to b", "a to b times") is recorded as its two extremes.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import statistics
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import stats

import real_parent_followup_tables as T

# The stored California-housing table's average-occupancy column, in the table's row order.
CA_COLUMNS = Path(__file__).resolve().parents[1] / "results" / "fixed_horizon_betting" / "california_housing_columns.json.gz"

A = "real-parent-ledger-followup"  # levels, proxy scales, large samples and long tails on eight real columns
B = "real-data-two-dimensional-bellman"  # two-dimensional fibers on real feature pairs

REAL = tuple(p for p, _ in T.COLUMNS)
HEAVY_REAL = tuple(p for p, _ in T.HEAVY_COLUMNS)
SMALL_N = T.SMALL_N
LARGE_N = T.LARGE_N
HEAVY_N = T.HEAVY_N
RATIOS_AT_LEAST_TWO = ("2", "3", "6")
SIXTH = "1/6"


def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'at least'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'at most', 'within' or 'up to'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def ceil_sci(x: float, exp: int, d: int) -> float:
    """``x`` rounded up at ``d`` decimals of its mantissa in units of 10^exp."""
    return math.ceil(x / 10.0**exp * 10**d - 1e-9) / 10**d * 10.0**exp


def record_numbers(put, put_group, data: dict) -> None:
    cells = data["cells"]
    summ = data["summary"]
    sweep = data["sweep"]

    def lev(p, n, raw=False):
        return T.levels_block(cells, p, n, raw=raw)

    def lar(p, n, raw=False):
        return T.large_block(cells, p, n, raw=raw)

    def arms(p, n):
        return T.heavy_arms(cells, p, n)

    def kurt(p):
        return cells[f"levels:{p}:20"]["config"]["excess_kurtosis"]

    # The column sets the text names, read from the stored excess kurtosis.
    below20 = tuple(p for p in REAL if kurt(p) < 20)  # "the six columns with excess kurtosis below 20"
    light = tuple(p for p in REAL if kurt(p) < 5)  # "the five light-tailed columns"
    assert below20 == ("ca_houseage", "ca_medinc", "diabetes_target", "bc_mean_area", "wine_malic_acid",
                       "sp500_logret"), below20
    assert light == ("ca_houseage", "ca_medinc", "diabetes_target", "bc_mean_area", "wine_malic_acid"), light
    four = tuple(p for p in HEAVY_REAL if p != "ca_aveoccup")  # the long-tailed columns other than average occupancy

    # ── settings ─────────────────────────────────────────────────────
    levels = sorted({float(a) for r in cells.values() if r["config"]["kind"] in ("levels", "largen")
                     for a in r["config"]["alphas"]})
    alpha_at = ["\\alpha =", "\\alpha \\in \\{", "\\alpha \\ge", "every $\\alpha$ from", "each level up to",
                "at every $n$, at", "n \\le 1000$, at", "500\\}$ and at"]
    for a in levels:
        put(A, f"level_{a:g}".replace(".", "_"), a, alpha_at)
    orders = sorted({float(p) for r in cells.values() if r["config"]["kind"] == "heavy" for p in r["config"]["p_orders"]})
    for p in orders:
        put(A, f"moment_order_{p:g}".replace(".", "_"), p, ["p \\in \\{", "$p ="])
    # The level of every Wilson interval: the stored intervals are Wilson intervals at 95 percent, which the
    # assertion below recomputes from a stored miss count.
    wilson = 0.95
    arm = arms("ca_aveoccup", 500)["fiber_sigma_hat"]
    z = stats.norm.isf((1 - wilson) / 2)
    k, m = arm["reps"] - arm["misses"], arm["reps"]
    ph = k / m
    centre = (ph + z * z / (2 * m)) / (1 + z * z / m)
    half = z / (1 + z * z / m) * math.sqrt(ph * (1 - ph) / m + z * z / (4 * m * m))
    assert abs(centre - half - arm["coverage_ci"][0]) < 1e-12 and abs(centre + half - arm["coverage_ci"][1]) < 1e-12
    put(A, "wilson_interval_level", wilson, "wilson $")
    # The reading's factor: its stored statement reads "q > alpha where q_G > 1.5 alpha and ...".
    statement = summ["light_column_side_reading"]["statement"]
    factor = float(re.search(r"q_G > ([0-9.]+) alpha", statement).group(1))
    put(A, "gaussian_side_factor", factor, "outside a factor of")

    # ── substrate ────────────────────────────────────────────────────
    pin = summ["pin_effect_aveoccup"]
    put_group(A, "lattice_pair_miss_difference_bound",
              {"value": ceil_to(pin["max_abs_q_change"], 3), "extremum": pin["max_abs_q_change"]},
              "differing by at most")
    n_over = {kind: max(r["config"]["n_over_N"] for r in cells.values()
                        if r["config"]["kind"] == kind and r["config"]["n_over_N"] is not None)
              for kind in ("levels", "heavy")}
    put(A, "largest_n_over_population_six_levels", n_over["levels"], "ratio $n/N$ reaches")
    put(A, "largest_n_over_population_long_tailed", n_over["heavy"], "$28$ at $n = 5000$ and")
    rel = max(x[0] for x in summ["instrument"]["control_continuity_corrected"]["max_rel_err"])
    put_group(A, "control_tail_relative_error_bound", {"value": ceil_sci(rel, -6, 1), "extremum": rel},
              "boundary to within")
    # The checks beyond four standard errors that come from single samples: each is a miss at a tiny exact q.
    flagged = []
    for r in cells.values():
        if r["config"]["kind"] not in ("levels", "largen"):
            continue
        for blk in r["measurements"]["alphas"].values():
            for c in blk["mc_checks"].values():
                for zk in ("z_mc", "z_unpinned"):
                    if c.get(zk) is not None and abs(c[zk]) > 4:
                        flagged.append(c["q_exact"])
    single = sorted(q for q in flagged if q < 1e-4)
    assert len(flagged) == 13 and len(single) == 12, (len(flagged), len(single))
    put(A, "single_sample_flags_typical_exact_probability", statistics.median(single), "exact probability near")

    # ── six levels ───────────────────────────────────────────────────
    def gz(blk_alpha):
        return blk_alpha["members"]["gauss_zstar"]

    q_over_a = []
    for p in below20:
        q_over_a += [gz(lev(p, n)[a])["q"] / float(a) for n in SMALL_N for a in lev(p, n)]
        q_over_a += [gz(lar(p, n)[a])["q"] / float(a) for n in LARGE_N for a in lar(p, n)]
    x = max(q_over_a)
    put_group(A, "gauss_cgf_fiber_q_over_alpha_bound_below20", {"value": ceil_to(x, 2), "extremum": x},
              "$q$ is at most")
    x = max(gz(lev("ca_population", n)["0.001"])["q"] / 0.001 for n in SMALL_N)
    put_group(A, "block_population_q_over_alpha_bound_0_001", {"value": ceil_to(x, 1), "extremum": x},
              "\\le 100$, with $q$ up to")
    put(A, "average_occupancy_q_n1000_alpha_0_05", gz(lar("ca_aveoccup", 1000)["0.05"])["q"], "1000$, where $q =")
    shares = []
    for p in ("ca_population", "ca_aveoccup"):
        for n in SMALL_N:
            for a, b in lev(p, n).items():
                if gz(b)["q"] > float(a) * (1 + 1e-12):
                    shares.append(math.exp(gz(b)["log_q_upper"] - gz(b)["log_q"]))
        for n in LARGE_N:
            for a, b in lar(p, n).items():
                if gz(b)["q"] > float(a) * (1 + 1e-12):
                    shares.append(math.exp(gz(b)["log_q_upper"] - gz(b)["log_q"]))
    misses_elsewhere = [p for p in REAL if p not in ("ca_population", "ca_aveoccup")
                        for n in SMALL_N for a, b in lev(p, n).items() if gz(b)["q"] > float(a) * (1 + 1e-12)]
    assert not misses_elsewhere and len(shares) == 15, (misses_elsewhere, len(shares))
    x = min(shares)
    put_group(A, "upper_tail_share_of_misses_bound", {"value": floor_to(x, 4), "extremum": x}, "accounts for at least")
    put(A, "average_occupancy_q_n20_alpha_0_001", gz(lev("ca_aveoccup", 20)["0.001"])["q"], "0.001$, $q =")
    top_row = gz(lar("ca_aveoccup", 1000)["0.05"])["single_row"]["floor"]
    pop = summ["parents"]["ca_aveoccup"]["N"]
    assert abs(top_row - (1 - (1 - 1 / pop) ** 1000)) < 1e-9  # one draw of the largest row in a sample of 1000
    put(A, "largest_row_drawn_probability_n1000", top_row, "drawn with probability")
    put(A, "block_population_q_n50_alpha_0_001", gz(lev("ca_population", 50)["0.001"])["q"], "0.001$, where $q =")
    wald = [lev(p, 500)[a]["members"]["wald_sigma"]["q"] / float(a) for p in light for a in lev(p, 500)
            if float(a) >= 0.01]
    put_group(A, "wald_q_over_alpha_light_n500", {"min": min(wald), "max": max(wald)}, "has $q$ between")

    # ── a proxy standard deviation ───────────────────────────────────
    zstar = {a: lev("ca_houseage", 20)[a]["z_star"] for a in lev("ca_houseage", 20)}
    r_star = [stats.norm.isf(float(a) / 2) / zstar[a] for a in zstar]
    put_group(A, "proxy_ratio_threshold_six_levels", {"min": min(r_star), "max": max(r_star)}, "a ratio between")

    def rq(p, n, a, r):
        return lev(p, n)[a]["ratios"][r]

    dev = [abs(rq(p, n, a, r)["q"] - rq(p, n, a, r)["q_gauss"]) for p in light for n in SMALL_N
           for a in lev(p, n) for r in lev(p, n)[a]["ratios"]]
    x = max(dev)
    put_group(A, "light_coverage_from_gaussian_bound", {"value": ceil_to(x, 3), "extremum": x},
              "the coverage lies within")
    cov = [1 - rq(p, n, "0.05", SIXTH)["q"] for p in light for n in SMALL_N]
    put_group(A, "light_coverage_sixth_alpha_0_05", {"min": min(cov), "max": max(cov)},
              "1/6$ and $\\alpha = 0.05$ it is between")
    gauss = 2 * stats.norm.cdf(zstar["0.05"] / 6) - 1
    assert abs(gauss - (1 - rq("ca_houseage", 100, "0.05", SIXTH)["q_gauss"])) < 1e-12
    put(A, "gaussian_coverage_sixth_alpha_0_05", gauss, ", against")
    exc = [rq("ca_aveoccup", n, a, SIXTH)["q_gauss"] - rq("ca_aveoccup", n, a, SIXTH)["q"]
           for n in (20, 50, 100) for a in lev("ca_aveoccup", n)]
    put_group(A, "average_occupancy_excess_sixth_small_n", {"min": min(exc), "max": max(exc)},
              "exceeds the gaussian value by")
    cov = [1 - rq("ca_aveoccup", n, "0.05", SIXTH)["q"] for n in (20, 50, 100)]
    put_group(A, "average_occupancy_coverage_sixth_alpha_0_05_small_n", {"min": min(cov), "max": max(cov)},
              "six levels. at $\\alpha = 0.05$ it is between")
    put(A, "average_occupancy_coverage_sixth_n200", 1 - rq("ca_aveoccup", 200, "0.05", SIXTH)["q"],
        "0.05$ the coverage is")
    put(A, "average_occupancy_coverage_sixth_n500", 1 - rq("ca_aveoccup", 500, "0.05", SIXTH)["q"],
        "at $n = 200$ and")
    exc = [rq(p, n, a, SIXTH)["q_gauss"] - rq(p, n, a, SIXTH)["q"] for p in ("ca_population", "sp500_logret")
           for n in SMALL_N for a in lev(p, n)]
    x = max(exc)
    put_group(A, "population_sp500_excess_sixth_bound", {"value": ceil_to(x, 3), "extremum": x}, "value by at most")
    over = [rq("ca_aveoccup", n, a, r)["q"] / float(a) for n in SMALL_N for a in lev("ca_aveoccup", n)
            for r in RATIOS_AT_LEAST_TWO if rq("ca_aveoccup", n, a, r)["q"] > float(a)]
    assert len(over) == 7, len(over)
    x = max(over)
    put_group(A, "average_occupancy_overstated_proxy_q_over_alpha_bound", {"value": ceil_to(x, 1), "extremum": x},
              "configurations, with $q$ up to")

    # ── large samples ────────────────────────────────────────────────
    def one_sided(n, key):
        return [lar(p, n)[a]["one_sided"][t][key] for p in below20 for a in lar(p, n) for t in ("up", "dn")]

    r1, r5 = one_sided(1000, "ratio_exact_over_asymp"), one_sided(5000, "ratio_exact_over_asymp")
    dev5 = max(abs(v - 1) for v in r5)
    put_group(A, "exact_radius_within_leading_term_n5000_pct_bound",
              {"value": ceil_to(100 * dev5, 1), "extremum": 100 * dev5}, "(3) lies within")
    # "lies between ... and ..." states that every ratio lies in the range: each end is rounded toward the
    # range; an end that is false at full precision is recorded as the extremum only.
    put_group(A, "radius_ratio_below20_n1000",
              {"low_extremum": min(r1), "high": ceil_to(max(r1), 3), "high_extremum": max(r1)},
              "w_{\\mathrm{asymp}}$ lies between")
    put_group(A, "radius_ratio_below20_n5000",
              {"low": floor_to(min(r5), 3), "low_extremum": min(r5), "high": ceil_to(max(r5), 3),
               "high_extremum": max(r5)}, "1000$ and between")
    s1, s5 = one_sided(1000, "nat_share"), one_sided(5000, "nat_share")
    put_group(A, "leading_term_budget_share_below20_n1000", {"low_extremum": min(s1), "high_extremum": max(s1)},
              "generating function, lies between")
    put_group(A, "leading_term_budget_share_below20_n5000", {"low_extremum": min(s5), "high_extremum": max(s5)},
              "1000$ and between")
    lead = [lar(p, n)[a]["members"]["lead_term"]["q"] / float(a) for p in REAL if p != "ca_aveoccup"
            for n in LARGE_N for a in lar(p, n)]
    x = max(lead)
    put_group(A, "leading_term_q_over_alpha_bound_seven", {"value": ceil_to(x, 2), "extremum": x},
              "except average occupancy, with $q$ at most")
    put(A, "average_occupancy_leading_term_q_n1000_alpha_0_01",
        lar("ca_aveoccup", 1000)["0.01"]["members"]["lead_term"]["q"], "1000$ it misses with probability")
    put(A, "average_occupancy_leading_term_q_n1000_alpha_0_05",
        lar("ca_aveoccup", 1000)["0.05"]["members"]["lead_term"]["q"], "0.01$ and")
    misses5 = [a for a in lar("ca_aveoccup", 5000)
               if lar("ca_aveoccup", 5000)[a]["members"]["lead_term"]["q"] > float(a)]
    assert misses5 == ["0.01"], misses5
    put(A, "average_occupancy_leading_term_q_n5000_alpha_0_01",
        lar("ca_aveoccup", 5000)["0.01"]["members"]["lead_term"]["q"], "0.01$, with probability")
    ch = [lar(p, n)[a]["members"]["chernoff_half"]["q"] / float(a) for p in REAL for n in LARGE_N for a in lar(p, n)]
    x = max(ch)
    put_group(A, "chernoff_q_over_alpha_bound", {"value": ceil_to(x, 3), "extremum": x}, "every column, with $q$ at most")
    loss = [lar(p, 5000)[a]["coverage_loss_ratio"] for p in below20 for a in lar(p, 5000)]
    put_group(A, "coverage_loss_over_gaussian_below20_n5000", {"min": min(loss), "max": max(loss)},
              "fiber is between")
    plug = [float(T.count_ratio(lar(p, n)[a]["plugin_lead_term"]["misses"], lar(p, n)[a]["plugin_lead_term"]["reps"])
                  / Fraction(a)) for p in below20 for n in LARGE_N for a in lar(p, n)]
    put_group(A, "plugin_q_over_alpha_below20",
              {"low": floor_to(min(plug), 2), "low_extremum": min(plug), "high": ceil_to(max(plug), 2),
               "high_extremum": max(plug)}, "columns, with $q$ between")
    wr = [lar(p, n)[a]["width_ratios"]["chernoff_over_plugin_mean"] for p in below20 for n in LARGE_N for a in lar(p, n)]
    put_group(A, "chernoff_over_plugin_width_below20", {"min": min(wr), "max": max(wr)}, "the chernoff interval is")
    for n, at in ((1000, "at $s$ misses with probability"), (5000, "at $n = 1000$ and")):
        q = [float(T.count_ratio(b["plugin_lead_term"]["misses"], b["plugin_lead_term"]["reps"]))
             for b in lar("ca_aveoccup", n).values()]
        put_group(A, f"average_occupancy_plugin_q_n{n}", {"min": min(q), "max": max(q)}, at)
    # The large-sample table's entries at s are Monte Carlo estimates: each is the largest misses/reps/alpha
    # over the levels, on the run's paths. Its standard error is the binomial one at the level that attains the
    # largest, sqrt(q(1 - q)/reps)/alpha; the assertion checks that every level's standard error keeps the bound.
    rows_at_s = REAL + (T.CONTROL[0],)
    reps = {b["plugin_lead_term"]["reps"] for p in rows_at_s for n in LARGE_N for b in lar(p, n).values()}
    assert reps == {summ["settings"]["large_reps"]}, reps
    put(A, "plugin_paths_large_n", summ["settings"]["large_reps"], "a monte carlo estimate on")

    def plugin_se(b, a):
        q = b["plugin_lead_term"]["misses"] / b["plugin_lead_term"]["reps"]
        return math.sqrt(q * (1 - q) / b["plugin_lead_term"]["reps"]) / float(a)

    def entry_se(p, n):
        blk = lar(p, n)
        top = max(blk, key=lambda a: T.count_ratio(blk[a]["plugin_lead_term"]["misses"],
                                                   blk[a]["plugin_lead_term"]["reps"]) / Fraction(a))
        return plugin_se(blk[top], top)

    for key, rows, at in (("plugin_q_over_alpha_standard_error_bound",
                           tuple(p for p in rows_at_s if p != "ca_aveoccup"), "with standard error at most"),
                          ("average_occupancy_plugin_q_over_alpha_standard_error_bound", ("ca_aveoccup",),
                           "and at most")):
        x = max(entry_se(p, n) for p in rows for n in LARGE_N)
        every = max(plugin_se(b, a) for p in rows for n in LARGE_N for a, b in lar(p, n).items())
        assert every <= ceil_to(x, 2), (key, x, every)
        put_group(A, key, {"value": ceil_to(x, 2), "extremum": x}, at)
    lo, hi = T.large_ratio_range(cells, "ca_aveoccup", 1000, raw=True)
    put_group(A, "average_occupancy_coarse_lattice_ratio_n1000", {"min": lo, "max": hi}, "ratio at $n = 1000$ is")

    # ── long-tailed columns ──────────────────────────────────────────
    def cover(p, n, k):
        return float(T.coverage_exact(arms(p, n)[k]))

    x = min(cover(p, n, "fiber_sigma_hat") for p in four for n in HEAVY_N)
    put_group(A, "plugin_fiber_coverage_four_bound", {"value": floor_to(x, 3), "extremum": x},
              "the fiber at $s$ covers at least")
    put_group(A, "average_occupancy_plugin_fiber_coverage",
              {f"n{n}": cover("ca_aveoccup", n, "fiber_sigma_hat") for n in HEAVY_N}, "average occupancy it covers")
    hed = data["hedged"]
    assert hed["n"] == 1000 and hed["alpha"] == 0.05 and hed["column"] == "ca_aveoccup"
    put(A, "average_occupancy_plugin_fiber_coverage_n1000_comparison_paths", hed["coverage"]["mean"],
        "the same fiber covers")
    # The raw column's rows at or below 5 sd, from the stored text that reports them.
    far = data["far_rows"]
    m = re.search(r"rows at or below 5 sd: mean ([-0-9.]+), sd ([0-9.]+)", far)
    put(A, "near_rows_mean_below_column_mean_sd", abs(float(m.group(1))), "that cut have a mean")
    put(A, "near_rows_sd_over_column_sd", float(m.group(2)), "column's and a standard deviation of")
    assert int(re.search(r"^N (\d+);", far).group(1)) == summ["parents"]["ca_aveoccup"]["N"]
    rows_sd = re.search(r"rows above 5 sd: \d+ \(\[([0-9.\s]+)\]\)", far).group(1).split()
    zfar = sorted((float(v) for v in rows_sd), reverse=True)
    x = min(cover(p, n, "fiber_3sigma_hat") for p in HEAVY_REAL for n in HEAVY_N)
    put_group(A, "three_s_fiber_coverage_bound", {"value": floor_to(x, 4), "extremum": x}, "the fiber covers at least")
    w3 = [arms(p, 500)["fiber_3sigma_hat"]["median_width_over_oracle_fiber"] for p in four]
    put_group(A, "three_s_width_four_n500", {"min": min(w3), "max": max(w3)}, "its median width is")
    pc = [cover(p, n, k) for p in HEAVY_REAL for n in HEAVY_N for k in T.P_CATONI]
    x = min(pc)
    put_group(A, "p_catoni_coverage_bound", {"value": floor_to(x, 3), "extremum": x}, "intervals cover at least")
    ci = [arms(p, 500)["p_catoni_ci_p1.5"]["median_width_over_oracle_fiber"] for p in four]
    cs = [arms(p, 500)["p_catoni_cs_p1.5"]["median_width_over_oracle_fiber"] for p in four]
    put_group(A, "p_catoni_fixed_n_width_four_n500", {"min": min(ci), "max": max(ci)}, "the fixed-$n$ interval is")
    put_group(A, "p_catoni_sequence_width_four_n500", {"min": min(cs), "max": max(cs)}, "the sequence is")
    put_group(A, "average_occupancy_p_catoni_widths_n500",
              {"fixed_n": arms("ca_aveoccup", 500)["p_catoni_ci_p1.5"]["median_width_over_oracle_fiber"],
               "sequence": arms("ca_aveoccup", 500)["p_catoni_cs_p1.5"]["median_width_over_oracle_fiber"]},
              "average occupancy they are")
    other = [cover(p, n, k) for p in HEAVY_REAL for n in HEAVY_N for k in arms(p, n)
             if k.startswith(("chen_catoni", "mom_bubeck")) and arms(p, n)[k].get("applicable")]
    put(A, "generalized_catoni_median_of_means_lowest_coverage", min(other), "median of means cover")
    mom = [arms(p, 500)[k]["median_width_over_oracle_fiber"] for p in four for k in ("mom_bubeck_p1.25", "mom_bubeck_p1.5")]
    put_group(A, "median_of_means_width_four_n500", {"min": min(mom), "max": max(mom)}, "median of means is")
    zc = max(abs(v[0]) for v in summ["instrument"]["heavy_control_plugin_vs_t"]["largest_abs_z"])
    put_group(A, "control_plugin_miss_rate_standard_errors_bound", {"value": ceil_to(zc, 1), "extremum": zc},
              "fiber at $s$ lies within")
    half = max((a["coverage_ci"][1] - a["coverage_ci"][0]) / 2 for p in HEAVY_REAL + ("control_gauss",)
               for n in HEAVY_N for k, a in arms(p, n).items()
               if k in ("fiber_sigma_hat", "fiber_3sigma_hat") + T.P_CATONI)
    put_group(A, "wilson_half_width_bound", {"value": ceil_to(half, 3), "extremum": half}, "half-width at most")

    # ── the fixed-tilt fibers ────────────────────────────────────────
    def widen(blk):
        return [b["widening"]["markov_over_gauss_zstar"] for b in blk.values()]

    w5 = widen(lar("ca_aveoccup", 5000))
    put_group(A, "average_occupancy_markov_widening_n5000", {"min": min(w5), "max": max(w5)}, "as wide at $n = 1000$ and")
    wp = [v for n in SMALL_N for v in widen(lev("ca_population", n))]
    x = max(wp)
    put_group(A, "block_population_markov_widening_small_n_bound", {"value": ceil_to(x, 1), "extremum": x},
              "falls from up to")
    wl = [v for n in LARGE_N for v in widen(lar("ca_population", n))]
    put_group(A, "block_population_markov_widening_large_n", {"min": min(wl), "max": max(wl)}, "500$ to between")
    wk = [v for p in below20 for n in LARGE_N for v in widen(lar(p, n))]
    put_group(A, "markov_widening_below20_large_n",
              {"low_extremum": min(wk), "high": ceil_to(max(wk), 3), "high_extremum": max(wk)},
              "below $20$ it lies between")
    margin_fine = [b["fiber_calibrated"]["margin_nats"] for n in SMALL_N for b in lev("ca_aveoccup", n).values()]
    x = max(margin_fine)
    put_group(A, "calibrated_margin_fine_lattice_bound", {"value": ceil_to(x, 3), "extremum": x}, "a margin of at most")
    # The earlier section's reading failed where the calibrated fiber's margin exceeded 0.05 nats on the
    # 2,048-point lattice, at the three levels that section ran (its stored reading statement).
    l3 = [(n, a) for n in SMALL_N for a in ("0.1", "0.05", "0.01")
          if lev("ca_aveoccup", n, raw=True)[a]["fiber_calibrated"]["margin_nats"] > 0.05]
    assert len(l3) == 8, l3
    reg = [lev("ca_aveoccup", n, raw=True)[a]["fiber_calibrated"]["margin_nats"] for n, a in l3]
    fine = [lev("ca_aveoccup", n)[a]["fiber_calibrated"]["margin_nats"] for n, a in l3]
    x = max(reg)
    put_group(A, "calibrated_margin_coarse_lattice_eight_bound", {"value": ceil_to(x, 2), "extremum": x},
              "reports margins up to")
    put_group(A, "calibrated_margin_fine_lattice_eight", {"min": min(fine), "max": max(fine)}, "lattice, it leaves")
    # "Its interquartile range then spans ... lattice steps": the raw column's interquartile range over the stored
    # spacing of the 32,768-point lattice. The stored column reproduces the stored mean, sd and spacing.
    fine_pin = summ["parents"][T.FINE]["pin"]
    with gzip.open(CA_COLUMNS, "rt", encoding="utf-8") as fh:
        occ = np.asarray(json.load(fh)["average_occupancy"], dtype=float)
    assert occ.size == summ["parents"][T.FINE]["N"]
    assert abs(occ.mean() - fine_pin["raw_mean"]) < 1e-9 and abs(occ.std() - fine_pin["raw_sd"]) < 1e-9
    assert abs((occ.max() - occ.min()) / (fine_pin["lattice_points"] - 1) - fine_pin["pin_spacing_raw"]) < 1e-12
    q1, q3 = np.percentile(occ, [25, 75])
    put(A, "average_occupancy_iqr_fine_lattice_steps", (q3 - q1) / fine_pin["pin_spacing_raw"],
        "interquartile range then spans")

    # The other rows of average occupancy: the column standardized to mean 0 and variance 1 (sum of squares N),
    # less its four rows above 21 sd, read from the stored text at two decimals. The rounding of those four
    # values moves the result by at most `spread`; the assertion checks that the printed digits do not move.
    big = [v for v in zfar if v > 21]
    assert len(big) == 4, zfar

    def other_sd(vals):
        k = pop - len(vals)
        mean = -sum(vals) / k
        return math.sqrt((pop - sum(v * v for v in vals)) / k - mean * mean)

    sd_other = other_sd(big)
    spread = max(abs(other_sd([v + s * 0.005 for v, s in zip(big, signs, strict=True)]) - sd_other)
                 for signs in ((1, 1, 1, 1), (-1, -1, -1, -1)))
    assert round(sd_other - spread, 2) == round(sd_other + spread, 2), (sd_other, spread)
    put(A, "other_rows_sd_over_column_sd", sd_other, "rows have a standard deviation of")

    # ── two-dimensional fibers on real feature pairs ─────────────────
    for a in sweep["alphas"]:
        put(B, f"level_{a:g}".replace(".", "_"), a, "\\alpha \\in \\{")
    sc = sweep["cells"]
    eta = [c["eta_ellipse_max"] for c in sc]
    x = 100 * max(eta)
    put_group(B, "ellipse_departure_pct_of_mean_radius_bound", {"value": ceil_to(x, 0), "extremum": x},
              ["stays under", "the sweep (under"])
    put(B, "ellipse_departure_max", max(eta), "has a maximum of")
    put_group(B, "ellipse_departure_range", {"min": min(eta), "max": max(eta)}, "range is $[")
    # The design's geometric criterion: an ellipse departure of at least 0.05 (the harness's threshold,
    # stored in the name of its count field `n_cells_eta_ellipse_ge_005`).
    criterion = 0.05
    put(B, "ellipse_departure_criterion", criterion, "ellipse}} \\ge")
    x = criterion / max(eta)
    put_group(B, "criterion_over_max_departure_bound", {"value": floor_to(x, 1), "extremum": x},
              "configurations, at least")
    dia = [100 * (c["axis_ratio"] - 1) for c in sc if not c["pair_label"].startswith("P6")]
    cif = [100 * (c["axis_ratio"] - 1) for c in sc if c["pair_label"].startswith("P6")]
    # "circular to within 0.106%" and "stays within 0.106% of one": the largest excess (0.10516 percent) rounded
    # up at the printed three decimals, with the extremum beside it.
    put_group(B, "diabetes_axis_ratio_excess_pct_max", {"value": ceil_to(max(dia), 3), "extremum": max(dia)},
              ["circular to within", "axis ratio stays within"])
    put_group(B, "diabetes_axis_ratio_excess_pct", {"min": min(dia), "max": max(dia)},
              ["it runs from", "diabetes pair, to between"])
    put_group(B, "cifar_axis_ratio_excess_pct", {"min": min(cif), "max": max(cif)},
              ["pair alone reaches", "feature-target pair reaches", "elongated ellipse, at"])
    put(B, "drawn_boundary_legibility_line_pct", T.ELONGATION_LINE_PCT, "the dashed line marks the")
    res = max(abs(c["max_abs_residual"]) for c in sc)
    assert res == sweep["max_abs_residual_global"]
    # "at most 6.49 x 10^-14": the largest residual (6.4837e-14) rounded up at the printed three significant
    # digits, with the extremum beside it.
    put_group(B, "budget_residual_max", {"value": ceil_to(res, 16), "extremum": res}, "per configuration, at most")
