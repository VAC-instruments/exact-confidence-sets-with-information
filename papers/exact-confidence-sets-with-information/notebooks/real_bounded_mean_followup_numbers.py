"""The numbers printed in the sections on the Kelly ledger and the Gaussian-form fiber on eight real columns.

`record_numbers(put, put_group, data)` computes every number those sections print from the stored
results and hands each one to the notebook's `put` / `put_group`, with the words printed just before
it (`at`). It reads nothing from disk and writes nothing; the notebook loads the stored results and
writes the numbers file.

Each number is one of: a measurement (an aggregate over the stored per-cell records); a setting (a
level or grid value read from the stored configuration); a closed form computed here. Where the text
states a bound ("exceeds", "at least", "within", "below"), the recorded value is the measured extremum
rounded toward the bound at the printed precision (`floor_to`, `ceil_to`); the extremum itself is
recorded beside it under the same key, as `extremum`. A range that the text says covers a set of values
is recorded the same way: the low end rounded down and the high end rounded up, with the extremes beside
them as `low_extremum` and `high_extremum`. A number the text prints in math mode followed by
the word "percent" is recorded in percent (`PCT` times the fraction).
"""

from __future__ import annotations

import math
import statistics

import numpy as np

COLUMNS = (
    "ca_houseage",  # dwelling age
    "ca_medinc",  # median income
    "ca_population",  # block population
    "ca_aveoccup",  # average occupancy
    "diabetes_target",  # diabetes target
    "covtype_pool1",  # high elevation (binary)
    "wine_malic_acid",  # malic acid
    "bc_mean_area",  # mean nucleus area
)
BINARY = "covtype_pool1"
CONTINUOUS = tuple(c for c in COLUMNS if c != BINARY)
LARGE_N = (1000, 10_000, 100_000, 300_000)
THREE_LARGE = ("ca_houseage", "ca_medinc", "covtype_pool1")  # the 800-path fixed-sample re-run
LOW_VARIANCE_PAIR = ("ca_population", "ca_aveoccup")  # block population, average occupancy

# The levels a reader meets as "\alpha = x", "\alpha \le x", "\alpha \ge x", "\alpha \in \{...\}".
ALPHA_ANCHORS = ["\\alpha =", "\\alpha \\le", "\\alpha \\ge", "\\alpha \\in \\{"]
PCT = 100.0  # a fraction printed as "x percent"


def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'exceeds' or 'at least'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'within' or 'at most'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def miss_probability(cov: dict) -> float:
    """One minus a stored coverage, as the exact fraction of the stored paths that missed."""
    paths = int(cov["paths"])
    covered = round(cov["mean"] * paths)
    return (paths - covered) / paths


def z_star(alpha: float) -> float:
    """The symmetric fiber's quantile, cosh^{-1}(alpha^{-2}) / sqrt(2 log(1/alpha))."""
    return math.acosh(alpha**-2) / math.sqrt(2.0 * math.log(1.0 / alpha))


def weighted_drift(ns, ratios, ses) -> tuple[float, float]:
    """Inverse-variance weighted slope of the ratio on log10 n, and its standard error."""
    x = np.asarray(ratios, float)
    se = np.asarray(ses, float)
    w = 1.0 / se**2
    t = np.log10(np.asarray(ns, float))
    tb = float(np.sum(w * t) / np.sum(w))
    xb = float(np.sum(w * x) / np.sum(w))
    slope = float(np.sum(w * (t - tb) * (x - xb)) / np.sum(w * (t - tb) ** 2))
    return slope, float(math.sqrt(1.0 / np.sum(w * (t - tb) ** 2)))


def loglog_slope(ns, widths) -> float:
    """Least-squares slope of log10 width on log10 n."""
    return float(np.polyfit(np.log10(np.asarray(ns, float)), np.log10(np.asarray(widths, float)), 1)[0])


def gap_decay(ns, medians) -> float:
    """beta in median gap ~ n^-beta: minus the least-squares slope of log gap on log n."""
    return float(-np.polyfit(np.log(np.asarray(ns, float)), np.log(np.asarray(medians, float)), 1)[0])


def record_numbers(put, put_group, data: dict) -> None:
    rows = data["rows"]  # {(group, column, n): stored record}
    cols = data["columns"]  # column properties
    paired = data["paired"]  # paired comparison with the first real-column section, "column:n"
    widths = data["widths"]  # {"column_n": per-path fixed-sample widths}
    exact = data["exact_miss"]  # exact miss probabilities of the fiber
    surf = data["surface"]  # certificate surface at v = 0 and its settings

    def m(g, c, n):
        return rows[(g, c, n)]["measurements"]

    def cfg(g, c, n):
        return rows[(g, c, n)]["config"]

    def nv0(g, c, n):
        return n * cfg(g, c, n)["v0"]

    # ── settings read from the stored configuration ─────────────────────
    alpha = cfg("led", COLUMNS[0], 100)["alpha"]  # the ledger's level, 0.05
    levels = sorted({a for (g, c, n), r in rows.items() if g == "cmp" for a in r["config"]["alphas"]})
    levels = sorted(set(levels) | {float(a) for a in m("led", COLUMNS[0], 100)["three_levels"]["by_alpha"]})
    for a in levels:
        put(f"level_{str(a).replace('.', '_')}", a, ALPHA_ANCHORS)
    # 0.95 bands: the stored band95 and wilson95 intervals are 95% intervals.
    put("band_level", 0.95, ["narrower, with a $", "1.000$, with a $", "outside the two ratios' $", "with wilson $"])
    n_max = max(n for (g, c, n) in rows if g == "cmp")
    put("largest_sample_size", n_max, ["sample size up to $", "and $150$ at $n =", "rows run to $n =",
                                       "paths per size, $150$ at $n =", "sample size from $20$ to $",
                                       "($600$ at $", "from $10^3$ to $", "between $n = 10^3$ and $",
                                       "three columns. at $n =", "width by $n ="])

    # ── the Kelly ledger: widths at the running maximum and the final sample ──
    LED = [(c, n) for c in COLUMNS for n in (25, 50, 100, 300)]

    def lr(c, n, k):
        return m("led", c, n)["ledger_vs_competitors"]["ratios"][k]

    n_over_n = max(m("led", c, n)["diagnostics"]["n_over_N"] for (g, c, n) in rows if g == "led")
    put("ledger_largest_n_over_population", n_over_n, "ratio $n/N$ reaches $")
    pop = [lr("ca_population", n, "hc_anytime_over_up_sup_interp")["ratio"] for n in (25, 50, 100, 300)]
    put_group("hedged_sequence_over_mixture_block_population", {"low": min(pop), "high": max(pop)},
              "at every $n$, by factors of $")
    b = lr(BINARY, 50, "hc_anytime_over_up_sup_interp")
    put("hedged_sequence_narrower_binary_n50_pct", PCT * (1.0 - b["ratio"]), "hedged capital's sequence is $")
    put_group("hedged_sequence_narrower_binary_n50_band_pct",
              {"low": PCT * (1.0 - b["band95"][1]), "high": PCT * (1.0 - b["band95"][0])},
              "narrower, with a $95\\%$ band of $")
    prpl_cs = [lr(c, n, "prpl_cs_over_up_sup_interp")["ratio"] for c, n in LED]
    put_group("plugin_eb_sequence_over_mixture", {"low": min(prpl_cs), "high": max(prpl_cs)},
              "in all 32, by factors of $")
    mp = [lr(c, n, "mp_over_up_end_interp")["ratio"] for c, n in LED]
    put_group("maurer_pontil_over_mixture_final", {"low": min(mp), "high": max(mp)},
              "32 configurations, by factors of $")
    hf = [lr(c, n, "hc_fixed_over_up_end_interp")["ratio"] for c, n in LED]
    put("hedged_interval_over_mixture_final_min", min(hf), "width falls to $")
    cov = [m("led", c, n)["ledger_vs_competitors"]["ledger"]["up_end"]["coverage"]["mean"] for c, n in LED]
    put_group("mixture_final_coverage", {"low": min(cov), "high": max(cov)}, "final sample lies between $")

    flat = [(lr(c, n, "flat_over_up_sup_interp")["ratio"], nv0("led", c, n), c) for c, n in LED]
    narrower_nv = min(v for r, v, _ in flat if r < 1.0)  # the smallest n v0 at which the plug-in is narrower
    put_group("plugin_narrower_region_lower_edge", {"value": floor_to(narrower_nv, 2), "extremum": narrower_nv},
              ["$n v_0$ lies between $", "population. below $", "variance lies between $",
               "on average occupancy, below $"])
    low = [PCT * (r - 1.0) for r, v, _ in flat if v < narrower_nv]
    put_group("plugin_wider_lowest_nv0_pct", {"low": min(low), "high": max(low)}, "occupancy at $n \\le 100$, it is $")
    high = [PCT * (r - 1.0) for r, v, c in flat if v > 5 and c != BINARY]
    put_group("plugin_wider_nv0_above_5_pct", {"low": min(high), "high": max(high)}, "exceeds $5$ it is $")

    # ── the threshold and the rate ───────────────────────────────────────
    TR = [(c, n) for c in COLUMNS for n in (25, 50, 100)]

    def lev(c, n):
        return m("led", c, n)["threshold_and_rate"]["levers"]["exact_refined"]

    put("calibrated_quantile_level", 1.0 - alpha, "candidate mean $m$ is the $")
    lose = [(c, n) for c, n in TR if lev(c, n)["hedged_over"]["up|markov"]["ratio"] < 1.0]
    mk = [lev(c, n)["hedged_over"]["up|markov"]["ratio"] for c, n in lose]
    ca = [lev(c, n)["hedged_over"]["up|calibrated"]["ratio"] for c, n in lose]
    put_group("hedged_over_mixture_where_markov_loses",
              {"markov_low": min(mk), "markov_high": max(mk), "calibrated_low": min(ca), "calibrated_high": max(ca)},
              "over the mixture's moves from $")
    cu = [m("led", c, n)["threshold_and_rate"]["members"]["up|calibrated"]["coverage"]["mean"] for c, n in TR]
    cf = [m("led", c, n)["threshold_and_rate"]["members"]["flat|calibrated"]["coverage"]["mean"] for c, n in TR]
    put("calibrated_mixture_mean_coverage", statistics.fmean(cu), "coverage over the 24 configurations is $")
    put("calibrated_plugin_mean_coverage", statistics.fmean(cf), "for the mixture and $")
    put("calibrated_lowest_coverage", min(cu + cf), "the lowest at $")
    dr = [lev(c, n)["d_rate_adaptive"] for c, n in TR]
    dt = [lev(c, n)["d_threshold_up"] for c, n in TR]
    put_group("rate_lever", {"low": min(dr), "high": max(dr)}, "the same width ratio by $")
    put_group("threshold_lever", {"low": min(dt), "high": max(dt)}, "$, against $")
    rho = [lev(c, n)["rho"] for c, n in TR]  # None where the rate lever is negative (rho infinite)
    rho_min = min(r for r in rho if r is not None)
    put_group("threshold_over_rate_lever_bound", {"value": floor_to(rho_min, 1), "extremum": rho_min},
              "lever is at least $")
    put("threshold_over_rate_lever_median", statistics.median([math.inf if r is None else r for r in rho]),
        "its median over the 24 configurations is $")

    # ── the expected-shortfall threshold ─────────────────────────────────
    ES = [(c, n) for c in COLUMNS for n in (25, 100, 300)]

    def es(c, n):
        return m("led", c, n)["expected_shortfall"]

    nar = {(c, n): PCT * (es(c, n)["ratios"]["markov_over_es_interp"]["ratio"] - 1.0) for c, n in ES}
    put("es_median_narrowing_pct", statistics.median(nar.values()), "by a median $")
    put("es_largest_narrowing_pct", max(nar.values()), "the largest narrowing is $")
    put("es_median_narrowing_n25_pct", statistics.median([v for (c, n), v in nar.items() if n == 25]),
        "shrinks with $n$, from a median $")
    put("es_median_narrowing_n300_pct", statistics.median([v for (c, n), v in nar.items() if n == 300]),
        "at $n = 25$ to $")
    nats = [es(c, n)["nats_recovered_at_m0"] for c, n in ES]
    put_group("es_nats_recovered_at_mean", {"low": min(nats), "high": max(nats)}, "recovers $")
    t = es(BINARY, 100)["ratios"]
    put("es_flip_binary_n100_markov", t["prpl_ci_over_markov_interp"]["ratio"], "the width ratio moves from $")
    put_group("es_flip_binary_n100_band_and_es",
              {"band_low": t["prpl_ci_over_markov_interp"]["band95"][0],
               "band_high": t["prpl_ci_over_markov_interp"]["band95"][1],
               "at_es": t["prpl_ci_over_es_interp"]["ratio"]},
              "1.000$, with a $95\\%$ band of $")
    ec = [es(c, n)["members"][k]["coverage"]["mean"] for c, n in ES for k in ("markov", "es")]
    put_group("es_mixture_coverage", {"low": min(ec), "high": max(ec)}, "the mixture covers between $")

    # ── the comparators at three levels ──────────────────────────────────
    A3 = sorted(m("led", COLUMNS[0], 100)["three_levels"]["by_alpha"], key=float, reverse=True)

    def tl(c, n, a):
        return m("led", c, n)["three_levels"]["by_alpha"][a]["ratios"]

    bk = min(tl(c, n, a)["bentkus_half_over_ledger_interp"]["ratio"] for c in COLUMNS for n in (100, 1000) for a in A3)
    put("bentkus_closest_excess_pct", PCT * (bk - 1.0), "comes closest, within $")
    p100 = [tl(c, 100, a)["prpl_ci_over_ledger_interp"]["ratio"] for c in COLUMNS for a in A3]
    put_group("plugin_eb_over_mixture_n100", {"low": min(p100), "high": max(p100)},
              "100$ in every configuration, by factors of $")
    six = [c for c in COLUMNS if nv0("led", c, 1000) > 15]
    g6 = min(tl(c, 1000, a)["ledger_over_hc_fixed_interp"]["ratio"] for c in six for a in A3)
    put_group("mixture_over_hedged_n1000_bound", {"value": floor_to(g6, 2), "extremum": g6}, "it exceeds $")
    put("average_occupancy_nv0_n1000", nv0("led", "ca_aveoccup", 1000), "where $n v_0$ is $")
    av = [tl("ca_aveoccup", n, a)["ledger_over_hc_fixed_interp"]["ratio"] for n in (100, 1000) for a in A3]
    put_group("average_occupancy_mixture_over_hedged", {"low": min(av), "high": max(av)}, "the ratio stays between $")
    for a, at in (("0.01", "0.01$ it falls from $"), ("0.001", "0.001$ it falls from $")):
        put_group(f"average_occupancy_fall_{a.replace('.', '_')}",
                  {"n100": tl("ca_aveoccup", 100, a)["ledger_over_hc_fixed_interp"]["ratio"],
                   "n1000": tl("ca_aveoccup", 1000, a)["ledger_over_hc_fixed_interp"]["ratio"]}, at)
    led_sup = m("led", BINARY, 100)["three_levels"]["by_alpha"]["0.001"]["ledger_sup"]
    put("binary_n100_lower_edge_pct", PCT * led_sup["edge_lo_frac"], "grid's edge on $")

    # ── the certificate ──────────────────────────────────────────────────
    a_test, a_tot, a_cert = surf["alpha_test"], surf["alpha_total"], surf["alpha_cert"]
    put("certificate_test_level", a_test, ["at level $", "the level-$", "c(m, 0,", "surface's level-$"])
    put("certificate_total_level", a_tot, ["at level $", "c(m, 0,"])
    put("certificate_level", a_cert, "\\alpha_{\\mathrm{cert}} =")
    put("certificate_quantile_096", 1.0 - a_test, ["since a $", "below an attainable $"])
    put("certificate_quantile_095", 1.0 - a_tot, "never below a $")
    rows_v0 = surf["rows_at_v0"]
    means = surf["means"]

    def c04(mean):
        r = rows_v0[f"{mean:g}|{a_test:g}"]
        return r.get("c_recorded", r["c"])

    def c05(mean):
        return rows_v0[f"{mean:g}|{a_tot:g}"]["c"]

    q96 = surf["two_point_law_quantile_096"]  # exact, four decimals
    invalid = sorted(float(k) for k in q96 if q96[k] > c04(float(k)))  # 0.25 and 0.75
    put_group("certificate_invalid_row_means", {"low": invalid[0], "high": invalid[-1]}, "quantile. at means $")
    for k in q96:  # the surface records this law's 0.95-quantile; its 0.96-quantile equals it to 4 decimals
        assert abs(rows_v0[f"{k}|{a_tot:g}"]["j_floor"] - q96[k]) < 1e-4
    put_group("certificate_two_point_law_quantile", {f"mean_{k.replace('.', '_')}": q96[k] for k in sorted(q96)},
              "either mean reaches $")
    put_group("certificate_recorded_row", {f"mean_{k.replace('.', '_')}": c04(float(k)) for k in sorted(q96)},
              "against the row's $")
    put_group("certificate_surface_means", {"low": min(means), "high": max(means)}, "stay inside $[")

    def ce(c):
        return m("led", c, 100)["certificate"]

    read = [c for c in COLUMNS if ce(c)["in_domain"]]
    share = [ce(c)["certified_over_v0_mean"] for c in read]
    put_group("certified_share_of_variance", {"low": min(share), "high": max(share)}, "the data certify $")
    vg = surf["v_grid"]  # the surface's positive variances
    put("certificate_floor_0_1", vg[1], "a floor of $")
    fl = [sum(v for k, v in ce(c)["v_used_hist"].items() if float(k) >= vg[1]) / sum(ce(c)["v_used_hist"].values())
          for c in read]
    put("certificate_floor_0_1_largest_pct", PCT * max(fl), "is certified on at most $")
    put("surface_smallest_positive_variance", vg[0], ["of variance below $", "certified variance is below $"])
    lowv = [c for c in read if cfg("led", c, 100)["v0"] < vg[0]]
    put("certificate_no_floor_least_pct", PCT * min(ce(c)["no_floor_frac"] for c in lowv), "0.05$ at least $")
    wider = [PCT * (1.0 / ce(c)["uncond_over_cert_interp"]["ratio"] - 1.0) for c in read]
    put_group("certified_class_wider_pct", {"low": min(wider), "high": max(wider)}, "member is therefore $")
    cc = [ce(c)["members"][k]["coverage"]["mean"] for c in read for k in ("certified_class", "unconditional")]
    put_group("certificate_coverage", {"low": min(cc), "high": max(cc)}, "both rules cover between $")
    # The surface's rows that bracket the means of median income and mean nucleus area.
    mi = [cfg("led", c, 100)["m0"] for c in ("ca_medinc", "bc_mean_area")]
    below = max(x for x in means if x <= min(mi))
    above = min(x for x in means if x >= max(mi))
    put_group("certificate_bracketing_means", {"low": below, "high": above}, "rows at means $")
    disorder = [x for x in means if f"{x:g}|{a_test:g}" in rows_v0 and c04(x) < c05(x)]
    unknown = [x for x in disorder if x not in invalid and x != below]
    put_group("certificate_disordered_means", {"low": unknown[0], "high": unknown[-1]}, "of order at means $")
    put("certificate_nominal_coverage", 1.0 - alpha, "nominal coverage is $")

    # ── the skewness rung ────────────────────────────────────────────────
    LAD = [(c, n) for c in COLUMNS for n in (25, 100)]

    def la(c, n):
        return m("lad", c, n)

    r23 = [la(c, n)["ratios"]["r2_over_r3_rand_interp"]["ratio"] for c, n in LAD]
    put_group("second_over_third_rung", {"low": min(r23), "high": max(r23)}, "third's lies between $")
    dev = PCT * max(abs(x - 1.0) for x in r23)
    put_group("second_third_rung_agreement_bound_pct", {"value": ceil_to(dev, 2), "extremum": dev},
              "interval to within $")
    put("average_occupancy_skewness", cols["ca_aveoccup"]["skewness"], "column of skewness $")
    ge = [la(c, n)["ratios"]["ge_over_r3_rand_interp"]["ratio"] for c, n in LAD]
    put_group("gaussian_efficient_over_third_rung", {"low": min(ge), "high": max(ge)}, "the third rung's is $")
    cu3 = [la(c, n)["members"][k]["coverage_exact_in_u"]["mean"] for c, n in LAD for k in ("r2_rand", "r3_rand", "ge_rand")]
    put_group("randomized_exact_coverage", {"low": min(cu3), "high": max(cu3)}, "member covers between $")
    ed = [PCT * la("ca_population", 100)["members"][k]["edge_lo_frac"] for k in ("r2_rand", "r3_rand", "ge_rand")]
    put_group("block_population_n100_lower_edge_pct", {"low": min(ed), "high": max(ed)}, "edge of the grid on $")

    # ── the Gaussian-form fiber against hedged capital ───────────────────
    CMP = sorted((c, n) for (g, c, n) in rows if g == "cmp")

    def ba(c, n, a="0.05"):
        return m("cmp", c, n)["by_alpha"][a]

    hf = [(ba(c, n)["width_over_fiber"]["hedged"]["ratio"], nv0("cmp", c, n), c, n) for c, n in CMP]
    above30 = [r for r, v, _, _ in hf if v > 30]
    put_group("hedged_over_fiber_nv0_above_30", {"low": min(above30), "high": max(above30)},
              "exceeds $30$ its width is $")
    cross = min(v for r, v, _, _ in hf if r < 1.0)  # the smallest n v0 at which hedged capital is narrower
    put_group("hedged_wider_region_upper_edge", {"value": floor_to(cross, 1), "extremum": cross},
              ["$n v_0$ is below $", "with $n v_0$ below $"])
    put("hedged_over_fiber_largest", max(r for r, _, _, _ in hf), "by a factor of up to $")
    ex = {(e["column"], e["n"], e["alpha"]): e["exact_miss_probability"] for e in exact}
    put("fiber_exact_miss_average_occupancy_n1000", ex[("ca_aveoccup", 1000, 0.05)],
        ["where it misses with probability $", "whose exact miss probability is $",
         "miss probability of section"])
    nN = max(m("cmp", c, n_max)["diagnostics"]["n_over_N"] for c in COLUMNS if ("cmp", c, n_max) in rows)
    put("comparison_largest_n_over_population_3e5", nN, "where $n/N$ reaches $")
    fo = [1.0 / ba(c, n)["width_over_fiber"]["hedged"]["ratio"] for c, n in CMP
          if c in ("ca_houseage", "diabetes_target") and n >= 100]
    put_group("fiber_over_hedged_symmetric_columns", {"low": min(fo), "high": max(fo)},
              "symmetric columns, the fiber is $")
    sym = [f"{c}:{n}" for c in ("ca_houseage", "diabetes_target") for n in (100, 300, 1000)]
    fg = [paired[k]["fiber_over_ge_det"]["ratio"] for k in sym]
    put_group("fiber_over_gaussian_efficient", {"low": min(fg), "high": max(fg)}, "$1000$ the fiber is $")
    covs = []
    for k in sym:
        c, n = k.split(":")
        covs += [paired[k]["fiber_coverage"], paired[k]["ge_det_coverage"],
                 ba(c, int(n))["members"]["hedged"]["coverage"]["mean"]]
    put_group("symmetric_columns_coverage_bound", {"value": floor_to(min(covs), 2), "extremum": min(covs)},
              "at or above $")

    def lsb(c, n):
        return m("cmp", c, n)["large_samples"]

    fixed = {}
    drift = {}
    for c in THREE_LARGE:
        rr, ss = [], []
        for n in LARGE_N:
            fw = lsb(c, n)["fiber_width"]
            w = widths[f"{c}_{n}"]
            rr.append(float(np.mean(w)) / fw)
            ss.append(float(np.std(w, ddof=1)) / math.sqrt(w.size) / fw)
        fixed[c] = rr
        drift[c] = weighted_drift(LARGE_N, rr, ss)
    allr = [x for c in THREE_LARGE for x in fixed[c]]
    # "it is 0.858 to 0.878 times the fiber's width at every n", and the caption's markers that "overlap at
    # every n, at ratios from 0.858 to 0.878": a range that covers the twelve ratios.
    put_group("fixed_over_fiber_800_paths_covering_range",
              {"low": floor_to(min(allr), 3), "high": ceil_to(max(allr), 3),
               "low_extremum": min(allr), "high_extremum": max(allr)},
              ["on those paths it is $", "at ratios from $"])
    span = math.log10(LARGE_N[-1] / LARGE_N[0])
    falls = [-s * span for s, _ in drift.values()]
    put_group("fixed_over_fiber_fitted_fall", {"low": min(falls), "high": max(falls)}, "10^5$ is $")
    zmin = min(abs(s / e) for s, e in drift.values())
    put_group("fixed_over_fiber_slope_z_bound", {"value": floor_to(zmin, 1), "extremum": zmin}, "lies at least $")
    ft = [lsb(c, n)["former_time_n_max"]["width_over_fiber"]["ratio"] for c in THREE_LARGE for n in LARGE_N[1:]]
    put_group("capital_at_time_n_over_fiber", {"low": min(ft), "high": max(ft)}, "alone lies between $")
    put("capital_at_time_n_limit", math.sqrt(2.0 * math.log(2.0 / alpha)) / z_star(alpha), "/z_\\ast =")
    cs = [lsb(c, LARGE_N[-1])["anytime"]["width_over_fiber"]["ratio"] for c in THREE_LARGE]
    put_group("hedged_sequence_over_fiber_3e5", {"low": min(cs), "high": max(cs)}, "the sequence is $")
    fx = {c: [lsb(c, n)["hedged"]["width_over_fiber"]["ratio"] for n in LARGE_N] for c in LOW_VARIANCE_PAIR}
    put_group("fixed_over_fiber_low_variance_n1000", {c: fx[c][0] for c in LOW_VARIANCE_PAIR},
              "than the fiber, at $")
    put_group("fixed_over_fiber_low_variance_3e5", {c: fx[c][-1] for c in LOW_VARIANCE_PAIR}, "it falls to $")
    put_group("low_variance_nv0_n1000", {c: nv0("cmp", c, 1000) for c in LOW_VARIANCE_PAIR},
              "10^3$ those two columns have")
    sl = {(c, k): loglog_slope(LARGE_N, [lsb(c, n)[k]["width"]["mean"] for n in LARGE_N])
          for c in THREE_LARGE + LOW_VARIANCE_PAIR for k in ("hedged", "prpl", "mp")}
    hp = [sl[(c, k)] for c in THREE_LARGE for k in ("hedged", "prpl")]
    put_group("loglog_slopes_hedged_plugin", {"shallowest": max(hp), "steepest": min(hp)}, "widths lie between $")
    mps = [sl[(c, "mp")] for c in THREE_LARGE]
    put_group("loglog_slopes_maurer_pontil", {"shallowest": max(mps), "steepest": min(mps)}, "slope is steeper, $")
    lv = [sl[(c, k)] for c in LOW_VARIANCE_PAIR for k in ("hedged", "prpl", "mp")]
    put_group("loglog_slopes_low_variance", {"shallowest": max(lv), "steepest": min(lv)}, "slopes run from $")

    # The endpoint gap. Hoeffding's interval at the half-range has a closed-form gap to the fiber.
    hg = [abs(0.5 * math.sqrt(2.0 * math.log(2.0 / alpha)) - cfg("cmp", c, 100)["sd"] * z_star(alpha))
          / (cfg("cmp", c, 100)["sd"] * z_star(alpha)) for c in COLUMNS]
    put_group("hoeffding_gap_constant", {"low": min(hg), "high": max(hg)}, "constant runs from $")
    full = [a for a in ("0.001", "0.01", "0.05", "0.1", "0.2")]  # the levels run at every size

    def beta(c, a, k):
        ns = [n for (cc, n) in CMP if cc == c and a in m("cmp", c, n)["by_alpha"] and "gap" in ba(c, n, a)]
        return gap_decay(ns, [ba(c, n, a)["gap"][k]["median"] for n in ns])

    bm = [beta(c, a, "mp") for c in COLUMNS for a in full]
    put_group("gap_decay_maurer_pontil", {"low": min(bm), "high": max(bm)}, "n^{-\\beta}$ with $\\beta$ from $")
    bp = [beta(c, a, "prpl") for c in COLUMNS for a in full if float(a) <= 0.01]
    put_group("gap_decay_plugin_eb", {"low": min(bp), "high": max(bp)}, "0.01$, with $\\beta$ from $")

    def sr(c, a):
        return ba(c, 5000, a)["signed_ratio_median"]["hedged"]

    six = [c for c in COLUMNS if c not in LOW_VARIANCE_PAIR]
    s6 = [sr(c, a) for c in six for a in full if float(a) >= 0.01]
    put_group("hedged_median_over_fiber_n5000", {"low": min(s6), "high": max(s6)}, "median width is $")
    sp = [sr("ca_population", a) for a in full if float(a) <= 0.1]
    put_group("hedged_median_over_fiber_n5000_block_population", {"low": min(sp), "high": max(sp)},
              "on block population it is $")
    sa = [sr("ca_aveoccup", a) for a in full]
    put_group("hedged_median_over_fiber_n5000_average_occupancy", {"low": min(sa), "high": max(sa)},
              "on average occupancy it is $")
    put_group("low_variance_nv0_n5000", {c: nv0("cmp", c, 5000) for c in LOW_VARIANCE_PAIR},
              "level. those two columns have")

    # The coverage of the fiber.
    fc = [ba(c, n)["members"]["fiber"]["coverage"]["mean"] for c in COLUMNS for n in (25, 100, 300, 1000)]
    put_group("fiber_coverage_alpha_0_05", {"low": min(fc), "high": max(fc)}, "coverage lies between $")
    put("fiber_nominal_coverage", 1.0 - alpha, "it falls below $")

    def fcov(c, n, a):
        return ba(c, n, a)["members"]["fiber"]["coverage"]

    put("fiber_miss_average_occupancy_n200_alpha_0_001", miss_probability(fcov("ca_aveoccup", 200, "0.001")),
        "misses the mean with probability $")
    put("fiber_miss_average_occupancy_n200_alpha_0_01", miss_probability(fcov("ca_aveoccup", 200, "0.01")),
        "0.001$ and $")
    put("fiber_miss_average_occupancy_n50_alpha_0_001", miss_probability(fcov("ca_aveoccup", 50, "0.001")),
        "50$ it misses with probability $")
    put("fiber_coverage_average_occupancy_n1000_alpha_0_01", fcov("ca_aveoccup", 1000, "0.01")["mean"], "it covers $")
    lv50 = sorted(float(a) for a in m("cmp", COLUMNS[0], 50)["by_alpha"])
    put_group("fiber_levels_at_n50_n200", {"low": lv50[0], "high": lv50[-1]}, "every level from $")
    put("fiber_exact_miss_block_population_n50", ex[("ca_population", 50, 0.001)], "miss probability of section")
    put("fiber_coverage_block_population_n50_alpha_0_001", fcov("ca_population", 50, "0.001")["mean"],
        "monte carlo coverage of $")
    put("sample_sd_fiber_coverage_average_occupancy_n1000",
        ba("ca_aveoccup", 1000)["members"]["fiber_plugin"]["coverage"]["mean"], "coverage there falls to $")
    # A binary sample of size 20 with no zero: probability m0^20, the column being 0/1 with mean m0.
    put("binary_no_zero_probability_n20", cfg("cmp", BINARY, 20)["m0"] ** 20, "drawn with probability $")
    hw = [PCT * (ba(c, 50, "0.01")["width_over_fiber"]["hedged"]["ratio"] - 1.0)
          for c in ("ca_houseage", "diabetes_target")]
    put_group("hedged_wider_n50_alpha_0_01_pct", {"dwelling_age": hw[0], "diabetes_target": hw[1]}, "wider there, by $")
