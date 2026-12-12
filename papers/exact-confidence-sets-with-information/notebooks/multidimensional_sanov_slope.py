"""The sharp Sanov normalizer at budget saturation on real discrete laws: the two tables and every number
the section prints.

`radius_gap_tabular(rows)` and `value_count_tabular(rows)` return the tabulars of the section's two
tables. `record_numbers(put, put_group, rows)` computes each printed number from the stored
per-cell rows (and closed forms of the chi-square predictor) and hands it to the notebook's `put` /
`put_group` with the words printed just before it. It reads nothing from disk.

Rows: `arm` is "real" (13 laws x 4 sample sizes), "uniform" (the uniform law at the real alphabet sizes) or
"control" (uniform laws at K = 3, 4, whose type distribution is enumerated exactly).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from multidimensional_sanov_common import PCT, ceil_to

ALPHAS = ("0.2", "0.1", "0.05", "0.01")
HS = ("0.03125", "0.0625", "0.125", "0.25")
H = "0.0625"  # the primary half-width, 1/16
NS = (50, 200, 1000, 5000)
# Settings of the run's design, printed as decimals (not stored in the rows):
RELERR_BAR = 0.20  # the bar on the slope's relative error
GAP_BAR = 0.05  # the bar on the radius gap's departure from its large-n value
VALUE_BAR = 0.05  # the bar on the value at the saturating radius
WELL_POPULATED = 5.0  # every category expected at least this many times


def by_arm(rows: list[dict]) -> tuple[list, list, list]:
    real = [r for r in rows if r["config"]["arm"] == "real"]
    unif = [r for r in rows if r["config"]["arm"] == "uniform"]
    ctrl = [r for r in rows if r["config"]["arm"] == "control"]
    return real, unif, ctrl


def lvl(r: dict, a: str) -> dict:
    return r["measurements"]["by_alpha"][a]


def rel(r: dict, a: str, h: str = H):
    return lvl(r, a)["by_h"][h]["relerr"]


def cf_slope(K: int, a: float) -> float:
    """The predictor's slope at s = 1: 2L f(2L)/F(2L), chi-square with K - 1 degrees of freedom."""
    L = math.log(1 / a)
    return L * 2 * stats.chi2.pdf(2 * L, K - 1) / stats.chi2.cdf(2 * L, K - 1)


def cf_log_value(K: int, n: int, a: float) -> float:
    """The closed-form value log F(2L) + E[chi2 | chi2 <= 2L]/(2n), chi-square with K - 1 degrees of freedom."""
    L = math.log(1 / a)
    F = stats.chi2.cdf(2 * L, K - 1)
    return math.log(F) + (K - 1) * stats.chi2.cdf(2 * L, K + 1) / F / (2 * n)


def omitted_slope_share(K: int, n: int, a: float) -> float:
    """|d/ds E[chi2 | chi2 <= 2Ls]/(2n)| at s = 1, over the predictor's slope 2L f(2L)/F(2L)."""
    L = math.log(1 / a)
    k, c = K - 1, 2 * L
    Fk, Fk2 = stats.chi2.cdf(c, k), stats.chi2.cdf(c, k + 2)
    fk, fk2 = stats.chi2.pdf(c, k), stats.chi2.pdf(c, k + 2)
    d_term = (2 * L / (2 * n)) * k * (fk2 * Fk - Fk2 * fk) / Fk**2
    return abs(d_term) / (2 * L * fk / Fk)


def departures(real: list, unif: list) -> tuple[dict, dict]:
    """At n = 5000: the relative gap (n r_alpha - L)/L minus its large-n value, by (label, alpha)."""
    dep = {(r["config"]["label"], a): lvl(r, a)["radius"]["gap_minus_large_n"]
           for r in real if r["config"]["n"] == 5000 for a in ALPHAS}
    udep = {(u["config"]["label"], a): lvl(u, a)["radius"]["gap_minus_large_n"]
            for u in unif if u["config"]["n"] == 5000 for a in ALPHAS}
    return dep, udep


def radius_gap_tabular(rows: list[dict]) -> str:
    real, unif, _ = by_arm(rows)
    dep, udep = departures(real, unif)
    npm = {r["config"]["label"]: r["config"]["n_p_min"] for r in real if r["config"]["n"] == 5000}
    digits = sorted(lab for lab in npm if lab.startswith("digits"))
    unif_labels = sorted({lab for lab, _a in udep})
    nk = [5000 / u["config"]["K"] for u in unif if u["config"]["n"] == 5000]

    def rng(vals):
        return f"${min(vals):.3f}$ to ${max(vals):.3f}$"

    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"law & $\alpha = 0.2$ & $\alpha = 0.1$ & $\alpha = 0.05$ & $\alpha = 0.01$ & $n\,p_{\min}$ \\",
             r"\midrule"]
    dn = [npm[lab] for lab in digits]
    lines.append(" & ".join([r"digit classes ($K = 17$)"] + [rng([dep[(lab, a)] for lab in digits]) for a in ALPHAS]
                            + [f"${min(dn):.0f}$ to ${max(dn):.0f}$"]) + r" \\")
    for lab, name in (("adult_education", r"education ($K = 16$)"), ("adult_occupation", r"occupation ($K = 14$)"),
                      ("adult_workclass", r"workclass ($K = 8$)")):
        lines.append(" & ".join([name] + [f"${dep[(lab, a)]:.3f}$" for a in ALPHAS] + [f"${npm[lab]:.1f}$"]) + r" \\")
    lines.append(" & ".join([r"uniform laws"] + [rng([udep[(lab, a)] for lab in unif_labels]) for a in ALPHAS]
                            + [f"${min(nk):.0f}$ to ${max(nk):.0f}$"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def value_misses(rs: list) -> dict:
    """|log Z_cl at s = 1 minus the closed-form value|, by (label, n, alpha)."""
    return {(r["config"]["label"], r["config"]["n"], a):
            abs(lvl(r, a)["log_Zcl_at_s1"] - cf_log_value(r["config"]["K"], r["config"]["n"], float(a)))
            for r in rs for a in ALPHAS}


def value_count_tabular(rows: list[dict]) -> str:
    real, unif, _ = by_arm(rows)
    dv, uv = value_misses(real), value_misses(unif)

    def cell(d, n, pred):
        ks = [k for k in d if k[1] == n and pred(k[0])]
        return f"${sum(d[k] <= VALUE_BAR for k in ks)}$ (${len(ks)}$)"

    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"law & $n = 50$ & $n = 200$ & $n = 1000$ & $n = 5000$ \\", r"\midrule"]
    lines.append(" & ".join(["digit classes"] + [cell(dv, n, lambda lab: lab.startswith("digits")) for n in NS])
                 + r" \\")
    lines.append(" & ".join(["education, occupation, workclass"]
                            + [cell(dv, n, lambda lab: lab.startswith("adult")) for n in NS]) + r" \\")
    lines.append(" & ".join(["uniform law"] + [cell(uv, n, lambda lab: True) for n in NS]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def record_numbers(put, put_group, rows: list[dict]) -> None:
    real, unif, ctrl = by_arm(rows)

    def bound_up(key, x, d, at):
        """An upper bound at d decimals: the stored maximum rounded up, with the maximum beside it."""
        put_group(key, {"value": ceil_to(x, d), "extremum": x}, at)

    # ---- levels and settings
    alphas = sorted({float(a) for a in ALPHAS}, reverse=True)
    put_group("levels", {f"alpha_{i}": a for i, a in enumerate(alphas)}, ["\\alpha = ", "\\alpha \\in \\{"])
    put_group("relative_error_bar", {"value": RELERR_BAR},
              ["of the $206$ have a measured error within $", "$\\alpha$ lies within $", "the dashed line is $"])
    put_group("value_bar", {"value": VALUE_BAR},
              ["at the saturating radius is within $", "$s = 1$ in $89$", "it lies within $",
               "on the digit classes it is within $", "on the uniform law it is within $",
               "the closed-form value lies within $", "the predictor is within $"])
    put_group("gap_bar", {"value": GAP_BAR}, ["exceeds its large-$n$ value by $"])
    put_group("coverage_quantile_level", {"value": 1 - 0.05}, ["reproduced by their $"])

    # ---- substrate
    npmin = [r["config"]["n_p_min"] for r in real]
    put("rarest_expected_count_smallest", min(npmin), "of a law's rarest category runs from $")
    share = max(omitted_slope_share(r["config"]["K"], r["config"]["n"], float(a)) for r in real for a in ALPHAS)
    put_group("omitted_order_1_over_n_share_bound_pct", {"value": ceil_to(PCT * share, 1), "extremum": PCT * share},
              ["of order $1/n$ is at most $"])

    # ---- the slope at the saturating radius
    res = [(r, a) for r in real for a in ALPHAS if lvl(r, a)["by_h"][H]["resolved"]]
    e = np.array([rel(r, a) for r, a in res])
    se = math.sqrt(sum(lvl(r, a)["by_h"][H]["relerr_se"] ** 2 for r, a in res)) / len(res)
    put_group("mean_relative_error", {"value": float(e.mean())},
              ["to a mean relative error of $", "configurations the mean relative error is $"])
    put("mean_relative_error_jackknife_se", se, "with jackknife standard error $")
    put("mean_relative_error_alpha_005", float(np.mean([rel(r, a) for r, a in res if a == "0.05"])), "alone it is $")
    byn = {n: float(np.mean([rel(r, a) for r, a in res if r["config"]["n"] == n])) for n in NS}
    put_group("mean_relative_error_by_n", {"n50": byn[50], "n5000": byn[5000]},
              ["the error falls with the sample size, from $", "it falls at every step in $n$, from $"])
    w5 = [rel(r, a) for r, a in res if r["config"]["n_p_min"] >= WELL_POPULATED]
    bound_up("well_populated_relative_error_bound", max(w5), 3,
             ["five times, the measured error is at most $", "five times, the measured error lies within $"])
    miss = [(r, a) for r, a in res if rel(r, a) > RELERR_BAR]
    cut = max(r["config"]["n_p_min"] for r, _a in miss)
    put_group("misses_rarest_expected_count_bound", {"value": ceil_to(cut, 1), "extremum": cut},
              ["has a category expected fewer than $", "above an expected count of $",
               "category is expected more than $"])
    above = [rel(r, a) for r, a in res if r["config"]["n_p_min"] >= ceil_to(cut, 1)]
    bound_up("relative_error_above_cut_bound", max(above), 3, ["at the saturating radius is at most $"])
    u17 = next(u for u in unif if u["config"]["K"] == 17 and u["config"]["n"] == 50)
    sl = [lvl(u17, "0.2")["by_h"][h]["slope_logZcl"] for h in HS]
    put_group("uniform_k17_n50_slope_range", {"low": min(sl), "high": max(sl)}, ["the measured slope ranges from $"])
    put("uniform_k17_n50_predicted_slope", cf_slope(17, 0.2), "against a predicted $")
    hm = {}
    for h in ("0.03125", "0.125", "0.25"):
        v = [rel(r, a, h) for r in real for a in ALPHAS if lvl(r, a)["by_h"][h]["resolved"]]
        hm[h] = float(np.mean(v))
    put_group("mean_relative_error_other_half_widths", {"h1_32": hm["0.03125"], "h1_8": hm["0.125"]},
              ["changes little, at $"])
    put("mean_relative_error_half_width_1_4", hm["0.25"], "at $1/4$ it is $")
    lf = [abs(lvl(r, a)["by_h"][H]["slope_logF"] - cf_slope(r["config"]["K"], float(a))) / cf_slope(r["config"]["K"], float(a))
          for r, a in res]
    put("log_probability_slope_mean_relative_error", float(np.mean(lf)), "alone has a mean relative error of $")
    rule = [lvl(r, a)["grid_secant_rule"] for r in real for a in ALPHAS]
    put("grid_secant_mean_relative_error", float(np.mean([x["h3_slope_relerr"] for x in rule])),
        "$2r_\\alpha$ has a mean relative error of $")
    up = [x["secant_s"][1] for x in rule if x["one_sided"]]
    put_group("one_sided_secant_end_range", {"low": min(up), "high": max(up)}, ["to a point between $s = "])

    # ---- the radius gap
    fac = [lvl(r, "0.05")["radius"]["r_alpha_cum"] / math.log(20) for r in real]
    put_group("radius_ratio_alpha_005_range", {"low": min(fac), "high": max(fac)},
              ["by a factor of $", "\\log(1/\\alpha)$ runs from $"])
    dep, udep = departures(real, unif)
    eleven = [abs(v) for (lab, _a), v in dep.items() if lab.startswith("digits") or lab == "adult_education"]
    bound_up("eleven_laws_departure_bound", max(eleven), 3,
             ["between the two radii lies within $", "the two agree within $", "the measured gap lies within $"])
    occ = max(dep[("adult_occupation", a)] for a in ALPHAS)
    wcl = max(dep[("adult_workclass", a)] for a in ALPHAS)
    # The text prints these three maxima themselves at nearest rounding ("the largest departure being",
    # "most at alpha = 0.2, by"): each record's `extremum`, with its upper bound beside it.
    assert max(ALPHAS, key=lambda a: dep[("adult_occupation", a)]) == "0.2"
    assert max(ALPHAS, key=lambda a: dep[("adult_workclass", a)]) == "0.2"
    bound_up("two_laws_departure_bound", max(occ, wcl), 3, ["the largest departure being $"])
    bound_up("occupation_departure_bound", occ, 3, ["most at $\\alpha = 0.2$, by $"])
    bound_up("workclass_departure_bound", wcl, 3, ["by $0.057$ and $"])
    npm5 = {r["config"]["label"]: r["config"]["n_p_min"] for r in real if r["config"]["n"] == 5000}
    put_group("rarest_expected_count_occupation_workclass",
              {"occupation": npm5["adult_occupation"], "workclass": npm5["adult_workclass"]},
              ["the rarest categories are expected $"])
    band = []
    for r in real + unif:
        if r["config"]["n"] != 5000:
            continue
        for a in ALPHAS:
            rd = lvl(r, a)["radius"]
            L = math.log(1 / float(a))
            band += [abs(b - rd["r_alpha_cum"]) / L for b in rd["r_alpha_band_cum"]]
    bound_up("order_statistic_band_effect_bound", max(band), 4, ["in the table by at most $"])
    bound_up("departure_alpha_005_bound", max(v for (lab, a), v in dep.items() if a == "0.05"), 3,
             ["the measured excess is at most $"])
    bound_up("uniform_departure_bound", max(abs(v) for v in udep.values()), 3,
             ["alphabet sizes lies within $"])

    # ---- the value at the saturating radius
    dv = value_misses(real)
    big = max(dv, key=dv.get)
    assert big == ("adult_education", 50, "0.2"), big
    put("largest_value_miss", dv[big], "the largest miss is $")
    eb = lvl(next(r for r in real if r["config"]["label"] == "adult_education" and r["config"]["n"] == 50), "0.2")
    put("education_n50_ball_probability", eb["F_at_s1"], "probability at $s = 1$ is $")
    put("education_n50_chi_square_value", eb["chi2_F_at_s1"], "below its chi-square value of $")

    # ---- instrument
    zs = [r["measurements"]["max_abs_z_point"] for r in ctrl]
    zsl = [abs(s["z"] or 0) for r in ctrl for b in r["measurements"]["by_alpha"].values() for s in b["symmetric"].values()]
    zr = [abs(b["d_rule_z"] or 0) for r in ctrl for b in r["measurements"]["by_alpha"].values()]
    bound_up("enumeration_agreement_z_bound", max(max(zs), max(zsl), max(zr)), 1,
             ["normalizers and slopes lie within $"])
    u5 = [rel(u, "0.05") for u in unif if u["config"]["n"] == 5000]
    bound_up("uniform_n5000_slope_relative_error_bound", max(u5), 4,
             ["relative error of the slope is at most $"])
    ex = {h: [] for h in HS}
    for r in ctrl:
        K = r["config"]["K"]
        for a, b in r["measurements"]["by_alpha"].items():
            c = cf_slope(K, float(a))
            for h in HS:
                ex[h].append(abs(b["symmetric"][h]["slope_exact"] - c) / c)
    means = [float(np.mean(v)) for v in ex.values()]
    put_group("enumerated_mean_relative_error_range", {"low": min(means), "high": max(means)},
              ["its mean relative error runs from $"])
    gs = [abs(b["d_rule_slope_exact"] - cf_slope(r["config"]["K"], float(a))) / cf_slope(r["config"]["K"], float(a))
          for r in ctrl for a, b in r["measurements"]["by_alpha"].items()]
    put("enumerated_grid_secant_mean_relative_error", float(np.mean(gs)), "on the grid has a mean relative error of $")
