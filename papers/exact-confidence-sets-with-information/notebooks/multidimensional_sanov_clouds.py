"""The calibrated ellipsoid and the mixture over the mixing vector on real multivariate clouds: the
per-cloud table and every number the section prints.

`clouds_tabular(ell)` returns the tabular of the per-cloud table. `record_numbers(put, put_group, ell, ph,
mech)` computes each printed number from the stored per-cell rows (and two values of a separate
check on the full clouds, `mech`) and hands it to the notebook's `put` / `put_group` with the words
printed just before it. It reads nothing from disk.

Notation of the rows: `ell[(cloud, d, n)]` is one cloud configuration; `ph[(pair, n)]` one pair
configuration. A coverage is one minus the stored share of replicates that missed.
"""

from __future__ import annotations

import math
import statistics

from multidimensional_sanov_common import PCT, ceil_to, misses_share, tex_int

FULL = {"california": 8, "diabetes": 10, "wine": 13, "breast_cancer": 30, "digits": 61, "olivetti": 64,
        "mnist": 653}
ROW_LABEL = {"california": "California housing", "diabetes": "Diabetes", "wine": "Wine",
             "breast_cancer": "Breast cancer", "digits": "Digits", "olivetti": "Olivetti faces", "mnist": "MNIST"}
ALPHAS = ("0.1", "0.05", "0.01")
GRIDS = (4, 16, 64, 256)
# Settings of the run's design, printed as decimals (not stored in the rows):
READING_Z = 3.29  # the coverage readings' tolerance in standard errors (two-sided 99.9 percent)
DELTA_FLAG = 0.05  # excess dispersion at or above which a configuration is flagged
INFORMATIVE_SE = 0.1  # a single-factor check counts where its exact standard error is at most this
WILSON_LEVEL = 0.95  # the level of the Wilson intervals drawn in the calibration figure


def split_rows(rows: list[dict]) -> tuple[dict, dict]:
    ell, ph = {}, {}
    for r in rows:
        c = r["config"]
        if c["kind"] == "ellipsoid":
            ell[(c["cloud"], c["d"], c["n"])] = r
        else:
            ph[(c["pair"], c["n"])] = r
    return ell, ph


def _n_for(cloud: str) -> int:
    return 100 if cloud == "mnist" else 200


def coverage(r: dict, a: str, construction: str, arm: str = "real_wr") -> float:
    return 1 - misses_share(r["measurements"]["arms"][arm]["oracle"][a][construction])


def hotelling_coverage(r: dict, key: str = "ell_hotelling", a: str = "0.05") -> float:
    return 1 - misses_share(r["measurements"]["arms"]["real_wr"]["plugin"]["coverage"][a][key])


def _fmt_delta(x: float) -> str:
    return f"{x:.2f}" if x >= 1 else f"{x:.3f}"


def _fmt_gap(x: float) -> str:
    return f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"


def _fmt_logv(x: float) -> str:
    return f"{x:.0f}" if abs(x) >= 100 else (f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}")


def clouds_tabular(ell: dict) -> str:
    """Each cloud at its full dimension and alpha = 0.05, with the exact covariance of the cloud."""
    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Cloud & $N$ & $d$ & $n$ & $\delta$ & ellipsoid & \v{S}id\'ak box & gap (nats) & "
        r"$\log(V/V_{\mathrm{Bonf}})$ \\",
        r"\midrule",
    ]
    for c in ("california", "diabetes", "wine", "breast_cancer", "digits", "olivetti", "mnist"):
        n = _n_for(c)
        r = ell[(c, FULL[c], n)]
        m = r["measurements"]
        sub = m["substrate"]
        dag = sub["by_alpha"]["0.05"]["pi_B"] >= 0.05 / 10  # a single row can move M past the threshold
        delta = _fmt_delta(sub["delta"]) + (r"^\dagger" if dag else "")
        gap = m["arms"]["real_wr"]["calibration_gap_nats"]["0.05"]
        logv = m["volumes"]["0.05"]["log_ratio_ell_over_bonf"]
        cells = [ROW_LABEL[c], f"${tex_int(r['config']['N'])}$", f"${FULL[c]}$", f"${n}$", f"${delta}$",
                 f"${coverage(r, '0.05', 'ell_chi2'):.3f}$", f"${coverage(r, '0.05', 'box_sidak'):.3f}$",
                 f"${_fmt_gap(gap)}$", f"${_fmt_logv(logv)}$"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def record_numbers(put, put_group, ell: dict, ph: dict, mech: dict) -> None:
    def bound_up(key, x, d, at):
        """An upper bound at d decimals: the stored maximum rounded up, with the maximum beside it."""
        put_group(key, {"value": ceil_to(x, d), "extremum": x}, at)

    # ---- levels and settings printed as decimals
    alphas = sorted({float(a) for r in ell.values() for a in r["config"]["alphas"]}, reverse=True)
    put_group("levels", {f"alpha_{i}": a for i, a in enumerate(alphas)},
              ["\\alpha = ", "\\alpha \\in \\{"])
    put_group("reading_tolerance_se", {"value": READING_Z},
              ["threshold covers within $", "every departure beyond $", "coverage falls more than $",
               "exceeds nominal beyond $"])
    put_group("dispersion_flag", {"value": DELTA_FLAG}, ["lies where $\\delta \\ge ", "wherever $\\delta < "])
    put_group("wilson_interval_level", {"value": WILSON_LEVEL}, ["with wilson $"])
    scales = sorted({float(s) for r in ph.values() for s in r["config"]["scales"]})
    put_group("pair_scales", {f"sigma_{i}": s for i, s in enumerate(scales)}, ["\\sigma \\in \\{"])
    reps = {r["config"]["ph_reps"] for r in ph.values()}
    assert len(reps) == 1
    put_group("pair_replicates", {"value": float(reps.pop())}, ["on shared draws, with $"])

    # ---- substrate and instruments
    nN = max(r["measurements"]["arms"]["real_wr"]["n_over_N"] for r in ell.values())
    put("with_replacement_n_over_N_max", nN, "with replacement $n/n$ reaches $")
    wor = [r["measurements"]["arms"]["real_wor"]["n_over_N"] for r in ell.values()
           if "real_wor" in r["measurements"]["arms"] and r["measurements"]["arms"]["real_wor"].get("n_over_N")]
    put_group("without_replacement_n_over_N_range", {"low": min(wor), "high": max(wor)}, ["at $n/n$ from $"])
    put("gaussian_arm_exception_mean_M_z",
        ell[("digits", 10, 100)]["measurements"]["arms"]["gauss_matched"]["M"]["z_mean_vs_exact"],
        "the mean of $m$ over the draws of that arm lies $")
    zM = max(abs(r["measurements"]["arms"]["real_wr"]["M"]["z_mean_vs_exact"]) for r in ell.values())
    bound_up("with_replacement_mean_M_z_bound", zM, 1, "the mean of $m$ lies within $")

    # ---- volume
    v10 = {c: ell[(c, 10, 200)]["measurements"]["volumes"]["0.05"]
           for c in ("diabetes", "wine", "breast_cancer", "digits", "olivetti")}
    indep = {v["indep_gauss_log_ratio_ell_over_bonf"] for v in v10.values()}
    assert len(indep) == 1
    put("independent_volume_ratio_d10", math.exp(indep.pop()), "volume ratio to the bonferroni box is $")
    ratios = {c: math.exp(v["log_ratio_ell_over_bonf"]) for c, v in v10.items()}
    assert max(ratios, key=ratios.get) == "digits" and min(ratios, key=ratios.get) == "breast_cancer"
    put_group("cloud_volume_ratio_d10_range", {"high_digits": ratios["digits"],
                                                "low_breast_cancer": ratios["breast_cancer"]},
              ["it runs from $", "on digits to $"])

    # ---- coverage of the calibrated ellipsoid
    three = ("digits", "breast_cancer", "california")
    short3 = [((1 - float(a)) - coverage(r, a, "ell_chi2"), c, d, n, a)
              for (c, d, n), r in ell.items() if c in three and n >= 200 for a in ALPHAS]
    worst = max(short3)
    assert worst[1:] == ("california", 8, 1000, "0.05"), worst
    bound_up("three_clouds_shortfall_bound", worst[0], 3, "n \\ge 200$, by up to $")
    put("largest_shortfall_california_d8_n1000", worst[0], "the largest shortfall among them is $")
    mn = {(d, a): (1 - float(a)) - coverage(ell[("mnist", d, 100)], a, "ell_chi2")
          for d in (100, 200, 500, 653) for a in ALPHAS}
    bound_up("mnist_shortfall_bound", max(mn.values()), 2, "on mnist at $n = 100$ it under-covers by up to $")
    put_group("mnist_shortfall_d653", {"alpha_0.1": mn[(653, "0.1")], "alpha_0.05": mn[(653, "0.05")]},
              ["reaching $"])
    ex = ell[("digits", 5, 1000)]
    put("exception_coverage", coverage(ex, "0.01", "ell_chi2"), "with coverage $")
    put("exception_delta", ex["measurements"]["substrate"]["delta"], "and $\\delta = ")
    errs = []
    for r in ell.values():
        for a in ALPHAS:
            ba = r["measurements"]["substrate"]["by_alpha"][a]
            if ba["pi_B"] < float(a) / 10:  # no single row can move M past the threshold
                errs.append(abs(misses_share(r["measurements"]["arms"]["real_wr"]["oracle"][a]["ell_chi2"])
                                - ba["satterthwaite_q"]))
    put("two_moment_median_error", statistics.median(errs), "its median error is $")
    put("two_moment_largest_error", max(errs), ["and its largest $", "is predicted to within $"])
    ca = [coverage(ell[("california", d, n)], "0.1", "ell_chi2") for d in (2, 3, 5, 8) for n in (50, 100)
          if ell[("california", d, n)]["measurements"]["arms"]["real_wr"]["oracle"]["0.1"]["ell_chi2"][
              "z_vs_nominal"] < -READING_Z]
    assert len(ca) == 4
    put_group("california_small_n_overcoverage", {"low": min(ca), "high": max(ca)}, ["in four configurations, at $"])
    put("california_mean_M_without_far_rows_n50",
        mech["california_d8_mean_of_M_in_samples_without_a_far_row"]["by_n"]["50"], "the mean of $m$ is $")
    gaps = {c: ell[(c, FULL[c], _n_for(c))]["measurements"]["arms"]["real_wr"]["calibration_gap_nats"]["0.05"]
            for c in FULL}
    bound_up("calibration_gap_six_clouds_bound", max(v for c, v in gaps.items() if c != "mnist"), 1,
             "the gap is at most $")
    put("calibration_gap_mnist", gaps["mnist"], "on mnist at $n = 100$ it is $")
    put("sidak_coverage_mnist_d653", coverage(ell[("mnist", 653, 100)], "0.05", "box_sidak"),
        "at $d = 653$ it covers $")

    # ---- balls at a dimension-free radius
    dev = []
    for r in ell.values():
        if r["config"]["n"] < 200:
            continue
        m = r["measurements"]
        for a in ALPHAS:
            ba = m["substrate"]["by_alpha"][a]
            if abs(m["substrate"]["delta"]) >= DELTA_FLAG or ba["pi_B"] >= float(a) / 10:
                continue
            for rad in ("ball_zstar", "ball_1side"):
                dev.append(abs(coverage(r, a, rad) - m["gauss_closed_forms"][a]["oracle"][rad]))
    bound_up("ball_gaussian_deviation_bound", max(dev), 3, "each ball covers within $")
    d3 = [coverage(r, "0.05", "ball_1side") for (c, d, n), r in ell.items() if d == 3]
    put_group("constant_radius_ball_d3_range", {"low": min(d3), "high": max(d3)}, ["(1/\\alpha)}$ covers $"])
    m8 = ell[("california", 8, 200)]
    gz = m8["measurements"]["gauss_closed_forms"]["0.05"]["oracle"]
    put_group("california_d8_ball_excess", {
        "zstar": coverage(m8, "0.05", "ball_zstar") - gz["ball_zstar"],
        "constant_radius": coverage(m8, "0.05", "ball_1side") - gz["ball_1side"]}, ["their gaussian values, by $"])

    # ---- the sample covariance (Hotelling's threshold, full dimension, n = 1000, alpha = 0.05)
    hot = {c: hotelling_coverage(ell[(c, FULL[c], 1000)]) for c in FULL if (c, FULL[c], 1000) in ell}
    bound_up("hotelling_diabetes_wine_deviation_bound", max(abs(hot[c] - 0.95) for c in ("diabetes", "wine")), 3,
             "$\\alpha = 0.05$ covers within $")
    put("hotelling_olivetti", hot["olivetti"], "nominal on diabetes and wine. it covers $")
    put("hotelling_breast_cancer", hot["breast_cancer"], "on the olivetti faces and $")
    put("hotelling_california", hot["california"], "on california housing it covers $")
    put("hotelling_digits_defined", hot["digits"], "where it is defined the ellipsoid covers $")
    put("hotelling_digits_undefined_as_miss",
        hotelling_coverage(ell[("digits", 61, 1000)], "ell_hotelling_undefined_as_miss"),
        "counted as misses it covers $")

    # ---- the mixture over the mixing vector
    def cells(arms=None):
        for r in ph.values():
            for arm, ar in r["measurements"]["arms"].items():
                if arms is not None and arm not in arms:
                    continue
                for s, bs in ar["by_scale"].items():
                    for N, bn in bs["N"].items():
                        yield r, arm, s, int(N), bn

    mixq = max(misses_share(bn["alpha"]["0.05"]["mix"]) for _r, _a, _s, _N, bn in cells())
    bound_up("mixture_miss_share_bound", mixq, 4, "every configuration and arm, at most $")
    allq = max(misses_share(bn["alpha"]["0.05"][al]) for _r, _a, _s, _N, bn in cells()
               for al in ("oracle", "plugin", "argmax"))
    bound_up("allocation_miss_share_bound_pct", PCT * allq, 1, "misses in fewer than $")
    pooled: dict = {}
    for r, arm, _s, N, bn in cells():
        grp = "control" if r["config"]["is_control"] else "real"
        p = pooled.setdefault((grp, arm, N), {"mix": 0, "oracle": 0, "plugin": 0, "argmax": 0})
        for k in p:
            p[k] += bn["alpha"]["0.05"][k]["misses"]

    def ratio(grp, arm, al, N):
        p = pooled[(grp, arm, N)]
        return p[al] / p["mix"]

    pl = [ratio("real", "real_wr", "plugin", N) for N in GRIDS]
    orc = [ratio("real", "real_wr", "oracle", N) for N in GRIDS]
    am = [ratio("real", "real_wr", "argmax", N) for N in GRIDS]
    pw = [ratio("real", "real_wor", "plugin", N) for N in GRIDS]
    put_group("pooled_plugin_ratio_with_replacement", {"low": min(pl), "high": max(pl)},
              ["the plug-in allocation misses $"])
    put_group("pooled_oracle_ratio_with_replacement", {"low": min(orc), "high": max(orc)},
              ["the oracle allocation misses $"])
    put("pooled_plugin_ratio_without_replacement_max", max(pw), "the plug-in ratio reaches $")
    put_group("pooled_argmax_ratio_with_replacement", {"low": min(am), "high": max(am)},
              ["the anticipating allocation misses $"])
    put("control_argmax_ratio_N4", ratio("control", "gauss_indep", "argmax", 4), "at $n = 4$ it misses $")
    bound_up("pooled_plugin_ratio_bound_caption", max(pl + pw), 2, "sample variances misses at most $")
    per = [bn["alpha"][a][al]["misses"] / bn["alpha"][a]["mix"]["misses"]
           for _r, _arm, _s, _N, bn in cells() for a in ALPHAS if bn["alpha"][a]["mix"]["misses"] >= 10
           for al in ("oracle", "plugin")]
    bound_up("per_configuration_ratio_bound", max(per), 1, "both ratios stay below $n$, at most $")
    sv = mech["average_occupancy_sample_variance_median"]["by_n"]
    bound_up("average_occupancy_sample_variance_median_bound", max(sv.values()), 2,
             "average occupancy lies below $")
    mm = max(bn["mean_mix"] for _r, _a, _s, _N, bn in cells())
    bound_up("mixture_mean_bound", mm, 2, "lies below one in every configuration, at most $")
    gp = [v["closed_form_robbins"] - v["mc_mean"] for (p_, _n), r in ph.items() if r["config"]["is_control"]
          for v in r["measurements"]["mean_mixture_vs_closed_form"].values()]
    put_group("control_mean_below_closed_form", {"low": min(gp), "high": max(gp)},
              ["the monte carlo mean falls $"])
    # the single exact-CGF factor: tilts u = +-2h and +-4h, h = 0.25/sqrt(n)
    tilt = []
    for (_p, n), r in ph.items():
        for ent in r["measurements"]["single_tilt"].values():
            for key, e in ent.items():
                if key.endswith("+2h"):
                    tilt.append(abs(e["u"]) * math.sqrt(n))
    assert max(tilt) - min(tilt) < 1e-9
    put_group("single_factor_tilt_half", {"value": tilt[0]}, ["at the tilts $u = \\pm "])
    zt = [abs(e["z"]) for r in ph.values() for arm, ent in r["measurements"]["single_tilt"].items()
          if arm != "real_wor" for e in ent.values() if e["informative"]]
    bound_up("single_factor_z_bound", max(zt), 1, "its monte carlo mean lies within $")
    put_group("single_factor_informative_se", {"value": INFORMATIVE_SE}, ["that standard error is at most $"])
    zw = [e["z"] for r in ph.values() for arm, ent in r["measurements"]["single_tilt"].items()
          if arm == "real_wor" for e in ent.values() if e["informative"]]
    bound_up("single_factor_without_replacement_z_bound", max(zw), 1, "it exceeds one by at most $")
