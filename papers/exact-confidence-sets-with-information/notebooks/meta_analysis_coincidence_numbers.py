"""Summaries, tables and printed numbers for the meta-analysis and between-domain sections.

The notebook `meta_analysis_coincidence.py` loads the stored results and calls the functions here.
Each function reads its arguments only: nothing here opens a file, draws a figure or writes output.

Each recorded number is one of: a measurement (an aggregate over the stored rows); a setting (a
level read from the stored configuration, or a fixed setting of the analysis named in a comment);
a closed form computed here. Where the text states a bound or a range that covers a set of values
("lies between", "at most"), the recorded value is the measured extremum rounded toward the bound
at the printed precision (`floor_to`, `ceil_to`), with the extremum itself recorded beside it. A
range that reports a set's extremes is recorded as the extremes, unrounded.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import stats

# ── shared helpers ───────────────────────────────────────────────────────────


def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the low end of a range the text says covers a set."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: an upper bound ('at most'), or the high end of a covering range."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def z_star(alpha: float) -> float:
    """The symmetric fiber's radius, arccosh(alpha^-2) / sqrt(2 log(1/alpha)) (2.7309 at alpha 0.05)."""
    return float(np.arccosh(1.0 / alpha**2) / np.sqrt(2.0 * np.log(1.0 / alpha)))


def z_half(alpha: float) -> float:
    """The two-sided normal quantile z_{alpha/2}."""
    return float(stats.norm.ppf(1.0 - alpha / 2.0))


def correlation(x, y) -> dict:
    """Pearson and Spearman correlations of two equal-length lists."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return {"pearson": float(np.corrcoef(x, y)[0, 1]), "spearman": float(stats.spearmanr(x, y).statistic)}


# ── the eight canonical meta-analyses ────────────────────────────────────────

METHOD_KEYS = ("ivw", "dl", "reml", "bonferroni", "hmp", "evalue_am")
CONSERVATIVE = ("bonferroni", "hmp", "evalue_am")
RANDOM_EFFECTS = ("dl", "reml")
# The stratification by empirical I^2 (a setting of the analysis): low I^2 <= 0.25,
# moderate 0.25 < I^2 <= 0.50, high I^2 > 0.50.
TIER_EDGES = (0.25, 0.50)
# Display names in the catalog table, padded as the table prints them.
CATALOG_NAMES = {
    "LIDOCAINE_Hine1989": "Lidocaine",
    "ETS_Hackshaw1998": "Passive smoking",
    "H2ANTAGONISTS_Collins1985": "$H_2$ antagonists",
    "ANTICOAGULANTS_Anand1999": "Anticoagulants",
    "MAGNESIUM_Egger2001": "Magnesium",
    "DIURETICS_Collins1985": "Diuretics",
    "BCG_Colditz1994": "BCG",
    "STROKE_Normand1999": "Stroke units",
}
RATIO_NAMES = (
    ("ivw", "IVW (fixed-effect)"),
    ("dl", "DerSimonian--Laird (DL)"),
    ("reml", "REML"),
    ("bonferroni", "Bonferroni-intersect"),
    ("hmp", "harmonic-mean $p$"),
    ("evalue_am", "e-value arithmetic-mean"),
)


def tier_of(i2: float) -> str:
    if i2 <= TIER_EDGES[0]:
        return "low"
    return "moderate" if i2 <= TIER_EDGES[1] else "high"


def meta_summary(metas: list[dict], alpha: float) -> dict:
    """Every aggregate the sections print, from the eight per-meta-analysis rows."""
    ok = [r for r in metas if r["R_W"] is not None]
    rw = np.array([r["R_W"] for r in ok], dtype=float)
    corr = {key: correlation([r[field] for r in ok], rw)
            for key, field in (("Q", "Q"), ("I2", "I2_empirical"), ("k", "k"))}
    ratios = {}
    for key in METHOD_KEYS:
        rows = [r for r in metas if not r[key]["empty"]]
        q = np.array([r[key]["width"] / r["mci"]["width"] for r in rows], dtype=float)
        ratios[key] = {
            "n_used": len(rows),
            "n_empty": len(metas) - len(rows),
            "mean": float(q.mean()),
            "median": float(np.median(q)),
            "min": float(q.min()),
            "max": float(q.max()),
            "n_mci_narrower": int((q > 1.0).sum()),
            "by_meta": {r["meta_id"]: float(v) for r, v in zip(rows, q, strict=True)},
        }
    agree = {m: int(sum(r["significant"]["mci"] == r["significant"][m] for r in metas)) for m in RANDOM_EFFECTS}
    tiers = {}
    for name in ("low", "moderate", "high"):
        sub = [r for r in metas if tier_of(r["I2_empirical"]) == name]
        tiers[name] = {
            "n": len(sub),
            "mci_over_dl": float(np.mean([r["W_mci_over_W_dl"] for r in sub])),
            "mci_over_reml": float(np.mean([r["W_mci_over_W_reml"] for r in sub])),
        }
    factor = z_star(alpha) / z_half(alpha)
    mci_over_ivw = np.array([r["W_mci_over_W_ivw"] for r in metas], dtype=float)
    assert float(np.max(np.abs(mci_over_ivw - factor))) < 1e-12, "the combined interval is z*/z wider than IVW"
    return {
        "n": len(metas),
        "R_W": {"n": len(ok), "min": float(rw.min()), "max": float(rw.max()), "mean": float(rw.mean()),
                "median": float(np.median(rw)),
                "argmin": ok[int(np.argmin(rw))]["meta_id"], "argmax": ok[int(np.argmax(rw))]["meta_id"]},
        "correlations": corr,
        "ratios": ratios,
        "agreement": agree,
        "tiers": tiers,
        "factor": factor,
    }


def _sig(flag) -> str:
    return "sig" if flag else "---"


def catalog_tabular(metas: list[dict]) -> str:
    rows = sorted(metas, key=lambda r: r["I2_empirical"])
    out = [r"\begin{tabular}{lrrrrccc}", r"\toprule",
           r"meta-analysis & $k$ & $Q$ & $I^2$ & $R_W$ & MCI & DL & REML \\", r"\midrule"]
    for r in rows:
        rw = "empty" if r["R_W"] is None else f"${r['R_W']:+.3f}$"
        cells = [f"${r['k']}$", f"${r['Q']:.1f}$", f"${r['I2_empirical']:.2f}$", rw,
                 _sig(r["significant"]["mci"]), _sig(r["significant"]["dl"]), _sig(r["significant"]["reml"])]
        out.append(f"{CATALOG_NAMES[r['meta_id']]:<17}& " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def width_ratio_tabular(summary: dict) -> str:
    out = [r"\begin{tabular}{lcccc}", r"\toprule",
           r"method                 & mean $W_{\mathrm{m}}/W_{\mathrm{MCI}}$ &",
           r"                         median  &",
           r"                         $\#$ where MCI narrower & empty sets \\", r"\midrule"]
    for key, name in RATIO_NAMES:
        t = summary["ratios"][key]
        cells = [f"${t['mean']:.2f}$", f"${t['median']:.2f}$",
                 f"${t['n_mci_narrower']}\\,/\\,{t['n_used']}$", f"${t['n_empty']}$"]
        out.append(f"{name:<23}& " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def record_meta_numbers(put, put_group, metas: list[dict], summary: dict, alpha: float) -> None:
    """The numbers printed in the large-scale meta-analysis section."""
    by = {r["meta_id"]: r for r in metas}
    i2 = [r["I2_empirical"] for r in metas]
    put_group("empirical_i2_range", {"low": min(i2), "high": max(i2)}, "studies and empirical $I^2$ from")
    put("markov_threshold_factor", summary["factor"],
        ["z_\\ast/z_{\\alpha/2} =", "z_{\\ast} / z_{\\alpha/2} =", "markov-threshold factor of"])
    bcg = by["BCG_Colditz1994"]
    put("bcg_cochran_q", bcg["Q"], "and reproduce its $Q =")
    put("bcg_tau2_dersimonian_laird", bcg["tau2_DL"], "\\hat\\tau^2_{\\mathrm{DL}} =")
    put("bcg_empirical_i2", bcg["I2_empirical"], "and $I^2 =")
    rat = summary["ratios"]
    # "the ratio runs from ... to ..." reports the extremes of the ratios over the six meta-analyses.
    put_group("conservative_ratio_extremes",
              {"low": min(rat[m]["min"] for m in CONSERVATIVE), "high": max(rat[m]["max"] for m in CONSERVATIVE)},
              "arithmetic-mean combinations the ratio runs from")
    put_group("random_effects_ratio_extremes",
              {"low": min(rat[m]["min"] for m in RANDOM_EFFECTS), "high": max(rat[m]["max"] for m in RANDOM_EFFECTS)},
              ["against DL and REML the ratio runs from", "widen to as much as"])
    s = summary["R_W"]
    put_group("width_contrast_extremes", {"low": s["min"], "high": s["max"]}, "over the other six it runs from")
    put("width_contrast_mean", s["mean"], "(lidocaine), with mean")
    put("width_contrast_median", s["median"], "and median")
    c = summary["correlations"]
    put("width_contrast_i2_spearman", c["I2"]["spearman"], ["its rank correlation is", "(rank correlation"])
    put("width_contrast_i2_pearson", c["I2"]["pearson"], "with $I^2$ (Pearson")
    put("width_contrast_q_spearman", c["Q"]["spearman"], "), against")
    put("width_contrast_q_pearson", c["Q"]["pearson"], "with Cochran's $Q$ (Pearson")
    put("width_contrast_k_spearman", c["k"]["spearman"], ["$) and", "flat in the number of studies ("])
    put("width_contrast_k_pearson", c["k"]["pearson"], "with the number of studies $k$ (Pearson")
    mg = by["MAGNESIUM_Egger2001"]
    put_group("magnesium_combined_interval", {"lo": mg["mci"]["lo"], "hi": mg["mci"]["hi"]},
              "on the magnesium trials the MCI gives")
    put_group("magnesium_dl_interval", {"lo": mg["dl"]["lo"], "hi": mg["dl"]["hi"]}, "while DL gives")
    put_group("magnesium_reml_interval", {"lo": mg["reml"]["lo"], "hi": mg["reml"]["hi"]}, "]$ and REML $[")
    put_group("magnesium_ivw_interval", {"lo": mg["ivw"]["lo"], "hi": mg["ivw"]["hi"]},
              "the fixed-effect IVW interval")
    li = by["LIDOCAINE_Hine1989"]
    assert li["dl"] == li["reml"] == li["ivw"], "on the lidocaine trials DL and REML coincide with IVW"
    put("lidocaine_empirical_i2", li["I2_empirical"], "on the lidocaine trials, where $I^2 =")
    put_group("lidocaine_ivw_interval", {"lo": li["ivw"]["lo"], "hi": li["ivw"]["hi"]}, "coincide with IVW at")
    put("lidocaine_lower_endpoint", li["ivw"]["lo"],
        ["clears zero by", "whose endpoint sits", "whose lower endpoint sits"])
    put_group("lidocaine_combined_interval", {"lo": li["mci"]["lo"], "hi": li["mci"]["hi"]},
              "back across zero, to")
    st = by["STROKE_Normand1999"]
    put_group("stroke_reml_interval", {"lo": st["reml"]["lo"], "hi": st["reml"]["hi"]},
              "REML alone fails to exclude zero, at")
    put_group("stroke_dl_interval", {"lo": st["dl"]["lo"], "hi": st["dl"]["hi"]}, "against DL's")
    put_group("stroke_combined_interval", {"lo": st["mci"]["lo"], "hi": st["mci"]["hi"]}, "and the MCI's")
    put("stroke_empirical_i2", st["I2_empirical"], "; with $I^2 =")
    # "agrees with DL on six of eight meta-analyses and with REML on five of eight": the meta-analyses on
    # which the MCI and each random-effects interval agree on excluding zero, printed in words and row by
    # row in the catalog's last three columns.
    agree = summary["agreement"]
    put_group("significance_agreement_counts",
              {"dl": agree["dl"], "reml": agree["reml"], "meta_analyses": summary["n"]},
              ["the MCI agrees with DL on", "the random-effects significance verdict on"])
    put_group("i2_tier_edges", {"low_moderate": TIER_EDGES[0], "moderate_high": TIER_EDGES[1]},
              ["two low-$I^2$ ($I^2 \\le", "two moderate ($", "< I^2 \\le", "four high-$I^2$ ($I^2 >"])
    t = summary["tiers"]
    put("high_tier_mci_over_dl", t["high"]["mci_over_dl"], "W_{\\mathrm{MCI}}/W_{\\mathrm{DL}} =")
    put("high_tier_mci_over_reml", t["high"]["mci_over_reml"], "W_{\\mathrm{MCI}}/W_{\\mathrm{REML}} =")
    put_group("low_tier_mci_over_random_effects",
              {"dl": t["low"]["mci_over_dl"], "reml": t["low"]["mci_over_reml"]},
              ["in the low tier it is wider than both, by", "against DerSimonian--Laird and REML it is"])
    put_group("moderate_tier_mci_over_random_effects",
              {"dl": t["moderate"]["mci_over_dl"], "reml": t["moderate"]["mci_over_reml"]},
              "the moderate tier sits between the two, at")
    put("interval_level", 1.0 - alpha, "top:")
    # "DL and REML are 3.1 to 8.4 times the combined interval's width" on the two meta-analyses whose
    # conservative sets are empty: the extremes of the four ratios.
    severe = [1.0 / by[m][f"W_mci_over_W_{v}"] for m in ("BCG_Colditz1994", "STROKE_Normand1999")
              for v in ("dl", "reml")]
    # The text gives the range that covers the four ratios, rounded outward at one decimal.
    put_group("empty_set_random_effects_ratio_covering_range",
              {"low": floor_to(min(severe), 1), "high": ceil_to(max(severe), 1),
               "low_extremum": min(severe), "high_extremum": max(severe)},
              "and DL and REML are")
    di = by["DIURETICS_Collins1985"]
    put("diuretics_bonferroni_over_combined", di["bonferroni"]["width"] / di["mci"]["width"],
        "so the Bonferroni intersection is")
    put("diuretics_width_contrast", di["R_W"], "of the MCI's width and $R_W =")


# ── the random-effects correction on three real corpora ─────────────────────

E_CORPORA = (("bcg", "BCG"), ("normand", "Normand"), ("bcg_high_latitude", "BCG hi-lat"))
# Decimals the table prints the variance estimates at (a display setting).
TAU2_DECIMALS = {"bcg": 2, "normand": 0, "bcg_high_latitude": 2}
# The level of the stored study-level bootstrap intervals of the variance estimates (the
# `tau2_percentile_95` key: the 2.5% and 97.5% percentiles, a setting of the run).
VARIANCE_INTERVAL_LEVEL = 0.95


def power_tail(design: dict) -> float:
    """P(held-out hits <= observed) under the fitted model, from the stored hits histogram."""
    h = np.asarray(design["hits_histogram"], dtype=float)
    p = float(h[: design["observed_hits"] + 1].sum() / design["n_corpora"])
    assert h.sum() == design["n_corpora"] and p == design["p_hits_le_observed"], design["corpus"]
    return p


def correction_tabular(data: dict) -> str:
    by = {c["corpus"]: c for c in data["corpora"]}
    out = [r"\begin{tabular}{lcccccccccc}", r"\toprule",
           r" & & & & \multicolumn{4}{c}{at $z_\ast$} & \multicolumn{3}{c}{at $z_{\alpha/2}$} \\",
           r"\cmidrule(lr){5-8}\cmidrule(lr){9-11}",
           r"corpus & $I^2$ & $\widehat{\tau^2}_{\mathrm{DL}}$ & $\widehat{\tau^2}_{\bar D}$ & FE & DL & REML"
           r" & $\bar D_w$ & FE & DL & $\bar D_w$ \\",
           r"\midrule"]
    for key, name in E_CORPORA:
        c = by[key]
        d = TAU2_DECIMALS[key]
        mt, wa = c["loo_hits"]["markov_threshold"], c["loo_hits"]["wald"]
        cells = [f"${c['I2_percent']:.0f}\\%$", f"${c['tau2']['DL']:.{d}f}$", f"${c['tau2']['dbar_w']:.{d}f}$",
                 f"${mt['FE']}$", f"${mt['DL']}$", f"${mt['REML']}$", f"${mt['dbar_w']}$",
                 f"${wa['FE']}$", f"${wa['DL']}$", f"${wa['dbar_w']}$"]
        out.append(f"{name} ($k{{=}}{c['k']}$) & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def record_correction_numbers(put, put_group, data: dict) -> None:
    """The numbers printed in the section on the random-effects correction."""
    alpha = data["alpha"]
    by = {c["corpus"]: c for c in data["corpora"]}
    put("bcg_i2_percent", by["bcg"]["I2_percent"], "$13$ trials, $I^2 =")
    put("normand_i2_percent", by["normand"]["I2_percent"], "$9$ studies, $I^2 =")
    put("subset_i2_percent", by["bcg_high_latitude"]["I2_percent"], "$6$ trials, $I^2 =")
    designs = data["power_arm"]["designs"]

    def tails(corpus, estimator=None):
        return [power_tail(d) for d in designs
                if d["corpus"] == corpus and (estimator is None or d["tau2_estimator"] == estimator)]

    # "has probability ... to ... across those designs": the range that covers the designs, rounded
    # outward at the printed precision, with the extremes beside it.
    sub = tails("bcg_high_latitude")
    put_group("subset_shortfall_probability_covering_range",
              {"low": floor_to(min(sub), 2), "high": ceil_to(max(sub), 2),
               "low_extremum": min(sub), "high_extremum": max(sub)},
              "or fewer of $6$ has probability")
    put("nominal_coverage", 1.0 - alpha, "consistent with a coverage of")
    nd = tails("normand", "DL")
    put_group("normand_shortfall_probability_dl_covering_range",
              {"low": floor_to(min(nd), 3), "high": ceil_to(max(nd), 3),
               "low_extremum": min(nd), "high_extremum": max(nd)},
              "or fewer of $9$ has probability")
    nr = tails("normand", "REML")
    put_group("normand_shortfall_probability_reml_covering_range",
              {"low": floor_to(min(nr), 3), "high": ceil_to(max(nr), 3),
               "low_extremum": min(nr), "high_extremum": max(nr)},
              "at the DerSimonian--Laird variance and")
    put_group("bcg_variance_estimates", {"dbar_w": by["bcg"]["tau2"]["dbar_w"], "dl": by["bcg"]["tau2"]["DL"]},
              "departs from DL in its point value,")
    s = by["bcg_high_latitude"]["tau2"]
    put_group("subset_variance_estimates", {"dbar_w": s["dbar_w"], "dl": s["DL"]}, "on Normand and")
    lo, hi = by["bcg"]["bootstrap"]["tau2_dbar_w_minus_dl_percentile_95"]
    put_group("bcg_variance_difference_interval", {"lo": lo, "hi": hi}, "includes zero on every corpus,")
    # The table's caption: the study-level bootstrap interval of each variance estimate the table prints,
    # the DerSimonian--Laird one and the one with Q replaced by 2k Dbar_w, on each corpus.
    put("variance_interval_level", VARIANCE_INTERVAL_LEVEL, "the study-level bootstrap")
    for key, at in (("bcg", "_{\\bar D}$ are $["), ("normand", "on BCG, $["),
                    ("bcg_high_latitude", "on Normand and $[")):
        t = by[key]["bootstrap"]["tau2_percentile_95"]
        put_group(f"{key}_variance_intervals",
                  {"dl_lo": t["DL"][0], "dl_hi": t["DL"][1], "dbar_w_lo": t["dbar_w"][0], "dbar_w_hi": t["dbar_w"][1]},
                  at)


# ── the between-domain statistic on real image representations ──────────────

CORRUPTION_ROWS = (("gaussian_noise", r"\texttt{gaussian\_noise}"), ("fog", r"\texttt{fog}"),
                   ("elastic_transform", r"\texttt{elastic\_transform}"), ("contrast", r"\texttt{contrast}"))
# The bar an affine fit of the widening had to clear to count as a prediction (a setting of the run:
# R^2 of at least 0.8).
R2_BAR = 0.8
# The level of the stored percentile bootstrap intervals of Dbar_w (`dbar_w_percentile_lo/hi`: the 2.5%
# and 97.5% percentiles of the bootstrap replicates, a setting of the run).
DBAR_INTERVAL_LEVEL = 0.95


def exact_permutation_p(stat: list[float], severity: list[int]) -> tuple[int, int]:
    """Two-sided exact permutation p of Spearman(severity, statistic) over every distinct severity labelling."""
    sev = np.asarray(severity)
    levels = sorted(set(severity))
    counts = [int((sev == v).sum()) for v in levels]
    rb = stats.rankdata(stat)
    rho = float(stats.spearmanr(sev, stat).statistic)
    idx = range(len(stat))
    n_ge = n_tot = 0
    for first in itertools.combinations(idx, counts[0]):
        rest = [i for i in idx if i not in first]
        for second in itertools.combinations(rest, counts[1]):
            lab = np.array([levels[0] if i in first else (levels[1] if i in second else levels[2]) for i in idx])
            r = float(np.corrcoef(stats.rankdata(lab), rb)[0, 1])
            n_tot += 1
            n_ge += abs(r) >= abs(rho) - 1e-12
    return n_ge, n_tot


def domain_gap_summary(cells: list[dict], earlier: list[dict]) -> dict:
    sh = [c for c in cells if c["corruption"] != "__clean__"]
    d = [c["dbar_w"] for c in sh]
    sev = [c["severity"] for c in sh]
    mmd = [c["mmd"] for c in sh]
    wid = np.array([c["transfer_risk_widening"] for c in sh])
    sd = {(c["corruption"], c["severity"]): c["sigma_hat_per_domain"][1] / c["sigma_hat_per_domain"][0] for c in sh}
    s = np.array([sd[(c["corruption"], c["severity"])] for c in sh])
    factor = (1.0 + s**2) ** 1.5 / s
    alpha = sh[0]["alpha"]
    # the widening is 1 + (1 + s^2)^{3/2} sqrt(dbar_w) / (z_* s) at equal domain sizes
    zs = z_star(alpha)
    assert float(np.max(np.abs(1.0 + factor * np.sqrt(np.asarray(d)) / zs - wid))) < 1e-9
    other = np.array([(c["corruption"], c["severity"]) != ("contrast", 5) for c in sh])
    fc = float(factor[~other][0])
    n_ge, n_tot = exact_permutation_p(d, sev)
    es = [c for c in earlier if c["corruption"] != "__clean__"]
    return {
        "alpha": alpha,
        "z_star": zs,
        "rho_severity": float(stats.spearmanr(sev, d).statistic),
        "perm_p": n_ge / n_tot,
        "perm_counts": (n_ge, n_tot),
        "rho_mmd": float(stats.spearmanr(mmd, d).statistic),
        "rho_mmd_earlier": float(stats.spearmanr([c["mmd"] for c in es], [c["dbar_w"] for c in es]).statistic),
        "rho_shortfall": float(stats.spearmanr(d, [c["cov_shortfall_z"] for c in sh]).statistic),
        "r2_all": float(np.corrcoef(d, wid)[0, 1] ** 2),
        "r2_other": float(np.corrcoef(np.asarray(d)[other], wid[other])[0, 1] ** 2),
        "s_other_min": float(s[other].min()),
        "s_other_max": float(s[other].max()),
        "factor_spread_other": float(factor[other].max() / factor[other].min() - 1.0),
        "factor_ratio_low": fc / float(factor[other].max()),
        "factor_ratio_high": fc / float(factor[other].min()),
        "s": sd,
        "dbar": {(c["corruption"], c["severity"]): c["dbar_w"] for c in sh},
        "dbar_interval": {(c["corruption"], c["severity"]): (c["dbar_w_percentile_lo"], c["dbar_w_percentile_hi"])
                          for c in sh},
        "widening": {(c["corruption"], c["severity"]): c["transfer_risk_widening"] for c in sh},
    }


def domain_gap_tabular(summary: dict) -> str:
    out = [r"\begin{tabular}{lccc}", r"\toprule", r"Corruption & sev.\ 1 & sev.\ 3 & sev.\ 5 \\", r"\midrule"]
    for key, name in CORRUPTION_ROWS:
        cells = [f"${summary['dbar'][(key, sv)]:.1f}$" for sv in (1, 3, 5)]
        out.append(f"{name:<27}& " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def record_domain_gap_numbers(put, put_group, s: dict) -> None:
    """The numbers printed in the section on the between-domain statistic."""
    put("spearman_with_severity", s["rho_severity"],
        ["increases with corruption severity with Spearman $\\rho =", "ranks the domain gap (Spearman $\\rho ="])
    put("severity_exact_permutation_p", s["perm_p"], "exact permutation $p =")
    put("spearman_with_mmd", s["rho_mmd"], "features per domain, is $\\rho =")
    put("spearman_with_mmd_other_subsample", s["rho_mmd_earlier"], "on this subsample and")
    put("spearman_with_shortfall", s["rho_shortfall"], "transfer-risk signal ($\\rho =")
    put("fiber_radius", s["z_star"], "with $z_\\ast =")
    put("level", s["alpha"], "the symmetric-fiber radius at level")
    put("affine_fit_r2", s["r2_all"], "explains only $R^2 =")
    put("affine_fit_r2_bar", R2_BAR, "of its variance, below the")
    # "where s lies between 0.48 and 0.99": a range that covers the eleven ratios.
    put_group("sd_ratio_other_configurations_covering_range",
              {"low": floor_to(s["s_other_min"], 2), "high": ceil_to(s["s_other_max"], 2),
               "low_extremum": s["s_other_min"], "high_extremum": s["s_other_max"]},
              "where $s$ lies between")
    # "varies by at most 8%": the largest relative variation, max/min - 1, as an upper bound.
    put_group("factor_variation_bound", {"value": ceil_to(s["factor_spread_other"], 2),
                                         "extremum": s["factor_spread_other"]}, "varies by at most")
    put("affine_fit_r2_other_configurations", s["r2_other"], "and the same fit explains $R^2 =")
    put("contrast_severity5_sd_ratio", s["s"][("contrast", 5)], "the ratio $s$ falls to")
    # "the factor is 2.4 to 2.7 times as large": the covering range of the factor ratio, rounded outward.
    put_group("contrast_severity5_factor_ratio_covering_range",
              {"low": floor_to(s["factor_ratio_low"], 1), "high": ceil_to(s["factor_ratio_high"], 1),
               "low_extremum": s["factor_ratio_low"], "high_extremum": s["factor_ratio_high"]},
              "and the factor is")
    put_group("contrast_statistic", {"severity3": s["dbar"][("contrast", 3)], "severity5": s["dbar"][("contrast", 5)]},
              "For \\texttt{contrast}, $\\bar D_w$ is")
    put_group("contrast_widening",
              {"severity3": s["widening"][("contrast", 3)], "severity5": s["widening"][("contrast", 5)]},
              "the widening rises from")
    put_group("contrast_sd_ratio_step", {"severity3": s["s"][("contrast", 3)], "severity5": s["s"][("contrast", 5)]},
              "over the same step $s$ falls from")
    # The table's caption: "each entry's 95% percentile bootstrap interval lies within ... of the entry", an
    # upper bound on the distance from an entry to either end of its interval, over the twelve entries.
    put("dbar_interval_level", DBAR_INTERVAL_LEVEL, ["each entry's", "the two values'"])
    reach = max(max(s["dbar"][k] - lo, hi - s["dbar"][k]) for k, (lo, hi) in s["dbar_interval"].items())
    put_group("dbar_interval_reach_bound", {"value": ceil_to(reach, 1), "extremum": reach}, "interval lies within")


# ── the plug-in budget on a real representation ──────────────────────────────

# Decimals the excess table prints each level's excess at (a display setting).
EXCESS_DECIMALS = {0.01: 2, 0.05: 3, 0.1: 3}


def budget_excess(cells: list[dict], plugin: str, n: int, alpha: float) -> float:
    """Mean over seeds of the budget excess (realized budget minus log(1/alpha)) in one cell."""
    (c,) = [c for c in cells if c["plugin_type"] == plugin and c["n"] == n and c["alpha"] == alpha]
    assert c["exit_status"] == "ok", (plugin, n, alpha)
    v = float(np.mean(c["budget_excess_per_seed"]))
    assert abs(v - c["budget_excess_mean"]) < 1e-12
    return v


def plugin_tabular(cells: list[dict]) -> str:
    out = [r"\begin{tabular}{@{}rr@{}}", r"\toprule", r"$\alpha$ & excess (nats) \\", r"\midrule"]
    for a in sorted({c["alpha"] for c in cells}):
        v = budget_excess(cells, "gaussian_proxy", 10_000, a)
        out.append(f"${a:g}$ & ${v:.{EXCESS_DECIMALS[a]}f}$ \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def record_plugin_numbers(put, put_group, cells: list[dict]) -> None:
    """The numbers printed in the section on the plug-in budget cost."""
    alphas = sorted({c["alpha"] for c in cells})
    assert len(alphas) == 3
    put_group("levels", {"first": alphas[0], "second": alphas[1], "third": alphas[2]},
              "and level $\\alpha \\in \\{")
    put("level_of_the_falling_excess", alphas[0], "over-covers. at $\\alpha =")
    put_group("gaussian_proxy_excess_at_level_0_01",
              {"n100": budget_excess(cells, "gaussian_proxy", 100, alphas[0]),
               "n10000": budget_excess(cells, "gaussian_proxy", 10_000, alphas[0])},
              "falls in magnitude from")


# ── the plug-in Bellman fiber against the bootstrap on skewed columns ────────

# The skewed set (a setting of the run): |skewness| >= 1, level 0.05, n <= 200.
SKEW_MIN, SKEW_LEVEL, SKEW_MAX_N = 1.0, 0.05, 200
CONTROL_COLUMN = "HouseAge"
COLUMN_ROWS = (  # data set, column as printed, stored column name, decimals printed
    ("California housing", r"\texttt{MedInc}", "MedInc", 1),
    ("California housing", r"\texttt{Population}", "Population", 1),
    ("breast cancer", r"\texttt{mean area}", "mean area", 1),
    ("wine", r"\texttt{malic\_acid}", "malic_acid", 1),
    ("California housing, target", r"\texttt{MedHouseVal}", "MedHouseVal", 2),
    ("California housing, control", r"\texttt{HouseAge}", "HouseAge", 2),
)
# The intervals stored beside each coverage are 95% Wilson score intervals, z = 1.96 (a setting of the
# run, checked in `skew_summary` against every stored interval).
WILSON_LEVEL, WILSON_Z = 0.95, 1.96
COVERAGE_METHODS = ("bellman", "perc_boot", "bca_boot", "wald")


def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """The Wilson score interval of ``k`` successes in ``n`` trials."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def skew_summary(cells: list[dict]) -> dict:
    sk = [c for c in cells if abs(c["skewness"]) >= SKEW_MIN and c["alpha"] == SKEW_LEVEL and c["n"] <= SKEW_MAX_N]
    worst = min(sk, key=lambda c: c["cov_bellman"])
    ctrl = [c for c in cells if c["column"] == CONTROL_COLUMN]
    ctrl_ratio = [c["width_bellman"] / c["width_bca_boot"] for c in ctrl]
    for c in ctrl:
        assert abs(c["bellman_over_boot_width_ratio"] - c["width_bellman"] / c["width_bca_boot"]) < 1e-12
    (n_rep,) = {c["n_rep"] for c in cells}
    for c in cells:
        for m in COVERAGE_METHODS:
            k = round(c[f"cov_{m}"] * n_rep)
            assert abs(k / n_rep - c[f"cov_{m}"]) < 1e-12, (c["column"], c["n"], c["alpha"], m)
            lo, hi = wilson_interval(k, n_rep)
            assert max(abs(lo - c[f"cov_{m}_wilson"][0]), abs(hi - c[f"cov_{m}_wilson"][1])) < 1e-12, m
    return {
        "n_skewed": len(sk),
        "median_premium": float(np.median([c["bellman_over_boot_width_ratio"] for c in sk])),
        "worst_coverage": worst["cov_bellman"],
        "worst_cell": (worst["column"], worst["n"]),
        "control_ratio_min": float(min(ctrl_ratio)),
        "control_ratio_max": float(max(ctrl_ratio)),
        "level": SKEW_LEVEL,
        "n_rep": n_rep,
    }


def columns_tabular(columns: list[dict]) -> str:
    sk = {c["column"]: c["skewness"] for c in columns}
    out = [r"\begin{tabular}{@{}llr@{}}", r"\toprule", r"data set & column & skewness \\", r"\midrule"]
    for dataset, printed, key, d in COLUMN_ROWS:
        out.append(f"{dataset} & {printed} & ${sk[key]:.{d}f}$ \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def record_skew_numbers(put, put_group, s: dict) -> None:
    """The numbers printed in the section on the plug-in Bellman fiber against the bootstrap."""
    assert s["n_skewed"] == 16 and s["worst_cell"] == ("Population", 20)
    put("median_width_premium", s["median_premium"], "bounded median width premium of")
    put("fiber_coverage_at_its_miss", s["worst_coverage"], "lowest coverage estimate,")
    put("nominal_coverage", 1.0 - s["level"], ["within Monte Carlo error of", "the dashed line marks the nominal"])
    # The coverage-by-n figure's caption: the sub-samples each coverage is estimated on, and the level of
    # the Wilson intervals drawn with it.
    put("coverage_subsamples", s["n_rep"], "each coverage estimated on")
    put("coverage_interval_level", WILSON_LEVEL, "and drawn with its")
    # "the fiber is 1.27 to 1.54 times as wide": the covering range over the configurations, rounded outward.
    put_group("control_width_ratio_covering_range",
              {"low": floor_to(s["control_ratio_min"], 2), "high": ceil_to(s["control_ratio_max"], 2),
               "low_extremum": s["control_ratio_min"], "high_extremum": s["control_ratio_max"]},
              "on the near-symmetric control the fiber is")
    put("fiber_over_wald_ratio", z_star(s["level"]) / z_half(s["level"]), "the ratio is exactly")
    put("level", s["level"], "at $\\alpha =")
