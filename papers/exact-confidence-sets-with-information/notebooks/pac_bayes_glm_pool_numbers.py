"""The numbers printed by three evaluation sections of the paper, computed from the stored results.

The sections are the multi-prior PAC-Bayes bound on a real regression, the nested thresholds on a
generalized linear null over two real designs, and the geometric pool against the Bonferroni
intersection on eight real meta-analyses. Each function reads rows that the notebook has already
loaded and records every number the section prints, through ``put`` and ``put_group``. Each record
carries the words printed just before the number (its anchor), so a value counts only where the
section reports it.

A sentence that states a bound ("at least", "at most", "within", "below", "up to") reports the bound,
not the extremum. There the recorded value is the extremum rounded toward the bound at the printed
precision (``floor_to``, ``ceil_to``), and the extremum itself is recorded beside it as ``extremum``.
A range that a sentence says covers a set of values is recorded the same way, its low end rounded
down and its high end rounded up. Every other number is recorded at full precision.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

CONF = 0.95  # the level of every bootstrap interval in these sections (two-sided, BCa)
PCT = 100.0  # a fraction printed as "x percent"
# The California-housing design, which the GLM ladder leaves out: its geometry after the ladder's scaling,
# computed once from the public table and stored beside the run's rows (source, library versions and the
# input's sha256 inside the file).
CALIFORNIA_GEOMETRY = (Path(__file__).resolve().parents[1] / "results" / "pac_bayes_glm_pool"
                       / "california_design_geometry.json")


def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'exceeds' or 'at least'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'within' or 'at most'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def paired(x, y, seed: int) -> tuple[float, float, float]:
    """Mean of the paired differences x - y and its BCa bootstrap interval, at a fixed seed."""
    d = np.asarray(x, float) - np.asarray(y, float)
    ci = stats.bootstrap((d,), np.mean, n_resamples=10_000, method="BCa", confidence_level=CONF,
                         rng=np.random.default_rng(seed)).confidence_interval
    return float(d.mean()), float(ci.low), float(ci.high)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson 95% interval of k successes in n trials."""
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def crossover(pairs: list[dict]) -> float:
    """The variance ratio at which the two-study uniform pool's width ratio crosses one (log interpolation)."""
    pts = [(r["measurements"]["variance_ratio"],
            r["measurements"]["G"]["pools"]["uniform"]["mean_width_over_bonferroni"]) for r in pairs]
    for (r0, v0), (r1, v1) in itertools.pairwise(pts):
        if v0 < 1.0 <= v1:
            t = (1.0 - v0) / (v1 - v0)
            return math.exp(math.log(r0) + t * (math.log(r1) - math.log(r0)))
    raise ValueError("no crossing")


# Seeds of the paired bootstrap intervals, as the stored figure series were computed.
SEED_GROWING_REFERENCE = 3100        # + W, for the change from W = 1 when each prior is fit on 50 rows
SEED_CHOSEN_MINUS_UNIFORM = {"exch": 3300, "hetero": 3350}   # + W
SEED_CONTROL = 3400


# ── the multi-prior PAC-Bayes bound on a real regression ──────────────────────────────────────

def multiprior_numbers(rows: dict, summ: dict, put, put_group) -> None:
    stem = "real-multiprior-pac-bayes"
    R = summ["readings"]
    const = summ["constants"]
    WS = tuple(const["W"])
    sig = np.asarray(const["sigma_dial"], float)
    lam_grid = np.asarray(const["lambda_grid"], float)

    def arr(cell: str, key: str) -> np.ndarray:
        return np.asarray(rows[cell]["measurements"][key], dtype=float)

    def change16(arm: str, key: str = "tuned_bound") -> float:
        return float(np.mean(arr(f"{arm}:W16", key) - arr(f"{arm}:W1", key)))

    ci16 = {arm: R["R1_bound_vs_W"]["cells"][f"{arm}:tuned"]["paired_vs_W1"]["16"]["ci95"] for arm in ("exch", "hetero")}

    # lead paragraph and the caption's bold lead
    put_group(stem, "tuned_bound_change_W1_to_W16",
              {"exchangeable": change16("exch"), "regional": change16("hetero")}, "its mean rises by $")
    put_group(stem, "caption_tuned_bound_change_W1_to_W16",
              {"exchangeable": change16("exch"), "regional": change16("hetero")}, "independent sample rises by")
    r4 = R["R4_strata"]["cells"]
    r4_means = [r4[f"W{W}"]["mean"] for W in WS[1:]]
    r4_max = max(abs(m) for m in r4_means)
    put_group(stem, "sets_mean_difference_bound", {"value": ceil_to(r4_max, 4), "extremum": r4_max},
              "give mean bounds within $")
    # the certificate: every bound over the exact risk of its own posterior, at every prior scale
    bound = np.concatenate([arr(c, "bound").ravel() for c in sorted(rows)])
    cert = np.concatenate([arr(c, "cert_pop").ravel() for c in sorted(rows)])
    margin = float(np.min(bound - cert))
    put_group(stem, "certificate_margin_lower_bound", {"value": floor_to(margin, 3), "extremum": margin},
              "by at least $")

    # substrate
    par = summ["parent"]
    put(stem, "target_mean_on_unit_scale", par["target_mean_01"], "centered at its table mean, $")
    put(stem, "sampling_fraction_train", par["n_over_N_train"], "the sampling fraction $n/n$ is $")
    put(stem, "sampling_fraction_pool", par["n_over_N_pool"], "for the pool it is $")
    ties_train = float(np.mean(np.concatenate([arr(c, "tie_frac_train") for c in sorted(rows)])))
    ties_pool = float(np.mean(np.concatenate([arr(c, "tie_frac_pool") for c in sorted(rows)])))
    put_group(stem, "repeated_row_percent", {"training": PCT * ties_train, "pool": PCT * ties_pool},
              "replacement repeats $")
    put(stem, "delta", const["delta"], "at $\\delta =")
    put_group(stem, "prior_scale_grid", {f"sigma_{i}": s for i, s in enumerate(sig)}, "$\\sigma_p \\in \\{")
    put(stem, "interval_level", CONF, "intervals are $")
    # settings printed in the caption and in the weights paragraph
    put(stem, "near_uniform_tolerance", 0.02, ["the dashed line marks $", "keeps every weight within $"])  # the pre-registered tolerance on max_j |alpha_j - 1/W|
    put(stem, "vertex_weight_threshold", 0.95, "one weight exceeds $")  # a weight above this marks a vertex of the simplex

    # the number of priors
    b1 = float(np.mean(arr("exch:W1", "tuned_bound")))
    put(stem, "tuned_bound_W1", b1, "at one prior the mean tuned bound is")
    put(stem, "tuned_bound_W16_exchangeable", float(np.mean(arr("exch:W16", "tuned_bound"))),
        "with exchangeable priors it rises to $")
    put_group(stem, "change_W1_to_W16_exchangeable",
              {"mean": change16("exch"), "ci_low": ci16["exch"][0], "ci_high": ci16["exch"][1]},
              "w = 16$, a paired change of $")
    put_group(stem, "change_W1_to_W16_regional",
              {"bound_W16": float(np.mean(arr("hetero:W16", "tuned_bound"))), "mean": change16("hetero"),
               "ci_low": ci16["hetero"][0], "ci_high": ci16["hetero"][1]},
              "with regional priors it rises to $")
    los, his = [], []
    for arm in ("exch", "hetero"):
        for W in WS[1:]:
            lo, hi = R["R1_bound_vs_W"]["cells"][f"{arm}:tuned"]["paired_vs_W1"][str(W)]["ci95"]
            los.append(lo)
            his.append(hi)
    put_group(stem, "change_intervals_cover", {"low": floor_to(min(los), 4), "low_extremum": min(los),
                                               "high": ceil_to(max(his), 4), "high_extremum": max(his)},
              "from $w = 1$ lies between $")
    mde = max(v for arm in R["MDE"]["per_arm_W"].values() for v in arm.values())
    put_group(stem, "detectable_change_bound", {"value": ceil_to(mde, 4), "extremum": mde}, "a paired change of $")
    put(stem, "detection_power", 0.8, "with probability $")  # the power at which the minimum detectable effect is computed
    put(stem, "detection_level", 0.05, "at level $")  # the two-sided level of that computation
    put_group(stem, "training_risk_growth_W1_to_W16",
              {"exchangeable": change16("exch", "tuned_emp_risk"), "regional": change16("hetero", "tuned_emp_risk")},
              "training risk grows by $")
    put_group(stem, "exact_risk_growth_W1_to_W16",
              {"exchangeable": change16("exch", "tuned_cert_pop"), "regional": change16("hetero", "tuned_cert_pop")},
              "its exact risk grows by $")
    pc = R["PC_positive_control"]
    pc_fall = float(np.mean(arr("pc:W1", "tuned_bound") - arr("pc:W16", "tuned_bound")))
    put_group(stem, "growing_reference_fall_W1_to_W16",
              {"mean": pc_fall, "ci_low": pc["ci95"][0], "ci_high": pc["ci95"][1]}, "the bound falls by $")
    put_group(stem, "uniform_weight_change_W1_to_W16",
              {"exchangeable": change16("exch", "tuned_bound_uniform"),
               "regional": change16("hetero", "tuned_bound_uniform")},
              "at uniform weights the bound rises by $")
    kl_cfg = {c: float(np.mean(arr(c, "tuned_kl"))) for c in sorted(rows)}
    kl_max = max(kl_cfg.values())
    put_group(stem, "pool_relative_entropy_mean_bound", {"value": ceil_to(kl_max, 2), "extremum": kl_max},
              "averages below $")

    # the prior scale
    sel = np.concatenate([arr(c, "sigma_sel_idx") for c in sorted(rows)]).astype(int)
    chosen = np.unique(sig[sel])
    assert chosen.size == 1
    put(stem, "selected_prior_scale", chosen[0], "is least at $\\sigma_p =")
    put_group(stem, "pool_relative_entropy_per_configuration",
              {"low": min(kl_cfg.values()), "high": kl_max}, "relative entropy to the pool averages $")
    kl_one = max(float(np.max(arr(c, "tuned_kl"))) for c in sorted(rows))
    put_group(stem, "pool_relative_entropy_largest_bound", {"value": ceil_to(kl_one, 2), "extremum": kl_one},
              "reaches at most $")
    lam_sel = np.concatenate([arr(c, "lam_idx")[np.arange(arr(c, "lam_idx").shape[0]), arr(c, "sigma_sel_idx").astype(int)]
                              for c in sorted(rows)]).astype(int)
    lam_chosen = np.unique(lam_grid[lam_sel])
    assert lam_chosen.size == 1
    lam = float(lam_chosen[0])
    put(stem, "selected_lambda", lam, "the selected $\\lambda$ is $")
    n = const["n"]
    put(stem, "confidence_terms_at_selected_lambda",
        math.log(const["union_size"] / const["delta"]) / (lam * n) + lam / 8.0, "the training risk plus $")
    i001, i03 = int(np.argmin(np.abs(sig - 0.01))), int(np.argmin(np.abs(sig - 0.3)))
    kl_dial = R["R1_bound_vs_W"]["cells"]
    put_group(stem, "prior_relative_entropy_W1_dial",
              {"kl_at_0_01": kl_dial["exch:sigma_0.01"]["mean_kl_pool"]["1"], "sigma_low": sig[i001],
               "kl_at_0_3": kl_dial["exch:sigma_0.3"]["mean_kl_pool"]["1"], "sigma_high": sig[i03]},
              ["relative entropy to the prior grows from $", "nats at $\\sigma_p ="])
    put_group(stem, "bound_W1_dial",
              {"at_0_01": float(np.mean(arr("exch:W1", "bound")[:, i001])),
               "at_0_3": float(np.mean(arr("exch:W1", "bound")[:, i03]))},
              "the bound grows with it, from $")
    med = max(float(np.max(np.median(arr(f"{arm}:W{W}", "bound") - arr(f"{arm}:W1", "bound"), axis=0)))
              for arm in ("exch", "hetero") for W in WS[1:])
    put_group(stem, "median_change_bound", {"value": ceil_to(med, 3), "extremum": med},
              "the median change from $w = 1$ is below $")
    put_group(stem, "dial_scales_with_larger_mean_change",
              {f"sigma_{i}": sig[i] for i in (1, 2, 3)}, "is larger at $\\sigma_p =")
    put(stem, "dial_scale_named", sig[i001], ". at $\\sigma_p =")
    put_group(stem, "mean_change_W2_at_0_01",
              {"exchangeable": float(np.mean(arr("exch:W2", "bound")[:, i001] - arr("exch:W1", "bound")[:, i001])),
               "regional": float(np.mean(arr("hetero:W2", "bound")[:, i001] - arr("hetero:W1", "bound")[:, i001]))},
              "it reaches $")
    rep = {arm: arr(f"{arm}:W2", "bound")[:, i001] - arr(f"{arm}:W1", "bound")[:, i001] for arm in ("exch", "hetero")}
    lead = int(np.argmax(rep["exch"]))
    assert lead == int(np.argmax(rep["hetero"])) == 1
    put_group(stem, "replicate_change_W2_at_0_01",
              {"exchangeable": float(rep["exch"][lead]), "regional": float(rep["hetero"][lead])},
              "its bound rises by $")

    # the certificate
    put(stem, "smallest_margin", margin, "the smallest margin is $")
    ratio = bound / cert
    put_group(stem, "bound_over_exact_risk", {"low": float(ratio.min()), "high": float(ratio.max()),
                                              "median": float(np.median(ratio))},
              [". the bound is $", "risk, with median $"])
    tb = np.concatenate([arr(c, "tuned_bound") for c in sorted(rows)])
    tc = np.concatenate([arr(c, "tuned_cert_pop") for c in sorted(rows)])
    th = np.concatenate([arr(c, "tuned_cert_heldout") for c in sorted(rows)])
    put_group(stem, "exact_risk_at_tuned_scale", {"low": float(tc.min()), "high": float(tc.max())},
              "at the tuned scale the exact risk is $")
    put_group(stem, "ratio_at_tuned_scale", {"low": float((tb / tc).min()), "high": float((tb / tc).max())},
              "the ratio there is $")
    gap = float(np.max(np.abs(th - tc)))
    put_group(stem, "held_out_agreement_bound", {"value": ceil_to(gap, 4), "extremum": gap},
              "with the exact risk to within $")

    # the weights
    def med_of(arm: str, key: str) -> list[float]:
        return [float(np.median(arr(f"{arm}:W{W}", key))) for W in WS[1:]]
    dev_ex = med_of("exch", "tuned_max_abs_alpha_dev")
    dev_rg = med_of("hetero", "tuned_max_abs_alpha_dev")
    eff_ex = med_of("exch", "tuned_eff_num_priors")
    put_group(stem, "median_largest_deviation_exchangeable", {"low": min(dev_ex), "high": max(dev_ex)},
              "the median largest deviation from $1/w$ is $")
    put_group(stem, "median_effective_priors_exchangeable", {"W2": eff_ex[0], "W16": eff_ex[-1]},
              "grows from a median of $")
    put_group(stem, "median_largest_deviation_regional", {"low": min(dev_rg), "high": max(dev_rg)},
              "the median largest deviation there is $")
    on_s = [R["R3_weights_near_uniform"]["cells"][f"exch:W{W}"]["dial_median_max_dev_alpha_on_S"]["0.001"] for W in WS[1:]]
    put_group(stem, "median_largest_deviation_chosen_on_S", {"low": min(on_s), "high": max(on_s)},
              "with median largest deviation $")
    cu = {arm: {W: paired(arr(f"{arm}:W{W}", "tuned_bound"), arr(f"{arm}:W{W}", "tuned_bound_uniform"),
                          SEED_CHOSEN_MINUS_UNIFORM[arm] + W) for W in WS[1:]} for arm in ("exch", "hetero")}
    ex_means = [cu["exch"][W][0] for W in WS[1:]]
    put_group(stem, "chosen_minus_uniform_exchangeable", {"low": min(ex_means), "high": max(ex_means)},
              "the bound at uniform weights by $")
    put(stem, "chosen_minus_uniform_regional_W2", cu["hetero"][2][0], "chosen weights raise the bound by $")
    m8, lo8, hi8 = cu["hetero"][8]
    put_group(stem, "chosen_lowers_regional_W8", {"mean": -m8, "ci_near": -hi8, "ci_far": -lo8},
              "at $w = 8$ they lower the bound by $")
    m16, lo16, hi16 = cu["hetero"][16]
    put_group(stem, "chosen_lowers_regional_W16", {"mean": -m16, "ci_near": -hi16, "ci_far": -lo16},
              "they lower it by $")
    put(stem, "control_weight_on_permuted_prior", R["CTL_weight_instrument"]["mean_weight_on_noise_prior"],
        "that prior averages $")
    mc, loc, hic = paired(arr("ctl:W4", "tuned_bound"), arr("ctl:W4", "tuned_bound_uniform"), SEED_CONTROL)
    put_group(stem, "control_chosen_below_uniform", {"mean": -mc, "ci_near": -hic, "ci_far": -loc},
              "the bound at the chosen weights is then $")

    # exchangeable and regional priors
    put_group(stem, "sets_paired_difference_bound", {"value": ceil_to(r4_max, 4), "extremum": r4_max},
              "averages at most $")
    r4_lo = min(r4[f"W{W}"]["ci95"][0] for W in WS[1:])
    r4_hi = max(r4[f"W{W}"]["ci95"][1] for W in WS[1:])
    put_group(stem, "sets_intervals_cover", {"low": floor_to(r4_lo, 4), "low_extremum": r4_lo,
                                             "high": ceil_to(r4_hi, 4), "high_extremum": r4_hi},
              "contains zero and lies between $")
    r4_mde = max(r4[f"W{W}"]["mde"] for W in WS[1:])
    put_group(stem, "sets_detectable_difference_bound", {"value": ceil_to(r4_mde, 4), "extremum": r4_mde},
              "a difference of $")
    spread = [r4[f"W{W}"]["spread_means"][1] / r4[f"W{W}"]["spread_means"][0] for W in WS[1:]]
    put_group(stem, "regional_over_exchangeable_spread", {"low": min(spread), "high": max(spread)},
              "the regional prior means are $")
    er = [r4[f"W{W}"]["effective_rank_means"] for W in WS[1:]]
    put_group(stem, "effective_ranks", {"regional_low": min(e[1] for e in er), "regional_high": max(e[1] for e in er),
                                        "exchangeable_low": min(e[0] for e in er),
                                        "exchangeable_high": max(e[0] for e in er)},
              "the two sets are close, $")


# ── the nested thresholds on a generalized linear null over two real designs ──────────────────

def glm_numbers(main: list[dict], ctl: list[dict], matched: dict, put, put_group) -> None:
    stem = "real-glm-threshold-ladder"

    def M(r: dict) -> dict:
        return r["measurements"]

    th = [M(r)["thresholds_nats"] for r in main]
    spent = np.array([t["spent"] for t in th])
    meas = np.array([t["lyj_meas_mean"] for t in th])
    tab = np.array([t["lyj_tab"] for t in th])
    r_meas, r_tab = meas / spent, tab / spent
    put_group(stem, "published_over_calibrated_measured", {"low": float(r_meas.min()), "high": float(r_meas.max())},
              ["constant its threshold is $", "at the measured constant the published threshold is $"])
    put_group(stem, "published_over_calibrated_tabulated", {"low": float(r_tab.min()), "high": float(r_tab.max())},
              "the factor is $")
    put(stem, "lowest_factor_measured", float(r_meas.min()), "the lowest factor, $")
    S = np.array([r["config"]["S"] for r in main])
    norm = np.array([r["config"]["theta_star_norm"] for r in main])
    scale = np.unique(np.round(norm / S, 12))
    assert scale.size == 1
    put(stem, "planted_parameter_scale", float(scale[0]), "$\\theta_\\star =")

    geo = {}
    for r in main:
        g = r["config"]["design_geometry"]
        geo[(r["config"]["design"], r["config"]["d"])] = g
    bc = [geo[("breast_cancer", d)]["mean_sq_norm"] for d in (2, 5, 10)]
    ct = [geo[("covtype", d)]["mean_sq_norm"] for d in (2, 5, 10)]
    put_group(stem, "mean_squared_row_norm", {"breast_cancer_low": min(bc), "breast_cancer_high": max(bc),
                                              "cover_type_low": min(ct), "cover_type_high": max(ct)},
              "their mean squared norm is $")
    # California housing, left out of the ladder (8 columns, so no d = 10): the mean squared row norm of its
    # design after the same scaling, at d = 2 and 5.
    ca = json.loads(CALIFORNIA_GEOMETRY.read_text(encoding="utf-8"))
    assert (ca["N"], ca["columns"]) == (20640, 8)
    ca_geo = {d: ca["geometry"][f"d{d}"] for d in (2, 5)}
    assert all(g["d"] == d and g["unit_ball_mean_sq_norm"] == d / (d + 2.0) for d, g in ca_geo.items())
    put_group(stem, "california_housing_mean_squared_row_norm", {f"d{d}": g["mean_sq_norm"] for d, g in ca_geo.items()},
              "rows near the origin, with mean squared norm")
    dims = sorted({r["config"]["d"] for r in main})
    put_group(stem, "uniform_ball_mean_squared_norm", {f"d{d}": d / (d + 2) for d in (dims[0], dims[-1])},
              "$d/(d+2)$, which is $")
    put_group(stem, "condition_number_breast_cancer",
              {f"d{d}": geo[("breast_cancer", d)]["second_moment_condition"] for d in (2, 5, 10)},
              "has condition number $")
    cct = [geo[("covtype", d)]["second_moment_condition"] for d in (2, 5, 10)]
    put_group(stem, "condition_number_cover_type", {"low": min(cct), "high": max(cct)},
              "condition number stays between $")
    put(stem, "alpha", main[0]["config"]["alpha"], "on each design at $\\alpha =")
    nn = {(r["config"]["design"], r["config"]["n"]): r["config"]["n_over_N"] for r in main}
    put_group(stem, "sampling_fraction_breast_cancer", {"n100": nn[("breast_cancer", 100)],
                                                        "n1000": nn[("breast_cancer", 1000)]},
              "on breast cancer $n/n$ is $")
    ct_frac = max(v for (des, _), v in nn.items() if des == "covtype")
    put_group(stem, "sampling_fraction_cover_type_bound", {"value": ceil_to(ct_frac, 2), "extremum": ct_frac},
              "on cover type $n/n$ is at most $")

    cov_spent = [M(r)["coverage"]["spent"]["p"] for r in main]
    put_group(stem, "calibrated_coverage", {"low": min(cov_spent), "high": max(cov_spent)},
              "the calibrated member covers $")
    put(stem, "coverage_z_threshold", 3.29, "that is within $")  # the readings' tolerance, in standard errors
    nominal = {M(r)["coverage"][m]["nominal"] for r in main for m in ("spent", "plugin")}
    assert len(nominal) == 1
    put(stem, "nominal_coverage", nominal.pop(), ["standard errors of $", "wholly below $", "covered at exactly $"])

    lip = [M(r)["lipschitz"] for r in main]
    put(stem, "tabulated_over_measured_lipschitz_low", min(x["table1_over_measured"] for x in lip),
        "smaller by a factor of $")
    put_group(stem, "nats_charged_by_tabulated_bound",
              {"low": min(x["nats_charged_to_the_bound"] for x in lip), "high": max(x["nats_charged_to_the_bound"] for x in lip)},
              "accounts for $")
    ex = max(x["route2_max_relative_excess"] for x in lip)
    put_group(stem, "second_search_excess_bound", {"value": ceil_to(ex, 5), "extremum": ex}, "by less than $")

    infl = {r["config"]["is_inflate"] for r in main}
    assert len(infl) == 1
    put(stem, "laplace_proposal_scale", infl.pop() ** 2, "proposal $n(\\hat\\theta_n,")
    put(stem, "laplace_ess_threshold", 0.1, "effective sample size reaches $")  # the instrument's ESS cut
    put(stem, "closed_form_tolerance_nats", 0.001, "standard errors plus $")  # the instrument's additive tolerance
    zref = max(M(r)["mixture_instrument"]["prior_mc_reference"]["max_abs_z"] for r in main)
    put_group(stem, "reference_agreement_bound", {"value": ceil_to(zref, 1), "extremum": zref},
              "agrees with a monte carlo")
    put(stem, "estimability_ess_rule", 0.01, "mean effective sample size is at least $")  # the rung's estimability rule
    cell = next(r for r in main if r["cell_id"] == matched["cell"])
    put(stem, "defensive_ess_at_unresolved_cell", M(cell)["mixture_instrument"]["defensive"]["ess_mean"],
        "the mean effective sample size is $")
    mt = matched["matched"]
    put(stem, "refitted_sampler_ess", mt["ess_mean"], "sampler's mean effective sample size is $")
    put(stem, "refitted_mixture_threshold", mt["mixture_threshold"], "the mixture threshold there is $")
    put(stem, "refitted_mixture_threshold_se", mt["mixture_threshold_se"], "with standard error $")
    zn = matched["reference_check"]["max_abs_z_new"]
    put_group(stem, "refitted_reference_agreement_bound", {"value": ceil_to(zn, 1), "extremum": zn},
              "agrees with the monte carlo")
    mix_ratio, mix_cov = [], []
    for r in main:
        if r["cell_id"] == matched["cell"]:
            mix_ratio.append(mt["mixture_threshold"] / M(r)["thresholds_nats"]["spent"])
            gc = mt["granted_coverage"]
            mix_cov.append(gc["covered"] / gc["of"])
        else:
            assert M(r)["ladder"]["granted_rung_estimable"]
            mix_ratio.append(M(r)["thresholds_nats"]["granted_mean"] / M(r)["thresholds_nats"]["spent"])
            mix_cov.append(M(r)["coverage"]["granted"]["p"])
    put_group(stem, "mixture_over_calibrated", {"low": min(mix_ratio), "high": max(mix_ratio)},
              "and published thresholds, at $")
    put_group(stem, "mixture_member_coverage", {"low": min(mix_cov), "high": max(mix_cov)}, "its member covers $")

    v100 = [M(r)["volume"]["spent"]["fraction_of_ball"] for r in main if r["config"]["n"] == 100]
    put_group(stem, "calibrated_volume_fraction_n100", {"low": min(v100), "high": max(v100)}, "it occupies $")
    vm = [M(r)["volume"]["ratios"]["lyj_meas_over_spent"] for r in main if M(r)["volume"]["ratios"]["lyj_meas_over_spent_reportable"]]
    put_group(stem, "published_over_calibrated_volume", {"low": min(vm), "high": max(vm)},
              "volume at the measured constant is $")
    vp = [M(r)["volume"]["ratios"]["plugin_over_spent"] for r in main if M(r)["volume"]["ratios"]["plugin_over_spent_reportable"]]
    put_group(stem, "bootstrap_over_calibrated_volume", {"low": min(vp), "high": max(vp)},
              "bootstrap member's set is $")

    pl = [M(r)["coverage"]["plugin"] for r in main]
    p = [e["covered"] / e["R"] for e in pl]
    put_group(stem, "bootstrap_member_coverage", {"low": min(p), "high": max(p)}, "on the same replicates. it covers $")
    R_boot = {e["R"] for e in pl}
    assert len(R_boot) == 1
    nb = R_boot.pop()
    nom = M(main[0])["coverage"]["plugin"]["nominal"]
    kmax = max(k for k in range(nb + 1) if wilson(k, nb)[1] < nom)
    put(stem, "expected_intervals_wholly_below", len(main) * float(stats.binom.cdf(kmax, nb, nom)), "about $")
    pp = [M(r)["paired_plugin_vs_oracle"] for r in main]
    sf = [100.0 * x["shortfall"] for x in pp]
    gp = [x["threshold_gap_nats"] for x in pp]
    put_group(stem, "shortfall_points_range", {"low": min(sf), "high": max(sf)}, "the shortfall runs from $")
    put(stem, "shortfall_gap_correlation", float(np.corrcoef(gp, sf)[0, 1]), "the two correlating at $")
    per = {}
    for des in ("breast_cancer", "covtype"):
        idx = [i for i, r in enumerate(main) if r["config"]["design"] == des]
        per[des] = float(np.corrcoef([gp[i] for i in idx], [sf[i] for i in idx])[0, 1])
    put_group(stem, "shortfall_gap_correlation_by_design", {"breast_cancer": per["breast_cancer"], "cover_type": per["covtype"]},
              "the correlation is $")
    top = sorted(range(len(main)), key=lambda i: -sf[i])[:2]
    put_group(stem, "two_largest_shortfalls", {"first": sf[top[0]], "second": sf[top[1]]}, "the two largest shortfalls, $")
    put_group(stem, "two_largest_shortfalls_gap", {"first": gp[top[0]], "second": gp[top[1]]}, "come with thresholds $")
    put(stem, "mcnemar_level", 0.05, "the shortfall at $p <")  # the level of McNemar's exact test

    tot = {"inside": [0, 0, 0, 0.0], "boundary": [0, 0, 0, 0.0], "all": [0, 0, 0, 0.0]}
    all_gap = []
    for r in main:
        bs = M(r)["paired_plugin_vs_oracle"]["boundary_split"]
        sp = M(r)["thresholds_nats"]["spent"]
        b, i = bs["theta_hat_on_boundary"], bs["theta_hat_interior"]
        if b["replicates"] >= 50 and i["replicates"] >= 50:
            for key, g in (("inside", i), ("boundary", b)):
                n = g["replicates"]
                tot[key][0] += n
                tot[key][1] += g["oracle"]["covered"]
                tot[key][2] += g["plugin"]["covered"]
                tot[key][3] += n * (sp - g["plugin_threshold_mean"])
        elif i["replicates"] == 0:
            n = b["replicates"]
            tot["all"][0] += n
            tot["all"][1] += b["oracle"]["covered"]
            tot["all"][2] += b["plugin"]["covered"]
            all_gap.append(M(r)["paired_plugin_vs_oracle"]["threshold_gap_nats"])
    put_group(stem, "boundary_split_threshold_gap",
              {"boundary": tot["boundary"][3] / tot["boundary"][0], "inside": tot["inside"][3] / tot["inside"][0]},
              ["the bootstrap threshold is $", "on boundary fits and $"])
    put_group(stem, "boundary_split_shortfall_points",
              {"boundary": 100.0 * (tot["boundary"][1] - tot["boundary"][2]) / tot["boundary"][0],
               "inside": 100.0 * (tot["inside"][1] - tot["inside"][2]) / tot["inside"][0]},
              "the shortfall is $")
    four = [r for r in main if r["config"]["S"] == 4 and r["config"]["n"] == 1000 and r["config"]["d"] <= 5]
    oc = sum(M(r)["paired_plugin_vs_oracle"]["oracle_covers_plugin_misses"] for r in four)
    po = sum(M(r)["paired_plugin_vs_oracle"]["plugin_covers_oracle_misses"] for r in four)
    n4 = sum(M(r)["coverage"]["plugin"]["R"] for r in four)
    put(stem, "interior_pooled_shortfall_points", 100.0 * (oc - po) / n4, "their pooled shortfall is $")
    g7 = max(abs(x) for x in all_gap)
    put_group(stem, "all_boundary_gap_bound", {"value": ceil_to(g7, 1), "extremum": g7}, "lies within $")
    put(stem, "all_boundary_overcoverage_points", -100.0 * (tot["all"][1] - tot["all"][2]) / tot["all"][0],
        "the bootstrap member covers $")

    ob = [M(r)["coverage"]["spent_on_bootstrap_replicates"]["p"] for r in main]
    put_group(stem, "oracle_coverage_on_bootstrap_replicates", {"low": min(ob), "high": max(ob), "z_threshold": 3.29},
              "the oracle member covers $")
    rel = [M(r)["c1"]["rel_err"] for r in ctl]
    put_group(stem, "control_relative_difference", {"low": min(rel), "high": max(rel)}, "by a relative $")
    ks = min(M(r)["c1"]["ks_pvalue"] for r in ctl)
    put_group(stem, "control_ks_pvalue_bound", {"value": floor_to(ks, 3), "extremum": ks}, "with $p \\ge")
    cf = [M(r)["c1b"]["coverage_at_closed_form"]["p"] for r in ctl]
    put_group(stem, "control_closed_form_coverage", {"low": min(cf), "high": max(cf)}, "the closed-form threshold is $")
    piv = {M(r)["c3"]["pivotal_expectation"] for r in ctl}
    assert len(piv) == 1
    c3 = [M(r)["c3"]["plugin_coverage"] for r in ctl]
    put_group(stem, "control_bootstrap_coverage",
              {"expected": piv.pop(), "low": min(e["p"] for e in c3), "high": max(e["p"] for e in c3),
               "pooled": sum(e["covered"] for e in c3) / sum(e["R"] for e in c3)},
              ["has expected coverage $", "controls, $"])


# ── the geometric pool against the Bonferroni intersection on eight real meta-analyses ────────

def scalar_numbers(ens: list[dict], pairs: list[dict], settings: dict, put, put_group) -> None:
    stem = "real-scalar-pool"
    C = settings["constants"]

    def M(r: dict) -> dict:
        return r["measurements"]

    def pool(r: dict, a: str) -> dict:
        return M(r)["G"]["pools"][a]

    def prec(r: dict) -> np.ndarray:
        return 1.0 / np.asarray(M(r)["G"]["se"], float) ** 2

    pr = np.array([M(r)["ensemble"]["precision_ratio"] for r in ens])
    uni = np.array([pool(r, "uniform")["mean_width_over_bonferroni"] for r in ens])
    share = np.array([prec(r).max() / prec(r).sum() for r in ens])
    neff = np.array([prec(r).sum() ** 2 / (prec(r) ** 2).sum() for r in ens])
    put(stem, "comparable_precision_ratio", C["comparable_max"],
        ["is at most $", "precision ratios of $", "precision ratio at most $", "variance ratio of $", "percent at $"])
    sub = [M(r)["ensemble"]["n_over_N"] for r in ens if r["config"]["kind"] == "sub"]
    put_group(stem, "subset_fraction", {"low": min(sub), "high": max(sub)}, "of it, between $")
    put(stem, "precision_ratio_low", float(pr.min()), "it runs from $")
    put(stem, "matched_level", C["alpha"], "the matched level $\\alpha =")
    cross = crossover(pairs)
    put(stem, "uniform_pool_crossing", cross, ["crossing of one, at $", "crosses one at a variance ratio of $"])
    comp = pr <= C["comparable_max"]
    put_group(stem, "uniform_ratio_comparable", {"low": float(uni[comp].min()), "high": float(uni[comp].max())},
              "its width there is $")
    sharp = pr >= C["sharp_min"]
    umax = float(uni[sharp].max())
    put_group(stem, "uniform_ratio_sharp_bound", {"value": ceil_to(umax, 2), "extremum": umax}, "by factors up to $")
    put(stem, "read_z", C["read_z"], "by more than $")
    put(stem, "rank_correlation_precision_ratio", float(stats.spearmanr(uni, pr).statistic),
        "the width ratio has rank correlation $")
    put(stem, "rank_correlation_largest_share", float(stats.spearmanr(uni, share).statistic),
        "share of the total precision is $")
    put(stem, "largest_share_threshold", 0.9, "where the share exceeds $")  # the split of the descriptive count

    iv = np.array([pool(r, "inverse-variance")["mean_width_over_bonferroni"] for r in ens])
    g_iv = np.array([pool(r, "inverse-variance")["mean_width_over_bonferroni"] for r in pairs])
    both = np.concatenate([iv, g_iv])
    put(stem, "inverse_variance_least_reduction_pct", PCT * (1.0 - float(both.max())), "variance ratios, by $")
    g_ivref = {M(r)["variance_ratio"]: pool(r, "inverse-variance")["mean_width_over_reference"] for r in pairs}
    put(stem, "two_study_excess_equal_variances_pct", PCT * (g_ivref[1.0] - 1.0), "the excess is $")
    put_group(stem, "two_study_excess_pct", {"ratio_38": PCT * (g_ivref[38.0] - 1.0), "ratio_128": PCT * (g_ivref[128.0] - 1.0)},
              ["it falls to $", "$ and to $"])
    ivref = np.array([pool(r, "inverse-variance")["mean_width_over_reference"] for r in ens])
    put(stem, "ensemble_excess_low_pct", PCT * (float(ivref.min()) - 1.0), "the excess runs from $")
    put(stem, "excess_rank_correlation_effective_studies", float(stats.spearmanr(ivref, neff).statistic),
        "(rank correlation $")
    ise = [pool(r, "inverse-sd")["mean_width"] / pool(r, "inverse-variance")["mean_width"] - 1.0 for r in ens + pairs]
    dev = PCT * float(np.max(np.abs(ise)))
    put_group(stem, "inverse_se_within_bound_pct", {"value": ceil_to(dev, 1), "extremum": dev}, "gives mean widths within $")

    I2 = np.array([M(r)["ensemble"]["real_estimates"]["I2"] for r in ens])
    put(stem, "largest_I2", float(I2.max()), "$i^2$ up to $")
    Q = np.array([M(r)["ensemble"]["real_estimates"]["Q"] for r in ens])
    rho = [float(stats.spearmanr(np.array([M(r)["R"][c]["empty"] for r in ens], float), Q).statistic)
           for c in ("bonferroni-intersection", "uniform", "inverse-variance", "inverse-sd")]
    put_group(stem, "emptiness_rank_correlation_Q", {"low": min(rho), "high": max(rho)}, "(rank correlations $")
    ok = [r for r in ens if not M(r)["R"]["inverse-variance"]["empty"] and not M(r)["R"]["bonferroni-intersection"]["empty"]]
    exc = [r for r in ok if M(r)["R"]["inverse-variance"]["width"] >= M(r)["R"]["bonferroni-intersection"]["width"]]
    put(stem, "exceptions_bonferroni_realized_over_mean",
        float(np.median([M(r)["R"]["bonferroni-intersection"]["width"] / M(r)["G"]["bonferroni-intersection"]["mean_width"]
                         for r in exc])),
        "there is a median $")
    put(stem, "exceptions_pool_realized_over_mean",
        float(np.median([M(r)["R"]["inverse-variance"]["width"] / pool(r, "inverse-variance")["mean_width"] for r in exc])),
        "for the pool the median is $")
