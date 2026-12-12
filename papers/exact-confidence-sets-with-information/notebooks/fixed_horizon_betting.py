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
# # Fixed-horizon betting, the margin of the maximal inequality, and the split of the level
#
# This notebook draws the figures, writes the results tables and records the numbers of four
# parts of the paper's evaluation appendix: the fixed-horizon betting comparators read on the
# ledger (from "The fixed-horizon betting comparators on the ledger" to the end of that
# section), "The margin the maximal inequality leaves", "The overshoot at the first crossing,
# law by law" and "Three shares of the nominal level". It reads only the stored results in
# `../results/fixed_horizon_betting/`; it runs no experiment and needs no GPU. It finishes in
# under a minute on a CPU.
#
# Figures go to `../figures/fixed_horizon_betting/`, saved without a timestamp, so a rerun with
# the versions pinned in `../requirements.txt` writes the same bytes. Each table goes to
# `../tables/fixed_horizon_betting/` as its `tabular` alone. Every number the paper prints in
# these parts is written to `../results/numbers_fixed_horizon_betting.json` at full precision,
# with the words printed just before it (`at`) and the part of the paper that prints it (`_in`),
# so a value counts only where the paper reports it.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from scipy import stats  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))
import fixed_horizon_betting_laws as laws  # noqa: E402
import fixed_horizon_betting_surrogate as surrogate  # noqa: E402

TOPIC = "fixed_horizon_betting"
RES = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
TAB = ROOT / "tables" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/<topic>/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_rows(name: str) -> list[dict]:
    """Stored per-cell rows (JSON lines), in the order the run wrote them."""
    text = (RES / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def save_pdf(fig, name: str, dpi: float | None = None) -> None:
    kw = {"dpi": dpi} if dpi is not None else {}
    fig.savefig(FIG / name, metadata={"CreationDate": None}, **kw)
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


# Where the text states a bound ("within", "below", "at most") or a range it says covers a set of
# values ("stays between", "between ... and ..."), the recorded value is the measured extremum rounded
# toward the bound at the printed precision, with the extremum itself beside it (`extremum`, or
# `low_extremum` and `high_extremum` for a range).
def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'exceeds' or 'at least'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'within' or 'at most'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


S_BM = "bounded-mean-general-observations"
S_DEF = "ville-overshoot-deficit"
S_LED = "ville-overshoot-ledger"
S_RAND = "randomized-versus-exact-threshold"

h2h = load("gaussian_efficient_head_to_head.json")
cert = load("certified_threshold_on_gaussian_efficient.json")
star = load("target_recalculation_accounting.json")
ext = load("extremal_bet.json")
enum = load("exact_enumeration_symmetric_binary.json")
rungs = load_rows("real_column_moment_rungs.jsonl")
audit = load("surrogate_threshold_two_point_audit.json")
deficit = load("ville_deficit.json")
paired = load("ville_deficit_paired_endpoints.json")
ledger = load("overshoot_ledger.json")
certificate = load("overshoot_threshold_certificate.json")
split = load("level_split.json")
controls = load("level_split_simulation_controls.json")
with gzip.open(RES / "california_housing_columns.json.gz", "rt", encoding="utf-8") as fh:
    columns = json.load(fh)

# %% [markdown]
# ## The fixed-horizon betting comparators on the ledger
#
# Four measurements: the Gaussian-efficient (GE) interval against the composition, the
# certified threshold composed onto the GE statistic, target recalculation read the same way,
# and the extremal bet on the two-point experiment. Then the higher moment rungs on the real
# columns, the variance-matched surrogate threshold and the cost of certifying it.

# %%
LAWS = [("Bernoulli(.5)", r"Bernoulli$(\tfrac12)$"), ("Bernoulli(.1)", r"Bernoulli$(\tfrac1{10})$"),
        ("Beta(1,1)", r"Beta$(1,1)$"), ("Beta(10,30)", r"Beta$(10,30)$")]
HORIZONS = ["25", "100", "300", "1000"]
alpha_bm = float(ext["alpha"])
reps_bm = int(ext["reps"])
put(S_BM, "level", alpha_bm, ["replicates per configuration at $\\alpha =", "at the single level $\\alpha ="])
# The binomial standard error of a coverage estimate near the nominal level at 500 replicates.
put(S_BM, "coverage_standard_error", math.sqrt(alpha_bm * (1 - alpha_bm) / reps_bm),
    "has a standard error of about")

# Exact coverage at n = 25 on the symmetric binary law, every one of the 2^25 samples enumerated.
assert enum["paths_enumerated"] == 2 ** 25
put(S_BM, "enumerated_coverage_randomized", enum["coverage_randomized_per_path_pair"], "a coverage of exactly")
put(S_BM, "enumerated_coverage_deterministic", enum["coverage_deterministic"], "and the deterministic one")

# The anchor's own control, at the anchor's level: the product bet's limiting width ratio to Wald.
eff = h2h["efficiency_control"]
delta = float(eff["delta"])
product_limit = math.sqrt(2 * math.log(2 / delta)) / stats.norm.ppf(1 - delta / 2)
assert abs(product_limit - eff["product_predicted_asymptote"]) < 1e-12
put(S_BM, "anchor_control_level", delta, "at the anchor's level $\\alpha =")
put(S_BM, "product_bet_limiting_ratio", product_limit, "z_{\\alpha/2} =")
eff_rows = {int(r["n"]): r for r in eff["rows"]}
put_group(S_BM, "product_bet_ratio_to_wald", {"n500": eff_rows[500]["product_ratio"],
                                               "n2000": eff_rows[2000]["product_ratio"]}, "measured ratios of")
put(S_BM, "gaussian_efficient_ratio_to_wald_n2000_deterministic", eff_rows[2000]["ge_det_ratio"], "ratios fall to")
put(S_BM, "gaussian_efficient_ratio_to_wald_n2000_randomized", eff_rows[2000]["ge_rand_ratio"],
    "under the deterministic calibration and")

# The control table: each bet's width over Wald at the anchor's level, at both horizons.
ctl = {int(r["n"]): r for r in star["control"]}
assert all(ctl[n]["ordering_ok"] for n in ctl)
write_table("wald_width_control.tex", "\n".join([
    r"\begin{tabular}{@{}lrr@{}}",
    r"\toprule",
    r"bet & $n = 500$ & $n = 2000$ \\",
    r"\midrule",
    rf"product bet & ${ctl[500]['product']:.3f}$ & ${ctl[2000]['product']:.3f}$ \\",
    rf"target recalculation & ${ctl[500]['star']:.3f}$ & ${ctl[2000]['star']:.3f}$ \\",
    rf"Gaussian-efficient bet & ${ctl[500]['ge']:.3f}$ & ${ctl[2000]['ge']:.3f}$ \\",
    r"\bottomrule",
    r"\end{tabular}",
]))

# %% [markdown]
# ### The certified threshold on the GE statistic, and target recalculation on the ledger
#
# The budget left over by the two-point adversary is the Markov cap minus the certified
# threshold, floored at zero, read per candidate mean and side.

# %%
def median_left_over(by_n: dict) -> float:
    cap = float(by_n["cap"])
    left = [max(cap - c, 0.0) for pair in by_n["certified"].values() for c in pair]
    return float(np.median(left))


ge_left_100 = median_left_over(cert["by_n"]["100"])
ge_left_300 = median_left_over(cert["by_n"]["300"])
assert abs(ge_left_100 - cert["by_n"]["100"]["net_recovery_nats"]["median"]) < 1e-12
assert abs(ge_left_300 - cert["by_n"]["300"]["net_recovery_nats"]["median"]) < 1e-12
put(S_BM, "ge_certified_median_left_over_n100", ge_left_100,
    ["sample by construction. a median", "candidate means, against"])
put(S_BM, "ge_certified_median_left_over_n300", ge_left_300, "two-point adversary at $n = 100$, and")
put_group(S_BM, "monte_carlo_margins", {"monte_carlo": cert["margins"]["mc"], "search": cert["margins"]["search"]},
          "with margins of")
recalc = star["composition"]["100"]["recovery_nats"]
assert len(recalc) == 19
put(S_BM, "recalculating_certified_median_left_over_n100", float(np.median(recalc)),
    "the composition finds a median")

# %% [markdown]
# ### The extremal bet
#
# The table reads the mean-and-variance rung (the two-point bet) against the GE interval on
# matched paths, under the deterministic and the randomized terminal inversion.

# %%
cp_gap = max(float(c["max_abs_endpoint_diff_vs_CP"]) for c in ext["control"])
put(S_BM, "range_only_clopper_pearson_gap", cp_gap, "clopper--pearson endpoints to within")
cont = [ext["by_n"][n][law]["matched_rand"]["ratio"] for n in HORIZONS for law in ("Beta(1,1)", "Beta(10,30)")]
# "Stays between": a range that covers the eight ratios, its ends rounded outward at three decimals.
put_group(S_BM, "continuous_law_ratio_covering_range",
          {"low": floor_to(min(cont), 3), "high": ceil_to(max(cont), 3),
           "low_extremum": min(cont), "high_extremum": max(cont)}, "the ratio stays between")
# "Matches it to within 0.7 percent on the continuous laws": the largest deviation of the eight ratios from
# one, in percent, rounded up at one decimal (an upper bound), with the extremum beside it.
cont_deviation_pct = 100.0 * max(abs(1.0 - r) for r in cont)
put_group(S_BM, "continuous_law_within_pct_bound",
          {"value": ceil_to(cont_deviation_pct, 1), "extremum": cont_deviation_pct}, "matches it to within $")
# The level of the coverage band (the stored bands are 95 percent Wilson intervals).
put(S_BM, "coverage_band_level", 0.95, "has its whole")
low_cell = ext["by_n"]["100"]["Beta(10,30)"]["coverage_mc"]["eb_ext_rand"]
put(S_BM, "range_only_rung_coverage_beta_10_30_n100", low_cell["mean"], "rung on beta$(10,30)$ at $n = 100$ at")
put_group(S_BM, "range_only_rung_band_beta_10_30_n100",
          {"low": low_cell["wilson95"][0], "high": low_cell["wilson95"][1]}, "with band $[")

rows = []
for i, n in enumerate(HORIZONS):
    if i:
        rows.append(r"    \addlinespace[1pt]")
    for j, (key, label) in enumerate(LAWS):
        c = ext["by_n"][n][key]
        cov = c["coverage_mc"]
        head = f"${n}$" if j == 0 else ""
        rows.append(
            f"    {head} & {label} & ${c['matched_det']['ratio']:.3f}$ & ${c['matched_rand']['ratio']:.4f}$ & "
            f"${c['pathwise_2pt_rand_narrower_matched']:.2f}$ & ${cov['eb_2pt_det']['mean']:.3f}$ & "
            f"${cov['eb_2pt_rand']['mean']:.3f}$ & ${cov['ge_rand']['mean']:.3f}$ \\\\")
write_table("extremal_bet_against_gaussian_efficient.tex", "\n".join([
    r"  \begin{tabular}{@{}rlrrrrrr@{}}",
    r"    \toprule",
    r"    $n$ & law & det & rand & paths narrower & cov.\ ext.\ det & cov.\ ext.\ rand & cov.\ GE rand \\",
    r"    \midrule",
    *rows,
    r"    \bottomrule",
    r"  \end{tabular}",
]))


def lattice_reduction_pct(n: str, key: str) -> float:
    """Percent by which the extremal bet's mean width falls below the GE interval's."""
    return 100.0 * (1.0 - 1.0 / ext["by_n"][n][key]["matched_rand"]["ratio"])


# The text prints the reduction on the two lattice laws, Bernoulli(1/2) then Bernoulli(1/10), at
# n = 25 and at n = 1000, each from the stored ratio at full precision.
assert [key for key, _ in LAWS[:2]] == ["Bernoulli(.5)", "Bernoulli(.1)"]
put_group(S_BM, "lattice_width_reduction_pct_n25",
          {"bernoulli_half": lattice_reduction_pct("25", "Bernoulli(.5)"),
           "bernoulli_tenth": lattice_reduction_pct("25", "Bernoulli(.1)")}, "gaussian-efficient interval's by $")
put_group(S_BM, "lattice_width_reduction_pct_n1000",
          {"bernoulli_half": lattice_reduction_pct("1000", "Bernoulli(.5)"),
           "bernoulli_tenth": lattice_reduction_pct("1000", "Bernoulli(.1)")},
          "bernoulli$(\\tfrac1{10})$, and by $")

# %% [markdown]
# ### The higher moment rungs, on eight real columns
#
# The second rung's width over the third's, and the GE interval's over the third's, under the
# randomized inversion with one uniform pair per path, at n = 25 and n = 100.

# %%
assert len(rungs) == 16
r2r3 = [r["r2_over_r3_rand_interp"]["ratio"] for r in rungs]
ger3 = [r["ge_over_r3_rand_interp"]["ratio"] for r in rungs]
put_group(S_BM, "real_rung2_over_rung3_range", {"low": min(r2r3), "high": max(r2r3)}, "over the third's lies between")
# "To within ... percent on every column": an upper bound on the largest deviation, rounded up at two
# decimals.
r2r3_deviation_pct = 100.0 * max(abs(1.0 - v) for v in r2r3)
put_group(S_BM, "real_rung3_returns_rung2_within_pct_bound",
          {"value": ceil_to(r2r3_deviation_pct, 2), "extremum": r2r3_deviation_pct},
          "the second rung's interval to within")
# The largest skewness among the eight columns: average occupancy, read from the column itself.
put(S_BM, "average_occupancy_skewness", stats.skew(np.asarray(columns["average_occupancy"])),
    "the column of skewness")
put_group(S_BM, "real_ge_over_rung3_range", {"low": min(ger3), "high": max(ger3)},
          "over the third rung's lies between $")

# %% [markdown]
# ### The variance-matched surrogate threshold, audited on two-point laws
#
# The regularized member's exact coverage at the true mean, minimized over the sweep of
# two-point laws by jump size and expected jump count, at each true mean and horizon.

# %%
cells = audit["audit"]
means = sorted({float(c["m0"]) for c in cells})
assert len(means) == 6
put_group(S_BM, "audit_true_mean_range", {"low": means[0], "high": means[-1]}, "six true means from")
by_n: dict[int, list] = {}
for c in cells:
    by_n.setdefault(int(c["n"]), []).append(c)
worst_mean = {n: min(cs, key=lambda c: c["worst"]["coverage"])["m0"] for n, cs in by_n.items()}
assert len(set(worst_mean.values())) == 1
put(S_BM, "audit_mean_of_the_worst_case", next(iter(worst_mean.values())),
    ["each time at a mean of", "holds it below", "\\textbf{at a mean of", "at the true mean"])
# "At every mean and horizon some two-point law holds it below": an upper bound on the largest
# worst-case coverage, rounded up at two decimals.
worst_coverage_largest = max(c["worst"]["coverage"] for c in cells)
put_group(S_BM, "audit_worst_coverage_upper_bound",
          {"value": ceil_to(worst_coverage_largest, 2), "extremum": worst_coverage_largest}, "holds it below")
worst_low_mean = {n: min(c["worst"]["coverage"] for c in cs if abs(c["m0"] - means[0]) < 1e-12)
                  for n, cs in by_n.items()}
write_table("surrogate_two_point_audit.tex", "\n".join([
    r"\begin{tabular}{@{}cccc@{}}",
    r"\toprule",
    r"$n = 25$ & $n = 100$ & $n = 300$ & $n = 1000$ \\",
    r"\midrule",
    " & ".join(f"${worst_low_mean[n]:.2f}$" for n in (25, 100, 300, 1000)) + r" \\",
    r"\bottomrule",
    r"\end{tabular}",
]))
# On the sample with no jump, the statistic against the member's threshold at the floor variance.
w100 = next(c for c in cells if int(c["n"]) == 100 and abs(c["m0"] - means[0]) < 1e-12)["worst"]
nj = surrogate.no_jump_reading(100, means[0], w100["a"], w100["b"], w100["p_up"])
assert abs(nj["regularized_variance"] - 1 / (4 * 101)) < 1e-15 and not nj["accepted"]
print("no-jump sample at n = 100:", nj)
put_group(S_BM, "no_jump_statistic_and_threshold_n100", {"statistic": nj["statistic"], "threshold": nj["threshold"]},
          "quantile at that variance,")

# The cost of certifying: the certified variance interval's level and the remaining level.
alpha_cert = float(audit["alpha_cert"])
put(S_BM, "certification_level", alpha_cert, "\\alpha_{\\mathrm{cert}} =")
put(S_BM, "remaining_level", float(audit["alpha"]) - alpha_cert, "quantile at the remaining")

# %% [markdown]
# ## The margin the maximal inequality leaves
#
# The bounded-mean ledger on binary observations: the Markov threshold against the calibrated
# threshold, at the sample size and uniformly over t <= n, from the exact lattice law; then the
# anytime-valid intervals compared like with like, over 1200 replicates on paired draws.

# %%
alpha_def = float(deficit["alpha"])
nat = deficit["results"]["nat_ledger"]
NULLS = [(n, m) for n in (25, 50, 100) for m in ("0.05", "0.1", "0.25", "0.5")]
markov_nats = math.log(1 / alpha_def)
assert all(abs(nat[f"n{n}_m{m}"]["ville_markov_threshold_nats"] - markov_nats) < 1e-12 for n, m in NULLS)
put(S_DEF, "markov_threshold_nats", markov_nats, "\\log(1/\\alpha)=")
put(S_DEF, "level", alpha_def, ["at every null, $\\alpha =", "intervals at $\\alpha="])
fixed_cov = [nat[f"n{n}_m{m}"]["coverage_delivered_at_ville_fixed_n"] for n, m in NULLS]
fixed_rec = [nat[f"n{n}_m{m}"]["nats_recovered_fixed_n"] for n, m in NULLS]
any_cov = [nat[f"n{n}_m{m}"]["coverage_delivered_at_ville_anytime"] for n, m in NULLS]
any_rec = [nat[f"n{n}_m{m}"]["nats_recovered_anytime"] for n, m in NULLS]
put_group(S_DEF, "markov_coverage_at_n_range", {"low": min(fixed_cov), "high": max(fixed_cov)},
          "returns coverage between")
put(S_DEF, "nominal_coverage", 1 - alpha_def, "against a nominal")
put_group(S_DEF, "calibrated_below_markov_at_n_range", {"low": min(fixed_rec), "high": max(fixed_rec)},
          "calibrated threshold sits between")
put_group(S_DEF, "markov_coverage_uniform_range", {"low": min(any_cov), "high": max(any_cov)},
          "coverage runs between")
put_group(S_DEF, "nats_remaining_uniform_range", {"low": min(any_rec), "high": max(any_rec)}, "and between")

rows = []
for i, (n, m) in enumerate(NULLS):
    if i and m == "0.05":
        rows.append(r"    \addlinespace[1pt]")
    r = nat[f"n{n}_m{m}"]
    rows.append(f"    ${n}$ & ${m}$ & ${r['exact_fixed_n_threshold_nats']:.3f}$ & ${r['nats_recovered_fixed_n']:.3f}$ & "
                f"${r['coverage_delivered_at_ville_fixed_n']:.4f}$ & ${r['exact_anytime_threshold_nats']:.3f}$ & "
                f"${r['nats_recovered_anytime']:.3f}$ & ${r['coverage_delivered_at_ville_anytime']:.4f}$ \\\\")
write_table("ville_threshold_deficit.tex", "\n".join([
    r"  \begin{tabular}{@{}rr rrr rrr@{}}",
    r"    \toprule",
    r"    & & \multicolumn{3}{c}{at the sample size $n$}",
    r"      & \multicolumn{3}{c}{uniformly over $t\le n$} \\",
    r"    \cmidrule(lr){3-5}\cmidrule(lr){6-8}",
    r"    $n$ & $m$ & threshold & recovered & delivered",
    r"              & threshold & recovered & delivered \\",
    r"    \midrule",
    *rows,
    r"    \bottomrule",
    r"  \end{tabular}",
]))

# %%
widths = deficit["results"]["widths"]
CONFIGS = [(n, p) for n in (25, 50, 100) for p in ("0.1", "0.3", "0.5")]
rows, prpl, hedged = [], {}, {}
for i, (n, p) in enumerate(CONFIGS):
    if i and p == "0.1":
        rows.append(r"    \addlinespace[1pt]")
    w = widths[f"n{n}_p{p}"]
    lv = w["ledger_ville"]["E_width"]
    prpl[(n, p)] = w["prpl_eb_cs"]["E_width"] / lv
    hedged[(n, p)] = w["hedged_cs"]["E_width"] / lv
    rows.append(f"    ${n}$ & ${p}$ & ${lv:.4f}$ & ${w['ledger_ville']['coverage']:.4f}$ & ${prpl[(n, p)]:.3f}$ & "
                f"${hedged[(n, p)]:.3f}$ & ${w['ledger_exact']['E_width']:.4f}$ & ${w['ledger_exact']['coverage']:.4f}$ \\\\")
write_table("anytime_bounded_mean_widths.tex", "\n".join([
    r"  \begin{tabular}{@{}rr cc rr cc@{}}",
    r"    \toprule",
    r"    & & \multicolumn{4}{c}{ledger at $\log(1/\alpha)$, valid over all $n$}",
    r"      & \multicolumn{2}{c}{exact, horizon $n$} \\",
    r"    \cmidrule(lr){3-6}\cmidrule(lr){7-8}",
    r"    $n$ & $\mu$ & width & coverage & PrPl-EB & hedged & width & coverage \\",
    r"    \midrule",
    *rows,
    r"    \bottomrule",
    r"  \end{tabular}",
]))
put_group(S_DEF, "prpl_eb_over_ledger_range", {"low": min(prpl.values()), "high": max(prpl.values())},
          "in all nine configurations, by")
narrower = {k: 100 * (v - 1) for k, v in hedged.items() if v > 1}
wider = {k: 100 * (1 - v) for k, v in hedged.items() if v < 1}
assert len(narrower) == 7 and sorted(wider) == [(50, "0.1"), (100, "0.1")]
put_group(S_DEF, "ledger_narrower_than_hedged_pct_range", {"low": min(narrower.values()), "high": max(narrower.values())},
          "configurations by between")
put(S_DEF, "losing_configuration_mean", float(next(iter(wider))[1]), "with $\\mu=")
put_group(S_DEF, "ledger_wider_than_hedged_pct", {"n50": wider[(50, "0.1")], "n100": wider[(100, "0.1")]},
          "$\\mu=0.1$) by")

# The paired standard error and the endpoint split come from a replay of the run's own draws.
pe = {(int(r["n"]), r["mu"]): r for r in paired["rows"]}
assert all(pe[k]["banked_mean_match"] for k in pe)
for (n, p), v in hedged.items():
    if (n, float(p)) in pe:
        assert abs(pe[(n, float(p))]["hedged_over_ledger"] - v) < 5e-6
put_group(S_DEF, "paired_standard_error_of_ratio_pct", {"n50": 100 * pe[(50, 0.1)]["paired_se_of_ratio"],
                                                        "n100": 100 * pe[(100, 0.1)]["paired_se_of_ratio"]},
          "standard error of the width ratio is")
put_group(S_DEF, "hedged_upper_endpoint_lower_pct", {
    "n50": pe[(50, 0.1)]["upper_endpoint_lower_pct_of_ledger_width"],
    "n100": pe[(100, 0.1)]["upper_endpoint_lower_pct_of_ledger_width"]}, "sequence ends lower by")
put_group(S_DEF, "hedged_lower_endpoint_lower_pct", {
    "n50": -pe[(50, 0.1)]["lower_endpoint_higher_pct_of_ledger_width"],
    "n100": -pe[(100, 0.1)]["lower_endpoint_higher_pct_of_ledger_width"]}, "also sits lower, by")
# The caption's standard error of the hedged ratio, over the configurations the replay covers: the mean
# at which it covers every horizon, the one more mean it covers at n = 25, and an upper bound on the
# largest paired standard error, rounded up at the printed precision, with the extremum beside it.
every_n = sorted({mu for (_, mu) in pe if all((m, mu) in pe for m in (25, 50, 100))})
more_at_25 = sorted({mu for (n, mu) in pe if n == 25} - set(every_n))
assert every_n == [0.1] and more_at_25 == [0.3] and len(pe) == 4
put(S_DEF, "paired_standard_error_mean_every_horizon", every_n[0], "at $\\mu =")
put(S_DEF, "paired_standard_error_mean_also_at_n25", more_at_25[0], "with $\\mu =")
paired_se_largest = max(r["paired_se_of_ratio"] for r in pe.values())
put_group(S_DEF, "hedged_ratio_paired_standard_error_bound",
          {"value": ceil_to(paired_se_largest, 3), "extremum": paired_se_largest},
          "paired standard error of at most $")

# %% [markdown]
# ## The overshoot at the first crossing, law by law
#
# Every value below is an exact lattice computation (finite convolution with absorption), read
# from the stored run. The largest upward step of each increment law is a property of the law:
# its largest atom after normalization to unit variance, built here from the same constructors.

# %%
COL = {"rademacher": "#0072B2", "skewed_p0.10": "#E69F00",
       "skewed_p0.02": "#D55E00", "ca_houseage": "#009E73"}
PRETTY = {"rademacher": "symmetric two-point",
          "skewed_p0.10": "two-point, $p=0.10$",
          "skewed_p0.02": "two-point, $p=0.02$",
          "ca_houseage": "dwelling age (real)"}
SHORT = {"rademacher": "two-point", "uniform_21": "uniform", "ca_houseage": "age",
         "skewed_p0.10": "$p{=}0.10$", "gauss_lattice": "Gaussian",
         "ca_medinc": "income", "skewed_p0.02": "$p{=}0.02$"}
REAL = {"ca_houseage", "ca_medinc"}
# The largest mass-conservation defect over every row of the run is 3.7e-12, so values of
# R_N at or below 4e-12 are not resolved and are drawn at the floor.
FLOOR = 4e-12
FS = 8

built = laws.build_laws(np.asarray(columns["house_age"]), np.asarray(columns["median_income"]))
up = {k: laws.largest_upward_step(v) for k, v in built.items()}
d = ledger
fig = plt.figure(figsize=(6.5, 5.1))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.1], hspace=0.55, wspace=0.34)
ax_a = fig.add_subplot(gs[0, :])
ax_b = fig.add_subplot(gs[1, 0])
ax_c = fig.add_subplot(gs[1, 1])

# (a) the overshoot across laws
print("panel (a): largest upward step, Delta_tau (horizon 1280)")
rows_a = sorted((up[k], k, r["delta_tau"]) for k, r in d["laws"].items())
for x, k, y in rows_a:
    real = k in REAL
    ax_a.plot(x, y, "o", ms=5.5, color="#009E73" if real else "#0072B2",
              mfc="white" if real else None, mew=1.4)
    ax_a.annotate(SHORT[k], (x, y), xytext=(6, -3), textcoords="offset points", fontsize=FS)
    print(f"  {k:14s} up {x:6.3f}  Delta_tau {y:.6f}")
ys = [r[2] for r in rows_a]
increasing = bool(np.all(np.diff(ys) > 0))
print("  Delta_tau increasing in the largest upward step:", increasing)
ax_a.set_xlim(0, 8.2)
ax_a.set_xlabel("largest upward step of the increment law (standard deviations)", fontsize=FS)
ax_a.set_ylabel(r"overshoot $\Delta_\tau$", fontsize=FS)
ax_a.set_title("(a) seven laws at one temperature; open markers are real columns", fontsize=FS + 0.5, loc="left")

# (b) the surviving mass against the horizon
for law, rs in d["horizon_sweep"].items():
    n = np.array([r["N"] for r in rs], dtype=float)
    r_n = np.array([r["residual_survival"] for r in rs])
    above = r_n > FLOOR
    ax_b.plot(n[above], r_n[above], "-o", ms=3.4, lw=1.3, color=COL[law], label=PRETTY[law])
    ax_b.plot(n[~above], np.full((~above).sum(), FLOOR), "o", ms=3.4, mfc="white", mec=COL[law])
ax_b.axhspan(1e-16, FLOOR, color="0.9", zorder=0)
ax_b.text(0.98, 0.16, "numerical floor", transform=ax_b.transAxes, fontsize=FS, color="0.35", ha="right")
ax_b.set_xscale("log", base=2)
ax_b.set_yscale("log")
ax_b.set_ylim(1e-15, 3.0)
ax_b.set_xticks([40, 160, 640, 2560])
ax_b.set_xticklabels(["40", "160", "640", "2560"], fontsize=FS)
ax_b.set_xlabel(r"horizon $N$", fontsize=FS)
ax_b.set_ylabel(r"surviving mass $R_N$", fontsize=FS)
ax_b.set_title("(b) surviving mass against the horizon", fontsize=FS + 0.5, loc="left")
ax_b.legend(fontsize=FS, frameon=False, loc="lower left", handlelength=1.6)

# (c) refinement at fixed total time
print("panel (c): refinement slopes of log Delta_tau on log m")
slopes = {}
for law, rs in d["refinement"].items():
    m = np.array([r["m"] for r in rs], dtype=float)
    dt = np.array([r["delta_tau"] for r in rs])
    slope, icpt = np.polyfit(np.log(m), np.log(dt), 1)
    slopes[law] = float(slope)
    print(f"  {law:14s} slope {slope:+.4f}  (Delta_tau {dt[0]:.6f} at m=1 -> {dt[-1]:.6f} at m={int(m[-1])})")
    ax_c.plot(m, dt, "o", ms=3.8, color=COL[law], label=PRETTY[law])
    mm = np.array([m[0], m[-1]])
    ax_c.plot(mm, np.exp(icpt) * mm ** slope, "-", lw=1.0, color=COL[law], alpha=0.85)
    ax_c.text(m[-1] * 1.1, dt[-1], f"{slope:.2f}", fontsize=FS, color=COL[law], va="center")
m0 = np.array([1.0, 16.0])
ax_c.plot(m0, 0.24 * m0 ** -0.5, "--", lw=0.9, color="0.4")
ax_c.text(1.55, 0.215, r"slope $-1/2$", fontsize=FS, color="0.35")
ax_c.set_xscale("log", base=2)
ax_c.set_yscale("log")
ax_c.set_xlim(0.8, 28)
ax_c.set_xticks([1, 2, 4, 8, 16])
ax_c.set_xticklabels(["1", "2", "4", "8", "16"], fontsize=FS)
ax_c.set_xlabel(r"sub-increments per observation $m$", fontsize=FS)
ax_c.set_ylabel(r"overshoot $\Delta_\tau$", fontsize=FS)
ax_c.set_title("(c) refinement at fixed total time", fontsize=FS + 0.5, loc="left")
ax_c.legend(fontsize=FS, frameon=False, loc="lower left", handlelength=1.2)

for a in (ax_a, ax_b, ax_c):
    a.tick_params(which="both", labelsize=FS)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.subplots_adjust(left=0.1, right=0.97, top=0.94, bottom=0.09)
save_pdf(fig, "overshoot_ledger.pdf", dpi=220)

# %%
alpha_led = float(d["alpha"])
L = d["laws"]
defects = ([r["mass_defect"] for r in L.values()]
           + [r["mass_defect"] for rs in d["horizon_sweep"].values() for r in rs]
           + [r["mass_defect"] for rs in d["refinement"].values() for r in rs])
put(S_LED, "largest_mass_conservation_defect", max(defects), "departure from one is at most")
put(S_LED, "level", alpha_led, "/\\sqrt{40}$ at $\\alpha =")
# The up-probabilities of the two skewed two-point laws, read from the stored law names.
p_up = {k: float(k.split("_p")[1]) for k in L if k.startswith("skewed_p")}
put_group(S_LED, "two_point_up_probabilities", {"p_0_10": p_up["skewed_p0.10"], "p_0_02": p_up["skewed_p0.02"]},
          ["up-probability $p =", "for the law with $p =", "two-point law with $p =", "two-point laws with $p =",
           "and $p =", "on the law with $p ="])
put(S_LED, "overshoot_symmetric_two_point", L["rademacher"]["delta_tau"], "the overshoot runs from")
put(S_LED, "overshoot_two_point_p_0_02", L["skewed_p0.02"]["delta_tau"], "on symmetric two-point increments to")
pq = p_up["skewed_p0.02"]
put(S_LED, "skewness_two_point_p_0_02", (1 - 2 * pq) / math.sqrt(pq * (1 - pq)), "(skewness")
put(S_LED, "overshoot_spread_factor", L["skewed_p0.02"]["delta_tau"] / L["rademacher"]["delta_tau"], "a factor of")
attained = [100 * r["level_attained_fraction"] for r in L.values()]
put_group(S_LED, "markov_attains_pct_range", {"low": min(attained), "high": max(attained)},
          "markov threshold attains between")
assert increasing
put(S_LED, "overshoot_dwelling_age", L["ca_houseage"]["delta_tau"], "inside that ordering, at")
put(S_LED, "overshoot_median_income", L["ca_medinc"]["delta_tau"], "for dwelling age and")
put_group(S_LED, "surviving_mass_at_1280", {"two_point_p_0_10": L["skewed_p0.10"]["residual_survival"],
                                            "median_income": L["ca_medinc"]["residual_survival"],
                                            "two_point_p_0_02": L["skewed_p0.02"]["residual_survival"]},
          "four laws. it is")
hs = d["horizon_sweep"]
r40 = [next(r for r in hs[k] if r["N"] == 40)["residual_survival"] for k in ("rademacher", "ca_houseage")]
put(S_LED, "surviving_mass_at_40_smallest", min(r40), "it falls from above")
sk = {r["N"]: r["residual_survival"] for r in hs["skewed_p0.02"]}
put_group(S_LED, "surviving_mass_two_point_p_0_02", {"N640": sk[640], "N1280": sk[1280], "N2560": sk[2560]},
          ["then falls to", "at $n = 640$,", "at $n = 1280$ and"])
ref = d["refinement"]
put_group(S_LED, "refinement_symmetric_two_point", {"m1": ref["rademacher"][0]["delta_tau"],
                                                    "m16": ref["rademacher"][-1]["delta_tau"]},
          "the overshoot falls monotonically, from")
put_group(S_LED, "refinement_two_point_p_0_10", {"m1": ref["skewed_p0.10"][0]["delta_tau"],
                                                 "m16": ref["skewed_p0.10"][-1]["delta_tau"]},
          "two-point increments and from")
put(S_LED, "refinement_surviving_mass_largest", max(r["residual_survival"] for rs in ref.values() for r in rs),
    "with surviving mass at most")
put_group(S_LED, "refinement_slopes", {"symmetric_two_point": slopes["rademacher"],
                                       "two_point_p_0_10": slopes["skewed_p0.10"]}, "on $\\log m$ are")
put_group(S_LED, "non_coverage_at_m16", {"symmetric_two_point": ref["rademacher"][-1]["p_cross"],
                                         "two_point_p_0_10": ref["skewed_p0.10"][-1]["p_cross"]},
          "rises toward $\\alpha$, to")
mc = d["controls"]["monte_carlo"]
put(S_LED, "simulated_paths", mc["rademacher"]["reps"], "simulating")
# The BCa interval is the 95 percent interval of the stored control (ci95).
put_group(S_LED, "simulated_overshoot_symmetric_two_point", {"estimate": mc["rademacher"]["delta_tau_mc"],
                                                             "interval_level": 0.95}, "gives $\\delta_\\tau =")
put_group(S_LED, "simulated_interval_symmetric_two_point", {"low": mc["rademacher"]["ci95_lo"],
                                                            "high": mc["rademacher"]["ci95_hi"]}, "bca interval $[")
put(S_LED, "simulated_overshoot_two_point_p_0_10", mc["skewed_p0.10"]["delta_tau_mc"], "two-point increments and")
put_group(S_LED, "simulated_interval_two_point_p_0_10", {"low": mc["skewed_p0.10"]["ci95_lo"],
                                                         "high": mc["skewed_p0.10"]["ci95_hi"]}, "with interval $[")
put_group(S_LED, "computed_overshoot", {"symmetric_two_point": L["rademacher"]["delta_tau"],
                                        "two_point_p_0_10": L["skewed_p0.10"]["delta_tau"]}, "the computed values")
nv = d["controls"]["naive_vs_tilted"]
# Two records, not one group: each factor keeps its own anchor.
put(S_LED, "direct_route_error_factor_N160", nv["rademacher@N160"]["ratio"], "off by a factor of")
put(S_LED, "direct_route_error_factor_N640", nv["rademacher@N640"]["ratio"], "at $n = 160$ and")
assert nv["skewed_p0.10@N640"]["status"] == "out_of_float_range"
tc = certificate["thresholds"]
put_group(S_LED, "anytime_threshold", {k: tc[k]["T_star_tau"] for k in ("rademacher", "skewed_p0.10", "skewed_p0.02", "ca_houseage")},
          ["\\alpha$. it is", "two-point increments,", "$p = 0.02$, and"])
put_group(S_LED, "anytime_threshold_nats_recovered",
          {k: L[k]["nats_saved"] for k in ("rademacher", "skewed_p0.10", "skewed_p0.02", "ca_houseage")}, "so its logarithm sits")
for k in ("rademacher", "skewed_p0.10", "skewed_p0.02", "ca_houseage"):
    assert abs(L[k]["nats_saved"] - (math.log(1 / alpha_led) - math.log(tc[k]["T_star_tau"]))) < 1e-12
put(S_LED, "markov_threshold_nats", math.log(1 / alpha_led), "nats below $\\log(1/\\alpha) =")
put_group(S_LED, "anytime_threshold_attained_level",
          {k: tc[k]["p_at_T_certificate_horizon"] for k in ("rademacher", "skewed_p0.10", "skewed_p0.02", "ca_houseage")},
          "the returned threshold attains level")
assert all(tc[k]["valid_over_all_n"] for k in tc)
put(S_LED, "anytime_bound_largest", max(tc[k]["anytime_upper_bound"] for k in tc), "the largest being")
# Average occupancy, normalized: its largest value in standard deviations, and the mass the
# up-tilted law (density proportional to exp(eta y)) leaves off the largest atom.
occ = np.asarray(columns["average_occupancy"])
y = (occ - occ.mean()) / occ.std()
a_t = float(d["eta"]) * y
wt = np.exp(a_t - a_t.max())
print(f"average occupancy: largest value {y.max():.2f} standard deviations")
put(S_LED, "average_occupancy_tilted_mass_off_largest_atom", 1 - wt[np.argmax(a_t)] / wt.sum(), "places all but")

# %% [markdown]
# ## Three shares of the nominal level
#
# The level splits into what the Markov threshold attains, what randomization adds, and
# the remaining gap to nominal size. The Gaussian values are closed form. The increment
# laws use exact convolution at n = 40.

# %%
COLS3 = ["#009E73", "#E69F00", "#56B4E9"]
LAB3 = ["Markov threshold attains", "randomization adds", "remaining after randomization"]
# The increment laws of panel (b), in order, with the names the text gives them.
PRETTY3 = {
    "rademacher": "symmetric two-point",
    "skewed_p0.10": "two-point, $p=0.10$",
    "skewed_p0.02": "two-point, $p=0.02$",
    "uniform_21": "uniform on 21 atoms",
    "gauss_lattice": "lattice Gaussian",
    "ca_houseage": "dwelling age, real",
    "ca_medinc": "median income, real",
    "ca_population": "block population, real",
}
# Every string prints at 8 pt or more: the canvas is drawn at its include width, \linewidth (6.5 in).
FS3 = 8


def shares_alpha(dd: dict) -> tuple[list[str], np.ndarray]:
    keys = sorted(dd["gaussian_closed_form"], key=lambda s: -float(s))
    out = []
    for k in keys:
        v = dd["gaussian_closed_form"][k]
        a = float(k)
        out.append([v["markov_attains"] / a, v["randomization_recovers"] / a, v["exact_threshold_only_recovers"] / a])
    return [f"${k}$" for k in keys], np.array(out)


def shares_law(dd: dict) -> tuple[list[str], np.ndarray]:
    a = dd["alpha"]
    keys = [k for k in PRETTY3 if k in dd["fixed_n_split"]]
    out = []
    for k in keys:
        v = dd["fixed_n_split"][k]
        out.append([v["markov_attains"] / a, v["randomization_recovers"] / a, v["exact_threshold_only_recovers"] / a])
    return [PRETTY3[k] for k in keys], np.array(out)


# The bands of panel (b) are the three computed quantities of each law: P(A)/alpha, 1 - P_Q*(A) and Delta_n.
fs = split["fixed_n_split"]
for k, row in zip(PRETTY3, shares_law(split)[1]):
    v = fs[k]
    assert abs(row[0] - v["P_A"] / split["alpha"]) < 1e-12 and abs(row[1] - (1 - v["P_Qstar_A"])) < 1e-12
    assert abs(row[2] - v["Delta_n"]) < 1e-12

# The panels are placed by hand, not by tight_layout: the law names of (b) run down to the left, under
# the empty space beneath (a), and tight_layout would hold the panels apart by their whole length. The
# width ratios give every bar the same slot: (number of bars - 1 + bar width) plus the 5% x-margins.
BAR3 = 0.75
fig = plt.figure(figsize=(6.5, 3.5))
gs3 = GridSpec(1, 2, figure=fig, width_ratios=[1.1 * (5 - 1 + BAR3), 1.1 * (8 - 1 + BAR3)],
               left=0.105, right=0.995, bottom=0.37, top=0.865, wspace=0.07)
axes = [fig.add_subplot(gs3[0, 0]), fig.add_subplot(gs3[0, 1])]
for ax, (labels, S), title, xlab in (
    (axes[0], shares_alpha(split), "(a) Gaussian fiber, by level", r"level $\alpha$"),
    (axes[1], shares_law(split), rf"(b) increment law, $\alpha={split['alpha']}$", "increment law, unit variance"),
):
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for j in range(3):
        ax.bar(x, S[:, j], bottom=bottom, color=COLS3[j], width=BAR3, edgecolor="white", linewidth=0.6,
               label=LAB3[j] if ax is axes[0] else None)
        bottom += S[:, j]
    # Each annotation is a band's share of the level, in percent, centred in its band.
    for i in range(len(labels)):
        ax.text(x[i], 1.0 - S[i, 2] / 2, f"{100*S[i,2]:.1f}", ha="center", va="center", fontsize=FS3, color="black")
        if ax is axes[1]:
            ax.text(x[i], S[i, 0] + S[i, 1] / 2, f"{100*S[i,1]:.1f}", ha="center", va="center", fontsize=FS3,
                    color="black")
            # The bottom band is too thin on some laws to hold its share, so every share of it prints
            # just under its bar.
            ax.annotate(f"{100*S[i,0]:.1f}", (x[i], 0.0), xytext=(0, -2.5), textcoords="offset points",
                        ha="center", va="top", fontsize=FS3, color="black", annotation_clip=False)
    ax.set_xticks(x)
    rot = 0 if ax is axes[0] else 40
    ax.set_xticklabels(labels, fontsize=FS3, rotation=rot, ha="center" if rot == 0 else "right")
    ax.set_ylim(0, 1.0)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_xlabel(xlab, fontsize=FS3)
    ax.tick_params(axis="y", labelsize=FS3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.85", linewidth=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
# The row of bottom-band shares sits between the axis and the law names.
axes[1].tick_params(axis="x", length=0, pad=14)
axes[0].set_ylabel(r"share of the level $\alpha$", fontsize=FS3)
axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axes[0].set_yticklabels(["0", "25%", "50%", "75%", "100%"])
axes[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axes[1].set_yticklabels([])
# A figure-level legend, above both panels.
handles, hl = axes[0].get_legend_handles_labels()
fig.legend(handles, hl, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=FS3,
           columnspacing=1.0, handlelength=1.2, handletextpad=0.4)
save_pdf(fig, "level_split.pdf", dpi=200)
for labels, S in (shares_alpha(split), shares_law(split)):
    for lab, row in zip(labels, S):
        print(f"  {lab:24s} markov {100*row[0]:6.2f}  rand {100*row[1]:6.2f}  exact {100*row[2]:6.2f}  "
              f"sum {100*row.sum():7.3f}")

# %%
alpha_r = float(split["alpha"])
gauss = split["gaussian_closed_form"]
g_alphas = sorted(float(k) for k in gauss)
g_rand = [100 * gauss[k]["randomization_recovers"] / float(k) for k in gauss]
g_markov = [100 * gauss[k]["markov_attains"] / float(k) for k in gauss]
# Two ranges that cover the shares at the five levels, their ends rounded outward at one decimal.
put_group(S_RAND, "gaussian_randomization_adds_pct_covering_range",
          {"low": floor_to(min(g_rand), 1), "high": ceil_to(max(g_rand), 1),
           "low_extremum": min(g_rand), "high_extremum": max(g_rand)}, "fiber randomization adds between")
put_group(S_RAND, "gaussian_markov_attains_pct_covering_range",
          {"low": floor_to(min(g_markov), 1), "high": ceil_to(max(g_markov), 1),
           "low_extremum": min(g_markov), "high_extremum": max(g_markov)}, "to the markov threshold's")
put(S_RAND, "gaussian_calibrated_only_pct_at_largest_level", 100 * gauss[str(g_alphas[-1])]["Delta_n"],
    "as the level tightens, from")
put(S_RAND, "gaussian_level_largest", g_alphas[-1], "percent of the level at $\\alpha =")
put(S_RAND, "gaussian_calibrated_only_pct_at_smallest_level", 100 * gauss[str(g_alphas[0])]["Delta_n"],
    "$\\alpha = 0.2$ to")
put(S_RAND, "gaussian_level_smallest", g_alphas[0], "percent at $\\alpha =")
put(S_RAND, "level", alpha_r, ["increment laws at $\\alpha =", "at $\\alpha=", "all at $\\alpha =",
                               "left by randomization, all at $\\alpha =", "against a nominal $\\alpha ="])
l_markov = [100 * v["markov_attains"] / alpha_r for v in fs.values()]
l_rand = [100 * v["randomization_recovers"] / alpha_r for v in fs.values()]
# Two ranges that cover the eight increment laws, each end rounded outward at the decimals it prints.
put_group(S_RAND, "laws_markov_attains_pct_covering_range",
          {"low": floor_to(min(l_markov), 2), "high": ceil_to(max(l_markov), 1),
           "low_extremum": min(l_markov), "high_extremum": max(l_markov)}, "markov threshold attains between")
put_group(S_RAND, "laws_randomization_adds_pct_covering_range",
          {"low": floor_to(min(l_rand), 1), "high": ceil_to(max(l_rand), 1),
           "low_extremum": min(l_rand), "high_extremum": max(l_rand)}, "level. randomization adds between")
put(S_RAND, "calibrated_only_pct_symmetric_two_point", 100 * fs["rademacher"]["Delta_n"],
    "the gap left by randomization runs from")
put(S_RAND, "calibrated_only_pct_block_population", 100 * fs["ca_population"]["Delta_n"],
    "two-point increments to")
assert max(100 * v["Delta_n"] for v in fs.values()) == 100 * fs["ca_population"]["Delta_n"]

# The simulation control of the randomized Markov size identity, and its levels.
r2 = controls["R2"]
z975 = stats.norm.ppf(0.975)
put(S_RAND, "simulation_draws", r2["0.05"]["reps"], "\\min(\\alpha e, 1)$ over")
# The interval is the normal-approximation 95 percent half-width, z_{0.975} times the standard error.
put_group(S_RAND, "simulation_at_0_05", {"measured": r2["0.05"]["measured"], "half_width_level": 0.95},
          "symmetric fiber gives")
put(S_RAND, "simulation_half_width_at_0_05", z975 * r2["0.05"]["se"], "half-width of")
put(S_RAND, "predicted_at_0_05", r2["0.05"]["predicted_alpha_1_minus_Delta_n"], "against a predicted")
put(S_RAND, "simulation_deviation_largest_in_se", max(abs(v["deviation_in_se"]) for v in r2.values()),
    "the two agree within")
put_group(S_RAND, "simulation_levels", {f"alpha_{i}": float(k) for i, k in enumerate(r2)}, "each of $\\alpha \\in \\{")
rv = split["randomized_ville"]
put_group(S_RAND, "monitored_size_bracket_symmetric_two_point",
          {"low": rv["rademacher"]["size_lower_bound"], "high": rv["rademacher"]["size_upper_bound"]},
          "brackets the size in $[")
put_group(S_RAND, "monitored_size_bracket_two_point_p_0_10",
          {"low": rv["skewed_p0.10"]["size_lower_bound"], "high": rv["skewed_p0.10"]["size_upper_bound"]},
          "two-point increments and in $[")
put(S_RAND, "two_point_up_probability", float("skewed_p0.10".split("_p")[1]), "two-point law with $p =")
r1 = controls["R1"]
put_group(S_RAND, "monitored_size_simulated", {"symmetric_two_point": r1["rademacher"]["size_randomized_level"]["mean"],
                                               "two_point_p_0_10": r1["skewed_p0.10"]["size_randomized_level"]["mean"],
                                               "half_width_level": 0.95}, "paths it gives")
# "Each with a 95% half-width below": an upper bound on the larger half-width, rounded up at the printed
# precision (one digit at 10^-4).
monitored_half_width_largest = max(z975 * r1[k]["size_randomized_level"]["se"] for k in ("rademacher", "skewed_p0.10"))
put_group(S_RAND, "monitored_size_half_width_bound",
          {"value": ceil_to(monitored_half_width_largest, 4), "extremum": monitored_half_width_largest},
          "half-width below")
put_group(S_RAND, "monitored_size_over_level", {
    "symmetric_two_point": r1["rademacher"]["size_randomized_level"]["mean"] / alpha_r,
    "two_point_p_0_10": r1["skewed_p0.10"]["size_randomized_level"]["mean"] / alpha_r}, "rejects at about")
cpv = rv["rademacher"]["continuous_path_value"]
assert abs(cpv - alpha_r * (1 + math.log(1 / alpha_r))) < 1e-12
put(S_RAND, "continuous_path_size", cpv, "\\log(1/\\alpha))$ and gives")
asp = split["anytime_split"]
put_group(S_RAND, "randomization_at_the_crossing_adds", {
    "symmetric_two_point": asp["rademacher"]["randomized_at_crossing_recovers"],
    "two_point_p_0_10": asp["skewed_p0.10"]["randomized_at_crossing_recovers"]},
    ["r_n$, which is", "symmetric two-point increments and"])

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
