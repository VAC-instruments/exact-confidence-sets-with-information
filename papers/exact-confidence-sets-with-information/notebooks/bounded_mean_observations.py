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
# # The bounded mean: fixed-sample intervals and general observations
#
# This notebook writes the results tables and records the numbers of the paper's sections
# "Fixed-sample intervals for a bounded mean" and "General observations, and the cost of
# having no calibrated threshold". It reads only the stored results in
# `../results/bounded_mean_observations/`; it runs no experiment and needs no GPU. It
# finishes in well under a minute on a CPU.
#
# Each table goes to `../tables/bounded_mean_observations/` as its `tabular` alone. Every
# number the paper prints in these sections is written to
# `../results/numbers_bounded_mean_observations.json` at full precision, with the words
# printed just before it (`at`) and the part of the paper that prints it (`_in`), so a
# value counts only where the paper reports it. Where a sentence states a bound, or a range
# that covers a set of values, the record holds the bound the sentence prints, with the
# measured extremum beside it.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
TOPIC = "bounded_mean_observations"
RES = ROOT / "results" / TOPIC
TAB = ROOT / "tables" / TOPIC
TAB.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """One stored result file from ../results/<topic>/, by its file name."""
    return json.loads((RES / name).read_text(encoding="utf-8"))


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


def fmt(v: float, d: int) -> str:
    """A number as the paper prints it, rounded half up at d decimals."""
    from decimal import ROUND_HALF_UP, Decimal

    return format(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP), "f")


# Where a sentence states a bound ("exceeds", "at most"), or a range that covers a set of values
# ("sits within", "stays between"), the recorded value is the bound the sentence prints: the
# measured extremum rounded at the printed precision in the direction that keeps the sentence
# true. The extremum itself is recorded beside it (`extremum`, `low_extremum`, `high_extremum`).
def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: a lower bound, or the low end of a covering range."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: an upper bound, or the high end of a covering range."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def covering(lo: float, hi: float, d: int) -> dict:
    """A range that covers every value, printed at ``d`` decimals, with its extremes beside it."""
    return {"low": floor_to(lo, d), "high": ceil_to(hi, d), "low_extremum": lo, "high_extremum": hi}


# %% [markdown]
# ## Fixed-sample intervals for a bounded mean
#
# Binary observations at the twelve configurations n in {25, 50, 100, 200} and
# mu in {0.1, 0.3, 0.5}. The ledger, Clopper-Pearson and Blaker widths are exact over the
# sufficient statistic, with exact endpoints; the hedged capital, predictable-plug-in
# empirical Bernstein and Maurer-Pontil widths are averages over 1500 replicates. The last
# column of the table is the ledger at the Markov threshold over the ledger at the
# calibrated threshold, both exact over the sufficient statistic, with exact endpoints.

# %% [markdown]
# ### The Markov column, with exact endpoints
#
# On binary observations the ledger at the Markov threshold accepts the candidate mean m at
# count s when n kl(s/n || m) - R_n(s) < log(1/alpha), with R_n(s) the Krichevsky-Trofimov
# redundancy of a sequence with s ones. The stored run took the hull of that set on its grid
# of candidate means (step 0.001), and the hull computed here reproduces the stored
# Markov-threshold widths. Solving for the endpoints exactly gives the Markov-threshold width
# that the last column divides by the calibrated ledger's exact-endpoint width.

# %%
from scipy.optimize import brentq  # noqa: E402
from scipy.special import gammaln, xlogy  # noqa: E402
from scipy.stats import binom  # noqa: E402

FN = "bounded-mean-fixed-n"
fixed = load("fixed_n_intervals.json")
ALPHA = float(fixed["alpha"])
cells = fixed["results"]
GRID = np.linspace(0.001, 0.999, 999)  # the candidate means of the stored run, step 0.001
LOG_BUDGET = math.log(1.0 / ALPHA)


def kl_bern(a, m):
    return xlogy(a, a) - xlogy(a, m) + xlogy(1 - a, 1 - a) - xlogy(1 - a, 1 - m)


def kt_redundancy(n, s):
    log_ml = xlogy(s, s / n) + xlogy(n - s, (n - s) / n)
    log_kt = gammaln(s + 0.5) + gammaln(n - s + 0.5) - gammaln(n + 1) - math.log(math.pi)
    return log_ml - log_kt


markov_exact = {}
for n in (25, 50, 100, 200):
    counts = np.arange(n + 1)
    grid_w = np.empty(n + 1)
    exact_w = np.empty(n + 1)
    for s in counts:
        a, red = s / n, kt_redundancy(n, s)

        def gap(m, a=a, red=red, n=n):
            return n * kl_bern(a, m) - red - LOG_BUDGET

        inside = np.flatnonzero(gap(GRID) < 0)
        grid_w[s] = GRID[inside[-1]] - GRID[inside[0]]
        lo = 0.0 if s == 0 else brentq(gap, 1e-15, a)
        hi = 1.0 if s == n else brentq(gap, a, 1 - 1e-15)
        exact_w[s] = hi - lo
    for p in (0.1, 0.3, 0.5):
        c = cells[f"n{n}_p{p}"]
        pmf = binom.pmf(counts, n, p)
        assert abs(pmf @ grid_w - c["ledger_ville"]["E_width"]) < 1e-12  # the closed form reproduces the stored run
        markov_exact[(n, p)] = (pmf @ exact_w) / c["ledger_calibrated_exact"]["E_width"]
move = [abs(markov_exact[k] - cells[f"n{k[0]}_p{k[1]}"]["ledger_ville"]["ratio_to_ledger_exact"]) for k in markov_exact]
print("largest move of the Markov column from the stored grid hulls to exact endpoints:", max(move))

# %%
order = [(n, p) for n in (25, 50, 100, 200) for p in (0.1, 0.3, 0.5)]
rows = []
for n, p in order:
    c = cells[f"n{n}_p{p}"]
    led = c["ledger_calibrated_exact"]["E_width"]
    rows.append(
        {
            "n": n,
            "mu": p,
            "width": led,
            "coverage": c["ledger_calibrated_exact"]["coverage"],
            "blaker": c["blaker_exact"]["E_width"] / led,
            "cp": c["clopper_pearson_exact"]["E_width"] / led,
            "hedged": c["hedged_ci"]["E_width"] / led,
            "prpl": c["prpl_eb_ci"]["E_width"] / led,
            "eb": c["eb_ci_mp09"]["E_width"] / led,
            "markov": markov_exact[(n, p)],
            "markov_cov": c["ledger_ville"]["coverage"],
            "hedged_cov": c["hedged_ci"]["coverage"],
            "prpl_cov": c["prpl_eb_ci"]["coverage"],
            "eb_cov": c["eb_ci_mp09"]["coverage"],
            "led_over_cp": led / c["clopper_pearson_exact"]["E_width"],
        }
    )

lines = [
    "\\begin{tabular}{@{}rrcc rrrrr r@{}}",
    "\\toprule",
    "& & \\multicolumn{2}{c}{ledger, calibrated threshold}",
    "& \\multicolumn{5}{c}{competitor width $/$ ledger width}",
    "& Markov \\\\",
    "\\cmidrule(lr){3-4}\\cmidrule(lr){5-9}\\cmidrule(lr){10-10}",
    "$n$ & $\\mu$ & width & coverage",
    "& Blaker & C--P & hedged & PrPl-EB & EB & threshold \\\\",
    "\\midrule",
]
for i, r in enumerate(rows):
    if i and i % 3 == 0:
        lines.append("\\addlinespace[1pt]")
    cells_txt = [f"${r['n']}$", f"${r['mu']}$", f"${fmt(r['width'], 4)}$", f"${fmt(r['coverage'], 4)}$"]
    cells_txt += [f"${fmt(r[k], 3)}$" for k in ("blaker", "cp", "hedged", "prpl", "eb", "markov")]
    lines.append(" & ".join(cells_txt) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write_table("fixed_sample_intervals.tex", "\n".join(lines))


def col(k):
    return np.array([r[k] for r in rows])


markov = col("markov")
put_group(FN, "markov_threshold_coverage_range", {"low": col("markov_cov").min(), "high": col("markov_cov").max()},
          "delivers coverage between")
put(FN, "nominal_coverage", 1.0 - ALPHA, "against a nominal")
put_group(FN, "markov_over_calibrated_range", {"low": markov.min(), "high": markov.max()},
          "narrows the interval by a factor of between")
put_group(FN, "maurer_pontil_over_ledger_range", {"low": col("eb").min(), "high": col("eb").max()},
          "narrower in every configuration: by")
put_group(FN, "prpl_eb_over_ledger_range", {"low": col("prpl").min(), "high": col("prpl").max()}, "and by")
put_group(FN, "hedged_over_ledger_range", {"low": col("hedged").min(), "high": col("hedged").max()},
          "a betting construction, it is narrower by")
put(FN, "nominal_coverage_competitors", 1.0 - ALPHA, "at or above the nominal")
put(FN, "hedged_worst_coverage", col("hedged_cov").min(), "at worst")
put(FN, "prpl_eb_worst_coverage", col("prpl_cov").min(), "for hedged capital,")
put(FN, "maurer_pontil_worst_coverage", col("eb_cov").min(), "empirical bernstein and")
put(FN, "ledger_worst_coverage", col("coverage").min(), "own worst configuration is")
# the two configurations n = 50 and n = 100 at mu = 0.5 (a setting of the grid)
put(FN, "two_configurations_mu", rows[5]["mu"], "in two configurations,")
assert rows[5]["n"] == 50 and rows[8]["n"] == 100 and rows[5]["mu"] == rows[8]["mu"] == 0.5
put_group(FN, "hedged_coverage_mu_half", {"n50": rows[5]["hedged_cov"], "n100": rows[8]["hedged_cov"]},
          "hedged capital covers")
put_group(FN, "ledger_coverage_mu_half", {"n50": rows[5]["coverage"], "n100": rows[8]["coverage"]},
          "against the ledger's")
put_group(FN, "narrower_than_clopper_pearson_pct",
          {"low": 100 * (1 - col("led_over_cp")).min(), "high": 100 * (1 - col("led_over_cp")).max()},
          "narrower than clopper--pearson by")
blaker = col("blaker")
put_group(FN, "blaker_over_ledger_range", {"low": blaker.min(), "high": blaker.max()}, "the ratio sits between")
assert int((blaker < 1).sum()) == 10  # Blaker narrower in 10 of the 12 configurations
put(FN, "blaker_narrower_at_most_pct", 100 * (1 - blaker.min()), "configurations by at most")
print("fixed-sample table and its prose numbers recorded")

# %% [markdown]
# ### Bet against threshold
#
# Both bets (the Jeffreys mixture, which is the universal portfolio, and the
# variance-adaptive predictable weight) at all three thresholds (Markov, Ville, calibrated),
# with every one of the 2^n sequences enumerated at n in {8, 12, 16} and p in
# {0.1, 0.3, 0.5}.

# %%
bxt = load("bet_by_threshold.json")["cells"]
ns_b = (8, 12, 16)
ps_b = sorted({k for c in bxt.values() for k in c}, key=lambda s: float(s[1:]))
p_vals = [float(s[1:]) for s in ps_b]
assert p_vals == [0.1, 0.3, 0.5]


def w(n, bet, thr, p):
    return bxt[f"n{n}|{bet}|{thr}"][p]["width"]


lever = [w(n, b, "mkv", p) / w(n, b, "exa", p) for b in ("up", "wsr") for n in ns_b for p in ps_b]
lever_by_bet = {b: np.mean([w(n, b, "mkv", p) / w(n, b, "exa", p) for n in ns_b for p in ps_b]) for b in ("up", "wsr")}
put_group(FN, "bet_grid_p", {"p_low": p_vals[0], "p_mid": p_vals[1], "p_high": p_vals[2]}, "sequences over")
put_group(FN, "calibrated_threshold_lever",
          {"low": min(lever), "high": max(lever), "mean": float(np.mean(lever))}, "one narrows the interval by")
assert abs(lever_by_bet["up"] - lever_by_bet["wsr"]) < 1e-3  # the same mean factor under either bet
parity = {}
deviation = {}
for thr in ("mkv", "sup", "exa"):
    r = [w(n, "up", thr, p) / w(n, "wsr", thr, p) for n in ns_b for p in ps_b]
    parity[thr] = float(np.mean(r))
    deviation[thr] = 100 * max(abs(x - 1) for x in r)
put_group(FN, "mixture_over_adaptive_mean", {"markov": parity["mkv"], "ville": parity["sup"], "calibrated": parity["exa"]},
          "variance-adaptive predictable weight is")
put_group(FN, "largest_parity_deviation_pct",
          {"markov": deviation["mkv"], "ville": deviation["sup"], "calibrated": deviation["exa"]},
          "largest deviation from parity is")
put(FN, "mixture_narrower_n16_low_p_pct", 100 * (1 - w(16, "up", "exa", "p0.1") / w(16, "wsr", "exa", "p0.1")),
    "the jeffreys mixture is")
put_group(FN, "n16_p_settings", {"p_low": p_vals[0], "p_high": p_vals[2]}, "percent narrower at")
put(FN, "adaptive_narrower_n16_half_pct", 100 * (1 - w(16, "wsr", "exa", "p0.5") / w(16, "up", "exa", "p0.5")),
    "the variance-adaptive weight is")

# %% [markdown]
# ### The exact orderings and the significance regimes
#
# The ledger, Sterne's highest-density construction, Blaker's interval and Clopper-Pearson,
# inverted exactly over n in {10, 25, 50, 100} and mu in {0.1, 0.3, 0.5}, at
# alpha = 0.05 and then at alpha in {0.05, 0.01, 0.001}.

# %%
ordr = load("exact_orderings.json")
oc = ordr["cells"]
mus = sorted({c["p"] for c in oc.values()})
assert mus == [0.1, 0.3, 0.5]
put_group(FN, "ordering_grid_mu", {"mu_low": mus[0], "mu_mid": mus[1], "mu_high": mus[2]}, "and $\\mu \\in \\{")
l_s = [c["ledger_over_sterne"] for c in oc.values()]
l_b = [c["ledger_over_blaker"] for c in oc.values()]
# "the ledger's width runs from 0.972 to 1.037 times the highest-density interval's and from 0.984 to
# 1.031 times Blaker's": the smallest and largest of the twelve ratios each, at nearest rounding (the
# `low_extremum` and `high_extremum` of each record; the covering ends stay beside them).
put_group(FN, "ledger_over_sterne_covering_range", covering(min(l_s), max(l_s), 3), "the ledger's width runs from $")
put_group(FN, "ledger_over_blaker_covering_range", covering(min(l_b), max(l_b), 3),
          "times the highest-density interval's and from $")
assert all(c["width_ledger"] < c["width_cp"] for c in oc.values())
narrow_all = [c["n"] for c in oc.values() if c["p"] == mus[0]
              and c["width_ledger"] < min(c["width_sterne"], c["width_blaker"], c["width_cp"])]
assert sorted(narrow_all) == [10, 25, 50]
put(FN, "narrower_than_all_three_mu", mus[0], "narrower than all three at")

lev = load("orderings_by_level.json")
alphas = [float(a) for a in lev["alphas"]]
put_group(FN, "level_grid_alpha", {"a1": alphas[0], "a2": alphas[1], "a3": alphas[2]}, "across $\\alpha \\in \\{")
worst = {a: max(c["ledger_over_sterne"] for c in lev["cells"].values() if c["alpha"] == a) for a in alphas}
put_group(FN, "worst_ratio_vs_highest_density_by_level",
          {"a05": worst[alphas[0]], "a01": worst[alphas[1]], "a001": worst[alphas[2]]},
          "highest-density interval falls from")
assert all(c["cp_over_ledger"] > 1 for c in lev["cells"].values())
coincide = [c for c in lev["cells"].values() if c["alpha"] == alphas[2] and c["n"] == 10]
assert all(abs(c["ledger_over_sterne"] - 1) < 1e-12 for c in coincide)
put(FN, "coincidence_level", alphas[2], "every configuration at every level, and at $n=10$, $\\alpha=")
put(FN, "default_level", ALPHA, "reported at the default $\\alpha=")
put(FN, "caption_level", ALPHA, "expected width and coverage at $\\alpha=")

# %% [markdown]
# ## General observations, and the cost of having no calibrated threshold
#
# This section of the paper restates measurements from several studies: the real-column
# runs (eight real columns rescaled to [0, 1], drawn i.i.d. with replacement), the
# certified two-point thresholds and their audits, the composition of the certified
# threshold with the horizon-tuned statistic, and the certificate lever. Each block below
# reads one stored result and records the numbers the section prints.


# %%
def fx(v: float, d: int) -> str:
    """A table cell at d decimals, rounded as Python rounds the stored binary value."""
    return format(float(v), f".{d}f")


GO = "bounded-mean-general-observations"
LOG_BUDGET_05 = math.log(1.0 / 0.05)

# %% [markdown]
# ### The real columns: the mixture against both sequences, and the missing threshold

# %%
rl = load("real_columns_ledger.json")
led = {(c["column"], c["n"]): c for c in rl["cells"]}
N4 = (25, 50, 100, 300)
HIGH4 = ("covtype_pool1", "ca_houseage", "diabetes_target", "wine_malic_acid")  # the four of highest variance


def lr(key, sel):
    return [c["ratio_interp"][key] for k, c in led.items() if sel(k) and "ratio_interp" in c]


pop = lr("hc_anytime_over_up_sup", lambda k: k[0] == "ca_population" and k[1] in N4)
put_group(GO, "hedged_over_mixture_sup_block_population", {"low": min(pop), "high": max(pop)},
          "largest on block population, at")

vd = load("ville_deficit_binary.json")
widths = vd["results"]["widths"]
wider = [k for k, c in widths.items() if c["ledger_ville"]["E_width"] > c["hedged_cs"]["E_width"]]
assert len(wider) == 2 and len(widths) == 9
loss_means = {float(k.split("_p")[1]) for k in wider}
assert len(loss_means) == 1
put(GO, "binary_losses_mean", loss_means.pop(), "both at a bernoulli mean of")

put(GO, "binary_column_n50_hedged_narrower_pct",
    100 * (1 - led[("covtype_pool1", 50)]["ratio_interp"]["hc_anytime_over_up_sup"]),
    "where hedged capital's sequence is")
mp = lr("mp_over_up_end", lambda k: k[1] in N4)
assert len(mp) == 32
put_group(GO, "maurer_pontil_over_mixture_end", {"low": min(mp), "high": max(mp)}, "in all 32 configurations, by")
hf_high = lr("hc_fixed_over_up_end", lambda k: k[0] in HIGH4 and k[1] in N4)
hf_bin300 = led[("covtype_pool1", 300)]["ratio_interp"]["hc_fixed_over_up_end"]
assert hf_bin300 == min(hf_high)
put(GO, "hedged_fixed_over_mixture_binary_n300", hf_bin300, "there the ratio falls to")
cov_end = [c["coverage"]["up_end"] for k, c in led.items() if k[1] in N4]
put_group(GO, "mixture_end_coverage", {"low": min(cov_end), "high": max(cov_end)}, "coverage, which sits between")

nat = vd["results"]["nat_ledger"]
fixed_rec = [c["nats_recovered_fixed_n"] for c in nat.values()]
any_rec = [c["nats_recovered_anytime"] for c in nat.values()]
put_group(GO, "binary_fixed_recovery_nats", {"low": min(fixed_rec), "high": max(fixed_rec)}, "showed to be worth between")

cal = [c for k, c in led.items() if k[1] <= 100 and "lever" in c]
assert len(cal) == 24
put(GO, "calibrated_mean_coverage_mixture", np.mean([c["calibrated_coverage"]["up|calibrated"] for c in cal]),
    "falls from near one to")
put(GO, "calibrated_mean_coverage_plugin", np.mean([c["calibrated_coverage"]["flat|calibrated"] for c in cal]),
    "for the mixture and")
rate_share = [c["lever"]["d_rate"] / c["lever"]["d_threshold"] for c in cal]
put(GO, "rate_over_threshold_lever_max", max(rate_share), "comparison by at most")
put(GO, "rate_over_threshold_lever_median", float(np.median(rate_share)), "with a median of")
losing = [c for c in cal if c["lever"]["hedged_over"]["up|markov"] < 1]
assert len(losing) == 9
won = [c["lever"]["hedged_over"]["up|calibrated"] for c in losing]
put_group(GO, "calibrated_margin_losing_cells", {"low": min(won), "high": max(won)}, "the recovered margin,")
put_group(GO, "binary_fixed_hedged_range", {"low": col("hedged").min(), "high": col("hedged").max()}, "sits close to the")

# %% [markdown]
# ### The real columns: the matched ledger and the members of the two-horse family

# %%
rb = load("real_columns_betting.json")
classes = rb["classes"]
HIGH = classes["high"]
LOW = classes["low"]
CONT = [c for c in classes["high"] + classes["mid"] + classes["low"] if c != "covtype_pool1"]
bled = {(c["column"], c["n"]): c for c in rb["ledger_cells"]}
comp = {(c["column"], c["n"]): c for c in rb["composition_cells"]}


def levels(c):
    return [f"a{a}" for a in c["alphas"]]


def br(family, sel, alphas=None):
    out = []
    for k, c in bled.items():
        if not sel(k):
            continue
        for a in levels(c):
            if alphas and a not in alphas:
                continue
            key = f"{family}|{a}"
            if key in c["ratio_interp"]:
                out.append(c["ratio_interp"][key])
    return out


end_sup = br("tk99_end_over_tk99_sup", lambda k: k[0] in HIGH)
put_group(GO, "end_over_sup_high_variance", {"low": min(end_sup), "high": max(end_sup)},
          "narrows the ledger by factors of")
matched = br("hedged_end_over_tk99_end", lambda k: k[0] in CONT) + br("hedged_rm_over_tk99_sup", lambda k: k[0] in CONT)
put(GO, "hedged_narrower_than_matched_max_pct", 100 * (1 - min(matched)), "narrower than the ledger by at most")
low_m = br("hedged_end_over_tk99_end", lambda k: k[0] in LOW and k[1] <= 100) + br(
    "hedged_rm_over_tk99_sup", lambda k: k[0] in LOW and k[1] <= 100)
put_group(GO, "hedged_over_matched_low_variance", {"low": min(low_m), "high": max(low_m)},
          "the ledger is narrower by factors of")
cov_sup = [c["coverage"][f"tk99_sup|{a}"] for k, c in bled.items() if k[0] in HIGH for a in levels(c)]
cov_hed = [c["coverage"][f"hedged_rm|{a}"] for k, c in bled.items() if k[0] in HIGH for a in levels(c)]
put_group(GO, "matched_sup_coverage_high_variance", {"low": min(cov_sup), "high": max(cov_sup)},
          "coverage at the running maximum is")
put_group(GO, "hedged_sup_coverage_high_variance", {"low": min(cov_hed), "high": max(cov_hed)}, ", against")
steps = {c["hedged_routine_step"] for c in bled.values() if c["hedged_routine_step"] is not None}
assert len(steps) == 1
put(GO, "hedged_routine_grid_step", steps.pop(), "within its grid step of")

real_levels = sorted({a for c in led.values() for a in c["levels_measured"]}, reverse=True)
assert len(real_levels) == 3
put_group(GO, "real_column_levels", {"a1": real_levels[0], "a2": real_levels[1], "a3": real_levels[2]},
          "all three levels")
a2 = rl["mixture_over_hedged_n100_n1000"]
v0 = {k: p["v0"] for k, p in rl["parents"].items()}
grows = {col: all(a2[f"{col}:{a}"][1] > a2[f"{col}:{a}"][0] for a in ("0.05", "0.01", "0.001")) for col in v0}
assert sum(grows.values()) == 7
high_nv = [col for col in v0 if 1000 * v0[col] > 15]
assert len(high_nv) == 6
n1000 = [a2[f"{col}:{a}"][1] for col in high_nv for a in ("0.05", "0.01", "0.001")]
# "at n = 1000 it exceeds 1.07": a lower bound, the smallest ratio rounded down.
put_group(GO, "mixture_over_hedged_n1000_high_nv_bound", {"value": floor_to(min(n1000), 2), "extremum": min(n1000)},
          "at $n = 1000$ it exceeds")
occ = {a: a2[f"ca_aveoccup:{a}"] for a in ("0.05", "0.01", "0.001")}
assert occ["0.05"][1] > occ["0.05"][0] and occ["0.01"][1] < occ["0.01"][0] and occ["0.001"][1] < occ["0.001"][0]
put(GO, "occupancy_level_bound", real_levels[1], "does not grow at")

six = [col for col, v in v0.items() if v > 0.01]
agree = br("hedged_rm_over_tk99_sup", lambda k: k[0] in six and k[1] == 1000)
put(GO, "full_range_agreement_n1000_pct", 100 * max(abs(1 - x) for x in agree),
    "agrees with the hedged member within")
low_fr = br("hedged_rm_over_tk99_sup", lambda k: k[0] in LOW and k[1] in (100, 1000))
put_group(GO, "hedged_over_full_range_low_variance", {"low": min(low_fr), "high": max(low_fr)},
          "it is narrower by factors of")
bin100 = br("hedged_rm_over_tk99_sup", lambda k: k == ("covtype_pool1", 100))
put_group(GO, "hedged_over_full_range_binary_n100", {"low": min(bin100), "high": max(bin100)},
          "hedged member's width at")
bin1000 = br("hedged_rm_over_tk99_sup", lambda k: k == ("covtype_pool1", 1000))
put(GO, "full_range_binary_n1000_agreement_pct", 100 * max(abs(1 - x) for x in bin1000), "the two agree within")
ga25 = br("agrapa50_over_hedged_rm", lambda k: k[0] in HIGH and k[1] == 25) + br(
    "agrapa75_over_hedged_rm", lambda k: k[0] in HIGH and k[1] == 25)
put(GO, "growth_adaptive_n25_factor_max", 1 / min(ga25), "three of those columns, by factors up to")
ga75 = [x for x in br("agrapa75_over_hedged_rm", lambda k: k[0] in HIGH and k[1] in (50, 100)) if x < 1]
assert len(ga75) == 5
put(GO, "growth_adaptive_c34_factor_max", 1 / min(ga75), "five more configurations")

prc = load("portfolio_regret_comparators.json")["cells"]
pr = [c[arm]["E_width"] / c["led_exact"]["E_width"] for c in prc.values() if "led_exact" in c
      for arm in ("oj_thm1", "rb_ville")]
put_group(GO, "calibrated_vs_portfolio_regret", {"low": min(pr), "high": max(pr)}, "by construction, and by")

# %% [markdown]
# ### The anchoring table: every competitor against the ledger on binary data
#
# The two binary benchmark laws at n = 100 and the levels alpha in {0.05, 0.01, 0.001}. The
# ledger's width is enumerated over the count with exact endpoints at every level, and so are
# the Anderson and Bentkus widths, since on binary data both intervals read the sample only
# through its count. Hedged capital and the predictable-plug-in empirical Bernstein interval are
# averages over 1500 replicates, run as in the fixed-sample table and on its sample paths, so at
# alpha = 0.05 the two tables print the same ratios. Three checks tie the run to the stored
# results: its enumerated ledger is the orderings section's at every level, its alpha = 0.05
# competitors are the fixed-sample table's, and at mu = 1/2, where no interval is clipped to
# [0, 1], its enumerated Anderson and Bentkus widths are the comparator audit's sampled ones.

# %%
anch = load("comparator_anchor_n100.json")
fixed_n = load("fixed_n_intervals.json")
by_level = load("orderings_by_level.json")["cells"]
audit_cells = load("comparator_benchmark.json")["benchmark"]
ANCHOR_LAWS = {"Bernoulli(.5)": 0.5, "Bernoulli(.1)": 0.1}
assert anch["n"] == 100 and anch["mc_reps"] == fixed_n["mc_reps"] == 1500
anchor_cells = [f"a{a}|{law}|n100" for a in anch["alphas"] for law in ANCHOR_LAWS]
assert len(anchor_cells) == 6
for level in anch["alphas"]:
    for law, mu in ANCHOR_LAWS.items():
        cell_row = anch["cells"][f"a{level}|{law}|n100"]
        led_by_level = by_level[f"a{level}|n100|p{mu}"]["width_ledger"]
        assert abs(cell_row["ledger_calibrated_exact"]["E_width"] - led_by_level) < 1e-8
        if float(level) == float(fixed_n["alpha"]):
            for arm in ("hedged_ci", "prpl_eb_ci"):
                stored = fixed_n["results"][f"n100_p{mu}"][arm]
                assert abs(cell_row[arm]["E_width"] - stored["E_width"]) < 1e-9
                assert cell_row[arm]["coverage"] == stored["coverage"]
        if mu == 0.5:
            for arm in ("anderson", "bentkus_half_alpha"):
                assert abs(cell_row[arm]["E_width"] - audit_cells[f"a{level}|{law}|n100"][arm]["E_width"]) < 1e-9
anchor = {}
for arm in ("hedged_ci", "prpl_eb_ci", "anderson", "bentkus_half_alpha"):
    r = [anch["cells"][k][arm]["E_width"] / anch["cells"][k]["ledger_calibrated_exact"]["E_width"]
         for k in anchor_cells]
    anchor[arm] = (min(r), max(r))
# "narrower than every tabulated competitor throughout, by factors of [low] to [high]"
anchor_low = min(lo for lo, _ in anchor.values())
anchor_high = max(hi for _, hi in anchor.values())
assert anchor_low > 1
write_table(
    "comparators_against_ledger.tex",
    "\n".join(
        [
            "\\begin{tabular}{@{}cccc@{}}",
            "\\toprule",
            "hedged capital & PrPl-EB & Anderson & Bentkus \\\\",
            "\\midrule",
            " & ".join(f"${fx(lo, 2)}$ to ${fx(hi, 2)}$" for lo, hi in anchor.values()) + " \\\\",
            "\\bottomrule",
            "\\end{tabular}",
        ]
    ),
)
put_group(GO, "anchor_levels", {f"a{i}": a for i, a in enumerate(anch["alphas"])}, "benchmark laws at $n = 100$ and")
put_group(GO, "anchor_competitor_over_ledger_range", {"low": anchor_low, "high": anchor_high},
          "tabulated competitor throughout, by factors of")

# %% [markdown]
# ### The adversarial threshold, the jump-count floor and the mirror basin
#
# The two-point sweep reads each mean's two-point laws by jump size and by expected jump
# count on both sides. The probe of the adversarial support reported the supremum over
# laws on at most five points; the audit swept the down-jump family in expected jump count.

# %%
sweep = load("two_point_sweep.json")
sweep1000 = load("two_point_sweep_n1000.json")
SW_ALPHA = float(sweep["alpha"])
rows25 = {r["m"]: r for r in sweep["size"]["n25"]["rows"]}
rows100 = {r["m"]: r for r in sweep["size"]["n100"]["rows"]}
rows1000 = {r["m"]: r for r in sweep1000["size"]["n1000"]["rows"]}
probe = load("adversarial_support_probe.json")["cells"]
missed = []
for n, sweep_rows in ((25, rows25), (100, rows100)):
    for m in (0.1, 0.3, 0.5):
        reported = max(probe[f"n{n}|m{m}|a0.05"]["adversarial"].values())
        missed.append(sweep_rows[m]["floor"] - reported)
put(GO, "missed_two_point_excess_max", max(missed), "two-point laws it missed sit up to")

markov = math.log(1.0 / SW_ALPHA)
recov = {nk: [markov - r["symmetrized"] for r in sweep["size"][nk]["rows"]] for nk in ("n25", "n100")}
for nk in recov:
    assert abs(min(recov[nk]) - sweep["recovery"][nk]["symmetrized"][0]) < 1e-12
    assert abs(max(recov[nk]) - sweep["recovery"][nk]["symmetrized"][1]) < 1e-12
both = recov["n25"] + recov["n100"]
put_group(GO, "symmetrized_recovery_nats", {"low": min(both), "high": max(both)}, "the certified threshold recovers")

audit = load("jump_count_floor_audit.json")["cells"]
au = {(c["n"], c["m"]): c for c in audit}
put(GO, "grid_band_mean", au[(1000, 0.1)]["m"], "and a mean of")
# The certified pipeline's position layer grids the bulk atom at linspace(m + 1e-3, 1 - 1e-3, 59) with the rare
# atom at 1e-6 (its stated grid); its first point's expected jump count is n * (b - m) / (b - a).
n_band, m_band, a_lo = 1000, au[(1000, 0.1)]["m"], 1e-6
b_grid = np.linspace(m_band + 1e-3, 1 - 1e-3, 59)
jump_counts = n_band * (b_grid - m_band) / (b_grid - a_lo)
assert round(jump_counts[1]) in (141, 142)
put(GO, "first_grid_jump_count", jump_counts[0], "expected jump counts of")
law1000 = rows1000[0.1]["floor_law"]  # (rare atom, bulk atom, bulk weight)
put(GO, "extremal_jump_count_n1000", 1000 * (1 - law1000[2]), "the extremal law sits at")
put(GO, "jump_count_sweep_step", 0.2, "in steps of")  # the audit's grid of expected jump counts, step 0.2

grids = load("certified_threshold_grids.json")["grids"]
searched = {}
for (n, m), c in au.items():
    if n in (25, 100):
        searched[(n, m)] = grids[f"n{n}"]["base"][str(m)]
    else:
        searched[(n, m)] = c["recorded_c"]
margin = {k: c["needed_c"] - c["j2_downjump_floor"] for k, c in au.items()}
excess = {k: au[k]["j2_downjump_floor"] - (searched[k] - margin[k]) for k in au}
assert sum(v > 0 for v in excess.values()) == 4 and len(excess) == 9
put(GO, "jump_floor_excess_over_searched_floor_max", max(excess.values()), "by as much as")
put(GO, "searched_threshold_cell_mean", au[(100, 0.1)]["m"], "with a mean of")
put(GO, "jump_floor_excess_over_threshold", au[(100, 0.1)]["j2_downjump_floor"] - searched[(100, 0.1)],
    "the floor plus its margin, by")

sym_max = max(sweep["size"]["n25"]["max_size_symmetrized"], sweep["size"]["n100"]["max_size_symmetrized"])
# "the size is then at most 0.0481" and "they reject with probability at most 0.0481": upper bounds, the
# largest symmetrized size rounded up.
put_group(GO, "symmetrized_size_max_bound", {"value": ceil_to(sym_max, 4), "extremum": sym_max},
          "the size is then at most")
put_group(GO, "symmetrized_size_max_sweep_bound", {"value": ceil_to(sym_max, 4), "extremum": sym_max},
          "they reject with probability at most")

over = [(int(nk[1:]), m, s) for nk in ("n25", "n100") for m, s in sweep["size"][nk]["recorded_over_alpha"]]
assert [(n, m) for n, m, _ in over] == [(25, 0.65), (100, 0.85), (100, 0.9)]
mirror_lines = [
    "\\begin{tabular}{@{}rrrr@{}}",
    "\\toprule",
    "$n$ & $m$ & size over the sweep & size by simulation \\\\",
    "\\midrule",
]
# The raw-path simulation of the two n = 100 cells: 300,000 paths per cell drawn from the size-maximizing law of the
# sweep, the statistic evaluated one observation at a time along each path, and the null rejected when it reaches
# the recorded threshold. Its laws, thresholds and exact sizes are the sweep's. The n = 25 cell was not simulated.
SIM = load("mirror_cells_simulation.json")
assert SIM["mode"] == "full"
sim = {}
for cell in SIM["cells"]:
    row = rows100[cell["m"]]
    assert cell["n"] == 100 and cell["threshold_recorded"] == row["recorded"]
    assert [cell["law"]["a"], cell["law"]["b"], cell["law"]["p_b"]] == row["size_recorded_law"]
    assert cell["size_exact"] == row["size_recorded"] and all(c["ok"] for c in cell["controls"].values())
    p_hat = cell["rejections"] / cell["paths"]
    se = math.sqrt(p_hat * (1.0 - p_hat) / cell["paths"])
    assert abs(p_hat - row["size_recorded"]) <= 3.0 * se  # "simulation agrees": within three standard errors
    sim[cell["m"]] = p_hat
assert sorted(sim) == [0.85, 0.9]
for n, m, s in over:
    sim_cell = f"${fx(sim[m], 3)}$" if n == 100 else "--"
    mirror_lines.append(f"${n}$ & ${fx(m, 2)}$ & ${fx(s, 3)}$ & {sim_cell} \\\\")
    if n == 100:
        put(GO, f"mirror_simulated_size_m{round(100 * m)}", sim[m], f"${fx(m, 2)}$ & ${fx(s, 3)}$ &")
mirror_lines += ["\\bottomrule", "\\end{tabular}"]
write_table("mirror_basin_size.tex", "\n".join(mirror_lines))
put(GO, "mirror_level", SW_ALPHA, "with probability above the level")

# %% [markdown]
# ### The durable repair: the covering certificate

# %%
cover = load("covering_certificate.json")["cells"]
cc = {(c["n"], c["m"]): c for c in cover}
# "these ceilings bracket the supremum to between 0.06 and 0.42 nats": each certified ceiling minus the
# two-point sweep's floor at the same configuration (the floors this section prints), over the five
# configurations the covering closes. A range that covers the five brackets, rounded outward.
sweep_rows = {25: rows25, 100: rows100}
brackets = [c["certified_c"] - sweep_rows[c["n"]][c["m"]]["floor"] for c in cover if c["certified_c"] is not None]
assert len(brackets) == 5 and min(brackets) > 0
put_group(GO, "covering_bracket_nats", covering(min(brackets), max(brackets), 2),
          "bracket the supremum to between")
block = load("block_layer_closure.json")
put(GO, "block_layer_increment_max", block["summary"]["max_increment"], "ensembles add at most")
cover_lines = ["\\begin{tabular}{@{}rrr@{}}", "\\toprule", "$m$ & $n = 25$ & $n = 100$ \\\\", "\\midrule"]
for m in sorted({m for _, m in cc}):
    vals = [cc[(n, m)]["certified_c"] for n in (25, 100)]
    cover_lines.append(f"${m}$ & " + " & ".join("--" if v is None else f"${fx(v, 2)}$" for v in vals) + " \\\\")
cover_lines += ["\\bottomrule", "\\end{tabular}"]
write_table("covering_certificate.tex", "\n".join(cover_lines))
open_cells = [k for k, c in cc.items() if c["certified_c"] is None]
assert open_cells == [(100, 0.1)]
put(GO, "covering_open_cell_mean", open_cells[0][1], "the covering does not close at")

# %% [markdown]
# ### The movement of the boundary with scale

# %%
rc = load("real_columns_certified.json")["cells"]
cert = {(c["column"], c["n"]): c for c in rc}
sym100 = [c["symmetrized"]["coverage"] for (col, n), c in cert.items()
          if n == 100 and "symmetrized" in c and c["symmetrized"]["in_domain"]]
put_group(GO, "symmetrized_coverage_n100", {"low": min(sym100), "high": max(sym100)},
          "it over-covers on every such column, at")
floors3 = [sr[m]["floor"] for sr in (rows25, rows100) for m in (0.1, 0.3, 0.5)]
# "its two-point floor sits between 1.63 and 1.95 nats at both n=25 and n=100, across the three nulls": a
# range that covers the six floors.
put_group(GO, "two_point_floor_three_nulls_covering_range", covering(min(floors3), max(floors3), 2),
          "two-point floor sits between")
cols = sorted({col for col, _ in cert})
drop = [cert[(col, 25)]["own_law_quantile"] - cert[(col, 1000)]["own_law_quantile"] for col in cols]
put_group(GO, "own_law_quantile_drop", {"low": min(drop), "high": max(drop)}, "under its own law falls instead, by")
move = [max(cert[(col, n)]["two_point_floor_at_mean"] for n in (25, 100, 300, 1000))
        - min(cert[(col, n)]["two_point_floor_at_mean"] for n in (25, 100, 300, 1000)) for col in cols]
# "the floor at its mean moves by at most 0.035 nats": an upper bound, the largest movement rounded up.
put_group(GO, "floor_at_mean_movement_bound", {"value": ceil_to(max(move), 3), "extremum": max(move)},
          "the floor at its mean moves by at most")
put(GO, "envelope_mean", rows1000[0.1]["m"], "the envelope does not fall: at a mean of")
exhibit = {r["m"]: r for r in load("three_point_floor_exhibit.json")["runs"]}
q3 = exhibit[0.1]["search_q"]
assert abs(q3 - rows1000[0.1]["floor"]) < 1e-4  # the two-point floor at n = 1000 reproduces it to four decimals
put(GO, "three_point_law_quantile_n1000", q3, "reproduces to four decimals the")
put(GO, "three_point_search_mean", exhibit[0.1]["m"], "exhibits that law at a mean of")
put(GO, "floor_table_upper_mean", rows25[0.1]["m"], "upper block: at $m =")

floor_lines = [
    "\\begin{tabular}{@{}ccc@{}}",
    "\\toprule",
    "$n = 25$ & $n = 100$ & $n = 1000$ \\\\",
    "\\midrule",
    " & ".join(f"${fx(r[0.1]['floor'], 2)}$" for r in (rows25, rows100, rows1000)) + " \\\\",
    "\\midrule",
    " & ".join(f"$m = {m}$" for m in sorted(rows1000)) + " \\\\",
    "\\midrule",
    " & ".join(f"${fx(rows1000[m]['floor'], 2)}$" for m in sorted(rows1000)) + " \\\\",
    "\\bottomrule",
    "\\end{tabular}",
]
write_table("two_point_floor_by_scale.tex", "\n".join(floor_lines))

# Each row is the range over the null grid that covers every null's recovery, so the whole column takes
# one rule: the low end rounded down and the high end rounded up.
rec_lines = ["\\begin{tabular}{@{}rr@{}}", "\\toprule", "$n$ & nats recovered \\\\", "\\midrule"]
for nk in ("n25", "n100"):
    lo_r, hi_r = floor_to(min(recov[nk]), 2), ceil_to(max(recov[nk]), 2)
    rec_lines.append(f"${nk[1:]}$ & ${fx(lo_r, 2)}$ to ${fx(hi_r, 2)}$ \\\\")
rec_lines += ["\\bottomrule", "\\end{tabular}"]
write_table("symmetrized_recovery.tex", "\n".join(rec_lines))

# %% [markdown]
# ### The two adaptivity channels compose

# %%
syn = load("composition_thresholds_n100.json")
put_group(GO, "composition_margins", {"mc": syn["margins"]["mc"], "search": syn["margins"]["search"]},
          "explicit margins of")
gnt = load("composition_gauntlet_n100.json")
rej = [c["max_rejection"] for c in gnt["cells"].values()]
# "At every null on the grid ... stays between 0.035 and 0.044", "the binary controls themselves sit at 0.038
# to 0.043" and "the certified quantile sits 0.17 to 1.14 nats below the Markov budget across the null grid":
# ranges that cover every null's (every control's) value.
put_group(GO, "gauntlet_rejection_covering_range", covering(min(rej), max(rej), 3),
          "maximizing rejection directly stays between")
put(GO, "gauntlet_nominal", gnt["alpha"], "against the nominal")
ctrl = [c["bernoulli"] for c in gnt["controls"].values()]
put_group(GO, "gauntlet_bernoulli_controls_covering_range", covering(min(ctrl), max(ctrl), 3),
          "the binary controls themselves sit at")
budget = math.log(1.0 / syn["alpha"])
gap = [budget - min(c["c_synth"], budget) for c in syn["c_of_m"].values()]
put_group(GO, "composition_recovery_n100_covering_range", covering(min(gap), max(gap), 2), "the certified quantile sits")


def cr(sel, alphas=None):
    out = []
    for k, c in comp.items():
        if not sel(k):
            continue
        for a in levels(c):
            if alphas and a not in alphas:
                continue
            if c["in_domain"].get(f"composition|{a}"):
                out.append(c["ratio_interp"][f"hedged_over_composition|{a}"])
    return out


g100 = cr(lambda k: k[1] == 100, ["a0.05"])
put_group(GO, "composition_gain_n100", {"low": min(g100), "high": max(g100)}, "grids' range of means, by factors of")
g_all = cr(lambda k: True)
put_group(GO, "composition_gain_all", {"low": min(g_all), "high": max(g_all)},
          "every size and level measured, by factors of")
put_group(GO, "composition_gain_median",
          {"n25": float(np.median(cr(lambda k: k[1] == 25, ["a0.05"]))),
           "n1000": float(np.median(cr(lambda k: k[1] == 1000, ["a0.05"])))},
          "the median factor falls from")
g_str = cr(lambda k: k[1] == 100, ["a0.01", "a0.001"])
put_group(GO, "composition_gain_stringent", {"low": min(g_str), "high": max(g_str)}, "at $n = 100$ it is")
s25 = load("composition_thresholds_n25.json")
b25 = math.log(1.0 / s25["alpha"])
gap25 = [b25 - min(c["c_synth"], b25) for c in s25["c_of_m"].values()]
# "At n = 25 the composition's certified threshold recovers 0.40 to 1.55 nats": a range over the null grid,
# read as covering every null's recovery.
put_group(GO, "composition_recovery_n25_covering_range", covering(min(gap25), max(gap25), 2),
          "the composition's certified threshold recovers")
scale = load("composition_thresholds_scale.json")["by_n"]
advq = [c["adv_quantile"] for n in ("300", "1000") for c in scale[n]["c_of_m"].values()]
put_group(GO, "composition_adversarial_quantile_scale", {"low": min(advq), "high": max(advq)},
          "nearly flat in the null and in the size, at")
g_scale = cr(lambda k: k[1] in (300, 1000))
put_group(GO, "composition_gain_scale", {"low": min(g_scale), "high": max(g_scale)}, "it leaves the hedged interval")

strg = load("composition_gauntlet_stringent.json")["by_alpha"]
g_lines = ["\\begin{tabular}{@{}rcc@{}}", "\\toprule", "$\\alpha$ & worst rejection & bar \\\\", "\\midrule"]
for a, d in (("0.01", 4), ("0.001", 5)):
    worst = max(c["max_rejection"] for c in strg[a]["gauntlet"]["cells"].values())
    bar = strg[a]["gauntlet"]["exceed_threshold"]
    g_lines.append(f"${a}$ & ${fx(worst, d)}$ & ${fx(bar, 4)}$ \\\\")
g_lines += ["\\bottomrule", "\\end{tabular}"]
write_table("composition_gauntlet_stringent.tex", "\n".join(g_lines))

# %% [markdown]
# ### The budget audit
#
# A fixed law's quantile is computed exactly over the count of upper atoms: for a two-point
# law the mixture statistic is a polynomial in the portfolio weight, so Chebyshev-Gauss
# quadrature with n + 64 nodes integrates it exactly against the arcsine prior.

# %%
from scipy.special import logsumexp  # noqa: E402


def log_e_two_point(n, m, a, c):
    """log E_n(m) of the Jeffreys mixture at k = 0..n upper atoms c and n - k lower atoms a."""
    nodes = n + 64
    i = np.arange(1, nodes + 1)
    b = np.sin((2 * i - 1) * np.pi / (4 * nodes)) ** 2
    lw = np.full(nodes, -math.log(nodes))
    with np.errstate(divide="ignore"):
        lfc = np.log(np.maximum(b * (c / m) + (1 - b) * ((1 - c) / (1 - m)), 0.0))
        lfa = np.log(np.maximum(b * (a / m) + (1 - b) * ((1 - a) / (1 - m)), 0.0))
    k = np.arange(n + 1, dtype=float)
    e = k[:, None] * lfc[None, :] + (n - k)[:, None] * lfa[None, :] + lw[None, :]
    return logsumexp(np.where(np.isnan(e), -np.inf, e), axis=1)


def quantile_two_point(n, m, a, c, p_up, alpha):
    """inf{x : P(log E_n(m) <= x) >= 1 - alpha} with the count of upper atoms ~ Bin(n, p_up)."""
    stat = log_e_two_point(n, m, a, c)
    pmf = binom.pmf(np.arange(n + 1), n, p_up)
    order = np.argsort(stat, kind="stable")
    cdf = np.cumsum(pmf[order])
    return float(stat[order][np.argmax(cdf >= 1 - alpha - 1e-15)])


put_group(GO, "symmetrized_recovery_nats_audit", {"low": min(both), "high": max(both)}, "so the recovered")
a_lo100, b_up100, p_up100 = rows100[0.1]["floor_law"]
assert abs(quantile_two_point(100, 0.1, a_lo100, b_up100, p_up100, SW_ALPHA) - rows100[0.1]["floor"]) < 1e-9
put_group(GO, "fixed_extremal_law_quantile",
          {"n25": quantile_two_point(25, 0.1, a_lo100, b_up100, p_up100, SW_ALPHA),
           "n300": quantile_two_point(300, 0.1, a_lo100, b_up100, p_up100, SW_ALPHA)},
          "has quantile")
put(GO, "extremal_law_mean", rows100[0.1]["m"], "at $n=300$. at a mean of")
w25 = 1 - rows25[0.1]["floor_law"][2]
w100 = 1 - rows100[0.1]["floor_law"][2]
assert rows25[0.1]["floor_law"][0] == 0.0 and rows100[0.1]["floor_law"][0] == 0.0  # a downward jump to zero
put_group(GO, "extremal_jump_weight", {"n25": w25, "n100": w100}, "whose weight falls from")
put(GO, "extremal_jump_count_mean", (25 * w25 + 100 * w100) / 2, "expected jump count near")  # mean of 2.82 and 2.95
symin = [c["symmetrized"]["coverage"] for c in cert.values() if "symmetrized" in c and c["symmetrized"]["in_domain"]]
put_group(GO, "symmetrized_coverage_in_domain", {"low": min(symin), "high": max(symin)},
          "within the grids' range of means, at")
cc100 = [c["coverage"]["composition|a0.05"] for k, c in comp.items()
         if k[1] == 100 and c["in_domain"]["composition|a0.05"]]
put_group(GO, "composition_coverage_n100", {"low": min(cc100), "high": max(cc100)}, "at $n = 100$ sits at")
put_group(GO, "binary_fixed_recovery_nats_audit", {"low": min(fixed_rec), "high": max(fixed_rec)},
          "the difference between recovering")
put_group(GO, "binary_anytime_recovery_nats", {"low": min(any_rec), "high": max(any_rec)},
          "at the fixed-$n$ threshold and")

# %% [markdown]
# ### The certificate lever

# %%
cs = load("certificate_surface.json")
kc = cs["kill_criterion"]
central = kc["Bernoulli(.5)"]
put_group(GO, "certificate_cell", {"m": central["m_cell"], "v": central["v_oracle"]}, "(m, v) = (")
put(GO, "conditional_threshold", central["c_v_recorded"], "it reaches")
put(GO, "unconditional_threshold", central["c_uncond_atest_recorded"], "against the unconditional")
cert_cols = rl["certificate_columns"]
share = [led[(col, 100)]["certificate"]["certified_over_v0_mean"] for col in cert_cols]
wider_pct = [100 * (1 / led[(col, 100)]["certificate"]["uncond_over_cert_interp"] - 1) for col in cert_cols]
put_group(GO, "certified_variance_share", {"low": min(share), "high": max(share)}, "the data certify")
put_group(GO, "certified_class_wider_pct", {"low": min(wider_pct), "high": max(wider_pct)}, "on any column: it is")
put(GO, "oracle_certificate_recovery", central["recovery_nats"], "high certified variance, with")
put(GO, "split_cost", central["split_cost_nats"], "at the oracle certificate against a")
put(GO, "sampling_correction_eps", cs["eps_lln"], "and $\\varepsilon =")
put(GO, "variance_floor_lowest", cs["v_grid"][0], "so a floor of")
low_mean = kc["Bernoulli(.1)"]["m_cell"]
put(GO, "low_mean", low_mean, "constrains them at no mean. a mean of")
put(GO, "low_mean_variance_cap", low_mean * (1 - low_mean), "caps the variance at")
put(GO, "next_variance_floor", cs["v_grid"][1], "below the next floor measured,")

# %% [markdown]
# ### The regime of each member

# %%
put_group(GO, "binary_fixed_recovery_nats_guide", {"low": min(fixed_rec), "high": max(fixed_rec)},
          "uses the actual quantile, worth")
put_group(GO, "median_income_margin",
          {"n25": cert[("ca_medinc", 25)]["symmetrized"]["hedged_over_certified_interp"],
           "n100": cert[("ca_medinc", 100)]["symmetrized"]["hedged_over_certified_interp"]},
          "on median income,")
put_group(GO, "composition_gain_guide", {"low": min(g_all), "high": max(g_all)}, "hedged interval by construction,")

ext = load("extremal_bet_vs_gaussian_efficient.json")
mr = [v["ratio"] for v in ext["matched_rand"].values()]
assert abs(min(mr) - ext["summary"]["matched_rand_ge_over_2pt_min"]) < 1e-12
eoc = [1 / v for k, v in rb["extremal_over_composition"].items()
       if k.split(":")[0] in HIGH and int(k.split(":")[1]) <= 100]
sup_wins = [c for k, c in led.items() if k[1] in N4
            and c["ratio_interp"]["hc_anytime_over_up_sup"] > 1 and c["ratio_interp"]["prpl_cs_over_up_sup"] > 1]
n_sup = sum(1 for k in led if k[1] in N4)
bin_wins = [k for k, c in widths.items() if c["ledger_ville"]["E_width"] < min(c["hedged_cs"]["E_width"],
                                                                                 c["prpl_eb_cs"]["E_width"])]
# The columns are the kernel's p columns: the frozen NeurIPS variant reads this table and does not load the
# array package. Each cell opens with the \raggedright that >{\raggedright\arraybackslash} put there, and a
# cell of the last column also restores \\ to end the row, as \arraybackslash did.
RAGGED, RAGGED_LAST = "\\raggedright ", "\\raggedright\\let\\\\\\tabularnewline "
guide = [
    "\\begin{tabular}{@{}p{0.17\\linewidth}p{0.12\\linewidth}p{0.25\\linewidth}p{0.37\\linewidth}@{}}",
    "\\toprule",
    f"{RAGGED}observations & {RAGGED}stopping & {RAGGED}member (rate, threshold) & {RAGGED_LAST}measured record \\\\",
    "\\midrule",
    f"{RAGGED}binary & {RAGGED}fixed $n$ & {RAGGED}mixture, calibrated (deterministic) & "
    f"{RAGGED_LAST}${fx(col('hedged').min(), 2)}$--"
    f"${fx(col('hedged').max(), 2)}$ vs hedged capital and within two percent of Blaker, at $\\alpha = {fx(ALPHA, 2)}$ "
    f"in every configuration measured with $n \\ge {min(r['n'] for r in rows)}$ \\\\",
    "\\midrule",
    f"{RAGGED}general $[0,1]$ & {RAGGED}fixed $n$ & {RAGGED}extremal two-point bet, randomized inversion & "
    f"{RAGGED_LAST}${fx(min(mr), 3)}$--${fx(max(mr), 3)}$ "
    "vs the randomized Gaussian-efficient interval on matched paths and uniforms, on all four laws at every $n$ "
    "measured; "
    f"${fx(min(eoc), 2)}$--${fx(max(eoc), 2)}$ vs the certified composition on the four real columns of highest "
    "variance at $n \\le 100$ \\\\",
    "\\midrule",
    f"{RAGGED}any & {RAGGED}optional stopping & {RAGGED}mixture, Ville at $\\sup_t$ & "
    f"{RAGGED_LAST}ahead of both sequential comparators in ${len(sup_wins)}$ "
    f"of ${n_sup}$ configurations on eight real columns and ${len(bin_wins)}$ of ${len(widths)}$ on binary laws \\\\",
    "\\bottomrule",
    "\\end{tabular}",
]
write_table("member_guide.tex", "\n".join(guide))

# %% [markdown]
# ### The plug-in against the mixture under a misspecified working model

# %%
cont_cols = [c for c in v0 if c != "covtype_pool1"]
hi_nv = [100 * (c["ratio_interp"]["flat_over_up_sup"] - 1) for k, c in led.items()
         if k[1] in N4 and k[0] in cont_cols and c["nv0"] > 5]
put_group(GO, "plugin_wider_high_nv_pct", {"low": min(hi_nv), "high": max(hi_nv)}, "the plug-in is")
occ_nv = [100 * (c["ratio_interp"]["flat_over_up_sup"] - 1) for k, c in led.items()
          if k[0] == "ca_aveoccup" and k[1] <= 100]
assert max(led[("ca_aveoccup", n)]["nv0"] for n in (25, 50, 100)) < 0.02
put_group(GO, "plugin_wider_occupancy_pct", {"low": min(occ_nv), "high": max(occ_nv)}, "occupancy, below $0.02$, it is")
print("general-observations tables and numbers recorded")

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) - 1 for g in NUMBERS.values()), "records")
