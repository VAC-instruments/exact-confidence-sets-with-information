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
# # The appendices: the plug-in cumulant, the applications, the experimental detail and the summary tables
#
# This notebook records the numbers that the paper prints from its related-work section to its end:
# the caption of the table that names one member per regime, the obstruction to a plug-in empirical
# cumulant, the applications appendix (off-policy value, SGD iterates and bandits), and the section
# "Experimental detail". It also writes three results tables: the member guide and the two tables of
# principal findings by family. It runs no experiment and needs no GPU; it finishes in a few seconds
# on a CPU.
#
# The plug-in cumulant numbers are closed forms and exact computations on a two-point law, made here.
# Every other number restates a stored result that another notebook of this folder reads too; this
# notebook reads those stored files by their explicit paths under `../results/` and recomputes each
# value from them.
#
# Each table goes to `../tables/appendix_summary/` as its `tabular` alone. Every number is written to
# `../results/numbers_appendix_summary.json` at full precision, with the words printed just before
# it (`at`), so a value counts only where the paper prints it.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import special, stats

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
TOPIC = "appendix_summary"
RESULTS = ROOT / "results"
TAB = ROOT / "tables" / TOPIC
TAB.mkdir(parents=True, exist_ok=True)


def load_json(rel: str):
    """One stored result file, by its path under ../results/."""
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def load_jsonl(rel: str) -> list[dict]:
    """Stored per-cell rows (JSON lines), by their path under ../results/."""
    text = (RESULTS / rel).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_jsonl_gz(rel: str) -> list[dict]:
    """Stored per-cell rows (gzipped JSON lines), by their path under ../results/."""
    with gzip.open(RESULTS / rel, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_table(name: str, tabular: str) -> None:
    """A table's tabular environment alone; the caption and label stay in the paper."""
    assert tabular.lstrip().startswith("\\begin{tabular") and tabular.rstrip().endswith("\\end{tabular}")
    assert "@@" not in tabular, "an unfilled cell"
    (TAB / name).write_text(tabular.rstrip() + "\n", encoding="utf-8")
    print(f"wrote tables/{TOPIC}/{name}")


def fill(template: str, cells: dict) -> str:
    """Put each formatted cell into its slot @@NAME@@ of a tabular template."""
    out = template
    for k, v in cells.items():
        slot = f"@@{k}@@"
        assert slot in out, k
        out = out.replace(slot, v)
    return out


NUMBERS: dict[str, dict] = {}


def put(group: str, key: str, value, at) -> None:
    """One reported number of the paper's main file, scoped by the words printed just before it."""
    v = float(value)
    assert math.isfinite(v), (group, key, value)
    g = NUMBERS.setdefault(group, {})
    assert key not in g, f"duplicate key {group}.{key}"
    g[key] = {"value": v, "at": at}


def put_group(group: str, key: str, values: dict, at) -> None:
    """Several reported numbers under one anchor (a range, a pair, a list)."""
    g = NUMBERS.setdefault(group, {})
    assert key not in g, f"duplicate key {group}.{key}"
    rec = {"at": at}
    for k, v in values.items():
        v = float(v)
        assert math.isfinite(v), (group, key, k, v)
        rec[k] = v
    g[key] = rec


def floor_to(x: float, d: int) -> float:
    """The largest number at ``d`` decimals not above ``x``: the printed form of a lower bound."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """The smallest number at ``d`` decimals not below ``x``: the printed form of an upper bound."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def fx(x: float, d: int) -> str:
    """A number at ``d`` decimals, rounded to nearest."""
    return f"{x:.{d}f}"


def sci(x: float, digits: int) -> tuple[str, int]:
    """Mantissa (at ``digits`` decimals) and exponent of ``x`` in scientific notation."""
    e = math.floor(math.log10(abs(x)))
    m = x / 10**e
    if round(m, digits) >= 10:
        e += 1
        m = x / 10**e
    return f"{m:.{digits}f}", e


# %% [markdown]
# ## The obstruction to a plug-in empirical cumulant
#
# Centered Bernoulli increments: $d = 1 - p$ with probability $p$ and $d = -p$ otherwise, at a fixed
# tilt $\lambda$. After $t$ increments with $k$ successes the recentered empirical cumulant is the
# centered cumulant of a Bernoulli$(k/t)$ law, $\log(1 + (k/t)(e^\lambda - 1)) - \lambda k/t$, so the
# plug-in capital $M_T$ and the deficit $D_T$ depend on the path only through its running success
# count. Their exponential moments under the law are therefore exact sums over that count, computed by
# a forward pass in log space. A brute-force sum over all $2^T$ paths checks the pass at small $T$.

# %%
def cgf(lam: float, p: float) -> float:
    """The cumulant of the centered increment, log E[exp(lam d)]."""
    return math.log(p * math.exp(lam * (1 - p)) + (1 - p) * math.exp(-lam * p))


def plug_in_cgf(lam: float, k, t):
    """The recentered empirical cumulant after t increments with k successes."""
    q = np.asarray(k, dtype=float) / t
    return np.log1p(q * math.expm1(lam)) - lam * q


def tilt_quantities(lam: float, p: float) -> dict:
    """chi^2 of the tilt, the tilt's mean, the increment variance and Var(xi), from the closed forms."""
    psi1, psi2 = cgf(lam, p), cgf(2 * lam, p)
    chi2 = math.exp(psi2 - 2 * psi1) - 1.0
    m_tilt = p * (1 - p) * (math.exp(lam * (1 - p)) - math.exp(-lam * p)) / math.exp(psi1)
    var_d = p * (1 - p)
    var_xi = chi2 - 2 * lam * m_tilt + lam**2 * var_d
    return {"psi": psi1, "chi2": chi2, "m_tilt": m_tilt, "var_d": var_d, "var_xi": var_xi}


def log_exponential_moments(lam: float, p: float, T: int) -> tuple[float, float]:
    """log E[M_T] and log E[exp(D_T)] under the law, exactly, by a forward pass over the success count."""
    lp, lq = math.log(p), math.log1p(-p)
    up, down = lam * (1 - p), -lam * p
    psi = cgf(lam, p)
    wm = np.array([lq, lp])  # log weights after one increment, by success count
    wd = np.array([lq, lp])
    for t in range(2, T + 1):
        pt = plug_in_cgf(lam, np.arange(t), t - 1)
        nm = np.full(t + 1, -np.inf)
        nd = np.full(t + 1, -np.inf)
        nm[:t] = np.logaddexp(nm[:t], wm + lq + down - pt)
        nm[1:] = np.logaddexp(nm[1:], wm + lp + up - pt)
        nd[:t] = np.logaddexp(nd[:t], wd + lq + psi - pt)
        nd[1:] = np.logaddexp(nd[1:], wd + lp + psi - pt)
        wm, wd = nm, nd
    return float(special.logsumexp(wm)), float(special.logsumexp(wd))


def brute_force_moments(lam: float, p: float, T: int) -> tuple[float, float]:
    """The same two moments by summing over every path of length T (small T only)."""
    psi = cgf(lam, p)
    em = ed = 0.0
    for path in itertools.product((0, 1), repeat=T):
        prob = math.prod(p if s else 1 - p for s in path)
        k = path[0]
        log_m = log_d = 0.0
        for t in range(2, T + 1):
            pt = float(plug_in_cgf(lam, k, t - 1))
            d = (1 - p) if path[t - 1] else -p
            log_m += lam * d - pt
            log_d += psi - pt
            k += path[t - 1]
        em += prob * math.exp(log_m)
        ed += prob * math.exp(log_d)
    return math.log(em), math.log(ed)


for lam_c, p_c in ((0.5, 0.5), (5.0, 0.02), (1.3, 0.2)):
    exact = log_exponential_moments(lam_c, p_c, 12)
    brute = brute_force_moments(lam_c, p_c, 12)
    assert max(abs(a - b) for a, b in zip(exact, brute)) < 1e-9, (lam_c, p_c, exact, brute)
print("forward pass agrees with the sum over all 4096 paths at T = 12 on three laws")

G = "plug_in_cumulant_obstruction"
# The two Bernoulli instances of the paragraph (their settings): a symmetric law at a small tilt and a
# rare-jump law at a large one; the level is the paper's alpha = 0.05.
P_SYM, LAM_SYM = 0.5, 0.5
P_JUMP, LAM_JUMP = 0.02, 5.0
ALPHA = 0.05
T_SHORT, T_LONG = 500, 2000

sym = tilt_quantities(LAM_SYM, P_SYM)
jump = tilt_quantities(LAM_JUMP, P_JUMP)
lm_sym_short, _ = log_exponential_moments(LAM_SYM, P_SYM, T_SHORT)
lm_sym_long, _ = log_exponential_moments(LAM_SYM, P_SYM, T_LONG)
lm_jump, ld_jump = log_exponential_moments(LAM_JUMP, P_JUMP, T_SHORT)
print({"symmetric": sym, "rare jump": jump})
print("log E[M_T], symmetric law:", lm_sym_short, "(T = 500)", lm_sym_long, "(T = 2000)")
print("rare-jump law at T = 500: log E[M_T] =", lm_jump, " log E[exp(D_T)] =", ld_jump)

put(G, "rare_jump_up_probability", P_JUMP,
    ["instances below; at $(p, \\lambda) = (", "known range. centered bernoulli increments at $(p, \\lambda) = (",
     "any evidence exists: at $(p, \\lambda, \\alpha) = ("])
put_group(G, "rare_jump_realized_inflation_and_deficit_moment_T500",
          {"log_mean_capital": lm_jump, "log_mean_exp_deficit": ld_jump},
          "stays below the deficit's own moment, at")
put_group(G, "symmetric_law_settings", {"p": P_SYM, "lambda": LAM_SYM},
          "on a centered bernoulli at $(p, \\lambda) = (")
put(G, "symmetric_law_horizon_times_var_xi_T2000", T_LONG * sym["var_xi"], "where $t\\var_p(\\xi_\\lambda)$ is $")
put_group(G, "symmetric_law_log_mean_capital_against_mixture_surcharge",
          {"log_mean_capital_T500": lm_sym_short, "half_log_T500": 0.5 * math.log(T_SHORT),
           "log_mean_capital_T2000": lm_sym_long, "half_log_T2000": 0.5 * math.log(T_LONG)},
          "$\\log\\e_p[m_t]$ is $")
put(G, "rare_jump_var_xi", jump["var_xi"], "give $\\var_p(\\xi_\\lambda) = ")
harmonic = float(np.sum(1.0 / np.arange(1, T_SHORT)))  # H_{T-1}
surcharge = (T_SHORT - 1) * jump["var_xi"] + 0.5 * (jump["chi2"] - jump["var_xi"]) * harmonic
print("Gaussian-order surcharge at T = 500:", surcharge, "nats;", surcharge / ld_jump, "times the deficit moment")
assert math.floor(surcharge / ld_jump) == 16
put(G, "rare_jump_gaussian_order_surcharge_T500", surcharge, "surcharge} reads $")
put(G, "rare_jump_cgf", jump["psi"], ["deficit is at most $\\psi(\\lambda) = ",
                                     "the exact compensator holds $\\psi(\\lambda) = "])
put(G, "rare_jump_deficit_ceiling_T500", (T_SHORT - 1) * jump["psi"], "is at most $(t-1)\\psi(\\lambda) = ")
put(G, "rare_jump_deficit_moment_T500", ld_jump, "= 635.4$ nats; it is $")
# On a null path the recentered estimate is zero until the first success: each failure adds
# lambda * d = -lambda p, and the first success lambda (1 - p).
cost_per_failure = LAM_JUMP * P_JUMP
first_success_gain = LAM_JUMP * (1 - P_JUMP)
put(G, "rare_jump_cost_per_failure", cost_per_failure, "each failure costs only $\\lambda p = ")
put(G, "rare_jump_first_success_exponent", first_success_gain, "multiplies the capital by $e^{")
put(G, "level", ALPHA, ["which clears the $\\alpha = ", "\\alpha) = (0.02, 5, "])
budget = math.log(1 / ALPHA)
max_failures = math.floor((first_success_gain - budget) / cost_per_failure + 1e-12)
assert max_failures + 1 == 20  # "as long as fewer than 20 failures precede it"
put(G, "rare_jump_failure_probability", 1 - P_JUMP, "with probability $1 - ")
put(G, "rare_jump_success_within_20_rounds", 1 - (1 - P_JUMP) ** (max_failures + 1), "^{20} \\approx ")
# The validity floor of the unseen-jump proposition: the smallest integer k above
# log(1/(1-alpha)) / log(1/(1-p)), and the floor lambda (1-p) - lambda p (k - 1) - log(1/alpha).
k_floor = math.floor(math.log(1 / (1 - ALPHA)) / math.log(1 / (1 - P_JUMP))) + 1
assert k_floor == 3  # "within the first three rounds"
floor_nats = LAM_JUMP * (1 - P_JUMP) - LAM_JUMP * P_JUMP * (k_floor - 1) - budget
put(G, "rare_jump_validity_floor_nats", floor_nats, "it requires more than $")
put(G, "rare_jump_range_envelope_per_round", LAM_JUMP**2 / 8, "the range envelope holds $\\lambda^2/8 = ")
# "Both clear the floor": a constant per-round penalty phi holds c_t = t * phi by round t, and the floor
# asks for c_t above it at some round t <= k_floor.
assert k_floor * LAM_JUMP**2 / 8 > floor_nats and k_floor * jump["psi"] > floor_nats
print(json.dumps(NUMBERS[G], indent=1))

# %% [markdown]
# ## The table that names one member per regime, and its caption
#
# The table restates measurements of the bounded-mean evaluation, and so does its caption. This cell
# recomputes every cell from the stored files that evaluation reads: the binary fixed-sample widths,
# the randomized extremal bet against the randomized Gaussian-efficient interval, the real columns'
# certified composition and extremal bet, the real columns' sequential comparators and the binary
# laws' sequential widths.

# %%
BMO = "bounded_mean_observations/"
fixed_n = load_json(BMO + "fixed_n_intervals.json")
hedged_over_mixture, blaker_gap = [], []
for cell in fixed_n["results"].values():
    led_w = cell["ledger_calibrated_exact"]["E_width"]
    hedged_over_mixture.append(cell["hedged_ci"]["E_width"] / led_w)
    blaker_gap.append(abs(cell["blaker_exact"]["E_width"] / led_w - 1.0))
sizes = [int(k.split("_")[0][1:]) for k in fixed_n["results"]]
assert max(blaker_gap) < 0.02  # "within two percent of Blaker"
fixed_n_level = float(fixed_n["alpha"])  # one level for every configuration of the fixed-sample grid

ext_vs_ge = load_json(BMO + "extremal_bet_vs_gaussian_efficient.json")
ge_over_extremal = [v["ratio"] for v in ext_vs_ge["matched_rand"].values()]
assert len({k.split("|")[0] for k in ext_vs_ge["matched_rand"]}) == 4  # "on all four laws"

real_betting = load_json(BMO + "real_columns_betting.json")
HIGH_VARIANCE = real_betting["classes"]["high"]
assert len(HIGH_VARIANCE) == 4  # "the four real columns of highest variance"
N_EXTREMAL_MAX = 100  # the horizons at which the extremal bet was run on the real columns
composition_over_extremal = [1.0 / v for k, v in real_betting["extremal_over_composition"].items()
                             if k.split(":")[0] in HIGH_VARIANCE and int(k.split(":")[1]) <= N_EXTREMAL_MAX]

real_ledger = load_json(BMO + "real_columns_ledger.json")
seq_cells = {(c["column"], c["n"]): c for c in real_ledger["cells"]}
SEQ_N = (25, 50, 100, 300)  # the horizons of the sequential comparison
seq_read = [c for k, c in seq_cells.items() if k[1] in SEQ_N]
assert len({c["column"] for c in seq_read}) == 8  # "on eight real columns"
seq_wins = [c for c in seq_read
            if c["ratio_interp"]["hc_anytime_over_up_sup"] > 1 and c["ratio_interp"]["prpl_cs_over_up_sup"] > 1]
binary_widths = load_json(BMO + "ville_deficit_binary.json")["results"]["widths"]
binary_wins = [k for k, c in binary_widths.items()
               if c["ledger_ville"]["E_width"] < min(c["hedged_cs"]["E_width"], c["prpl_eb_cs"]["E_width"])]

MEMBER_GUIDE = r"""\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.17\linewidth}>{\raggedright\arraybackslash}p{0.12\linewidth}>{\raggedright\arraybackslash}p{0.25\linewidth}>{\raggedright\arraybackslash}p{0.37\linewidth}@{}}
    \toprule
    observations & stopping & member (rate, threshold) & measured record \\
    \midrule
    binary & fixed $n$ & mixture, calibrated (deterministic) & $@@HEDGED_LOW@@$--$@@HEDGED_HIGH@@$ vs hedged capital and within two percent of Blaker, at $\alpha = @@ALPHA@@$ in every configuration measured with $n \ge @@N_MIN@@$ \\
    \midrule
    general $[0,1]$ & fixed $n$ & extremal two-point bet, randomized inversion & $@@GE_LOW@@$--$@@GE_HIGH@@$ vs the randomized Gaussian-efficient interval on matched paths and uniforms, on all four laws at every $n$ measured; $@@COMP_LOW@@$--$@@COMP_HIGH@@$ vs the certified composition on the four real columns of highest variance at $n \le @@N_EXT@@$ \\
    \midrule
    any & optional stopping & mixture, Ville at $\sup_t$ & ahead of both sequential comparators in $@@SEQ_WINS@@$ of $@@SEQ_ALL@@$ configurations on eight real columns and $@@BIN_WINS@@$ of $@@BIN_ALL@@$ on binary laws \\
    \bottomrule
  \end{tabular}"""
write_table("member_guide.tex", fill(MEMBER_GUIDE, {
    "HEDGED_LOW": fx(min(hedged_over_mixture), 2), "HEDGED_HIGH": fx(max(hedged_over_mixture), 2),
    "ALPHA": fx(fixed_n_level, 2), "N_MIN": str(min(sizes)),
    "GE_LOW": fx(min(ge_over_extremal), 3), "GE_HIGH": fx(max(ge_over_extremal), 3),
    "COMP_LOW": fx(min(composition_over_extremal), 2), "COMP_HIGH": fx(max(composition_over_extremal), 2),
    "N_EXT": str(N_EXTREMAL_MAX),
    "SEQ_WINS": str(len(seq_wins)), "SEQ_ALL": str(len(seq_read)),
    "BIN_WINS": str(len(binary_wins)), "BIN_ALL": str(len(binary_widths)),
}))
print("hedged over mixture:", min(hedged_over_mixture), max(hedged_over_mixture), "Blaker gap", max(blaker_gap))
print("GE over extremal:", min(ge_over_extremal), max(ge_over_extremal))
print("composition over extremal:", min(composition_over_extremal), max(composition_over_extremal))
print("sequential wins:", len(seq_wins), "of", len(seq_read), "; binary:", len(binary_wins), "of", len(binary_widths))

# The caption (and the main text's guide): the certified composition inside hedged capital, over every
# real column within the grids' range of means, at every horizon and level measured.
gain = [c["ratio_interp"][f"hedged_over_composition|a{a}"] for c in real_betting["composition_cells"]
        for a in c["alphas"] if c["in_domain"].get(f"composition|a{a}")]
print("hedged over composition, in the grids' range of means:", len(gain), min(gain), max(gain))
put_group("member_guide_caption", "hedged_over_composition_in_domain", {"low": min(gain), "high": max(gain)},
          ["hedged-capital interval by construction and $", "hedged-capital interval by construction, $"])

# %% [markdown]
# ## Applications: off-policy value from logged data
#
# The per-cell rows of the real-data run carry, for each table (cover type, digits), overlap target,
# horizon, estimand and member, the mean width on the policy-value scale and the coverage. The
# inverse-propensity variable is `ips`; the doubly robust variable with the cross-fit outcome model is
# `dr_mean`, and with the held-out classifier `dr_model`. Target `A` is the overlap $w_{\max} = 7/3$.

# %%
bm_rows = load_jsonl_gz("real_betting_members/betting_members_per_cell.jsonl.gz")
OPE = {r["cell_id"]: r for r in bm_rows if r["cell_id"].startswith("ope:")}
assert len(OPE) == 8 and all(r["exit_status"] == "ok" for r in OPE.values())
TABLES = ("covtype", "digits")
TARGETS = ("A", "B")
HORIZONS = (100, 1000)


def ope_m(table: str, target: str, n: int) -> dict:
    return OPE[f"ope:{table}:{target}:{n}"]["measurements"]


def ope_width(table: str, target: str, n: int, estimand: str, member: str) -> float:
    return ope_m(table, target, n)["estimands"][estimand][member]["width_psi"]["mean"]


cfg = OPE["ope:covtype:A:100"]["config"]
ESTIMANDS, MEMBERS = cfg["estimands"], cfg["members"]
assert cfg["target"] == "A" and "7/3" in cfg["target_label"]

G = "off_policy_value"
put_group(G, "range_calibrated_ips_over_composition_dr_n1000",
          {t: ope_width(t, "A", 1000, "ips", "hoeffding") / ope_width(t, "A", 1000, "dr_mean", "composition")
           for t in TABLES}, "variance adaptation, reaching $")
put_group(G, "range_over_variance_adaptive_on_dr",
          {f"{t}_n{n}": ope_width(t, "A", n, "dr_mean", "hoeffding") / ope_width(t, "A", n, "dr_mean", "composition")
           for n in HORIZONS for t in TABLES}, "widens with the horizon, from $")
put_group(G, "held_out_classifier_dr_over_ips_composition_n1000",
          {t: ope_m(t, "A", 1000)["dr_over_ips"]["dr_model|composition"]["ratio"] for t in TABLES},
          "under the composition at $n = 1000$ is $")
put_group(G, "cross_fit_dr_over_ips_composition_n1000",
          {t: ope_m(t, "A", 1000)["dr_over_ips"]["dr_mean|composition"]["ratio"] for t in TABLES},
          "inverse-propensity width, against $")
cov = [ope_m(t, g, n)["estimands"][e][m]["coverage"]["mean"]
       for t in TABLES for g in TARGETS for n in HORIZONS for e in ESTIMANDS for m in MEMBERS]
assert len(cov) == 160
put_group(G, "coverage_every_member_and_configuration", {"low": min(cov), "high": max(cov)},
          "every member covers in every configuration, at $")
print(json.dumps(NUMBERS[G], indent=1))

# The figure's caption: panel (a) on the cover-type table at w_max = 7/3, ten pairings of a member with
# the inverse-propensity or the cross-fit doubly robust variable; panel (c) the composition over hedged
# capital in all 32 configurations of table, overlap, estimand and horizon.
G = "off_policy_value_caption"
pairings = {n: {(m, e): ope_width("covtype", "A", n, e, m) for m in MEMBERS for e in ("ips", "dr_mean")}
            for n in HORIZONS}
assert all(len(p) == 10 for p in pairings.values())
best100 = min(pairings[100], key=pairings[100].get)
best1000 = min(pairings[1000], key=pairings[1000].get)
assert best100 == ("composition", "ips") and best1000 == ("composition", "dr_mean"), (best100, best1000)
put(G, "narrowest_pairing_width_n100", pairings[100][best100], "the narrowest of the 10 pairings ($")
put(G, "narrowest_pairing_width_n1000", pairings[1000][best1000], "the composition is the narrowest ($")
put(G, "ips_over_dr_under_composition_n1000",
    pairings[1000][("composition", "ips")] / pairings[1000][("composition", "dr_mean")], "ringed), $")
comp_over_hedged = [ope_width(t, g, n, e, "composition") / ope_width(t, g, n, e, "hedged")
                    for t in TABLES for g in TARGETS for n in HORIZONS for e in ESTIMANDS]
assert len(comp_over_hedged) == 32
put_group(G, "composition_over_hedged_all_configurations",
          {"low": min(comp_over_hedged), "high": max(comp_over_hedged)}, "32 markers overlap at $")
print(json.dumps(NUMBERS[G], indent=1))

# %% [markdown]
# ## Applications: the SGD iterates and the bandit policies
#
# The SGD numbers come from the stored calibration run on the least-squares trajectories of the diabetes
# corpus. The bandit numbers come from the stored best-arm identification rerun (four configurations,
# mean pulls over 200 replicates) and from the stored joint-ellipsoid cells on two real reward pools.

# %%
sgd = load_json("lattice_simplex_policy/sgd_calibration_real.json")
A_SGD = float(sgd["alpha"])
G = "sgd_iterates"
put(G, "pointwise_band_anytime_miss_rate", sgd["clt_band_anytime_miss_rate"], "is left anytime by $")
put(G, "fixed_tilt_envelope_over_pointwise_band",
    math.sqrt(2 * math.log(1 / A_SGD)) / stats.norm.ppf(1 - A_SGD / 2),
    "\\sqrt{2\\log(1/\\alpha)}/z_{\\alpha/2} = ")
put(G, "level", A_SGD, "= 1.249$ at $\\alpha=")
print(json.dumps(NUMBERS[G], indent=1))

G = "bandit_policies"
# The joint ellipsoid's level, read back from the Bonferroni critical value each stored cell carries:
# z_bonf = z_{alpha / (2K)}.
joint = load_json("real_streams/joint_ellipsoid_cells.json")
levels_joint, joint_z = [], []
for pool in joint:
    for c in pool["measurements"]["configs"].values():
        levels_joint.append(2 * c["K"] * stats.norm.sf(c["z_bonf"]))
        if c["n"] in (50, 100):  # "50 or 100 pulls per arm", at the population per-arm scales
            o = c["oracle_scale"]["ellipsoid_chi2"]
            joint_z.append((o["coverage"], o["n"]))
assert max(levels_joint) - min(levels_joint) < 1e-9
a_joint = float(np.mean(levels_joint))
nominal_joint = 1.0 - a_joint
z_dev = [abs(cv - nominal_joint) / math.sqrt(nominal_joint * (1 - nominal_joint) / r) for cv, r in joint_z]
print("joint ellipsoid level", a_joint, "; largest |coverage - nominal| in standard errors:", max(z_dev),
      "over", len(z_dev), "configurations")
put(G, "joint_ellipsoid_nominal_coverage", nominal_joint, "stays within three monte carlo standard errors of $")

best_arm = load_json("lattice_simplex_policy/best_arm_rerun.json")
ba_cfg = best_arm["configs"]
assert len(ba_cfg) == 4
assert all(ba_cfg[c]["SE-KT"]["errors"] == 0 for c in ba_cfg)  # "at zero misidentifications"
lead = [ba_cfg[c]["pull_ratio_vs_SE-KT"][m] for c in ba_cfg for m in ("SE-hedged", "SE-EB")]
# "by 1.29x to 1.84x ... on every configuration measured": a range over every configuration, printed
# with its low end rounded down and its high end rounded up.
put_group(G, "elimination_pull_ratio_every_configuration",
          {"low": floor_to(min(lead), 2), "low_extremum": min(lead),
           "high": ceil_to(max(lead), 2), "high_extremum": max(lead)}, "empirical-bernstein sequences by $")
low_mean = min(float(k.split("(")[1].split(")")[0]) for k in best_arm["width_diagnostic"])
put(G, "low_mean_arm", low_mean, "cannot see that a bernoulli$(")
put(G, "low_mean_arm_variance", low_mean * (1 - low_mean), "bernoulli$(0.1)$ arm's variance is $")
low_cfg = [c for c in ba_cfg if "lowmean" in c]
assert len(low_cfg) == 1
put(G, "lilucb_over_mixture_pulls_low_mean", ba_cfg[low_cfg[0]]["pull_ratio_vs_SE-KT"]["lilUCB"],
    "elimination under the mixture finishes $")
print(json.dumps(NUMBERS[G], indent=1))

# %% [markdown]
# ## Experimental detail
#
# The heavy-tailed real substrate is the block-population column; the second real column is household
# occupancy. Both comparisons are stored with their substrate's moments, the coverage and the width over
# the calibrated member's at each horizon; the comparison panel at $n = 40$ adds Catoni's interval and
# the Gaussian-efficient betting interval.

# %%
blockpop = load_json("real_bounded_mean/block_population_comparison.json")
panels = load_json("real_bounded_mean/comparison_panels.json")
occupancy = load_json("real_bounded_mean/household_occupancy_comparison.json")
A_DET = float(blockpop["alpha"])
assert panels["n"] == 40 and blockpop["panel_n"] == 40 and float(panels["alpha"]) == A_DET
G = "experimental_detail"
put_group(G, "heavy_tailed_substrate_moments",
          {"skewness": blockpop["substrate"]["skewness"], "kurtosis": blockpop["substrate"]["kurtosis"]},
          "includes a real substrate of skewness $")
put(G, "two_tailed_markov_over_calibrated_gaussian",
    math.sqrt(2 * math.log(2 / A_DET)) / stats.norm.ppf(1 - A_DET / 2),
    "\\sqrt{2\\log(2/\\alpha)}/z_{\\alpha/2} = ")
at40 = blockpop["sweep_n"]["40"]
spent40 = at40["Exact (budget spent)"]
assert spent40["width_over_calibrated_threshold"] == 1.0
put_group(G, "width_over_calibrated_n40",
          {"markov_threshold": at40["Exact (budget granted)"]["width_over_calibrated_threshold"],
           "catoni": panels["real_substrate_extra"]["Catoni (true variance)"]["width"] / spent40["width"]},
          "real substrate at $n = 40$ it is $")
sota = {"prpl_eb": at40["PrPl-EB (WSR Thm 2)"], "hedged": at40["Hedged capital (WSR Thm 3)"],
        "ge_betting": panels["real_substrate_extra"]["GE-betting (Martinez-Taboada & Ramdas)"]}
assert all(v["coverage"] >= 1 - A_DET for v in sota.values())  # "keep coverage there"
sota_ratio = {"prpl_eb": sota["prpl_eb"]["width_over_calibrated_threshold"],
              "hedged": sota["hedged"]["width_over_calibrated_threshold"],
              "ge_betting": sota["ge_betting"]["width"] / spent40["width"]}
put_group(G, "state_of_the_art_over_calibrated_n40",
          {"low": min(sota_ratio.values()), "high": max(sota_ratio.values())}, "intervals keep coverage there at $")
put(G, "second_column_skewness", occupancy["substrate"]["skewness"], "a second real column of skewness $")
occ = [occupancy["sweep_n"][n] for n in occupancy["sweep_n"]]
occ_cov = [c["Calibrated threshold"]["coverage"] for c in occ]
put_group(G, "second_column_calibrated_coverage", {"low": min(occ_cov), "high": max(occ_cov)},
          "the calibrated-threshold set covers between $")
occ_catoni = [c["Catoni (true variance)"]["width_over_calibrated_threshold"] for c in occ]
put_group(G, "second_column_catoni_over_calibrated", {"low": min(occ_catoni), "high": max(occ_catoni)},
          "interval at the population variance at $")
# The Monte Carlo protocol's precision on a Type-I rate: at 2,000 replicates, the 95% Clopper-Pearson
# interval on a rate of 0.05 (100 rejections) has half-width below 0.01, an upper bound printed to 2 decimals.
put(G, "protocol_type_one_ci_level", 0.95, "the clopper--pearson $")
_cp_lo = stats.beta.ppf(0.025, 100, 2000 - 100 + 1)
_cp_hi = stats.beta.ppf(0.975, 100 + 1, 2000 - 100)
_cp_half = float(_cp_hi - _cp_lo) / 2
assert _cp_half < 0.01, _cp_half
put_group(G, "protocol_type_one_ci_half_width", {"value": ceil_to(_cp_half, 2), "extremum": _cp_half},
          "type-i rate of $0.05$ has half-width below $")
# The protocol names two exceptions to fixed seeds. The second prints the domain-gap study's rank correlation
# with the kernel maximum-mean discrepancy on an earlier subsample, whose per-domain rows are stored.
gap_earlier = [c for c in load_jsonl("meta_analysis_coincidence/domain_gap_earlier_subsample.jsonl")
               if c["corruption"] != "__clean__"]
put(G, "domain_gap_mmd_rank_correlation_earlier_subsample",
    stats.spearmanr([c["mmd"] for c in gap_earlier], [c["dbar_w"] for c in gap_earlier]).statistic,
    "rank correlations with the kernel maximum-mean discrepancy, $")
print("state of the art over calibrated at n = 40:", sota_ratio)
print(json.dumps(NUMBERS[G], indent=1))

# %% [markdown]
# ## The tables of principal findings by family
#
# Each cell restates a stored result of one experiment family. Every number is formatted from the stored
# value at the precision the paper prints. Where a row states a comparison only inside a band of detection
# rates, the band's ends are settings of the reading, recorded with the numbers; the cell checks the
# comparison at every stored configuration inside the band.

# %%
NUMBER_WORDS = {2: "two", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def bayes_exact_coverage(theta0: float, n: int, sigma: float, tau: float, alpha: float) -> float:
    """Exact frequentist coverage of the N(0, tau^2)-prior credible interval at the true mean theta0."""
    data_prec = n / sigma**2
    post_prec = data_prec + 1.0 / tau**2
    s = data_prec / post_prec
    half = stats.norm.ppf(1.0 - alpha / 2.0) / math.sqrt(post_prec)
    bias = (s - 1.0) * theta0
    sd = s * sigma / math.sqrt(n)
    return float(stats.norm.cdf((half - bias) / sd) - stats.norm.cdf((-half - bias) / sd))


# Calibration and width: the coverage sweep across the true mean.
piv = load_json("main_figures/gaussian_mean_coverage_across_theta.json")
SIGMA_PIV = 1.0  # the sweep's known scale
tau_mid, tau_one = piv["bayes_tau_list"][1], piv["bayes_tau_list"][2]
theta_edge = max(abs(t) for t in piv["theta"])
cov_tau1_edge = bayes_exact_coverage(theta_edge, piv["n"], SIGMA_PIV, tau_one, piv["alpha"])

# The GLM confidence sequence on two real designs (24 main configurations).
glm = [r for r in load_jsonl("pac_bayes_glm_pool/glm_ladder_per_cell.jsonl")
       if r["config"]["kind"] == "main" and r["exit_status"] == "ok"]
assert len(glm) == 24
gm = [r["measurements"] for r in glm]
published_cov = min(min(m["coverage"]["lyj_tab"]["p"], m["coverage"]["lyj_ell"]["p"]) for m in gm)
plugin = [m["coverage"]["plugin"] for m in gm]
# The plug-in member runs one replicate count at one nominal level in every configuration, and the stored
# flag reads "its Wilson interval wholly below the nominal level".
plugin_reps, plugin_nominal = {p["R"] for p in plugin}, {p["nominal"] for p in plugin}
assert len(plugin_reps) == 1 and len(plugin_nominal) == 1, (plugin_reps, plugin_nominal)
assert all(p["wholly_below_nominal"] == (p["wilson95"][1] < p["nominal"]) for p in plugin)
plugin_reps, plugin_nominal = plugin_reps.pop(), plugin_nominal.pop()
plugin_below = sum(p["wholly_below_nominal"] for p in plugin)
plugin_low = min(p["covered"] / p["R"] for p in plugin)
whole_ball = sum(m["volume"]["lyj_meas"]["fills_ball"] for m in gm)
meas_ratio = [m["thresholds_nats"]["lyj_meas_mean"] / m["thresholds_nats"]["spent"] for m in gm]
tab_ratio = [m["thresholds_nats"]["lyj_tab"] / m["thresholds_nats"]["spent"] for m in gm]

# Distributional robustness: the tail-regime sweep and the household-occupancy column.
tails = load_json("main_figures/tail_regime_coverage_and_width.json")


def tail_row(law: str, method: str) -> dict:
    hit = [r for r in tails["rows"] if r["distribution"] == law and r["method"] == method]
    assert len(hit) == 1, (law, method)
    return hit[0]


fiber_t2 = tail_row("t2", "bellman")
p_catoni = [tail_row("t2", m)["width_mean"] / fiber_t2["width_mean"] for m in ("p_catoni_ci", "p_catoni_cs")]
LEVEL_KEPT, LEVEL_MISSED = 0.05, 0.025  # the levels the row reads off the six-level sweep of real columns
occ_sub = occupancy["substrate"]
largest_sd = (occ_sub["max"] - occ_sub["mean"]) / occ_sub["sd"]

# The level kept on the real columns of the parent follow-up: the exact miss probability q of the
# Gaussian-CGF fiber at the true variance, at each stored level and sample size (the six-level sweep at
# n <= 500 and the large-sample cells). Average occupancy is read on its 32,768-point lattice wherever that
# lattice was run, as the follow-up's own section reads it.
parent_cells = {r["cell_id"]: r for r in load_jsonl_gz("real_parent_followup/parent_followup_cells.jsonl.gz")}
OCCUPANCY, OCCUPANCY_FINE = "ca_aveoccup", "ca_aveoccup_p32768"  # the column of skewness OCC_SKEW, and its lattice
PARENT_SWEEP, PARENT_KINDS = "levels", ("levels", "largen")
parent_real = sorted({r["config"]["parent"] for r in parent_cells.values()
                      if r["config"]["kind"] in PARENT_KINDS and not r["config"]["is_control"]} - {OCCUPANCY_FINE})
parent_n = sorted({r["config"]["n"] for r in parent_cells.values() if r["config"]["kind"] in PARENT_KINDS})
sweep_n = sorted({r["config"]["n"] for r in parent_cells.values() if r["config"]["kind"] == PARENT_SWEEP})
sweep_levels = sorted({a for r in parent_cells.values() if r["config"]["kind"] == PARENT_SWEEP
                       for a in r["config"]["alphas"]})


def parent_miss(parent: str, n: int, level: float) -> float:
    kind = next(k for k in PARENT_KINDS if f"{k}:{parent}:{n}" in parent_cells)
    if parent == OCCUPANCY and f"{kind}:{OCCUPANCY_FINE}:{n}" in parent_cells:
        parent = OCCUPANCY_FINE
    return parent_cells[f"{kind}:{parent}:{n}"]["measurements"]["alphas"][f"{level:g}"]["members"]["gauss_zstar"]["q"]


# "keeps its level at alpha = 0.05 for n <= 500": the largest stored n up to which the fiber misses with
# probability at most the level on every column at every stored n.
kept_at = {n: all(parent_miss(p, n, LEVEL_KEPT) <= LEVEL_KEPT for p in parent_real) for n in parent_n}
n_kept = max(n for n in parent_n if all(kept_at[m] for m in parent_n if m <= n))
# "under-covers at alpha <= 0.025 on the column of skewness 97.6": in the sweep, average occupancy misses
# above the level at some n at every stored level up to LEVEL_MISSED and at no stored level above it.
occupancy_missed = {a for a in sweep_levels if any(parent_miss(OCCUPANCY, n, a) > a for n in sweep_n)}
assert occupancy_missed == {a for a in sweep_levels if a <= LEVEL_MISSED}, occupancy_missed
assert max(sweep_n) <= n_kept  # the sweep lies inside the bound
assert (NUMBER_WORDS[len(parent_real)], str(n_kept)) == ("eight", "500")  # "On eight real columns", "$n \le 500$"

# The two near-symmetric columns of the bounded-mean follow-up (dwelling age and the diabetes target, the
# two of smallest absolute skewness) at every stored horizon from 100 to the largest horizon of the
# comparison paired with the first section. Hedged capital's width over the fiber's is the follow-up's
# per-cell ratio; the deterministic Gaussian-efficient interval's is the paired ratio, on the same paths.
followup = load_json("real_bounded_mean_followup/real_columns_summary.json")
NEAR_SYMMETRIC = ("ca_houseage", "diabetes_target")
by_skewness = sorted(followup["columns"], key=lambda c: abs(followup["columns"][c]["skewness"]))
assert set(by_skewness[: len(NEAR_SYMMETRIC)]) == set(NEAR_SYMMETRIC), by_skewness
SYM_N_MIN = 100  # the smallest horizon the row reads: at n = 25 hedged capital is wider than the fiber
FOLLOWUP_LEVEL = "0.05"  # the follow-up comparison's level, at which the paired ratios take the fiber's width
paired = followup["paired_with_first_section"]
sym_n = sorted({int(k.split(":")[1]) for k in paired if int(k.split(":")[1]) >= SYM_N_MIN})
followup_cmp = {(r["config"]["law"], r["config"]["n"]): r["measurements"]["by_alpha"][FOLLOWUP_LEVEL]
                for r in load_jsonl_gz("real_bounded_mean_followup/real_columns_per_cell.jsonl.gz")
                if r["config"]["group"] == "cmp"}
hedged_narrower_pct = [100 * (1 - m["width_over_fiber"]["hedged"]["ratio"]) for (c, n), m in followup_cmp.items()
                       if c in NEAR_SYMMETRIC and min(sym_n) <= n <= max(sym_n)]
ge_det_narrower_pct = [100 * (1 - 1 / paired[f"{c}:{n}"]["fiber_over_ge_det"]["ratio"])
                       for c in NEAR_SYMMETRIC for n in sym_n]
assert (NUMBER_WORDS[len(NEAR_SYMMETRIC)], str(min(sym_n)), str(max(sym_n))) == ("two", "100", "1000")
assert (fx(min(hedged_narrower_pct), 0), fx(max(hedged_narrower_pct), 0)) == ("10", "13")
assert (fx(min(ge_det_narrower_pct), 0), fx(max(ge_det_narrower_pct), 0)) == ("17", "25")

# Dimension and geometry: the real multivariate clouds.
clouds = {}
for r in load_jsonl_gz("multidimensional_sanov/multivariate_clouds_and_pairs_cells.jsonl.gz"):
    c = r["config"]
    if c["kind"] == "ellipsoid":
        clouds[(c["cloud"], c["d"], c["n"])] = r


def cloud_coverage(r: dict, a: str, construction: str) -> float:
    e = r["measurements"]["arms"]["real_wr"]["oracle"][a][construction]
    return 1.0 - e["misses"] / e["R"]


CLOUD_ALPHAS = ("0.1", "0.05", "0.01")
mnist_short = {(d, a): (1 - float(a)) - cloud_coverage(r, a, "ell_chi2")
               for (cl, d, n), r in clouds.items() if cl == "mnist" and n == 100 for a in CLOUD_ALPHAS}
mnist_worst = max(mnist_short, key=mnist_short.get)
indep_volume = {}
for (cl, d, n), r in clouds.items():
    v = r["measurements"]["volumes"]["0.05"]["indep_gauss_log_ratio_ell_over_bonf"]
    indep_volume.setdefault(d, set()).add(round(v, 9))
assert all(len(s) == 1 for s in indep_volume.values())


def volume_ratio(K: int, alpha: float) -> float:
    """Volume of the chi^2_K ellipsoid over the Bonferroni box, for independent Gaussian coordinates."""
    r = math.sqrt(stats.chi2.ppf(1 - alpha, K))
    zb = stats.norm.ppf(1 - alpha / (2 * K))
    return math.exp(K / 2 * math.log(math.pi) - special.gammaln(K / 2 + 1) + K * math.log(r) - K * math.log(2 * zb))


VOL_D_LOW, VOL_D_HIGH = 10, 50  # the two dimensions of the stored grid at which the row prints the volume ratio
assert VOL_D_LOW in indep_volume and VOL_D_HIGH in indep_volume
vol10, vol50 = math.exp(indep_volume[VOL_D_LOW].pop()), math.exp(indep_volume[VOL_D_HIGH].pop())
assert abs(vol10 / volume_ratio(VOL_D_LOW, 0.05) - 1) < 1e-8 and abs(vol50 / volume_ratio(VOL_D_HIGH, 0.05) - 1) < 1e-8
ball_by_d: dict[int, list[float]] = {}
for (cl, d, n), r in clouds.items():
    ball_by_d.setdefault(d, []).append(cloud_coverage(r, "0.05", "ball_1side"))
BALL_D_LOW = 3  # the dimension of the stored grid at which the row prints the first coverage range
assert BALL_D_LOW in ball_by_d
# The smallest dimension from which the coverage at the dimension-free radius is zero on every real cloud.
ball_d_zero = min(d for d in ball_by_d if all(max(ball_by_d[k]) == 0.0 for k in ball_by_d if k >= d))
ball_d3 = ball_by_d[BALL_D_LOW]
ball_d30 = [c for d in ball_by_d if d >= ball_d_zero for c in ball_by_d[d]]
m10, e10 = sci(vol10, 2)
m50, e50 = sci(vol50, 2)

EXPERIMENTS_A = r"""\begin{tabular}{@{}p{0.15\linewidth}p{0.52\linewidth}p{0.30\linewidth}@{}}
    \toprule
    \textbf{Setting} & \textbf{Principal finding} & \textbf{Governing quantity} \\
    \midrule
    \multicolumn{3}{@{}l}{\textbf{Calibration and width against baselines}} \\
    \midrule
    Coverage pivotality (across $\theta$)
      & With $\sigma$ known, Wald and Bellman intervals are pivotal in
        $\theta$ by construction; an informative-prior Bayesian credible
        interval undercovers under prior--data conflict, isolating the
        frequentist-coverage cost of prior misspecification that the
        Bellman interval avoids.
      & Coverage independent of $\theta$ for Wald/Bellman; a prior with
        $\tau \le @@TAU_MID@@$ undercovers away from the prior mean,
        and $\tau = @@TAU_ONE@@$ mildly ($@@COV_TAU1@@$ at $|\theta| = @@THETA_EDGE@@$) \\
    \midrule
    GLM confidence sequence (Bernoulli)
      & The published likelihood-ratio confidence sequence and the
        calibrated-threshold set are sublevel sets of one statistic. On two real
        design matrices under a planted logistic null the published
        set and its ellipsoidal relaxation cover $@@PUB_COV@@$ in all @@N_GLM@@
        configurations while the calibrated-threshold member holds nominal
        coverage. A parametric bootstrap estimates that threshold
        without the null. \emph{Negative result:} the plug-in calibrated member,
        at that bootstrap's threshold, undercovers, its Wilson interval on $@@PLUGIN_R@@$ replicates wholly below $@@PLUGIN_NOMINAL@@$, in @@PLUGIN_BELOW@@ of the @@N_GLM@@
        configurations, at both horizons and down to $@@PLUGIN_LOW@@$. At the measured
        Lipschitz constant the published set is the whole parameter ball in
        @@WHOLE_BALL@@ of the @@N_GLM@@.
      & Published threshold, valid uniformly in time, $@@MEAS_LOW@@$--$@@MEAS_HIGH@@\times$ the
        fixed-horizon calibrated-threshold one at the measured Lipschitz constant
        ($@@TAB_LOW@@$--$@@TAB_HIGH@@\times$ at the tabulated one); the mixture threshold between them is $\log(1/\alpha)$ plus the realized code
        regret \\
    \midrule
    \textbf{Distributional robustness}
      & On @@N_PARENT@@ real columns the Gaussian-CGF fiber at the true variance keeps
        its level at $\alpha = @@LEVEL_KEPT@@$ for $n \le @@N_KEPT@@$ and under-covers at
        $\alpha \le @@LEVEL_MISSED@@$ on the column of skewness $@@OCC_SKEW@@$.
        On the @@N_SYM@@ near-symmetric real columns at $n$ from $@@SYM_N_LOW@@$ to $@@SYM_N_HIGH@@$, hedged capital is
        $@@HC_LOW@@$ to $@@HC_HIGH@@$ percent narrower than the fiber and deterministic
        Gaussian-efficient betting $@@GED_LOW@@$ to $@@GED_HIGH@@$ percent narrower.
        \emph{Negative result:} at infinite variance ($t_2$) the fiber fails;
        the $p$-Catoni intervals at the population moment of order $@@P_ORDER@@$
        cover at $@@PCAT_LOW@@$ to $@@PCAT_HIGH@@$ times its width.
      & $t_2$ coverage $@@T2_COV@@$ (vs.\ nominal $@@NOMINAL@@$); on real data, a largest
        value $@@LARGEST_SD@@$ standard deviations above the mean \\
    \midrule
    \textbf{Dimension and geometry}
      & Calibrated ellipsoidal set is super-exponentially smaller in $d$ than the
        Bonferroni / \v{S}id\'ak hyperrectangles at nominal coverage, on six real
        clouds as with independent coordinates; the same statistic at the
        dimension-free radius, for which no Markov guarantee holds, under-covers
        catastrophically. \emph{Negative result:} with the exact covariance of
        the cloud the $\chi^2_d$ threshold under-covers on heavy-tailed clouds,
        by up to $@@MNIST_SHORT@@$ on MNIST pixels at $d = @@MNIST_D@@$.
      & Volume ratio to the Bonferroni box $@@V10_M@@\!\times\!10^{@@V10_E@@}$ ($d{=}@@V10_D@@$),
        $@@V50_M@@\!\times\!10^{@@V50_E@@}$ ($d{=}@@V50_D@@$) with independent coordinates;
        dimension-free-radius coverage $@@BALL3_LOW@@$--$@@BALL3_HIGH@@$ ($d{=}@@BALL3_D@@$) to $@@BALL30@@$ ($d \ge @@BALL30_D@@$) on real clouds \\
    \bottomrule\end{tabular}"""
write_table("principal_findings_calibration_glm_robustness_geometry.tex", fill(EXPERIMENTS_A, {
    "TAU_MID": f"{tau_mid:g}", "TAU_ONE": f"{tau_one:g}", "COV_TAU1": fx(cov_tau1_edge, 3),
    "THETA_EDGE": f"{theta_edge:g}",
    "PUB_COV": fx(published_cov, 4), "N_GLM": str(len(glm)), "PLUGIN_BELOW": NUMBER_WORDS[plugin_below],
    "PLUGIN_R": str(plugin_reps), "PLUGIN_NOMINAL": fx(plugin_nominal, 2),
    "PLUGIN_LOW": fx(plugin_low, 3), "WHOLE_BALL": str(whole_ball),
    "MEAS_LOW": fx(min(meas_ratio), 1), "MEAS_HIGH": fx(max(meas_ratio), 1),
    "TAB_LOW": fx(min(tab_ratio), 1), "TAB_HIGH": fx(max(tab_ratio), 0),
    "LEVEL_KEPT": f"{LEVEL_KEPT:g}", "LEVEL_MISSED": f"{LEVEL_MISSED:g}", "OCC_SKEW": fx(occ_sub["skewness"], 1),
    "N_PARENT": NUMBER_WORDS[len(parent_real)], "N_KEPT": str(n_kept),
    "N_SYM": NUMBER_WORDS[len(NEAR_SYMMETRIC)], "SYM_N_LOW": str(min(sym_n)), "SYM_N_HIGH": str(max(sym_n)),
    "HC_LOW": fx(min(hedged_narrower_pct), 0), "HC_HIGH": fx(max(hedged_narrower_pct), 0),
    "GED_LOW": fx(min(ge_det_narrower_pct), 0), "GED_HIGH": fx(max(ge_det_narrower_pct), 0),
    "P_ORDER": f"{tails['p_moment_bound']['t2']['p']:g}",
    "PCAT_LOW": fx(min(p_catoni), 1), "PCAT_HIGH": fx(max(p_catoni), 1),
    "T2_COV": fx(fiber_t2["coverage_mean"], 3), "NOMINAL": fx(1 - tails["alpha"], 2),
    "LARGEST_SD": fx(largest_sd, 0),
    "MNIST_SHORT": fx(ceil_to(mnist_short[mnist_worst], 2), 2), "MNIST_D": str(mnist_worst[0]),
    "V10_M": m10, "V10_E": str(e10), "V50_M": m50, "V50_E": str(e50),
    "V10_D": str(VOL_D_LOW), "V50_D": str(VOL_D_HIGH),
    "BALL3_LOW": fx(min(ball_d3), 2), "BALL3_HIGH": fx(max(ball_d3), 2), "BALL3_D": str(BALL_D_LOW),
    "BALL30": fx(max(ball_d30), 0), "BALL30_D": str(ball_d_zero),
}))
print("tau = 1 exact coverage at |theta| =", theta_edge, ":", cov_tau1_edge)
print("GLM: published", published_cov, "; plug-in on", plugin_reps, "replicates at nominal", plugin_nominal,
      "; Wilson interval wholly below in", plugin_below, "down to", plugin_low,
      "; whole ball", whole_ball, "; measured", min(meas_ratio), max(meas_ratio), "; tabulated", min(tab_ratio),
      max(tab_ratio))
print("t2: fiber coverage", fiber_t2["coverage_mean"], "; p-Catoni over fiber", p_catoni, "; largest sd", largest_sd)
print("level", LEVEL_KEPT, "kept on", len(parent_real), "real columns for n <=", n_kept, "; occupancy misses at levels",
      sorted(occupancy_missed), "; near-symmetric at n", sym_n, ": hedged narrower by", min(hedged_narrower_pct),
      "to", max(hedged_narrower_pct), "percent, deterministic Gaussian-efficient by", min(ge_det_narrower_pct), "to",
      max(ge_det_narrower_pct))
print("MNIST worst shortfall", mnist_worst, mnist_short[mnist_worst], "; volumes", vol10, vol50,
      "; ball d =", BALL_D_LOW, min(ball_d3), max(ball_d3), "; zero from d =", ball_d_zero, max(ball_d30))

# %%
# Combination across sources: eight published meta-analyses.
meta = load_json("meta_analysis_coincidence/canonical_meta_analyses.json")
assert len(meta["meta_analyses"]) == 8  # "on eight published meta-analyses"
A_META = float(meta["alpha"])
z_markov = float(np.arccosh(1.0 / A_META**2) / np.sqrt(2.0 * np.log(1.0 / A_META)))
combination_factor = z_markov / stats.norm.ppf(1 - A_META / 2)
studies = [m["k"] for m in meta["meta_analyses"]]

# Sequential monitoring: the clinical trial under a schedule of looks.
trial = load_json("sequential_monitoring/clinical_trial_looks_results.json")
looks = trial["K_list"]
fiber_t1 = {K: trial["by_K"][str(K)]["markov_fiber_fixed_tilt"]["exact_H0"]["reject"] for K in looks}
ahead = [K for K in looks
         if trial["by_K"][str(K)]["lan_demets_obf"]["exact_H1"]["reject"]
         > trial["by_K"][str(K)]["markov_fiber_fixed_tilt"]["exact_H1"]["reject"]
         and trial["by_K"][str(K)]["lan_demets_obf"]["exact_H1"]["ess"]
         < trial["by_K"][str(K)]["markov_fiber_fixed_tilt"]["exact_H1"]["ess"]]
assert ahead == [K for K in looks if K >= min(ahead)]  # "when 5 or more looks are fixed in advance"
overshoot = load_json("fixed_horizon_betting/overshoot_ledger.json")["laws"]
assert len(overshoot) == 7 and sum(k.startswith("ca_") for k in overshoot) == 2  # seven laws, two real columns
delta_tau = [v["delta_tau"] for v in overshoot.values()]
attained_pct = [100 * v["level_attained_fraction"] for v in overshoot.values()]

# Sequential monitoring: the real streams at the stopping rules, for the fixed-tilt e-process and the
# one-shot construction re-tuned at every n, at each stored level (the levels share each stream's paths).
streams = [c for c in load_json("real_streams/stopping_rule_cells.json")
           if c["config"]["parent_meta"]["kind"] == "real"]
STREAM_CONSTRUCTIONS, FIRST_CROSSING = ("fixed_tilt", "per_t_one_shot"), "iii_first_crossing"
stream_levels = sorted(streams[0]["measurements"]["alphas"], key=float)
stream_rules = sorted(streams[0]["measurements"]["alphas"][stream_levels[0]]["fixed_tilt"])
assert all(sorted(c["measurements"]["alphas"], key=float) == stream_levels for c in streams)
assert all(sorted(c["measurements"]["alphas"][a][k]) == stream_rules
           for c in streams for a in stream_levels for k in STREAM_CONSTRUCTIONS)
assert FIRST_CROSSING in stream_rules
# "covers at its level at each of six rules": on every real stream, at every stored level.
assert all(c["measurements"]["alphas"][a]["fixed_tilt"][k]["coverage"] >= 1 - float(a)
           for c in streams for a in stream_levels for k in stream_rules)
# "falls below its level at the first crossing on four of the five": the same count at every stored level.
one_shot_below = {a: sum(c["measurements"]["alphas"][a]["per_t_one_shot"][FIRST_CROSSING]["coverage"] < 1 - float(a)
                         for c in streams) for a in stream_levels}
assert len(set(one_shot_below.values())) == 1, one_shot_below
n_one_shot_below = one_shot_below[stream_levels[0]]
assert (NUMBER_WORDS[len(streams)], NUMBER_WORDS[len(stream_rules)], NUMBER_WORDS[n_one_shot_below]) == (
    "five", "six", "four")  # "On five real streams", "each of six rules", "four of the five"

# A/B testing: detection by the budget N, and the Type-I rate at no lift, on every family.
ab = load_json("sequential_monitoring/ab_detection_scaling_results.json")
LIFT = ab["deltas"]["bernoulli"][3]  # the lift the row reports, a setting of the sweep
baseline = ab["theta_a"]["bernoulli"]
at_lift = [c for c in ab["cells"] if c["dist"] == "bernoulli" and c["delta"] == LIFT]
assert len(at_lift) == 1
det = {m: at_lift[0]["by_method"][m]["detection_rate"]
       for m in ("fixed_tilt_null", "kt_null_mixture", "gaussian_mixture_plugin")}
type_one = [c["by_method"][m]["detection_rate"] for c in ab["cells"] if c["delta"] == 0.0
            for m in ab["methods_new"] if m in c["by_method"]]

# The row's comparisons among the members calibrated from the null law, at every stored family and lift. A
# member detects in k of its R runs; its detection time is its mean first rejecting look over all runs,
# counting N for runs that never detect. The two bands say where a comparison is read: their ends are
# thresholds that define the band, settings of the reading and not measurements, so they are declared here,
# printed from here and recorded below at the words printed just before them.
DETECT_BAND_PCT = (10, 95)  # "where some member detects in between 10 and 95 percent of runs", ends included
EITHER_DETECTS_PCT = 10  # "at every lift at which either detects in at least 10 percent of runs"
FIXED_TILT, EXACT_MIXTURE, GAUSS_MIXTURE = "fixed_tilt_null", "kt_null_mixture", "gaussian_mixture_plugin"
ab_lifted = [c for c in ab["cells"] if c["delta"] > 0]


def ab_members(c: dict) -> list[str]:
    return [m for m in ab["methods_new"] if m in c["by_method"]]


def detects_pct_in(c: dict, m: str, low: float, high: float = 100) -> bool:
    k, runs = c["by_method"][m]["n_detected"], c["by_method"][m]["n_reps"]
    return low * runs <= 100 * k <= high * runs


def detect_time(c: dict, m: str) -> float:
    return c["by_method"][m]["restricted_mean_detect_n"]


ab_band = [c for c in ab_lifted if any(detects_pct_in(c, m, *DETECT_BAND_PCT) for m in ab_members(c))]
assert ab_band and all(c["by_method"][FIXED_TILT]["detection_rate"]
                       > max(c["by_method"][m]["detection_rate"] for m in ab_members(c) if m != FIXED_TILT)
                       for c in ab_band)  # "detects most often where some member detects in between 10 and 95"
ab_every = [c for c in ab_lifted if all(detects_pct_in(c, m, 100) for m in ab_members(c))]
assert ab_every and all(detect_time(c, m) < detect_time(c, FIXED_TILT)
                        for c in ab_every for m in (EXACT_MIXTURE, GAUSS_MIXTURE))  # "where every member detects"
ab_read = [c for c in ab_lifted if c["dist"] == "bernoulli"
           and any(detects_pct_in(c, m, EITHER_DETECTS_PCT) for m in (EXACT_MIXTURE, GAUSS_MIXTURE))]
assert ab_read and all(detect_time(c, EXACT_MIXTURE) < detect_time(c, GAUSS_MIXTURE) for c in ab_read)
G = "principal_findings_ab_testing"
put_group(G, "detection_band_percent", {"low": DETECT_BAND_PCT[0], "high": DETECT_BAND_PCT[1]},
          "most often where some member detects in between $")
put(G, "mixture_comparison_detection_floor_percent", EITHER_DETECTS_PCT,
    "approximation at every lift at which either detects in at least $")

cgf_sub = load_json("sequential_monitoring/cgf_substitution_results.json")["cells"]
half_width_err = max(c["half_width_rel_error_fixed_tilt"] for c in cgf_sub)

# Computational cost: five real columns at four sample sizes, 20 timed calls each.
timing = load_jsonl("cost_and_prediction/real_column_timing_rows.jsonl")
assert len(timing) == 20 and all(r["exit_status"] == "ok" and r["run_mode"] == "production" for r in timing)
assert all(r["measurements"].get("guard_run_pass") is True for r in timing)  # the run's slowing guard passed
TM = {(r["config"]["column"], r["config"]["n"]): r["measurements"] for r in timing}
assert len({c for c, _ in TM}) == 5  # "on five real columns"
EST, CF = "markov_fiber_estimated_cgf", "markov_threshold_fiber"


def timed(key: tuple, method: str, control: bool = False) -> np.ndarray:
    return np.asarray(TM[key][method + ("__control" if control else "")]["times_s"], dtype=float)


search_over_closed = [float(np.median(timed(k, EST)) / np.median(timed(k, CF))) for k in TM]
paired_search = []
for k in TM:
    pr = float(np.median(timed(k, EST) / timed(k, EST, control=True)))
    assert pr == TM[k][EST + "__paired_ratio_median"]
    paired_search.append(pr)
c_low, c_low_e = sci(min(search_over_closed), 1)
c_high, c_high_e = sci(max(search_over_closed), 1)
# The supplement's wall-clock curves come from another timing run (cost_and_prediction's benchmark), where the
# root-finding on the synthetic Gaussian sample is timed against the closed form at each sample size.
bench_w = load_json("cost_and_prediction/construction_time_benchmark.json")
assert bench_w["mode"] == "full" and (bench_w.get("guard") or {}).get("pass") is True
synthetic_over_closed = [r[EST]["median_s"] / r[CF]["median_s"] for r in bench_w["timing"]["gaussian"].values()
                         if EST in r and CF in r]
assert len(synthetic_over_closed) == 4  # n = 1e2 to 1e5
w_low, w_low_e = sci(min(synthetic_over_closed), 1)
w_high, w_high_e = sci(max(synthetic_over_closed), 1)

EXPERIMENTS_B = r"""\begin{tabular}{@{}p{0.15\linewidth}p{0.52\linewidth}p{0.30\linewidth}@{}}
    \toprule
    \textbf{Setting} & \textbf{Principal finding} & \textbf{Governing quantity} \\
    \midrule
    \multicolumn{3}{@{}l}{\textbf{Combination across sources}} \\
    \midrule
    Meta-analysis combination
      & On eight published meta-analyses the combination on the pooled
        statistic is centered at the inverse-variance-weighted (IVW)
        fixed-effect estimate. It is
        $z_\ast/z_{\alpha/2} = @@COMB@@$ times as wide as the IVW interval in
        every one, with strictly less budget than Bonferroni. The Bonferroni
        intersection is empty on the two most heterogeneous. Under
        heterogeneity the fixed-effect interval under-covers in
        leave-one-study-out prediction.
      & $\bar D_w = Q/(2k)$ at equal
        variances, above the bonus of the study posteriors; $@@K_LOW@@$ to $@@K_HIGH@@$ studies per meta-analysis \\
    \midrule
    \multicolumn{3}{@{}l}{\textbf{Testing and sequential deployment}} \\
    \midrule
    Sequential monitoring (clinical trial)
      & The Markov-threshold fiber with its tilt fixed in advance keeps
        Type-I below $\alpha$ under any schedule of looks by Ville's
        inequality ($@@T1_LOW@@$ to $@@T1_HIGH@@$ over $@@LOOKS_LOW@@$ to $@@LOOKS_HIGH@@$ looks); when $@@AHEAD@@$ or
        more looks are fixed in advance, Lan--DeMets calibrated to them has
        more power and a smaller expected sample size. On @@N_STREAMS@@ real streams
        the fixed-tilt e-process covers at its level at each of @@N_RULES@@
        rules. The one-shot construction, re-tuned at every $n$, falls below
        its level at the first crossing on @@N_BELOW@@ of the @@N_STREAMS@@.
      & Overshoot $\Delta_\tau$ at the first crossing $@@OV_LOW@@$ to $@@OV_HIGH@@$ on
        seven lattice laws, two of them real columns; the anytime non-coverage
        at the Markov threshold is $@@ATT_LOW@@$ to $@@ATT_HIGH@@$ percent of $\alpha$ \\
    \midrule
    A/B testing (detection time); CGF substitution (fixed $n$)
      & Calibrated from the null law, the fiber with its tilt fixed at the
        sample budget $N$ detects most often where some member detects in between
        $@@BAND_LOW@@$ and $@@BAND_HIGH@@$ percent of runs, and the mixtures
        detect sooner than the fixed tilt where every member detects in every
        run; on Bernoulli data the mixture on the exact null law of the
        discordant pairs detects sooner than its Gaussian approximation at
        every lift at which either detects in at least $@@READ_FLOOR@@$
        percent of runs.
        At a fixed $n$, substituting the family-exact conditional CGF into
        the one-shot e-process keeps coverage at level $\alpha$ in every
        configuration checked, small samples included; the Gaussian CGF, even
        with the correct variance, falls below nominal at small samples.
      & Detection by $N = @@N_BUDGET@@$ per arm over $@@N_LOOKS@@$ geometric looks, at a lift of $@@LIFT@@$ on a $@@BASE_PCT@@\%$ baseline: $@@DET_TILT@@$
        (fixed tilt), $@@DET_EXACT@@$ (exact-law mixture), $@@DET_GAUSS@@$ (Gaussian mixture),
        Type-I at most $@@T1_MAX@@$; at a fixed $n$, average half-width within $@@HW_PCT@@\%$ of the set's half-width when
        the sample mean equals the true mean, at $@@N_CGF@@$ configurations
        (Bernoulli / Poisson / Gamma; panels in the supplementary
        material) \\
    \midrule
    \textbf{Computational cost}
      & With a known CGF the Markov-threshold fiber is a closed form after
        one pass over the data; with an estimated CGF the benchmarked
        root-finding, which nests a maximization over the tilt, takes
        $@@C_LOW@@ \times 10^@@C_LOW_E@@$ to $@@C_HIGH@@ \times 10^@@C_HIGH_E@@$ times as long on five real
        columns, timed in one Linux container. On
        each column it takes $@@P_LOW@@$ to $@@P_HIGH@@$ times as long as on a synthetic
        Gaussian sample timed in alternating calls. The supplementary material
        plots these ratios, and wall-clock curves from another container, where the
        root-finding on a synthetic Gaussian sample takes $@@W_LOW@@ \times 10^@@W_LOW_E@@$
        to $@@W_HIGH@@ \times 10^@@W_HIGH_E@@$ times the closed form.
      & Closed form $O(n)$; single-root inversion $O(n)$ per step; hedged-capital inversion
        $O(n\,n_{\mathrm{grid}})$ \\
    \bottomrule\end{tabular}"""
write_table("principal_findings_combination_testing_cost.tex", fill(EXPERIMENTS_B, {
    "COMB": fx(combination_factor, 2), "K_LOW": str(min(studies)), "K_HIGH": str(max(studies)),
    "T1_LOW": fx(fiber_t1[min(looks)], 4), "T1_HIGH": fx(fiber_t1[max(looks)], 4),
    "LOOKS_LOW": str(min(looks)), "LOOKS_HIGH": str(max(looks)), "AHEAD": str(min(ahead)),
    "OV_LOW": fx(min(delta_tau), 3), "OV_HIGH": fx(max(delta_tau), 3),
    "ATT_LOW": fx(min(attained_pct), 0), "ATT_HIGH": fx(max(attained_pct), 0),
    "N_STREAMS": NUMBER_WORDS[len(streams)], "N_RULES": NUMBER_WORDS[len(stream_rules)],
    "N_BELOW": NUMBER_WORDS[n_one_shot_below],
    "BAND_LOW": str(DETECT_BAND_PCT[0]), "BAND_HIGH": str(DETECT_BAND_PCT[1]), "READ_FLOOR": str(EITHER_DETECTS_PCT),
    "N_BUDGET": f"{ab['n_budget']:,}".replace(",", "{,}"), "N_LOOKS": str(len(ab["looks"])),
    "LIFT": f"{LIFT:g}", "BASE_PCT": fx(100 * baseline, 0),
    "DET_TILT": fx(det["fixed_tilt_null"], 2), "DET_EXACT": fx(det["kt_null_mixture"], 2),
    "DET_GAUSS": fx(det["gaussian_mixture_plugin"], 2),
    "T1_MAX": fx(ceil_to(max(type_one), 2), 2), "HW_PCT": fx(100 * ceil_to(half_width_err, 2), 0),
    "N_CGF": str(len(cgf_sub)),
    "C_LOW": c_low, "C_LOW_E": str(c_low_e), "C_HIGH": c_high, "C_HIGH_E": str(c_high_e),
    "P_LOW": fx(min(paired_search), 2), "P_HIGH": fx(max(paired_search), 2),
    "W_LOW": w_low, "W_LOW_E": str(w_low_e), "W_HIGH": w_high, "W_HIGH_E": str(w_high_e),
}))
print("combination factor", combination_factor, "; studies", min(studies), max(studies))
print("Type-I of the fixed-tilt fiber by looks:", fiber_t1, "; Lan-DeMets ahead from", min(ahead))
print("real streams", len(streams), "; rules", len(stream_rules), "; one-shot below its level at the first crossing on",
      one_shot_below, "; A/B: fixed tilt most often at", [(c["dist"], c["delta"]) for c in ab_band],
      "; mixtures sooner at", [(c["dist"], c["delta"]) for c in ab_every], "; exact-law mixture sooner at",
      [(c["dist"], c["delta"]) for c in ab_read])
print("overshoot", min(delta_tau), max(delta_tau), "; attained percent", min(attained_pct), max(attained_pct))
print("detection at lift", LIFT, det, "; largest Type-I", max(type_one), "; half-width error", half_width_err,
      "over", len(cgf_sub), "configurations")
print("search over closed form", min(search_over_closed), max(search_over_closed), "; paired",
      min(paired_search), max(paired_search), "; synthetic, other run", min(synthetic_over_closed),
      max(synthetic_over_closed))

# %% [markdown]
# ## The numbers

# %%
(RESULTS / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) for g in NUMBERS.values()), "records")
