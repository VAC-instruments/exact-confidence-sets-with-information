# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Reproducing the headline results
#
# This notebook checks two of the paper's identities, recomputes closed-form
# values printed in the paper, and checks the results reported in the paper
# against four stored studies. It runs on a laptop CPU in
# a few seconds and needs only `numpy` and `scipy`.
#
# Each check either re-derives a value or verifies it against the record:
#
# * **Re-derived.** The quantity is recomputed here from first principles, in code
#   written independently of the code that produced the stored results. Every
#   identity claim but one is of this kind: separate routes to the same quantity
#   are implemented and compared against each other, so agreement is evidence
#   about the mathematics rather than about a stored file. The exception
#   reads the residual recorded by the large run. The closed-form values of
#   section 3 are also of this kind.
# * **Verified against the record.** The quantity comes from a search or a large
#   Monte-Carlo run that is not repeatable in a few minutes. The paper's reported
#   value is asserted against the stored artifact; the assertion checks that the
#   paper reports the run's output.
#
# Every check is an assertion, so a wrong number stops the notebook. Tolerances are
# stated inline at each step.

# %%
import gzip
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp  # noqa: F401
from scipy.stats import chi2, norm

_HERE = Path(__file__).resolve().parent if "__file__" in dir() else Path.cwd()
RESULTS = _HERE.parent / "results" if _HERE.name == "notebooks" else _HERE / "results"

# Each study is referred to below by what it measures. This is the one place the
# stored filenames appear.
STUDIES = {
    "simplex": "lattice_simplex_policy/simplex_sets_rerun.json",
    "best_arm": "lattice_simplex_policy/best_arm_rerun.json",
    "policy_value": "real_betting_members/betting_members_per_cell.jsonl.gz",
    "composition": "certified_composition_thresholds.json",
}

def load(study: str) -> dict | list[dict]:
    """Read the stored results of one study, by name.

    A JSON file is read whole; a gzip-compressed JSON Lines file is read as a list of rows.
    """
    path = RESULTS / STUDIES[study]
    if not path.exists():
        raise FileNotFoundError(
            f"missing the stored results for the {study} study ({path.name}). "
            "Run this notebook from the directory that holds them."
        )
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return [json.loads(line) for line in f if line.strip()]
    return json.loads(path.read_text())

PASSED: list[str] = []

def check(label: str, ok: bool, detail: str) -> None:
    if not ok:
        raise AssertionError(f"{label}: {detail}")
    PASSED.append(label)
    print(f"  ok  {label}: {detail}")

# %% [markdown]
# ## 1. The prior-to-posterior identity, by three independent routes
#
# The paper's central object is the log-evidence against a categorical law
# $\theta$ on a $K$-letter alphabet,
#
# $$\log E_n(\theta) \;=\; \log P_{\mathrm{KT}}(s) \;-\; \log P(s \mid \theta),$$
#
# where $P_{\mathrm{KT}}$ is the Dirichlet$(\tfrac12,\dots,\tfrac12)$ mixture. It is
# computed by these routes:
#
# 1. the **sequential** product of one-step Krichevsky--Trofimov predictions;
# 2. the **closed form** in log-Gamma functions;
# 3. the **divergence form** $n\,\mathrm{KL}(\hat\theta \Vert \theta) - \rho_n(s)$,
#    where $\rho_n(s) = -\log P_{\mathrm{KT}}(s) - n\,\mathrm{H}(\hat\theta)$ is the
#    regret of the mixture code against the maximum-likelihood code.
#
# Route 3 is the one the paper's geometry rests on: it says the confidence set is a
# relative-entropy ball whose radius is the budget plus the code's learning regret.
# The three are implemented separately below and compared.

# %%
def log_pkt_sequential(symbols: np.ndarray, K: int) -> float:
    """Route 1: running product of one-step KT predictions."""
    counts = np.zeros(K)
    total = 0.0
    for x in symbols:
        total += math.log((counts[x] + 0.5) / (counts.sum() + K / 2.0))
        counts[x] += 1
    return total

def log_pkt_closed_form(counts: np.ndarray, K: int) -> float:
    """Route 2: the Dirichlet(1/2) marginal likelihood in log-Gamma form."""
    n = counts.sum()
    return float(
        gammaln(K / 2.0) - K * gammaln(0.5)
        + np.sum(gammaln(counts + 0.5))
        - gammaln(n + K / 2.0)
    )

def log_e_divergence_form(counts: np.ndarray, theta: np.ndarray, K: int) -> float:
    """Route 3: n*KL(theta_hat || theta) - rho_n(s)."""
    n = counts.sum()
    theta_hat = counts / n
    nz = counts > 0
    entropy_hat = -np.sum(theta_hat[nz] * np.log(theta_hat[nz]))
    rho_n = -log_pkt_closed_form(counts, K) - n * entropy_hat
    kl = np.sum(theta_hat[nz] * np.log(theta_hat[nz] / theta[nz]))
    return float(n * kl - rho_n)

def log_e_direct(counts: np.ndarray, theta: np.ndarray, K: int) -> float:
    """log P_KT(s) - log P(s | theta), straight from the definition."""
    return float(log_pkt_closed_form(counts, K) - np.sum(counts * np.log(theta)))

# %%
rng = np.random.default_rng(20260808)
gaps_seq, gaps_kl = [], []

for _ in range(300):
    K = int(rng.integers(2, 12))
    n = int(rng.integers(5, 400))
    theta = rng.dirichlet(np.ones(K) * float(rng.uniform(0.3, 3.0)))
    theta = np.clip(theta, 1e-9, None)
    theta /= theta.sum()
    symbols = rng.choice(K, size=n, p=theta)
    counts = np.bincount(symbols, minlength=K).astype(float)

    direct = log_e_direct(counts, theta, K)
    seq = log_pkt_sequential(symbols, K) - float(np.sum(counts * np.log(theta)))
    divg = log_e_divergence_form(counts, theta, K)

    gaps_seq.append(abs(direct - seq))
    gaps_kl.append(abs(direct - divg))

max_seq, max_kl = max(gaps_seq), max(gaps_kl)
print(f"sequential vs closed form : max |diff| = {max_seq:.3e}")
print(f"divergence form vs closed : max |diff| = {max_kl:.3e}")
check("identity: sequential route", max_seq < 1e-9, f"max |diff| {max_seq:.3e} < 1e-9")
check("identity: divergence route", max_kl < 1e-9, f"max |diff| {max_kl:.3e} < 1e-9")

# %% [markdown]
# The recorded run reports agreement at $2.4\times10^{-13}$ over its own random
# draws. The independent reimplementation above agrees to within
# $1.3\times10^{-12}$, which is floating-point noise on quantities of size tens of
# nats. The identity is exact, so these checks measure the arithmetic.

# %%
recorded = load("simplex")["receipts"]
print("recorded checks:", json.dumps(recorded, indent=2))
check(
    "the run's recorded identity check is at machine precision",
    recorded["identity_seq_vs_gamma_max_abs"] < 1e-11,
    f"{recorded['identity_seq_vs_gamma_max_abs']:.3e} < 1e-11",
)

# %% [markdown]
# ## 2. The projection identity
#
# Each coordinate of the relative-entropy ball reads as the ordinary
# one-dimensional interval at the joint radius. Concretely, minimizing
# $\mathrm{KL}(\hat\theta \Vert \theta)$ over the slice $\{\theta : \theta_k = t\}$
# gives exactly the binary divergence $\mathrm{kl}(\hat\theta_k, t)$ — the log-sum
# inequality at its equality case, with the remaining mass allocated in proportion
# to $\hat\theta$.
#
# Below, the constrained minimum is computed numerically by allocating mass
# proportionally, and compared against the closed form.

# %%
def kl_binary(p: float, q: float) -> float:
    terms = 0.0
    if p > 0:
        terms += p * math.log(p / q)
    if p < 1:
        terms += (1 - p) * math.log((1 - p) / (1 - q))
    return terms

def constrained_min_kl(theta_hat: np.ndarray, k: int, t: float) -> float:
    """Minimize KL(theta_hat || theta) over {theta : theta_k = t}."""
    rest = np.delete(theta_hat, k)
    mass = rest.sum()
    theta = np.empty_like(theta_hat)
    theta[k] = t
    idx = [j for j in range(len(theta_hat)) if j != k]
    theta[idx] = (1.0 - t) * rest / mass
    nz = theta_hat > 0
    return float(np.sum(theta_hat[nz] * np.log(theta_hat[nz] / theta[nz])))

gaps_proj = []
for _ in range(500):
    K = int(rng.integers(3, 15))
    theta_hat = rng.dirichlet(np.ones(K))
    theta_hat = np.clip(theta_hat, 1e-6, None)
    theta_hat /= theta_hat.sum()
    k = int(rng.integers(0, K))
    t = float(rng.uniform(0.01, 0.99))
    gaps_proj.append(abs(constrained_min_kl(theta_hat, k, t) - kl_binary(theta_hat[k], t)))

max_proj = max(gaps_proj)
print(f"projection identity: max |diff| = {max_proj:.3e}")
check("projection identity", max_proj < 1e-12, f"max |diff| {max_proj:.3e} < 1e-12")

# %% [markdown]
# ## 3. Critical values, thresholds and volume ratios, from closed forms
#
# Each value below is printed in the paper and has a closed form. It is
# recomputed here with `scipy.stats` and asserted against the printed figure at
# the printed precision. All are at $\alpha = 0.05$.
#
# * The symmetric e-process tuned to one horizon is $E = \alpha\cosh(\lambda Z)$,
#   with $\lambda = \sqrt{2\log(1/\alpha)}$ and $Z$ standard normal under the
#   null. At the Markov threshold $1/\alpha$ its fiber has half-width
#   $z^* = \cosh^{-1}(\alpha^{-2})/\lambda$ standard errors, misses with
#   probability $2\Phi(-z^*)$ and leaves $\log(\alpha/(2\Phi(-z^*)))$ nats
#   unused. The calibrated threshold $T^*$ is solved from the coverage identity
#   $\Pr(E \ge T) = \alpha$ by root-finding and compared with its closed form
#   $\alpha\cosh(\lambda z_{\alpha/2})$, whose fiber is the Wald interval.
# * A test read once at sample size $n$ rejects when $\sqrt{n}\,|\bar X_n|$
#   exceeds its critical value $c$: $z_{\alpha/2}$ for Wald, $\lambda$ for the
#   likelihood ratio $\exp(n\bar X_n^2/2)$ at threshold $1/\alpha$, and, for the
#   Gaussian-mixture e-value with prior variance $\tau^2 = 1$,
#   $c_n = \sqrt{(1 + 1/n)\,(2\log(1/\alpha) + \log(1 + n))}$. Its size is
#   $2\Phi(-c)$, and its power at effect size $\delta$ is
#   $\Phi(\delta\sqrt{n} - c) + \Phi(-\delta\sqrt{n} - c)$.
# * The calibrated ellipsoid's volume ratio to a box with per-coordinate critical
#   value $z$ is $(V_d/2^d)\,(\sqrt{\chi^2_d(1-\alpha)}/z)^d$, with $V_d$ the volume
#   of the unit ball in $d$ dimensions: $z = z_{\alpha/(2d)}$ for Bonferroni and
#   $z = z_{(1-(1-\alpha)^{1/d})/2}$ for Šidák.

# %%
ALPHA = 0.05


def printed(value: float, shown: float, decimals: int) -> bool:
    # the value rounds to the figure printed with this many decimals
    return abs(value - shown) <= 0.5 * 10.0 ** (-decimals) + 1e-12


def printed_sci(value: float, mantissa: float, exponent: int) -> bool:
    # the value matches a figure printed as mantissa x 10^exponent, three digits
    return abs(value / 10.0**exponent - mantissa) <= 0.005 + 1e-12


lam = math.sqrt(2 * math.log(1 / ALPHA))
z_wald = norm.isf(ALPHA / 2)
z_star = math.acosh(ALPHA**-2) / lam
miss = 2 * norm.sf(z_star)
unused = math.log(ALPHA / miss)
t_closed = ALPHA * math.cosh(lam * z_wald)
t_solved = brentq(
    lambda t: 2 * norm.sf(math.acosh(t / ALPHA) / lam) - ALPHA,
    ALPHA * (1 + 1e-9),
    1 / ALPHA,
    xtol=1e-14,
)


def mixture_critical(n: int) -> float:
    return math.sqrt((1 + 1 / n) * (2 * math.log(1 / ALPHA) + math.log(1 + n)))


def power(c: float, n: int, delta: float) -> float:
    shift = delta * math.sqrt(n)
    return norm.cdf(shift - c) + norm.cdf(-shift - c)


def volume_ratio(d: int, z: float) -> float:
    log_ball_to_box = (d / 2) * math.log(math.pi) - gammaln(d / 2 + 1) - d * math.log(2)
    return math.exp(log_ball_to_box + d * math.log(math.sqrt(chi2.isf(ALPHA, d)) / z))


c50, c200, c500 = (mixture_critical(n) for n in (50, 200, 500))
bonf = {d: volume_ratio(d, norm.isf(ALPHA / (2 * d))) for d in (10, 50)}
sidak = {d: volume_ratio(d, norm.isf((1 - (1 - ALPHA) ** (1 / d)) / 2)) for d in (10, 50)}

check("Wald critical value", printed(z_wald, 1.960, 3), f"z = {z_wald:.4f}, printed 1.960")
check(
    "likelihood-ratio critical value and size",
    printed(lam, 2.448, 3) and printed(2 * norm.sf(lam), 0.0144, 4),
    f"{lam:.4f} and size {2 * norm.sf(lam):.5f}, printed 2.448 and 0.0144",
)
check(
    "Markov half-width, miss probability and coverage",
    printed(z_star, 2.731, 3) and printed(miss, 0.0063, 4) and printed(1 - miss, 0.9937, 4),
    f"z* = {z_star:.4f}, miss {miss:.5f}, coverage {1 - miss:.5f}, printed 2.731, 0.0063, 0.9937",
)
check(
    "width premium of the Markov threshold",
    printed(z_star / z_wald, 1.393, 3),
    f"z*/z = {z_star / z_wald:.4f}, printed 1.393",
)
check(
    "unused budget of the Markov set",
    printed(unused, 2.07, 2),
    f"{unused:.4f} nats, printed 2.07",
)
check(
    "calibrated threshold, closed form and coverage identity",
    printed(t_closed, 3.03, 2) and abs(t_solved - t_closed) < 1e-9,
    f"closed form {t_closed:.6f}, root {t_solved:.6f}, printed 3.03",
)
check(
    "mixture e-value critical values",
    printed(c50, 3.18, 2) and printed(c500, 3.50, 2),
    f"{c50:.4f} at n = 50 and {c500:.4f} at n = 500, printed 3.18 and 3.50",
)
check(
    "mixture e-value size",
    printed(2 * norm.sf(c50), 0.0015, 4) and printed(2 * norm.sf(c500), 0.0005, 4),
    f"{2 * norm.sf(c50):.5f} at n = 50 and {2 * norm.sf(c500):.5f} at n = 500, "
    "printed 0.0015 and 0.0005",
)
check(
    "power at n = 200 and effect size 0.2",
    printed(power(c200, 200, 0.2), 0.294, 3) and printed(power(z_wald, 200, 0.2), 0.807, 3),
    f"mixture {power(c200, 200, 0.2):.4f}, Wald {power(z_wald, 200, 0.2):.4f}, "
    "printed 0.294 and 0.807",
)
check(
    "ellipsoid volume ratios to the Bonferroni and Sidak boxes",
    printed_sci(bonf[10], 1.69, -1)
    and printed_sci(bonf[50], 1.14, -8)
    and printed_sci(sidak[10], 1.73, -1)
    and printed_sci(sidak[50], 1.27, -8),
    f"Bonferroni {bonf[10]:.3e}, {bonf[50]:.3e}; Sidak {sidak[10]:.3e}, {sidak[50]:.3e}; "
    "printed 1.69e-1, 1.14e-8, 1.73e-1, 1.27e-8",
)

# %% [markdown]
# ## 4. The budget ledger on the simplex
#
# The calibrated threshold replaces $\log(1/\alpha)$ by the $(1-\alpha)$-quantile of
# $\log E_n(\theta)$ under the null, and the difference is the budget recovered by
# the procedure. The fixed-sample recovery at the uniform null grows with the
# sample size at every dimension, and with the dimension at $n \ge 100$, from
# 3.1 nats at $(K, n) = (3, 25)$ to 34.8 at $(20, 1000)$. Calibrating the running
# maximum up to $n$ instead, which holds only for stopping times bounded by $n$,
# recovers between 0.28 and 1.10 nats in every configuration.

# %%
cells = {(c["K"], c["n"], c["null"]): c for c in load("simplex")["cells"]}
lo = cells[(3, 25, "uniform")]["recovery_calibrated_at_truth_nats"]
hi = cells[(20, 1000, "uniform")]["recovery_calibrated_at_truth_nats"]
print(f"recovered at fixed n:  K=3,  n=25   -> {lo:.2f} nats")
print(f"recovered at fixed n:  K=20, n=1000 -> {hi:.2f} nats")
check("fixed-n recovery, small cell", printed(lo, 3.1, 1), f"{lo:.3f} matches the reported 3.1")
check("fixed-n recovery, large cell", printed(hi, 34.8, 1), f"{hi:.3f} matches the reported 34.8")

running = [c["recovery_running_max_to_n_nats"] for c in cells.values()]
print(f"running-maximum recovery range: {min(running):.4f} to {max(running):.4f} nats")
check(
    "running-maximum recovery lies between 0.28 and 1.10 nats",
    0.28 <= min(running) <= 0.29 and 1.09 <= max(running) <= 1.10,
    f"range [{min(running):.4f}, {max(running):.4f}] within the reported 0.28 to 1.10",
)

cov_cal = [c["coverage_at_truth"]["calibrated"] for c in cells.values()]
cov_wilks = {key: c["coverage_at_truth"]["wilks"] for key, c in cells.items()}
worst = min(cov_wilks, key=cov_wilks.get)
print(f"calibrated-set coverage across all {len(cov_cal)} configurations: "
      f"{min(cov_cal):.4f} to {max(cov_cal):.4f}")
print(f"large-sample chi-square set, same cells: lowest {cov_wilks[worst]:.4f} "
      f"at K={worst[0]}, n={worst[1]}, {worst[2]} law")
check(
    "calibrated set holds its level in every configuration",
    printed(min(cov_cal), 0.938, 3) and printed(max(cov_cal), 0.965, 3),
    f"coverage {min(cov_cal):.4f} to {max(cov_cal):.4f} matches the reported "
    "0.938 to 0.965 (Monte-Carlo s.e. about 0.005)",
)
check(
    "the large-sample set does not, at small n",
    worst == (20, 25, "uniform")
    and printed(cov_wilks[worst], 0.906, 3)
    and cov_wilks[worst] < min(cov_cal),
    f"its lowest configuration, K=20 and n=25 under the uniform law, covers "
    f"{cov_wilks[worst]:.4f}: the reported 0.906, below the calibrated set's lowest coverage",
)

# %% [markdown]
# ## 5. Faster search from narrower intervals
#
# Confidence sets are the inner loop of best-arm identification, so a narrower
# interval shows up directly as fewer pulls. These are stored results: each
# configuration is 200 replications of a full elimination run.

# %%
configs = load("best_arm")["configs"]

# The comparison that isolates the confidence sequence holds the sampling rule
# fixed: all three of these run the same uniform-round elimination and differ only
# in the interval they eliminate with. The factors are those of the paper's table
# of mean pulls, to two decimals.
MATCHED = ["SE-hedged", "SE-EB"]
REPORTED = {
    "K5_flat_gap.2": {"SE-hedged": 1.34, "SE-EB": 1.40},
    "K5_staircase": {"SE-hedged": 1.83, "SE-EB": 1.66},
    "K10_gap.15": {"SE-hedged": 1.58, "SE-EB": 1.43},
    "K5_lowmean_gap.15": {"SE-hedged": 1.30, "SE-EB": 1.35},
}

for name, cfg in configs.items():
    ratios = cfg["pull_ratio_vs_SE-KT"]
    matched = {k: v for k, v in ratios.items() if k in MATCHED}
    pretty = ", ".join(f"{k} {v:.2f}x" for k, v in matched.items())
    print(f"  {name}: {pretty}")
    check(
        f"at a matched sampling rule, the ledger needs the fewest pulls in {name}",
        all(v >= 1.0 for v in matched.values())
        and all(printed(matched[k], REPORTED[name][k], 2) for k in MATCHED),
        f"every matched comparator needs more pulls ({pretty}), the factors printed in the paper",
    )

# %% [markdown]
# lil'UCB is deliberately excluded from the assertion above, and the paper reports
# it the same way: at the heuristic settings its authors recommend it beats
# uniform-round elimination on the high-mean configurations, because it concentrates
# samples on the contending arms. That is a *sampling-rule* advantage, orthogonal to
# which confidence sequence is used, and it is not evidence about the interval. On
# the low-mean family the ordering inverts. Both directions are checked below.

# %%
high_mean = [
    c["pull_ratio_vs_SE-KT"]["lilUCB"]
    for n, c in configs.items()
    if "lowmean" not in n and "lilUCB" in c["pull_ratio_vs_SE-KT"]
]
low_mean = [
    c["pull_ratio_vs_SE-KT"]["lilUCB"]
    for n, c in configs.items()
    if "lowmean" in n and "lilUCB" in c["pull_ratio_vs_SE-KT"]
]
print(f"  lil'UCB on high-mean configurations: {min(high_mean):.2f}x to {max(high_mean):.2f}x")
check(
    "lil'UCB's sampling-rule advantage reproduces on the high-mean family",
    max(high_mean) < 1.0 and printed(min(high_mean), 0.49, 2) and printed(max(high_mean), 0.76, 2),
    f"it finishes in {min(high_mean):.2f}x to {max(high_mean):.2f}x the pulls, "
    "the range printed in the paper",
)
if low_mean:
    print(f"  lil'UCB on the low-mean family: {min(low_mean):.2f}x")
    check(
        "the ordering inverts on the low-mean family",
        min(low_mean) > 1.0 and printed(min(low_mean), 1.44, 2),
        f"lil'UCB needs {min(low_mean):.2f}x the pulls there, the factor printed in the paper",
    )

# %% [markdown]
# ## 6. Off-policy evaluation
#
# Policy-value intervals narrow in the same way, and there width converts to logged
# traffic. The run turns two real labeled tables into logged bandit data. Each table
# has two target policies, two log lengths and four forms of the policy-value
# variable, so the run has 32 configurations, each of 1,200 replicates. Stored
# results.

# %%
ope = [row for row in load("policy_value") if row["cell_id"].startswith("ope:")]
configurations = [
    {m: estimand[m] for m in row["config"]["members"]}
    for row in ope
    for estimand in row["measurements"]["estimands"].values()
]
check(
    "the stored run has the paper's design",
    len(configurations) == 32 and all(row["config"]["reps"] == 1200 for row in ope),
    f"{len(configurations)} configurations of {ope[0]['config']['reps']} replicates",
)


def width(members: dict, m: str) -> float:
    return members[m]["width_psi"]["mean"]


def narrowest(members: dict) -> str:
    return min(members, key=lambda m: width(members, m))


plug_in = [width(c, "prpl_eb") / width(c, "hedged") for c in configurations]
composed = [width(c, "composition") / width(c, "hedged") for c in configurations]
coverage = [c[m]["coverage"]["mean"] for c in configurations for m in c]
print(f"  plug-in empirical Bernstein over hedged capital: {min(plug_in):.4f} to {max(plug_in):.4f}")
print(f"  composition over hedged capital: {min(composed):.4f} to {max(composed):.4f}")
print(f"  coverage over {len(coverage)} pairs of member and configuration: "
      f"{min(coverage):.4f} to {max(coverage):.4f}")
check(
    "the predictable-plug-in empirical-Bernstein interval is wider than hedged capital",
    printed(min(plug_in), 1.11, 2) and printed(max(plug_in), 2.07, 2),
    f"{min(plug_in):.4f} to {max(plug_in):.4f} times as wide, printed as 1.11 to 2.07",
)
check(
    "the plug-in interval is narrower than the Maurer-Pontil and Hoeffding intervals",
    all(width(c, "prpl_eb") < min(width(c, "maurer_pontil"), width(c, "hoeffding")) for c in configurations),
    f"in all {len(configurations)} configurations",
)
check(
    "the composition is the narrowest member",
    all(narrowest(c) == "composition" for c in configurations)
    and printed(min(composed), 0.94, 2)
    and printed(max(composed), 0.97, 2),
    f"in all {len(configurations)} configurations, at {min(composed):.4f} to {max(composed):.4f} times "
    "the mean width of hedged capital, printed as 0.94 to 0.97",
)
check(
    "every member holds its level",
    min(coverage) >= 0.95 and printed(min(coverage), 0.958, 3) and printed(max(coverage), 1.0, 3),
    f"coverage {min(coverage):.4f} to {max(coverage):.4f}, printed as 0.958 to 1.000",
)

# %% [markdown]
# ## 7. The certified composition thresholds
#
# These come from an adversarial search and are reported with explicit numerical
# margins. The search is not a few-minute computation, so the stored record is
# checked here. The first check confirms the property that the construction is
# built for: the composed threshold never exceeds the information budget
# $\log(1/\alpha)$. The second matches the gap between them to the range printed in
# the paper, which covers every point of the grid.

# %%
rec = load("composition")
alpha = rec["alpha"]
budget = math.log(1.0 / alpha)
margins = rec["margins"]
worst = max(v["c_synth"] for v in rec["c_of_m"].values())
print(f"budget log(1/alpha) = {budget:.4f} nats at alpha = {alpha}")
print(f"margins applied: Monte-Carlo {margins['mc']}, search {margins['search']}")
print(f"largest certified threshold over the grid: {worst:.4f} nats")
check(
    "the composed threshold stays inside the budget",
    worst <= budget,
    f"{worst:.4f} <= {budget:.4f}",
)
gap = [budget - min(v["c_synth"], budget) for v in rec["c_of_m"].values()]
print(f"certified quantile below the budget: {min(gap):.4f} to {max(gap):.4f} nats")
check(
    "the certified quantile sits 0.17 to 1.14 nats below the budget",
    0.17 <= min(gap) <= 0.18 and 1.13 <= max(gap) <= 1.14,
    f"{min(gap):.4f} to {max(gap):.4f} nats across the grid, within the printed 0.17 to 1.14",
)

# %% [markdown]
# ## Summary

# %%
print(f"\n{len(PASSED)} checks passed:\n")
for label in PASSED:
    print(f"  - {label}")
print(
    "\nSections 1 to 3 re-derive the identities and the closed-form values from "
    "first principles, beside one check of the large run's recorded residual; "
    "sections 4 to 7 verify the paper's reported values against the stored "
    "results of runs too large to repeat here."
)
