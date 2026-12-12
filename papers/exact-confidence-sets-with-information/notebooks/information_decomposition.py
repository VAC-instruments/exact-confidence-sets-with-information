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
# # Each bound keeps the share of the event's information that its variance proxy allows
#
# This notebook draws the figure of the five increment laws (two bounds each, the information each bound keeps
# and the information it discards) and records the numbers printed in its caption. It reads only stored results:
# the daily log returns of the S&P 500 index in `../results/main_figures/`, and the exact tail and the Monte Carlo
# of the S&P 500 row in `../results/information_decomposition/`. The tails of the four synthetic laws are closed
# forms, computed here with exact integer and decimal arithmetic. It runs no experiment, needs no GPU and finishes
# in a few seconds on a CPU.
#
# The figure goes to `../figures/information_decomposition/`, saved without a timestamp, so a rerun with the
# versions pinned in `../requirements.txt` writes the same bytes. Every number the caption prints is written to
# `../results/numbers_information_decomposition.json` at full precision, with the words printed just before it
# (`at`), so a value counts only where the paper reports it.

# %% [markdown]
# Before the first run, install the pinned packages from this directory:
# `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import gzip
import hashlib
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter, from notebooks/
    ROOT = Path.cwd().parent
import sys  # noqa: E402

if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))

from main_figures_style import OKABE_ITO, TEXT_WIDTH_IN, apply_style  # noqa: E402

TOPIC = "information_decomposition"
RETURNS = ROOT / "results" / "main_figures" / "sp500_daily_log_returns.json"
MC = ROOT / "results" / TOPIC
FIG = ROOT / "figures" / TOPIC
FIG.mkdir(parents=True, exist_ok=True)


def load(path: Path):
    """One stored result file, by its path."""
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def save_pdf(fig, name: str) -> None:
    fig.savefig(FIG / name, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote figures/{TOPIC}/{name}")


NUMBERS: dict[str, dict] = {}


def put(group: str, key: str, value, at: str) -> None:
    """One reported number, scoped to the words printed before it (main-text captions take no file scope)."""
    v = float(value)
    assert math.isfinite(v), (group, key, value)
    g = NUMBERS.setdefault(group, {})
    assert key not in g, f"duplicate key {group}.{key}"
    g[key] = {"value": v, "at": at}


def put_group(group: str, key: str, values: dict, at: str) -> None:
    """Several reported numbers under one anchor (a range, a pair, a list)."""
    g = NUMBERS.setdefault(group, {})
    assert key not in g, f"duplicate key {group}.{key}"
    rec: dict = {"at": at}
    for k, v in values.items():
        v = float(v)
        assert math.isfinite(v), (group, key, k, v)
        rec[k] = v
    g[key] = rec


def close(a: float, b: float, what: str, rtol: float = 1e-9, atol: float = 1e-12) -> None:
    if not np.isclose(a, b, rtol=rtol, atol=atol):
        raise AssertionError(f"check failed: {what}: recomputed {a!r} against stored {b!r}")


# %% [markdown]
# ## The crossing event and the four synthetic laws
#
# Every law is read at the same event, $S_T \ge 2\sigma\sqrt T$ at $T = 2000$, for a sum of $T$ i.i.d. centred
# increments with standard deviation $\sigma$; its tail information is $-\log P(S_T \ge 2\sigma\sqrt T)$. For the
# two lattice laws the tail is a binomial sum, computed exactly with integers. For the uniform law on $[-1, 1]$ it
# is the Irwin-Hall distribution function, an alternating sum evaluated with 600 significant digits. For the
# Gaussian it is $-\log\bar\Phi(2)$.

# %%
T_STEPS = 2000
Z_DEV = 2.0


def rademacher_tail(t: int) -> float:
    """Steps +-1: S_T = 2K - T with K ~ Binomial(T, 1/2)."""
    k0 = math.ceil((t + Z_DEV * math.sqrt(t)) / 2.0)
    return math.log(2 ** t) - math.log(sum(math.comb(t, k) for k in range(k0, t + 1)))


def twopoint_tail(t: int) -> float:
    """Steps +2 with probability 1/3 and -1 with probability 2/3 (sigma = sqrt 2): S_T = 3K - T."""
    k0 = math.ceil((t + Z_DEV * math.sqrt(2.0 * t)) / 3.0)
    return math.log(3 ** t) - math.log(sum(math.comb(t, k) * 2 ** (t - k) for k in range(k0, t + 1)))


def uniform_tail(t: int, prec: int = 600) -> float:
    """Steps uniform on [-1, 1] (sigma = 1/sqrt 3): S_T = 2U - T, U a sum of T uniforms on [0, 1].

    By symmetry P(U >= (T + x)/2) = F((T - x)/2), with F(z) = (1/T!) sum_{k <= z} (-1)^k C(T, k) (z - k)^T.
    """
    with localcontext() as ctx:
        ctx.prec = prec
        z = (Decimal(t) - 2 * (Decimal(t) / 3).sqrt()) / 2
        total = Decimal(0)
        for k in range(int(z) + 1):
            term = Decimal(math.comb(t, k)) * (z - k) ** t
            total = total - term if k % 2 else total + term
        return -float((total / Decimal(math.factorial(t))).ln())


tails_closed = {
    "rademacher": rademacher_tail(T_STEPS),
    "twopoint": twopoint_tail(T_STEPS),
    "uniform": uniform_tail(T_STEPS),
    "gaussian": float(-stats.norm.logsf(Z_DEV)),
}
print({k: round(v, 6) for k, v in tails_closed.items()})

# %% [markdown]
# ## The S&P 500 row
#
# The increments are the stored daily log returns of the S&P 500 index (5,029 returns, closes 2006-08-17 to
# 2026-08-17), centred, drawn i.i.d. with replacement, and bounded by their own observed range. The bar plots the
# exact tail of that sum, computed by inversion of its characteristic function and stored in
# `../results/information_decomposition/`. Two other routes stored there check that value. The Monte Carlo
# (200,000 paths, seed 73122) must lie within three of its standard errors; its event count, tail and standard
# error are computed here from the stored sum of every path and checked against the stored summary. The
# saddlepoint value must agree to a relative 1e-5. The closed forms above are read against the summary's own.

# %%
sp = load(RETURNS)
r_sp = np.asarray(sp["log_returns"], float)
assert hashlib.sha256(r_sp.tobytes()).hexdigest() == sp["float64_sha256"]
c_sp = r_sp - r_sp.mean()
sigma_sp = float(c_sp.std())  # population standard deviation
range_sp = float(c_sp.max() - c_sp.min())  # the observed range, which also bounds a centred increment
kurt_sp = float(stats.kurtosis(r_sp, fisher=True, bias=False))
x_sp = Z_DEV * sigma_sp * math.sqrt(T_STEPS)

mc = load(MC / "sp500_tail_monte_carlo_summary.json")
close(sigma_sp, mc["statistics"]["sd_population"], "sd of the centred returns", rtol=1e-12)
close(range_sp, mc["statistics"]["range"], "range of the returns", rtol=1e-12)
close(kurt_sp, mc["statistics"]["excess_kurtosis"], "excess kurtosis", rtol=1e-12)
close(x_sp, mc["threshold"], "the event's threshold", rtol=1e-12)
for law, v in tails_closed.items():
    close(v, mc["checks"]["closed_form_tails"]["values"][law], f"closed-form tail, {law}", rtol=1e-12)

paths = load(MC / mc["monte_carlo"]["paths_file"])
s_paths = np.asarray(paths["path_sums"], float)
n_paths = s_paths.size
assert n_paths == mc["monte_carlo"]["paths"] == paths["paths"]
print("smallest distance of a path sum from the threshold:", float(np.min(np.abs(s_paths - x_sp))))
k_sp = int((s_paths >= x_sp).sum())
assert k_sp == mc["monte_carlo"]["in_event"]
p_sp = k_sp / n_paths
tail_mc = -math.log(p_sp)
se_mc = math.sqrt((1.0 - p_sp) / (n_paths * p_sp))  # delta method
close(tail_mc, mc["monte_carlo"]["tail_nats"], "Monte Carlo tail", rtol=1e-12)
close(se_mc, mc["monte_carlo"]["se_nats"], "its standard error", rtol=1e-12)
tail_exact = mc["exact_tail_nats"]
close(tail_exact, mc["saddlepoint_tail_nats"], "exact tail against the saddlepoint", rtol=1e-5)
assert abs(tail_mc - tail_exact) < 3.0 * se_mc, "the exact tail lies outside 3 standard errors of the Monte Carlo"
assert mc["checks"]["monte_carlo_on_plus_minus_one_steps"]["ok"]
assert mc["checks"]["sp500_bytes_and_statistics"]["ok"]
print({"in_event": k_sp, "paths": n_paths, "tail_mc": tail_mc, "se": se_mc, "tail_exact": tail_exact,
       "mc_minus_exact_in_se": (tail_mc - tail_exact) / se_mc})

# The bar plots the exact tail of the resampled sum, the value the caption describes. Set SP500_TAIL =
# "monte_carlo" to plot the Monte Carlo estimate instead; the caption then needs the standard error recorded below.
SP500_TAIL = "exact"
tail_sp = tail_mc if SP500_TAIL == "monte_carlo" else tail_exact

# %% [markdown]
# The row's distribution sketch: the density of the standardized returns in 40 bins on $[-6, 6]$, normalized over
# the returns inside that range, drawn at 40 equally spaced points.

# %%
emp_hist, _ = np.histogram(c_sp / sigma_sp, bins=40, range=(-6.0, 6.0), density=True)
close(float(np.max(np.abs(emp_hist - np.asarray(mc["density_sketch"]["density"])))), 0.0, "density sketch")

# %% [markdown]
# ## Two bars per law
#
# Both bounds are Chernoff bounds on a quadratic cumulant majorant $\lambda^2 v/2$ and differ only in the variance
# proxy $v$ they pay, so at this deviation each captures exactly $2\sigma^2/v$ nats. The range-matched Azuma bound
# pays $v = R^2/4$; the variance-aware Freedman-Bernstein bound read on an i.i.d. stream pays
# $v/\sigma^2 = 1 + 2b/(3\sigma\sqrt T)$, for increments bounded above by $b$. The Gaussian has no finite range, so
# both bounds fall back on $v = \sigma^2$. On the S&P 500 row $b$ is the full observed range, the conservative
# choice.

# %%
LAWS = ["Rademacher", "Two-point $\\{+2,-1\\}$", "Uniform $[-1,1]$", "Gaussian, matched var.", "S&P 500 daily"]
KINDS = ["rademacher", "twopoint", "uniform", "gaussian", "empirical"]
tail = np.array([tails_closed["rademacher"], tails_closed["twopoint"], tails_closed["uniform"],
                 tails_closed["gaussian"], tail_sp])
# (sigma, b, R) per law: b the almost-sure upper bound on a centred increment, R the range.
PARAMS = [(1.0, 1.0, 2.0), (math.sqrt(2.0), 2.0, 3.0), (1.0 / math.sqrt(3.0), 1.0, 2.0),
          (1.0, math.inf, math.inf), (sigma_sp, range_sp, range_sp)]
proxy_h = np.array([(R ** 2 / 4) / s ** 2 if math.isfinite(R) else 1.0 for s, _b, R in PARAMS])
proxy_b = np.array([1.0 if not math.isfinite(b) else 1.0 + 2.0 * b / (3.0 * s * math.sqrt(T_STEPS))
                    for s, b, _R in PARAMS])
hoeff = 2.0 / proxy_h
bern = 2.0 / proxy_b
print({"azuma_capture": hoeff.round(4).tolist(), "bernstein_capture": bern.round(4).tolist(),
       "tail": tail.round(4).tolist(), "mean_tail": float(tail.mean())})

# %%
BLUE, SKY, VERM = OKABE_ITO["blue"], OKABE_ITO["sky"], OKABE_ITO["vermillion"]
BLACK, GREY = OKABE_ITO["black"], "#999999"


def cartoon(ax, kind: str, yi: float, half: float = 0.30, x0: float = 0.0, x1: float = 1.0) -> None:
    """A sketch of one increment law centred on row yi; each is scaled so its peak reaches `half` above it."""
    def up(v):
        v = np.asarray(v, float)
        return yi + half * v / v.max()

    def xs(u):
        return x0 + (x1 - x0) * np.asarray(u, float)

    if kind == "rademacher":
        for x in (0.28, 0.72):
            ax.plot(xs([x, x]), [yi, yi + half], color=BLACK, lw=1.5, solid_capstyle="butt")
        ax.plot(xs([0.28, 0.72]), [yi, yi], color=GREY, lw=0.5)
    elif kind == "twopoint":
        for x, h in zip((0.18, 0.92), up(np.array([2 / 3, 1 / 3])), strict=True):
            ax.plot(xs([x, x]), [yi, h], color=BLACK, lw=1.5, solid_capstyle="butt")
        ax.plot(xs([0.18, 0.92]), [yi, yi], color=GREY, lw=0.5)
    elif kind == "uniform":
        ax.fill_between(xs([0.14, 0.86]), yi, yi + half, color=BLACK, alpha=0.30, linewidth=0)
        ax.plot(xs([0.14, 0.14, 0.86, 0.86]), [yi, yi + half, yi + half, yi], color=BLACK, lw=1.0)
    elif kind == "gaussian":
        t = np.linspace(-3.2, 3.2, 200)
        ax.plot(xs(0.5 + t / 7.4), up(np.exp(-t ** 2 / 2)), color=BLACK, lw=1.1)
        ax.plot(xs([0.07, 0.93]), [yi, yi], color=GREY, lw=0.5)
    elif kind == "empirical":
        t = np.linspace(-6, 6, emp_hist.size)
        ax.plot(xs(0.5 + t / 13.9), up(emp_hist), color=BLACK, lw=1.0)
        ax.plot(xs([0.07, 0.93]), [yi, yi], color=GREY, lw=0.5)


apply_style()
plt.rcParams.update({"xtick.labelsize": 9, "ytick.labelsize": 9})  # the sizes this figure is printed with
fig, ax = plt.subplots(figsize=(0.80 * TEXT_WIDTH_IN, 3.4))
y = np.arange(len(LAWS))[::-1]  # Rademacher on top
OFF, H = 0.19, 0.33  # pair offset and bar height
for kind, yi in zip(KINDS, y, strict=True):
    cartoon(ax, kind, yi - 0.20, x0=-0.70, x1=-0.14)


def label(xc: float, yc: float, val: float, thin_at: float) -> None:
    """The number inside the bar, or just outside when the bar is too thin."""
    if val >= thin_at:
        ax.text(xc, yc, f"{val:.2f}", ha="center", va="center", color="white", fontsize=8.0)
    else:
        ax.text(val + 0.09, yc, f"{val:.2f}", ha="left", va="center", color=BLACK, fontsize=8.0)


# Upper bar of each pair: the range-matched Azuma bound; lower bar: the variance-aware Freedman-Bernstein bound.
for yi, ih, ib, ex in zip(y, hoeff, bern, tail, strict=True):
    for yy, val, col in ((yi + OFF, ih, BLUE), (yi - OFF, ib, SKY)):
        ax.barh(yy, val, color=col, edgecolor="white", height=H)
        ax.barh(yy, ex - val, left=val, color=VERM, edgecolor="white", height=H)
        label(val / 2, yy, val, 0.35)
        ax.text(val + (ex - val) / 2, yy, f"{ex - val:.2f}", ha="center", va="center", color="white",
                fontsize=8.0)

mean_tail = float(tail.mean())
ax.axvline(mean_tail, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=0)
ax.text(mean_tail - 0.06, y.max() + 0.52, "mean tail information\n$-\\log P(A)=D(P^\\ast\\Vert P)$",
        fontsize=8.2, va="bottom", ha="right", color=BLACK)


def fmt(v: float) -> str:
    return f"{v:.2f}" if v < 10 else f"{v:.1f}"


ax.text(4.52, y.max() + 0.60, "$v/\\sigma^2$", fontsize=8.2, ha="center", va="bottom", color=BLACK)
for yi, ph, pb in zip(y, proxy_h, proxy_b, strict=True):
    ax.text(4.52, yi + OFF, fmt(ph), fontsize=8.0, ha="center", va="center", color=BLUE)
    ax.text(4.52, yi - OFF, fmt(pb), fontsize=8.0, ha="center", va="center", color=SKY)

ax.set_yticks(y)
ax.set_yticklabels(LAWS, fontsize=9)
ax.tick_params(axis="y", length=0, pad=3)
ax.set_xlabel("information (nats)")
ax.set_xlim(-0.78, 4.92)
ax.set_xticks([0, 1, 2, 3, 4])
ax.set_ylim(-0.5, len(LAWS) - 1 + 0.9)
ax.spines[["top", "right", "left"]].set_visible(False)  # the bar baseline is x = 0, drawn below
ax.axvline(0.0, color=BLACK, lw=0.8, zorder=3)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, SKY, VERM)]
fig.legend(handles, ["upper bar: captured by the range-matched (Azuma) bound",
                     "lower bar: captured by the variance-aware (Bernstein) bound",
                     "information the bound discards"],
           loc="lower center", fontsize=8.2, frameon=False, ncol=1, bbox_to_anchor=(0.5, 0.0),
           handlelength=1.3, columnspacing=1.0)
fig.tight_layout(rect=(0.0, 0.175, 1.0, 1.0))
save_pdf(fig, "information_decomposition_bar.pdf")

# %% [markdown]
# ## The numbers in the caption

# %%
G = "information_decomposition_caption"
put(G, "horizon_steps", T_STEPS, at="a sum of $t=")
if SP500_TAIL == "monte_carlo":
    put(G, "sp500_tail_standard_error", se_mc, at="is a monte carlo estimate with standard error $")
put_group(G, "rademacher_captures", {"bernstein": bern[0], "azuma": hoeff[0]},
          at="already tight, at rademacher keeping $")
put(G, "proxy_floor", proxy_h[0], at="gives the column the lower bound $")
put(G, "gaussian_capture", bern[3], at="and its two bars coincide at $")
put_group(G, "sp500_kurtosis_and_range", {"excess_kurtosis": kurt_sp, "range_over_sd": range_sp / sigma_sp},
          at="own observed range, with excess kurtosis $")
put(G, "sp500_range_proxy_over_variance", proxy_h[4], at="which inflates the range proxy to $")
put(G, "sp500_variance_aware_proxy_over_variance", proxy_b[4], at="the variance-aware proxy stays at $")
put(G, "sp500_bernstein_share_percent", 100.0 * bern[4] / tail[4],
    at="of the available information and bernstein $")
# "Azuma holds under one percent of the available information": a bound in words, checked here.
assert 100.0 * hoeff[4] / tail[4] < 1.0
print(json.dumps(NUMBERS[G], indent=1))

# %% [markdown]
# The prose beside the figure closes the split in the Gaussian limit: at a $z$-standard-deviation excursion a
# Chernoff bound on the variance proxy $\sigma^2$ captures $z^2/2$ nats of the tail information
# $-\log P(Z > z)$, and discards $-\log P(Z > z) - z^2/2$.

# %%
G2 = "gaussian_prefactor_residual"


def captured_fraction(z: float) -> float:
    return (z * z / 2.0) / float(-stats.norm.logsf(z))


put_group(G2, "capture_and_residual_at_z2", {"capture": 2.0 ** 2 / 2.0,
                                             "residual": float(-stats.norm.logsf(2.0)) - 2.0},
          at="at $z=2$ the two are $")
put_group(G2, "captured_fraction", {"z1": captured_fraction(1.0), "z2": captured_fraction(2.0),
                                    "z10": captured_fraction(10.0)},
          at="the captured fraction rises from $")
print(json.dumps(NUMBERS[G2], indent=1))

# %% [markdown]
# ## The numbers

# %%
(ROOT / "results" / f"numbers_{TOPIC}.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8")
print(f"wrote results/numbers_{TOPIC}.json:", sum(len(g) for g in NUMBERS.values()), "records")
