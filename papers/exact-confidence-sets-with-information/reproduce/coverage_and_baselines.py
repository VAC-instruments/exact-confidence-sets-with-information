"""The set is a fiber: invert the e-process, check where the budget runs out, measure coverage.

Everything else in this folder takes for granted that the confidence set *is*
the sublevel set of an e-process at the budget. This script does that inversion
explicitly and checks the three things that make it more than a definition.

* **The boundary is where the budget runs out.** Evaluating the e-process on a
  grid and subtracting the log-evidence from the budget leaves the unspent nats
  at each candidate: positive inside the set, negative outside, and zero at the
  boundary. That is the statement, and it is checkable to solver tolerance.
* **Inverting on a grid agrees with the closed form.** The Gaussian member has a
  closed-form interval, so the grid inversion has something to be right about.
* **The coverage is what the level promised, or more.** Measured by simulation
  at several levels, against the identity's closed-form prediction.

The comparison at the end is against the Robbins normal-mixture confidence
sequence of ``_comparators.py`` beside this script, which carries the same
anytime guarantee on the same Gaussian data, so the two are directly comparable
at the horizon.

CPU only, a few seconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import conf_fiber

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _comparators import mixture_cs  # noqa: E402

SEED = 20260814
SIGMA = 1.0


def boundary_is_where_the_budget_runs_out(alpha: float = 0.05) -> None:
    """Unspent nats are positive inside, negative outside, zero at the edge."""
    rng = np.random.default_rng(SEED)
    n = 100
    x = 0.3 + SIGMA * rng.standard_normal(n)

    process = conf_fiber.gaussian_eprocess(x, sigma=SIGMA, alpha=alpha)
    grid = np.linspace(-0.5, 1.1, 8001)
    fiber = conf_fiber.invert_eprocess(process, grid, alpha, threshold="markov")

    closed_form = conf_fiber.interval(x, alpha, sigma=SIGMA, threshold="markov")
    unspent = fiber.unspent_nats

    print(f"Inverting the Gaussian e-process at alpha = {alpha}, n = {n}")
    print(f"  budget                     {fiber.budget:.6f} nats  (= log(1/alpha))")
    print(f"  grid inversion             [{fiber.lower:.6f}, {fiber.upper:.6f}]")
    print(f"  closed form                [{closed_form.lower:.6f}, {closed_form.upper:.6f}]")
    grid_step = float(grid[1] - grid[0])
    agree = max(
        abs(fiber.lower - closed_form.lower), abs(fiber.upper - closed_form.upper)
    )
    print(f"  largest disagreement       {agree:.3e}  (grid step {grid_step:.3e})")
    print(f"  contiguous                 {fiber.contiguous}")
    print(
        f"  unspent nats at the center {unspent[np.argmin(np.abs(grid - x.mean()))]:>9.6f}"
        f"   (positive: inside)"
    )
    edge = int(np.argmin(np.abs(grid - fiber.upper)))
    print(f"  unspent nats at the edge   {unspent[edge]:>9.6f}   (zero: the boundary)")
    outside = int(np.argmin(np.abs(grid - (fiber.upper + 0.2))))
    print(f"  unspent nats well outside  {unspent[outside]:>9.6f}   (negative: excluded)")
    print()


def coverage_across_levels() -> None:
    """Measured coverage against the identity's closed-form prediction."""
    rng = np.random.default_rng(SEED)
    n, theta_true, replicates = 64, 0.0, 20000

    print(f"Measured coverage against the identity (n = {n}, {replicates} replicates)")
    print(
        f"  {'alpha':>7}  {'rule':<11} {'predicted':>10}  {'measured':>9}  "
        f"{'nominal':>8}"
    )
    for alpha in (0.10, 0.05, 0.01):
        predicted = conf_fiber.gaussian_coverage_identity(alpha).coverage
        for rule in ("markov", "exhausted"):

            def make(r: np.random.Generator, _rule: str = rule):
                x = theta_true + SIGMA * r.standard_normal(n)
                iv = conf_fiber.interval(x, alpha, sigma=SIGMA, threshold=_rule)
                return (iv.lower, iv.upper)

            led = conf_fiber.audit_by_simulation(
                make, theta_true, alpha, n_replicates=replicates, rng=rng
            )
            shown = f"{predicted:>10.6f}" if rule == "markov" else f"{1 - alpha:>10.6f}"
            print(
                f"  {alpha:>7.2f}  {rule:<11} {shown}  {led.coverage:>9.5f}  "
                f"{1 - alpha:>8.2f}"
            )
    print(
        "  The Markov rule tracks the identity's closed-form over-coverage; the\n"
        "  exhausted rule, the paper's calibrated member, tracks the nominal level\n"
        "  and so spends the whole budget."
    )
    print()


def against_a_matched_confidence_sequence(alpha: float = 0.05) -> None:
    """The anytime-valid member against a Robbins normal-mixture sequence."""
    rng = np.random.default_rng(SEED)
    replicates = 400

    print(f"Anytime-valid width at the horizon, alpha = {alpha}, {replicates} replicates")
    print(f"  {'n':>6}  {'fiber (Markov)':>15}  {'normal mixture':>15}  {'ratio':>7}")
    for n in (50, 200, 1000):
        ours, theirs = [], []
        for _ in range(replicates):
            x = SIGMA * rng.standard_normal(n)
            iv = conf_fiber.interval(x, alpha, sigma=SIGMA, threshold="markov")
            ours.append(iv.upper - iv.lower)
            _, lo, hi = mixture_cs(x, alpha=alpha, sigma2=SIGMA**2)
            theirs.append(float(hi[-1] - lo[-1]))
        a, b = float(np.mean(ours)), float(np.mean(theirs))
        print(f"  {n:>6}  {a:>15.5f}  {b:>15.5f}  {b / a:>6.2f}x")
    print(
        "  Both are valid at every sample size. The ratio is what the exact\n"
        "  accounting buys over a mixture tuned for the same guarantee."
    )
    print()


def main() -> None:
    boundary_is_where_the_budget_runs_out()
    coverage_across_levels()
    against_a_matched_confidence_sequence()


if __name__ == "__main__":
    main()
