"""Reproducibility smoke test: recover the paper's headline identities.

Every check below is anchored to a value the mathematics fixes in advance --- a
closed form, an exact enumeration, a definition --- rather than to a number
recorded from a previous run of this code. A correct installation reproduces
them to solver or floating-point tolerance and no further.

1. The budget identity. A level-(1 - alpha) set is granted ``log(1 / alpha)`` nats and
   the Markov threshold is ``1 / alpha``. Both are definitions, so they must hold
   to machine precision at every level, and an installation that fails here has
   something wrong below the level of any statistics.

2. The Gaussian coverage identity. The closed-form ledger predicts the Markov
   rule's exact over-coverage; simulation must land on it, and the wasted nats
   must equal ``log(alpha / non-coverage)`` recomputed from the coverage alone.

3. The e-process is mean one, by enumeration rather than by sampling. On binary
   data of length ``n`` there are ``2^n`` paths and their probabilities are known
   exactly, so the expected wealth against a candidate mean is an exact finite
   sum. It must be 1. This is the property everything else rests on: if the
   wealth is not mean one, no threshold on it means what it claims.

4. Fiber inversion round-trips. Inverting the Gaussian e-process on a grid must
   recover the closed-form interval to within a grid step.

Exit status is 0 when every check passes. Runtime is a few seconds, CPU only.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

import conf_fiber

sys.path.insert(0, str(Path(__file__).resolve().parent / "reproduce"))

from _comparators import enumerate_bernoulli_paths  # noqa: E402
from _ledger_grid import ledger_grid  # noqa: E402

SEED = 20260814
LEVELS = (0.20, 0.10, 0.05, 0.01, 0.001)


def check_budget_identity() -> bool:
    """``log(1/alpha)`` nats granted, thresholded at ``1/alpha``. Definitions."""
    worst_budget = max(
        abs(conf_fiber.budget_nats(a) - math.log(1.0 / a)) for a in LEVELS
    )
    worst_threshold = max(
        abs(conf_fiber.markov_threshold(a) - 1.0 / a) for a in LEVELS
    )
    passed = worst_budget < 1e-15 and worst_threshold < 1e-12
    print(
        f"  [{'PASS' if passed else 'FAIL'}] budget identity across {len(LEVELS)} levels: "
        f"worst deviation {worst_budget:.2e} in nats, {worst_threshold:.2e} in the threshold"
    )
    return passed


def check_coverage_identity() -> bool:
    """The closed-form over-coverage, against simulation and against its own definition."""
    rng = np.random.default_rng(SEED)
    n, sigma, theta_true, replicates = 64, 1.0, 0.0, 40000
    alpha = 0.05

    ledger = conf_fiber.gaussian_coverage_identity(alpha)

    # The ledger's own arithmetic: wasted nats are log(alpha / non-coverage).
    recomputed = math.log(alpha / ledger.non_coverage)
    self_consistent = abs(recomputed - ledger.wasted_nats) < 1e-12

    def make(r: np.random.Generator):
        x = theta_true + sigma * r.standard_normal(n)
        iv = conf_fiber.interval(x, alpha, sigma=sigma, threshold="markov")
        return (iv.lower, iv.upper)

    measured = conf_fiber.audit_by_simulation(
        make, theta_true, alpha, n_replicates=replicates, rng=rng
    )
    # Standard error of a proportion near the predicted coverage.
    se = math.sqrt(ledger.coverage * (1 - ledger.coverage) / replicates)
    within = abs(measured.coverage - ledger.coverage) < 4.0 * se

    passed = bool(self_consistent and within)
    print(
        f"  [{'PASS' if passed else 'FAIL'}] Gaussian coverage identity: predicted "
        f"{ledger.coverage:.6f}, measured {measured.coverage:.6f} "
        f"({abs(measured.coverage - ledger.coverage) / se:.2f} standard errors), "
        f"wasted-nats arithmetic exact to {abs(recomputed - ledger.wasted_nats):.2e}"
    )
    return passed


def check_eprocess_is_mean_one() -> bool:
    """Exact expectation over all ``2^n`` binary paths must be 1, not approximately 1."""
    n = 8
    worst = 0.0
    for m in (0.25, 0.5, 0.7):
        paths, probs = enumerate_bernoulli_paths(n, m)
        grid = np.array([m])
        # Terminal wealth of each variant against the candidate mean m.
        wealth = {"universal portfolio": [], "flattened leader": []}
        for path in paths:
            up, flat, _ = ledger_grid(path, grid)
            wealth["universal portfolio"].append(math.exp(up[-1, 0]))
            wealth["flattened leader"].append(math.exp(flat[-1, 0]))
        for name, values in wealth.items():
            expectation = float(np.dot(probs, values))
            worst = max(worst, abs(expectation - 1.0))
            del name
    passed = worst < 1e-10
    print(
        f"  [{'PASS' if passed else 'FAIL'}] e-process is mean one by exact enumeration "
        f"(n={n}, {2**n} paths, 3 candidate means, both variants): "
        f"worst |E[wealth] - 1| = {worst:.2e}"
    )
    return passed


def check_fiber_inversion_round_trip() -> bool:
    """Grid inversion must recover the closed form to within a grid step."""
    rng = np.random.default_rng(SEED)
    sigma, alpha = 1.0, 0.05
    worst_excess = -np.inf
    for n in (25, 100, 400):
        x = 0.3 + sigma * rng.standard_normal(n)
        closed = conf_fiber.interval(x, alpha, sigma=sigma, threshold="markov")
        span = 3.0 * (closed.upper - closed.lower)
        grid = np.linspace(closed.center - span, closed.center + span, 20001)
        step = float(grid[1] - grid[0])
        fiber = conf_fiber.invert_eprocess(
            conf_fiber.gaussian_eprocess(x, sigma=sigma, alpha=alpha),
            grid,
            alpha,
            threshold="markov",
        )
        gap = max(
            abs(fiber.lower - closed.lower), abs(fiber.upper - closed.upper)
        )
        worst_excess = max(worst_excess, gap - step)
        if not fiber.contiguous:
            print("  [FAIL] fiber inversion: the recovered set is not contiguous")
            return False
    passed = worst_excess <= 0.0
    print(
        f"  [{'PASS' if passed else 'FAIL'}] fiber inversion round-trips at 3 sample "
        f"sizes: worst endpoint gap exceeds the grid step by {worst_excess:.2e} "
        f"(non-positive means within one step)"
    )
    return passed


def main() -> int:
    print("Reproducibility smoke test\n")
    results = [
        check_budget_identity(),
        check_coverage_identity(),
        check_eprocess_is_mean_one(),
        check_fiber_inversion_round_trip(),
    ]
    print()
    if all(results):
        print("SMOKE PASS")
        return 0
    print("SMOKE FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
