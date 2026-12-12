"""Every level-(1 - alpha) confidence set spends log(1/alpha) nats; over-coverage is what it left unspent.

This is the paper's central accounting, and it is an identity rather than a
bound. A set with coverage at least ``1 - alpha`` induces the e-value
``E(theta) = alpha^-1 1{theta not in C}``, whose fiber it is. Thresholding that
e-value at ``1/alpha`` is what the level buys, so the level *grants* a budget of
``log(1/alpha)`` nats. What the set's boundary *demands* is ``log(1/q)``, where
``q`` is the non-coverage it actually realizes. The difference is non-negative
and is zero exactly when coverage is exactly ``1 - alpha``.

The point of putting it this way is that the scale does not care where a set
came from. An exact set, an asymptotic one, an adaptive one, one built by
someone else out of machinery unrelated to any of this -- each has a coverage
number, and a coverage number is all the audit needs. What separates the
constructions is how much of the granted budget each one demands.

Run this to see three things:

* the granted budget as a function of the level, and the Markov threshold it
  corresponds to;
* what over-coverage costs, read directly off measured coverage;
* the two thresholds on the same data. The Markov threshold on a fixed
  e-process is valid at every level and sample size at once and pays for that
  with over-coverage; solving the coverage identity for the threshold instead
  gives exact coverage for an atomless null law, and on Gaussian data returns
  the Wald interval.

CPU only, a few seconds.
"""

from __future__ import annotations

import numpy as np

import conf_fiber

ALPHA = 0.05
SEED = 20260814
N_REPLICATES = 20000


def granted_budget() -> None:
    """The budget the level grants, and the threshold it corresponds to."""
    print("The budget a level grants")
    print("  level     log(1/alpha)      Markov threshold 1/alpha")
    for alpha in (0.10, 0.05, 0.01, 0.001):
        print(
            f"  {alpha:<8.3f}  {conf_fiber.budget_nats(alpha):>8.4f} nats  "
            f"{conf_fiber.markov_threshold(alpha):>16.1f}"
        )
    print()


def over_coverage_is_unspent_budget() -> None:
    """Read the unspent nats straight off a coverage number."""
    print(f"What over-coverage costs, at alpha = {ALPHA}")
    print("  coverage   demanded    granted    unspent    over-coverage")
    for coverage in (0.950, 0.970, 0.990, 0.995, 0.999):
        led = conf_fiber.audit(coverage, ALPHA)
        print(
            f"  {coverage:<9.3f}  {led.demanded_nats:>6.3f} n   "
            f"{led.granted_nats:>6.3f} n   {led.unspent_nats:>6.3f} n   "
            f"{led.over_coverage_factor:>8.2f}x"
        )
    print("  (unspent is zero exactly when coverage is exactly 1 - alpha)")
    print()


def two_thresholds_on_gaussian_data() -> None:
    """Granting the budget and spending it are different thresholds."""
    ledger = conf_fiber.gaussian_coverage_identity(ALPHA)
    print(f"The two thresholds, on Gaussian data at alpha = {ALPHA}")
    print(
        f"  Markov threshold 1/alpha, tilt set for this level and a fixed n: "
        f"delivers coverage {ledger.coverage:.6f}"
    )
    print(
        f"  against the nominal {ledger.nominal_coverage:.2f}, so it leaves "
        f"{ledger.wasted_nats:.4f} nats unspent"
    )
    print(
        f"  The identity accounts for that term by term: the tilted tail "
        f"probability is {ledger.p_tilted:.6f}\n  and the expected overshoot "
        f"past the threshold is {ledger.slack:.6f}"
    )
    print(
        f"  Solving the coverage identity for the threshold instead spends the "
        f"budget exactly,\n  and needs a far smaller threshold to do it: "
        f"{conf_fiber.exhausted_threshold_gaussian(ALPHA):.6f} against the Markov "
        f"{conf_fiber.markov_threshold(ALPHA):.1f}."
    )
    print("  On Gaussian data that exhausted member is the Wald interval.")
    print(
        f"  The width factor between them is the closed-form price of the "
        f"stronger guarantee: {conf_fiber.price_of_anytime_validity(ALPHA):.4f}x"
    )
    print()


def audit_both_by_simulation() -> None:
    """Measure each interval's coverage, then place it on the nat scale."""
    rng = np.random.default_rng(SEED)
    n, sigma, theta_true = 64, 1.0, 0.0

    def make(rule: str):
        def _make(r: np.random.Generator):
            x = theta_true + sigma * r.standard_normal(n)
            iv = conf_fiber.interval(x, ALPHA, sigma=sigma, threshold=rule)
            return (iv.lower, iv.upper)

        return _make

    print(
        f"Measured coverage of each rule, then audited "
        f"(n = {n}, {N_REPLICATES} replicates)"
    )
    print("  rule        coverage    demanded   granted   unspent")
    for rule in ("markov", "exhausted"):
        led = conf_fiber.audit_by_simulation(
            make(rule), theta_true, ALPHA, n_replicates=N_REPLICATES, rng=rng
        )
        print(
            f"  {rule:<11s} {led.coverage:<10.5f}  {led.demanded_nats:>6.3f} n  "
            f"{led.granted_nats:>6.3f} n  {led.unspent_nats:>6.3f} n"
        )
    print(
        "  The exhausted rule lands on the granted budget; the Markov rule "
        "over-covers,\n  and the gap is the price of the e-process's guarantee."
    )
    print()


def main() -> None:
    granted_budget()
    over_coverage_is_unspent_budget()
    two_thresholds_on_gaussian_data()
    audit_both_by_simulation()


if __name__ == "__main__":
    main()
