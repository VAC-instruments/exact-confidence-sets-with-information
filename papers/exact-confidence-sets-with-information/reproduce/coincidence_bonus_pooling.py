"""Sharing one budget across independent sources, and the bonus their agreement pays.

Splitting a level across ``k`` sources by Bonferroni would cost ``log k`` nats,
the split penalty printed below. Sharing one budget on the pooled statistic
avoids that charge: the sources' precisions add, so the pooled interval is
narrower than any one source's by the usual inverse-variance factor.

Running alongside that is a quantity with no counterpart in the Bonferroni
account: the coincidence bonus. Mixing ``k`` sources against weights ``w``, the
gap between the mixture's log-evidence and the weighted average of the
components' is a relative-entropy Jensen gap. It is exactly zero when the
sources agree -- there is nothing to gain from consulting several witnesses who
say the same thing -- and grows without bound as they separate.

Run this to see the split penalty, the pooled efficiency, and the bonus
as a function of how far the sources are pushed apart.

CPU only, seconds.
"""

from __future__ import annotations

import numpy as np

import conf_fiber

ALPHA = 0.05


def pooling_recovers_full_efficiency() -> None:
    """Precisions add; only a Bonferroni split would pay the split penalty."""
    means = np.array([0.50, 0.60, 0.55, 0.48])
    variances = np.array([1.00, 2.00, 0.50, 4.00])

    print(f"Pooling {means.size} independent Gaussian sources at alpha = {ALPHA}")
    print(f"  {'source':<8} {'mean':>7} {'variance':>9} {'own half-width':>16}")
    for i, (m, v) in enumerate(zip(means, variances, strict=True)):
        solo = conf_fiber.pool_sources(means[i : i + 1], variances[i : i + 1], ALPHA)
        print(f"  {i:<8} {m:>7.3f} {v:>9.3f} {solo.half_width:>16.4f}")

    pooled = conf_fiber.pool_sources(means, variances, ALPHA)
    best_single = min(
        conf_fiber.pool_sources(means[i : i + 1], variances[i : i + 1], ALPHA).half_width
        for i in range(means.size)
    )
    print()
    print(f"  pooled center            {pooled.center:.6f}")
    print(f"  pooled variance          {pooled.variance:.6f}  (1 / sum of precisions)")
    print(f"  pooled interval          [{pooled.lower:.6f}, {pooled.upper:.6f}]")
    print(f"  pooled half-width        {pooled.half_width:.6f}")
    print(f"  best single source       {best_single:.6f}")
    print(f"  narrowing                {best_single / pooled.half_width:.4f}x")
    print(
        f"  split penalty avoided    {pooled.split_penalty_nats:.6f} nats  "
        f"(= log {means.size} = {np.log(means.size):.6f})"
    )
    print()


def bonus_is_zero_at_agreement() -> None:
    """The bonus vanishes when the sources say the same thing."""
    weights = np.array([0.5, 0.5])
    print("The coincidence bonus at exact agreement")
    for level in (-1.0, -3.0, 0.0):
        agreeing = np.array([[level, level, level], [level, level, level]])
        bonus = conf_fiber.coincidence_bonus(agreeing, weights)
        print(f"  both sources at log-density {level:>5.1f}:  bonus = {bonus:.3e} nats")
    print("  Agreement pays nothing, exactly, whatever the common level.")
    print()


def bonus_grows_with_separation() -> None:
    """Push two sources apart and watch the gap open."""
    weights = np.array([0.5, 0.5])
    print("The coincidence bonus as two sources separate")
    print(f"  {'separation':>11}  {'bonus (nats)':>13}")
    for sep in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        # Two sources that concentrate on opposite outcomes, `sep` nats apart.
        log_densities = np.array([[-0.0, -sep], [-sep, -0.0]])
        bonus = conf_fiber.coincidence_bonus(log_densities, weights)
        print(f"  {sep:>11.1f}  {bonus:>13.6f}")
    print("  Unbounded as they separate; the gap is a relative entropy, not a bound.")
    print()


def unequal_weights_shift_the_gap() -> None:
    """A confident majority pays less for one dissenter than an even split does."""
    log_densities = np.array([[-0.0, -6.0], [-6.0, -0.0], [-6.0, -0.0]])
    print("The bonus under unequal weights, three sources with one dissenter")
    print(f"  {'weight on the dissenter':>24}  {'bonus (nats)':>13}")
    for w_dissent in (1 / 3, 0.2, 0.1, 0.02):
        rest = (1.0 - w_dissent) / 2.0
        weights = np.array([w_dissent, rest, rest])
        bonus = conf_fiber.coincidence_bonus(log_densities, weights)
        print(f"  {w_dissent:>24.3f}  {bonus:>13.6f}")
    print("  Down-weighting the dissenter shrinks the gap toward the majority's agreement.")
    print()


def main() -> None:
    pooling_recovers_full_efficiency()
    bonus_is_zero_at_agreement()
    bonus_grows_with_separation()
    unequal_weights_shift_the_gap()


if __name__ == "__main__":
    main()
