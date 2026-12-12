"""Spending the one budget in d dimensions, and spending it over time.

Two consequences of the same accounting, neither of which needs new machinery.

**In d dimensions.** Splitting the level across coordinates by Bonferroni builds
a hyperrectangle: each coordinate gets ``alpha / d`` and pays ``log d`` extra
nats. Spending the single budget on the joint statistic instead builds an
ellipsoid. On Gaussian data with known covariance both cover at least
``1 - alpha``, and the ellipsoid's volume is smaller by a factor that decays
faster than exponentially in the dimension, because the hyperrectangle
must reach far enough to cover its corners and the corners are where almost all
of its volume lives.

**Over time.** Replacing a tilt chosen for one horizon by a mixture over tilts
costs ``0.5 log(1 + V_n / V_0)`` nats, where ``V_n`` is accumulated intrinsic
time. It is exact at finite ``n`` rather than asymptotic, it is additive on the
boundary scale, and it grows like ``log n`` -- so on the width scale, where
half-widths go as the square root of the budget, it is a slowly growing
multiplier rather than a fixed tax. It is the same object as the self-normalized
linear-bandit radius at one dimension.

CPU only, seconds.
"""

from __future__ import annotations

import numpy as np

import conf_fiber

ALPHA = 0.05


def ellipsoid_against_bonferroni() -> None:
    """One budget on the joint statistic against a level split across coordinates."""
    print(f"Ellipsoid against the Bonferroni hyperrectangle at alpha = {ALPHA}")
    print(
        f"  {'d':>4}  {'ellipsoid radius':>17}  {'volume ratio':>14}  "
        f"{'log10 ratio':>12}"
    )
    for d in (1, 2, 3, 5, 10, 20, 50, 100):
        radius = conf_fiber.ellipsoid_radius(d, ALPHA)
        ratio = conf_fiber.bonferroni_vs_ellipsoid_volume_ratio(d, ALPHA)
        print(
            f"  {d:>4}  {radius:>17.6f}  {ratio:>14.4e}  "
            f"{np.log10(ratio):>12.4f}"
        )
    print(
        "  The ratio is ellipsoid volume over hyperrectangle volume. It falls off a\n"
        "  cliff in the dimension: the two agree at d = 1 by construction and the\n"
        "  hyperrectangle is orders of magnitude larger well before d = 50."
    )
    print()


def sequential_surcharge_over_time() -> None:
    """What anytime-validity over a growing record costs, in nats and in width."""
    v_0 = 1.0
    base = conf_fiber.budget_nats(ALPHA)

    print(f"The mixture surcharge as the record grows (alpha = {ALPHA}, V_0 = {v_0})")
    print(
        f"  {'V_n':>9}  {'surcharge':>11}  {'total budget':>13}  "
        f"{'width multiplier':>17}"
    )
    for v_n in (1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0):
        surcharge = conf_fiber.sequential_surcharge(v_n, v_0)
        total = base + surcharge
        # Half-widths scale as the square root of the budget.
        print(
            f"  {v_n:>9.0f}  {surcharge:>11.6f}  {total:>13.6f}  "
            f"{np.sqrt(total / base):>17.4f}"
        )
    print(
        "  The surcharge grows like log V_n, so on the width scale it enters as a\n"
        "  square root of a logarithm: a hundred-thousand-fold increase in intrinsic\n"
        "  time costs well under a factor of two in width."
    )
    print()


def surcharge_is_exact_not_asymptotic() -> None:
    """Check the closed form against its definition at several points."""
    print("The surcharge against its closed form, 0.5 log(1 + V_n / V_0)")
    worst = 0.0
    for v_n, v_0 in ((1.0, 1.0), (100.0, 1.0), (1e6, 2.5), (3.0, 0.1), (0.0, 1.0)):
        got = conf_fiber.sequential_surcharge(v_n, v_0)
        want = 0.5 * np.log1p(v_n / v_0)
        worst = max(worst, abs(got - want))
        print(f"  V_n = {v_n:>10.1f}, V_0 = {v_0:>5.2f}   {got:>12.9f}")
    print(f"  Largest deviation from the closed form: {worst:.3e}")
    print(
        "  Exact at finite n, not an asymptotic approximation, and zero at V_n = 0\n"
        "  where there is no accumulated time to pay for."
    )
    print()


def main() -> None:
    ellipsoid_against_bonferroni()
    sequential_surcharge_over_time()
    surcharge_is_exact_not_asymptotic()


if __name__ == "__main__":
    main()
