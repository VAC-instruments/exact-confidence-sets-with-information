"""The bounded-mean ledger against the betting intervals, at a matched level.

Both ledger members threshold the wealth at ``1 / alpha``: the anytime member
its running maximum, the fixed-horizon member its terminal value. Terminal
wealth never exceeds the running maximum, so the anytime set lies inside the
fixed-horizon set. The numbers below show how wide each member is against three
confidence sequences on laws of different shape.

The comparators come from ``_comparators.py`` beside this script:

* ``betting_cs`` -- hedged capital at a conservative bet, at most 0.45 and not tuned
  to the horizon, so it runs wider than the tuned betting intervals;
* ``empirical_bernstein_cs`` -- the predictable-plug-in empirical Bernstein
  sequence, variance-adaptive and closed-form;
* ``hoeffding_cs`` -- the variance-agnostic baseline, included so the
  variance-adaptive methods have something to separate from.

The three comparators are confidence *sequences*, valid at every sample size,
and are read at the horizon. So the table reports the ledger twice: its anytime
member, which carries the same guarantee as the comparators and is the matched
comparison, and its fixed-horizon member, which carries a weaker guarantee.
Reading only the second against the comparators would be comparing unlike
things.

Every interval is reported with its coverage over the same paired draws, since
a narrower interval is only interesting once it is known to cover. Coverage is a
check on this harness rather than on the constructions: both ledger variants are
exact e-processes, verified by enumeration in ``smoke_test.py``.

Runtime is two to three minutes at the default replicate count. Pass a smaller
count as the first argument to go faster; widths concentrate quickly, so the
ordering is visible well before the means settle.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _comparators import betting_cs, empirical_bernstein_cs, hoeffding_cs  # noqa: E402
from _ledger_grid import ledger_intervals  # noqa: E402

ALPHA = 0.05
SEED = 20260814
HORIZONS = (25, 100, 300)

# Each law is (sampler, true mean). They are ordered by decreasing variance, so
# the variance-adaptive methods should separate progressively further from
# Hoeffding down the table.
LAWS = {
    "Bernoulli(1/2)": (lambda r, k: (r.random(k) < 0.5).astype(float), 0.5),
    "Beta(1, 1)": (lambda r, k: r.beta(1.0, 1.0, k), 0.5),
    "Beta(10, 30)": (lambda r, k: r.beta(10.0, 30.0, k), 0.25),
    "clipped N(0.1, 0.02)": (
        lambda r, k: np.clip(r.normal(0.1, 0.02, k), 0.0, 1.0),
        0.1,
    ),
}


def _final(interval_fn, x: np.ndarray) -> tuple[float, float]:
    """Terminal interval of a confidence sequence, as ``(lo, hi)``."""
    _, lo, hi = interval_fn(x, alpha=ALPHA)
    return float(lo[-1]), float(hi[-1])


ANYTIME = "ledger, anytime"
FIXED = "ledger, fixed horizon"
METHODS = (ANYTIME, "hedged capital", "empirical Bernstein", "Hoeffding", FIXED)


def main() -> None:
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    rng = np.random.default_rng(SEED)

    print(f"Bounded-mean intervals at alpha = {ALPHA}, {reps} paired replicates")
    print(
        "Width is the mean over replicates; the ratio column is against the anytime\n"
        "ledger, the member whose guarantee matches the three comparators.\n"
        "\n"
        "Coverage carries its Monte-Carlo standard error because at this replicate\n"
        "count it is not informative on its own: near 0.95 a standard error spans several\n"
        "points, so a cell reading below the nominal 0.95 is noise rather than a\n"
        "violation. Validity is checked elsewhere -- smoke_test.py enumerates every\n"
        "binary path of length 8 and finds the wealth mean one to rounding error.\n"
    )

    for law, (draw, mu) in LAWS.items():
        print(f"  {law}   (true mean {mu})")
        print(f"    {'n':>5}  {'method':<22} {'width':>8}  {'coverage':>13}  {'ratio':>7}")
        for n in HORIZONS:
            widths: dict[str, list[float]] = {m: [] for m in METHODS}
            covered: dict[str, int] = {m: 0 for m in METHODS}
            for _ in range(reps):
                x = draw(rng, n)
                got = {
                    ANYTIME: ledger_intervals(x, ALPHA, anytime=True)["flat"],
                    FIXED: ledger_intervals(x, ALPHA, anytime=False)["flat"],
                    "hedged capital": _final(betting_cs, x),
                    "empirical Bernstein": _final(empirical_bernstein_cs, x),
                    "Hoeffding": _final(hoeffding_cs, x),
                }
                for name, (lo, hi) in got.items():
                    if not (np.isfinite(lo) and np.isfinite(hi)):
                        continue
                    widths[name].append(hi - lo)
                    covered[name] += int(lo <= mu <= hi)
            base = float(np.mean(widths[ANYTIME]))
            for name in METHODS:
                width = float(np.mean(widths[name]))
                p = covered[name] / reps
                se = float(np.sqrt(max(p * (1.0 - p), 0.0) / reps))
                marker = "  <- fixed horizon" if name == FIXED else ""
                print(
                    f"    {n:>5}  {name:<22} {width:>8.4f}  "
                    f"{p:>6.3f} +/-{se:>5.3f}  {width / base:>6.2f}x{marker}"
                )
        print()

    print(
        "  The anytime ledger's margin over Hoeffding is widest on the two lowest-variance\n"
        "  laws, which is what variance adaptivity buys. On Bernoulli(1/2) Hoeffding's proxy\n"
        "  of one quarter is the true variance, so the ledger's margin closes there, and\n"
        "  empirical Bernstein and hedged capital run wider than Hoeffding.\n"
        "\n"
        "  The anytime member is narrower than the fixed-horizon one, which looks\n"
        "  backwards but is correct. It thresholds the running maximum of the wealth rather\n"
        "  than its terminal value, and the maximum is the larger statistic, so its\n"
        "  acceptance set is the smaller one. Ville's inequality licenses that threshold\n"
        "  without raising it, so the narrower set is also the one valid at every stopping\n"
        "  time. The fixed-horizon member gives up the anytime guarantee and buys nothing\n"
        "  in width."
    )


if __name__ == "__main__":
    main()
