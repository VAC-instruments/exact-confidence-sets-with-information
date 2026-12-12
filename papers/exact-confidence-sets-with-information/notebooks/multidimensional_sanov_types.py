"""Sharp Sanov on real data: the exact relative-entropy set against the DKW band. The section's table and
every number the section prints.

`mt_ball_count_tabular(data)` returns the tabular of the section's table. `record_numbers(put, put_group,
data)` computes each printed number from the stored per-sample summaries and hands it to the notebook's
`put` / `put_group` with the words printed just before it. It reads nothing from disk.

A volume ratio is a base-10 logarithm. The section states its ranges over every realized sample, and the
figure's caption gives the median and the range over the 80 samples of the digit classes together at each
sample size: those ranges are covering ranges, recorded with the low end rounded down and the high end
rounded up at the printed precision (the stored extremes beside them).
"""

from __future__ import annotations

import math

import numpy as np

from multidimensional_sanov_common import ceil_to, floor_to

NS = (50, 200, 1000, 5000)
INTERVAL_LEVEL = 0.95  # the level of the Monte-Carlo intervals drawn in the coverage panel
# The words the caption prints just before the pooled digit-class median at each sample size.
DIGITS_POOLED_AT = {50: "the log ratio are $", 200: "at $n = 50$, $", 1000: "at $n = 200$, $",
                    5000: "at $n = 1000$ and $"}


def group_of(c: dict) -> str:
    return "digits" if c["config"]["dataset"] == "digits" else c["config"]["label"]


def ratios(c: dict, key: str) -> dict:
    return c["summary_over_samples"]["log10_ratios"][key]


def _samples(data: dict, group: str, n: int) -> list[float]:
    return [v for c in data["configurations"] if group_of(c) == group and c["config"]["n"] == n
            for v in ratios(c, "sharp_over_dkw")["values"]]


def mt_ball_count_tabular(data: dict) -> str:
    """Configurations (of 13) in which the median over samples of the ball at r_MT exceeds the DKW band."""
    rows = []
    for name, key in (("reverse ball", "reverse_mt_kt_over_dkw"), ("forward ball", "forward_mt_over_dkw")):
        counts = [sum(ratios(c, key)["median"] > 0 for c in data["configurations"] if c["config"]["n"] == n)
                  for n in NS]
        rows.append([name] + [f"${x}$" for x in counts])
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r" & $n = 50$ & $n = 200$ & $n = 1000$ & $n = 5000$ \\", r"\midrule"]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def record_numbers(put, put_group, data: dict) -> None:
    cf = data["configurations"]
    alpha = data["alpha"]
    put_group("level", {"alpha": alpha}, ["with $\\alpha = "])
    put_group("nominal_coverage", {"value": 1 - alpha},
              ["the largest deviation from $", "at coverage $", "the dotted line is $"])
    put_group("interval_level", {"value": INTERVAL_LEVEL}, ["(filled, with $"])

    # ---- coverage at the truth
    cov = [c["coverage_at_truth"]["sets"]["sharp"]["coverage"] for c in cf]
    put_group("exact_set_coverage_range", {"low": min(cov), "high": max(cov)}, ["covers the truth in $"])
    z = []
    for c in cf:
        ca = c["coverage_at_truth"]
        sh = ca["sets"]["sharp"]
        z.append(abs(sh["coverage"] - (1 - alpha)) / math.sqrt(sh["se"] ** 2 + ca["calibration_level_sd"] ** 2))
    put("largest_coverage_deviation_combined_se", max(z), "the largest deviation from $0.95$ is $")
    dkw = [c["coverage_at_truth"]["sets"]["dkw"]["coverage"] for c in cf]
    put_group("dkw_coverage_range", {"low": min(dkw), "high": max(dkw)}, ["the dkw band covers $"])

    # ---- volume (magnitudes of the base-10 log ratio, a covering range over the 312 samples at n >= 200)
    big = [-v for c in cf if c["config"]["n"] >= 200 for v in ratios(c, "sharp_over_dkw")["values"]]
    put_group("orders_of_magnitude_n200_plus", {"low": floor_to(min(big), 1), "high": ceil_to(max(big), 1),
                                                "low_extremum": min(big), "high_extremum": max(big)},
              ["realized samples, by $"])
    n50 = [v for c in cf if c["config"]["n"] == 50 for v in ratios(c, "sharp_over_dkw")["values"]]
    pos = [(v, c, i) for c in cf if c["config"]["n"] == 50
           for i, v in enumerate(ratios(c, "sharp_over_dkw")["values"]) if v > 0]
    assert len(pos) == 1 and len(n50) == 104, (len(pos), len(n50))
    v, c, i = pos[0]
    se = math.sqrt(c["sharp_log10_se_by_sample"][i] ** 2 + c["dkw_log10_se_by_sample"][i] ** 2)
    put("larger_sample_factor", 10**v, "by a factor of about $")
    put("larger_sample_log_ratio", v, "a log ratio of $")
    put("larger_sample_estimation_se", se, "estimation standard error of $")

    # ---- the digit classes pooled: the figure draws each class's median and range; the caption prints, at
    # each n, the median and the covering range over the 80 samples of the 10 classes together
    for n in NS:
        v = _samples(data, "digits", n)
        assert len(v) == 80, (n, len(v))
        put_group(f"digits_pooled_n{n}", {"median": float(np.median(v)), "low": floor_to(min(v), 2),
                                          "high": ceil_to(max(v), 2), "low_extremum": min(v),
                                          "high_extremum": max(v)}, [DIGITS_POOLED_AT[n]])

    # ---- the method-of-types ball
    rr = [c["radii"]["r_mt_over_r_p"] for c in cf]
    put_group("radius_ratio_range", {"low": min(rr), "high": max(rr)}, ["that radius is $"])
    rad = [-v for c in cf for v in ratios(c, "radius_effect_sharp_over_forward_mt")["values"]]
    put_group("radius_effect_orders_range", {"low": floor_to(min(rad), 1), "high": ceil_to(max(rad), 1),
                                             "low_extremum": min(rad), "high_extremum": max(rad)},
              ["r_{\\mathrm{mt}}$ is $10^{"])
    dirn = max(abs(v) for c in cf for v in ratios(c, "direction_effect_forward_mt_over_reverse_mt_kt")["values"])
    put_group("direction_effect_orders_bound", {"value": ceil_to(dirn, 2), "extremum": dirn},
              ["by at most a factor of $10^{"])
    fx = max(abs(v) for c in cf for v in ratios(c, "sharp_over_forward_fixed_rp")["values"])
    put_group("exact_radius_ball_orders_bound", {"value": ceil_to(fx, 2), "extremum": fx},
              ["within a factor of $10^{"])
