"""Small shared pieces of the multidimensional_sanov notebook: outward rounding for stated bounds.

Where a sentence states a bound ("at most", "within", "up to", "fewer than"), the recorded value is the
measured extremum rounded toward the bound at the printed precision; the extremum itself is recorded
beside it as `extremum`. A range that the text states over every value of a set (a covering range) is
recorded the same way: its low end rounded down and its high end rounded up.
"""

from __future__ import annotations

import math

PCT = 100.0  # a fraction printed as "x percent" or "x\%"


def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the bound a text states as 'exceeds' or 'at least'."""
    return math.floor(x * 10**d + 1e-9) / 10**d


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the bound a text states as 'within' or 'at most'."""
    return math.ceil(x * 10**d - 1e-9) / 10**d


def misses_share(e: dict) -> float:
    """The stored share of replicates that missed: misses over replicates."""
    return e["misses"] / e["R"]


def tex_int(k: int) -> str:
    """An integer as the paper prints it in math mode, with {,} as the thousands separator."""
    return f"{k:,}".replace(",", "{,}")
