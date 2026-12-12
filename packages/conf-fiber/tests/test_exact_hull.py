"""The exact member returns the hull of every mean accepted by its threshold.

The set of means accepted by the exact lattice threshold can carry an island,
and a scan over a grid of means misses an island narrower than its spacing.
These tests check the grid-free inversion against the threshold itself,
evaluated point by point through :func:`conf_fiber.lattice.exact_threshold_binary`.
They also check it against ends computed at 80 decimal digits from the same
rule, at levels where the rule cannot be decided in floating point, and against
exact coverage computed by summing over the count.
"""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest
from scipy.stats import binom

import conf_fiber as fb
from conf_fiber.interval import _kl_bernoulli
from conf_fiber.lattice import TIE_TOL, exact_threshold_binary, kt_regret_binary

ALPHA = 0.05


def _sample(n: int, s: int) -> np.ndarray:
    return np.concatenate([np.ones(s), np.zeros(n - s)])


def _exact(n: int, s: int, alpha: float = ALPHA):
    return fb.bounded_mean_interval(_sample(n, s), alpha, threshold="exact")


def _threshold_accepts(n: int, s: int, m: float, alpha: float = ALPHA) -> bool:
    # The pointwise predicate: the statistic against the exact lattice threshold at m.
    regret = kt_regret_binary(n)
    stat = float(n * _kl_bernoulli(np.array(s / n), np.array(m))) - float(regret[s])
    return bool(stat < exact_threshold_binary(n, m, alpha, regret) - TIE_TOL)


def _coverage(n: int, ms: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    lo = np.empty(n + 1)
    hi = np.empty(n + 1)
    for s in range(n + 1):
        iv = _exact(n, s, alpha)
        lo[s], hi[s] = iv.lower, iv.upper
    ms = np.atleast_1d(np.asarray(ms, dtype=np.float64))
    pmf = binom.pmf(np.arange(n + 1)[None, :], n, ms[:, None])
    inside = (lo[None, :] <= ms[:, None]) & (ms[:, None] <= hi[None, :])
    return (pmf * inside).sum(axis=1)


# ── the island the scan missed ───────────────────────────────────────────
def test_island_at_n50_s42_is_inside_the_interval():
    # The threshold accepts every mean in [0.935836, 0.937337]; the main run ends at 0.927088.
    n, s = 50, 42
    island = np.linspace(0.935836, 0.937337, 7)
    assert all(_threshold_accepts(n, s, float(m)) for m in island)
    assert not _threshold_accepts(n, s, 0.93)
    assert _threshold_accepts(n, s, 0.927)
    iv = _exact(n, s)
    assert all(m in iv for m in island)
    # the upper end is the island's upper boundary
    assert _threshold_accepts(n, s, iv.upper - 1e-9)
    assert not _threshold_accepts(n, s, iv.upper + 1e-9)
    assert iv.upper == pytest.approx(0.9373378, abs=1e-7)


def test_island_at_n55_s8_sets_the_lower_end():
    # At n = 55 the island [0.0568558, 0.0592746] holds none of the 257 means (k + 1/2) / 257, so a scan over
    # them, refined by bisection, returns 0.0651556 as the lower end of s = 8.
    iv = _exact(55, 8)
    assert iv.lower == pytest.approx(0.0568557535, abs=1e-9)
    assert _threshold_accepts(55, 8, iv.lower + 1e-9)
    assert not _threshold_accepts(55, 8, iv.lower - 1e-9)
    assert not _threshold_accepts(55, 8, 0.0620)  # the rejected stretch between island and main run


# ── the ends of the unit interval ────────────────────────────────────────
@pytest.mark.parametrize(("s", "side"), [(198, "upper"), (2, "lower")])
def test_n200_ends_are_tested_not_clamped(s, side):
    n = 200
    iv = _exact(n, s)
    if side == "upper":
        assert not _threshold_accepts(n, s, 0.9999)
        assert 0.9999 not in iv and iv.upper < 1.0
        end, inward = iv.upper, -1.0
    else:
        assert not _threshold_accepts(n, s, 1e-4)
        assert 1e-4 not in iv and iv.lower > 0.0
        end, inward = iv.lower, 1.0
    assert _threshold_accepts(n, s, end + inward * 1e-9)
    assert not _threshold_accepts(n, s, end - inward * 1e-9)


def test_n200_ends_mirror():
    a, b = _exact(200, 2), _exact(200, 198)
    assert a.lower == pytest.approx(1.0 - b.upper, abs=1e-12)
    assert a.upper == pytest.approx(1.0 - b.lower, abs=1e-12)


@pytest.mark.parametrize("n", [1, 2, 5, 50, 200])
def test_zero_and_one_are_decided_exactly(n):
    # m = 0 is accepted only by the sample with no one, m = 1 only by the sample with no zero.
    none_ = _exact(n, 0)
    all_ = _exact(n, n)
    assert none_.lower == 0.0 and none_.upper < 1.0
    assert all_.upper == 1.0 and all_.lower > 0.0
    assert none_.upper == pytest.approx(1.0 - all_.lower, abs=1e-12)
    for s in range(1, n):
        iv = _exact(n, s)
        assert 0.0 < iv.lower <= s / n <= iv.upper < 1.0


def test_all_zeros_upper_end_has_a_closed_form_at_n1():
    # n = 1, no one: the only count beyond the observed one is s = 1, so the set is {m : 1 - m > alpha}.
    iv = _exact(1, 0)
    assert iv.lower == 0.0
    assert 1.0 - ALPHA <= iv.upper <= 1.0 - ALPHA + 1e-9


# ── agreement with the threshold, point by point ─────────────────────────
@pytest.mark.parametrize(
    "n", [10, 25, pytest.param(50, marks=pytest.mark.slow), pytest.param(55, marks=pytest.mark.slow)]
)
def test_every_accepted_random_mean_lies_in_the_hull(n):
    rng = np.random.default_rng(20261110 + n)
    ms = rng.uniform(0.0, 1.0, 40)
    for s in range(n + 1):
        iv = _exact(n, s)
        for m in ms:
            if _threshold_accepts(n, s, float(m)):
                assert iv.lower <= m <= iv.upper, (n, s, float(m))


@pytest.mark.parametrize("n", [60, pytest.param(100, marks=pytest.mark.slow)])
def test_hull_ends_are_boundaries_of_the_accepted_set(n):
    # n = 60 carries islands (at s = 8 and s = 52), so some of these ends are island boundaries.
    for s in range(1, n):
        iv = _exact(n, s)
        assert _threshold_accepts(n, s, iv.lower + 1e-9) and not _threshold_accepts(n, s, iv.lower - 1e-9)
        assert _threshold_accepts(n, s, iv.upper - 1e-9) and not _threshold_accepts(n, s, iv.upper + 1e-9)


def test_grid_argument_is_ignored():
    x = _sample(55, 8)
    a = fb.bounded_mean_interval(x, ALPHA, threshold="exact")
    b = fb.bounded_mean_interval(x, ALPHA, threshold="exact", grid=3)
    assert a.as_tuple() == b.as_tuple()


# ── coverage, by summation over the count ────────────────────────────────
@pytest.mark.parametrize(("n", "m"), [(50, 0.937337), (50, 0.062700), (55, 0.05686)])
def test_exact_coverage_at_the_island_means(n, m):
    assert float(_coverage(n, np.array([m]))[0]) >= 1.0 - ALPHA - 1e-12


@pytest.mark.parametrize("n", [50, 55])
def test_exact_coverage_over_a_fine_set_of_means(n):
    ms = (np.arange(4000) + 0.5) / 4000
    assert float(_coverage(n, ms).min()) >= 1.0 - ALPHA - 1e-12


# ── expected widths at n = 50, as printed in the white paper's fixed-sample table ──
@pytest.mark.parametrize(("mu", "printed"), [(0.1, 0.1703), (0.3, 0.2559)])
def test_expected_width_at_n50_reproduces_the_printed_cells(mu, printed):
    n = 50
    widths = np.array([2.0 * _exact(n, s).half_width for s in range(n + 1)])
    expected = float(binom.pmf(np.arange(n + 1), n, mu) @ widths)
    assert round(expected, 4) == printed


# ── levels at which the probability only touches alpha, at m = 1/2 ──────
@pytest.mark.parametrize(("n", "s"), [(2, 0), (5, 1), (8, 0), (9, 2), (9, 3)])
def test_touching_level_reaches_the_hull(n, s):
    # At alpha = P(K <= s) + P(K >= n - s) under Bin(n, 1/2), the counts {k <= s} and {k >= n - s} carry
    # exactly alpha at m = 1/2 and more on either side, so the accepted set runs past m = 1/2 to the tie
    # breakpoint expit(TIE_TOL / (n - 2 s)). Floating point alone stops about 1e-8 short of m = 1/2.
    from math import comb

    from scipy.special import expit

    alpha = 2 * sum(comb(n, k) for k in range(s + 1)) / 2**n
    upper = float(expit(TIE_TOL / (n - 2 * s)))
    assert _exact(n, s, alpha).upper == pytest.approx(upper, abs=1e-12)
    assert _exact(n, n - s, alpha).lower == pytest.approx(1.0 - upper, abs=1e-12)


def test_touching_level_one_ulp_above_has_a_closed_form_at_n2():
    # alpha = 1/2 + 2**-53 at n = 2: the counts {0, 2} carry 1/2 + 2 (m - 1/2)**2, which exceeds alpha
    # exactly when |m - 1/2| > 2**-27. The sample with no one is accepted up to 1/2 - 2**-27, and the
    # sample with two ones from 1/2 + 2**-27.
    alpha = 0.5 + 2.0**-53
    edge = Decimal(1) / 2 - Decimal(2) ** -27
    hi = _exact(2, 0, alpha).upper
    lo = _exact(2, 2, alpha).lower
    assert Decimal(hi) >= edge and Decimal(hi) - edge < Decimal("1e-9")
    assert Decimal(lo) <= 1 - edge and (1 - edge) - Decimal(lo) < Decimal("1e-9")


# ── levels near a tie, with ends at 80 digits ──
# Each row is (n, s, alpha as hex, family, then a bracket of the infimum and one of the supremum
# of the accepted set). The brackets come from the rule evaluated in decimal arithmetic at 80
# digits and are printed to 24 decimals; each is under 1e-14 wide. "touch": alpha the first or
# second double above the probability at m = 1/2. "peak": alpha within units in the last place
# of the probability at a breakpoint; an island as narrow as 3e-17 hangs on those units.
# "onset": alpha at the onset level of an island.
_CELLS = [
    (2, 0, "0x1.0000000000001p-1", "touch", "0", "1.6e-24", "0.499999992549419403076171", "0.499999992549426508503529"),
    (2, 2, "0x1.0000000000002p-1", "touch", "0.500000010536709282860101", "0.500000010536716388287459", "0.999999999999999999999998", "1"),
    (30, 14, "0x1.b608c18000001p-1", "touch", "0.445338148032824676647578", "0.445338148032831782074936",
     "0.499999996421102821386739", "0.499999996421109926814096"),
    (30, 11, "0x1.9a99ac8000001p-3", "touch", "0.243673814498007699457839", "0.243673814498013106638484",
     "0.499999998987334492994705", "0.499999998987341598422062"),
    (60, 28, "0x1.65d40c72b0491p-1", "touch", "0.441622810146228086906096", "0.441622810146234389635876",
     "0.499999998902197262395930", "0.499999998902204367823287"),
    (60, 27, "0x1.09b4dd0764dfap-1", "touch", "0.408121676089834934720992", "0.408121676089841743838941",
     "0.499999998783181354156113", "0.499999998783188459583470"),
    (4, 2, "0x1.2954774ce39b7p-1", "peak", "0.226467211348640610599060", "0.226467211348647542697370",
     "0.773532788651352457302629", "0.773532788651359389400939"),
    (5, 3, "0x1.5629de6e96f76p-2", "peak", "0.314464930465348402321978", "0.314464930465355507749336",
     "0.820871215325728831270087", "0.820871215325734920400188"),
    (6, 3, "0x1.6759e7e819c6cp-2", "peak", "0.217948818016137661834653", "0.217948818016143309920472",
     "0.782051181983856690079527", "0.782051181983862338165346"),
    (28, 14, "0x1.257458e8a76cep-5", "peak", "0.289712104516093671180518", "0.289712104516103124170369",
     "0.710287895483896875829630", "0.710287895483906328819481"),
    (30, 3, "0x1.7055f27e0b19ap-19", "peak", "0.000882856453323199730220", "0.000882856453330305157578",
     "0.523960586085207819712804", "0.523960586085213973652116"),
    (60, 6, "0x1.ec5d2582ee6ffp-4", "onset", "0.048224370719246678618219", "0.048224370719253784045577",
     "0.178201872986076328109296", "0.178201872986081732788888"),
    (60, 6, "0x1.b05fd478274a8p-5", "onset", "0.039383214080211842062411", "0.039383214080221176070627",
     "0.200880498017410281763113", "0.200880498017418447213758"),
]


@pytest.mark.parametrize("row", _CELLS, ids=[f"{r[3]}-n{r[0]}-s{r[1]}-{r[2]}" for r in _CELLS])
def test_ends_agree_with_the_rule_at_80_digits(row):
    n, s, alpha_hex, _family, inf_out, inf_in, sup_in, sup_out = row
    iv = _exact(n, s, float.fromhex(alpha_hex))
    lo, hi = Decimal(iv.lower), Decimal(iv.upper)
    tol = Decimal("1e-9")
    # within 1e-9 of the infimum and supremum, and rounded outward
    assert Decimal(inf_out) - tol <= lo <= Decimal(inf_in)
    assert Decimal(sup_in) <= hi <= Decimal(sup_out) + tol


# ── tier 1 near the center of a large n, and the bound on n ──
_CENTER = [(None, 0.0), (None, 0.25), (-0.1, 0.0), (-0.25, 0.1), (-0.1, 0.25)]


@pytest.mark.parametrize("m", [0.5, 0.3])
def test_tier1_tails_are_within_their_allowance_near_the_center(m):
    # Tier 1 is trusted to within _SCREEN of the probability (before _SAFETY). At n = 10^7 and z = 0, Cephes' bdtrc
    # (scipy.special) errs by 2.7e-3 of the probability at m = 1/2 and 3.9e-3 at m = 0.3; tier 2 bounds its own error.
    from conf_fiber.interval import _SCREEN, _tails_logsum, _tails_scipy

    n = 10**7
    mu, sd = n * m, (n * m * (1.0 - m)) ** 0.5
    for z_lo, z_up in _CENTER:
        s = round(mu + z_up * sd)
        lo = -1 if z_lo is None else round(mu + z_lo * sd)
        value = float(_tails_scipy(n, lo, s, m))
        mass, rel = _tails_logsum(n, lo, s, m)
        assert abs(value - mass) <= _SCREEN * value + rel * mass + (n + 2) * 1e-300, (lo, s, value, mass)


@pytest.mark.slow
def test_lower_end_at_n1e7_alpha_095_is_below_an_accepted_breakpoint():
    # n = 10^7, s = n / 2, alpha = 0.95: the lowest accepted mean is the breakpoint 0.49999004999874240519346
    # (probability 0.9500746 there). Cephes' tails gave a lower end of 0.49999009999870575, 5.0e-8 above that
    # breakpoint.
    from conf_fiber.interval import _hull_lower

    lo = Decimal(_hull_lower(10**7, 5 * 10**6, 0.95))
    inf_out, inf_in = Decimal("0.49999004999874240519"), Decimal("0.49999004999874240520")
    # within 1e-9 of the infimum, and rounded outward
    assert inf_out - Decimal("1e-9") <= lo <= inf_in


def test_exact_threshold_refuses_n_above_its_bound():
    # The exact path reads only x.size before it refuses, so a broadcast view of 10^8 + 1 zeros costs no memory;
    # bounded_mean_interval would copy it first.
    from conf_fiber.interval import _MAX_N, _bounded_mean_exact

    x = np.broadcast_to(np.float64(0.0), (_MAX_N + 1,))
    with pytest.raises(ValueError, match="at most"):
        _bounded_mean_exact(x, ALPHA)
