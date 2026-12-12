"""Register this paper's bounded-mean ledger with the benchmark suite.

Importing this module registers the two variants of ``_ledger_grid`` (the
universal portfolio and the flattened leader) with ``conf_fiber.bench``, as fixed-n
intervals and as confidence sequences, so that they run beside every other
registered confidence interval and sequence:

* ``ecs-ledger-up`` and ``ecs-ledger-flat``: the terminal wealth at ``n``,
  thresholded at ``1/alpha``. This is ``ledger_intervals(x, alpha, anytime=False)``.
* ``ecs-ledger-up-cs`` and ``ecs-ledger-flat-cs``: the running maximum of the
  wealth, thresholded at ``1/alpha`` after every observation. At ``t = n`` it is the
  set ``ledger_intervals(x, alpha, anytime=True)`` computes.

The ledger stays in this folder because it belongs to this paper; the package
does not depend on the folder. Name the module as a plugin, with this folder on
the path::

    python -m conf_fiber.bench run --plugin bench_members --methods ecs-ledger-up ...

or call ``conf_fiber.bench.run(..., plugins=["bench_members"])``.

Inversion. Each set is the hull of the candidate means whose statistic stays
below ``log(1/alpha)`` on a grid spanning ``[1e-4, 1 - 1e-4]``, as in
``ledger_intervals``. That function reports the outermost accepted grid points.
Here each end is moved out to its rejected neighbour, so rounding widens the set,
and a run that reaches the end of the grid is extended to the end of the
support. The intervals use the two-stage grid of ``ledger_intervals``: 129
coarse points, then 129 points over the coarse bracket widened by one coarse
step. The second spacing is that span over 128, about ``1e-3`` at n = 40 and
smaller as the set narrows. The sequences use one grid of ``SEQUENCE_GRID``
points at every t. An empty set is returned as NaN endpoints, as
``ledger_intervals`` returns it; the runner counts it as a miss.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from conf_fiber import bench

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _ledger_grid import ledger_grid  # noqa: E402

__all__ = ["SEQUENCE_GRID", "ledger_interval", "ledger_sequence"]

#: Candidate means per sequence: the grid spacing is ``(1 - 2e-4)/(SEQUENCE_GRID - 1)``, about 0.002.
SEQUENCE_GRID = 513

_FLOOR = 1e-4  # the grid of candidate means spans [_FLOOR, 1 - _FLOOR], as in ledger_intervals
_COARSE = 129
_FINE = 129
_SRC = 'Balsubramani (2026), "Exact confidence sets spend information budgets"'
_PRIOR_ART = "Cover (1991), Math. Finance 1:1-29; Ryu and Bhatt (2024), IEEE Trans. Inform. Theory 70:7143-7161"
_VARIANTS = {"up": 0, "flat": 1}


def _check(x: np.ndarray, alpha: float, variant: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        msg = "x must contain at least one observation."
        raise ValueError(msg)
    if np.any(x < 0.0) or np.any(x > 1.0):
        msg = "the ledger needs observations in [0, 1]; rescale by the support first."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    if variant not in _VARIANTS:
        msg = f"variant must be 'up' or 'flat'; got {variant!r}."
        raise ValueError(msg)
    return x


def _widened(accepted: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # rows of accepted (k, M) on one grid: the hull of each row, each end moved to its rejected neighbour
    m = grid.size
    first = accepted.argmax(axis=1)
    last = m - 1 - accepted[:, ::-1].argmax(axis=1)
    lower = np.where(first > 0, grid[np.maximum(first - 1, 0)], 0.0 if grid[0] <= _FLOOR else grid[0])
    upper = np.where(last < m - 1, grid[np.minimum(last + 1, m - 1)], 1.0 if grid[-1] >= 1.0 - _FLOOR else grid[-1])
    empty = ~accepted.any(axis=1)
    return np.where(empty, np.nan, lower), np.where(empty, np.nan, upper)


def ledger_interval(x: np.ndarray, alpha: float, variant: str) -> tuple[float, float]:
    """The fixed-n ledger interval for one sample, rounded outward.

    The two-stage grid of ``ledger_intervals(x, alpha, anytime=False)``, with each
    end of the accepted run moved to its rejected neighbour.

    Parameters
    ----------
    x : ndarray, shape (n,)
        Observations in ``[0, 1]``.
    alpha : float
        Level; the wealth threshold is ``1/alpha``.
    variant : {"up", "flat"}
        The universal portfolio or the flattened leader.

    Returns
    -------
    (float, float)
        ``(lower, upper)``; ``(nan, nan)`` when no candidate is accepted.
    """
    x = _check(x, alpha, variant)
    k = _VARIANTS[variant]
    threshold = math.log(1.0 / alpha)
    coarse = np.linspace(_FLOOR, 1.0 - _FLOOR, _COARSE)
    accepted = ledger_grid(x, coarse)[k][-1] < threshold
    if not accepted.any():
        return math.nan, math.nan
    idx = np.flatnonzero(accepted)
    step = coarse[1] - coarse[0]
    fine = np.linspace(max(_FLOOR, coarse[idx[0]] - step), min(1.0 - _FLOOR, coarse[idx[-1]] + step), _FINE)
    lower, upper = _widened((ledger_grid(x, fine)[k][-1] < threshold)[None, :], fine)
    return float(lower[0]), float(upper[0])


def ledger_sequence(x: np.ndarray, alpha: float, variant: str, *, grid: int = SEQUENCE_GRID):
    """The ledger confidence sequence for one path: the running maximum of the wealth at every t.

    Parameters
    ----------
    x : ndarray, shape (T,)
        Observations in ``[0, 1]``.
    alpha : float
        Level; the wealth threshold is ``1/alpha``.
    variant : {"up", "flat"}
        The universal portfolio or the flattened leader.
    grid : int
        Candidate means, spread evenly over ``[1e-4, 1 - 1e-4]``.

    Returns
    -------
    lower, upper : ndarray, shape (T,)
        Entry ``t - 1`` is the set after ``t`` observations, rounded outward; NaN
        where the set is empty.
    """
    x = _check(x, alpha, variant)
    ms = np.linspace(_FLOOR, 1.0 - _FLOOR, int(grid))
    running = np.maximum.accumulate(ledger_grid(x, ms)[_VARIANTS[variant]], axis=0)
    return _widened(running < math.log(1.0 / alpha), ms)


def ledger_sequence_refined(
    x: np.ndarray,
    alpha: float,
    checkpoints,
    *,
    variants=("up", "flat"),
    grid: int = SEQUENCE_GRID,
    refine: int = 32,
) -> dict:
    """The ledger confidence sequences for one path, each end refined inside its last grid step.

    One evaluation of the statistic on the grid of :func:`ledger_sequence` gives
    each variant's sets at every t, rounded outward as :func:`ledger_sequence`
    rounds them. At each checkpoint ``t`` each end of the hull of the accepted
    grid points is then located to ``delta/refine``, ``delta`` the grid spacing:
    the same statistic, the running maximum of the wealth through ``t``, is
    evaluated at the ``refine - 1`` evenly spaced candidate means strictly inside
    the grid step between the end's last accepted grid point and its rejected
    neighbour. :func:`ledger_sequence` itself is unchanged.

    Parameters
    ----------
    x : ndarray, shape (T,)
        Observations in ``[0, 1]``.
    alpha : float
        Level; the wealth threshold is ``1/alpha``.
    checkpoints : sequence of int
        The times ``t``, with ``1 <= t <= T``, at which the ends are refined.
    variants : sequence of {"up", "flat"}
        The universal portfolio, the flattened leader, or both, from one
        evaluation of the statistic.
    grid : int
        Candidate means of the first grid, spread evenly over ``[1e-4, 1 - 1e-4]``.
    refine : int
        Each end is located to ``delta/refine``.

    Returns
    -------
    dict
        One entry per variant, a dict with keys

        * ``"lower"``, ``"upper"``: arrays of shape (T,), equal to
          ``ledger_sequence(x, alpha, variant, grid=grid)``;
        * ``"ends"``: for each checkpoint, ``None`` when no candidate is
          accepted, else ``(lower_out, lower_in, upper_in, upper_out)``.
          ``lower_in`` and ``upper_in`` are the outermost accepted candidates
          of the refined steps; ``lower_out`` and ``upper_out`` are the rejected
          candidates one refined step beyond them, so ``upper_out - lower_out``
          exceeds ``upper_in - lower_in`` by ``2 delta/refine``. An end whose
          accepted run reaches the end of the grid is not refined: its inner end
          is that grid point and its outer end the one :func:`ledger_sequence`
          reports;
        * ``"outward"``: for each checkpoint, ``(below, above)``, the numbers of
          accepted candidates among 16 points ``delta/8`` apart beyond each
          rounded end (two grid steps). The hull leaves out an accepted mean
          beyond a rejected neighbour, and these counts show where one lies near
          an end.
    """
    vs = tuple(variants)
    for v in vs:
        x = _check(x, alpha, v)
    cks = sorted({int(t) for t in checkpoints})
    if not cks or cks[0] < 1 or cks[-1] > x.size:
        msg = f"checkpoints must lie in [1, {x.size}]; got {list(checkpoints)!r}."
        raise ValueError(msg)
    if int(refine) < 2:
        msg = f"refine must be at least 2; got {refine!r}."
        raise ValueError(msg)
    threshold = math.log(1.0 / alpha)
    ms = np.linspace(_FLOOR, 1.0 - _FLOOR, int(grid))
    delta = float(ms[1] - ms[0])
    stats = ledger_grid(x, ms)
    running = {v: np.maximum.accumulate(stats[_VARIANTS[v]], axis=0) for v in vs}
    out = {}
    for v in vs:
        lower, upper = _widened(running[v] < threshold, ms)
        out[v] = {"lower": lower, "upper": upper, "ends": {}, "outward": {}}
    inside = np.arange(1, int(refine)) / float(refine)
    beyond = delta * np.arange(1, 17) / 8.0
    for t in cks:
        runs = {}
        pts = []
        for v in vs:
            idx = np.flatnonzero(running[v][t - 1] < threshold)
            runs[v] = None if idx.size == 0 else (int(idx[0]), int(idx[-1]))
            if runs[v] is None:
                continue
            first, last = runs[v]
            if first > 0:
                a, b = ms[first - 1], ms[first]
                pts += [a + (b - a) * inside, a - beyond]
            if last < ms.size - 1:
                a, b = ms[last], ms[last + 1]
                pts += [a + (b - a) * inside, b + beyond]
        cand = np.unique(np.concatenate(pts)) if pts else np.empty(0)
        cand = cand[(cand > 1e-7) & (cand < 1.0 - 1e-7)]
        refined = ledger_grid(x[:t], cand) if cand.size else None
        for v in vs:
            if runs[v] is None:
                out[v]["ends"][t] = None
                out[v]["outward"][t] = (0, 0)
                continue
            first, last = runs[v]
            ok = refined[_VARIANTS[v]].max(axis=0) < threshold if cand.size else np.zeros(0, dtype=bool)
            if first > 0:
                a, b = ms[first - 1], ms[first]
                step = (cand > a) & (cand < b)
                acc = cand[step & ok]
                lower_in = float(acc.min()) if acc.size else float(b)
                lower_out = float(np.concatenate(([a], cand[step & (cand < lower_in)])).max())
                below = int(np.count_nonzero((cand < a) & (cand >= a - 2.0 * delta - 1e-12) & ok))
            else:
                lower_in, lower_out, below = float(ms[0]), float(out[v]["lower"][t - 1]), 0
            if last < ms.size - 1:
                a, b = ms[last], ms[last + 1]
                step = (cand > a) & (cand < b)
                acc = cand[step & ok]
                upper_in = float(acc.max()) if acc.size else float(a)
                upper_out = float(np.concatenate(([b], cand[step & (cand > upper_in)])).min())
                above = int(np.count_nonzero((cand > b) & (cand <= b + 2.0 * delta + 1e-12) & ok))
            else:
                upper_in, upper_out, above = float(ms[-1]), float(out[v]["upper"][t - 1]), 0
            out[v]["ends"][t] = (lower_out, lower_in, upper_in, upper_out)
            out[v]["outward"][t] = (below, above)
    return out


def _unit(x: np.ndarray, bounds: tuple[float, float]) -> tuple[np.ndarray, float, float]:
    a, b = (float(v) for v in bounds)
    span = b - a
    if not span > 0.0:
        msg = f"the support {bounds} must satisfy a < b."
        raise ValueError(msg)
    return np.clip((np.asarray(x, dtype=np.float64) - a) / span, 0.0, 1.0), a, span


def _interval_member(variant: str):
    def fn(x, alpha, ctx):
        u, a, span = _unit(x, ctx.bounds)
        lo, hi = ledger_interval(u, alpha, variant)
        return a + span * lo, a + span * hi

    fn.__name__ = f"ecs_ledger_{variant}"
    fn.__doc__ = f"The fixed-n ledger interval, variant {variant!r}; see :func:`ledger_interval`."
    return fn


def _sequence_member(variant: str):
    def fn(x, alpha, ctx):
        u, a, span = _unit(x, ctx.bounds)
        lo, hi = ledger_sequence(u, alpha, variant)
        return a + span * lo, a + span * hi

    fn.__name__ = f"ecs_ledger_{variant}_cs"
    fn.__doc__ = f"The ledger confidence sequence, variant {variant!r}; see :func:`ledger_sequence`."
    return fn


_WHAT = {
    "up": (
        "universal portfolio",
        "The bet b in [0, 1] pays b x/m + (1 - b)(1 - x)/(1 - m) per observation; the wealth is mixed over b "
        "against the Jeffreys prior, by 256 nodes uniform in arcsin(sqrt(b)), a discrete mixture of e-processes "
        "and so an e-process.",
    ),
    "flat": (
        "flattened leader",
        "The bet is the empirical Kelly-optimal bet on the t' observations before t (over the same 256 nodes), "
        "shrunk toward 1/2 with weight 1/(t' + 1/2) on 1/2, and 1/2 at the first step. It is predictable, so the "
        "wealth is an e-process.",
    ),
}
_GUARANTEE = (
    f"{_SRC}: the wealth is an e-process under every law on [0, 1] with mean m, Markov's inequality at the "
    "terminal wealth"
)

for _variant, (_name, _how) in _WHAT.items():
    bench.register(
        f"ecs-ledger-{_variant}",
        kind="interval",
        guarantee="conservative",
        assumes=("bounded",),
        needs=("bounds",),
        reference=f"{_SRC}; {_PRIOR_ART}",
        implementation=(
            "native: the paper's reproduction folder, reproduce/_ledger_grid.ledger_grid, inverted on the two-stage "
            "grid of ledger_intervals(anytime=False) with each end moved to its rejected neighbour"
        ),
        label=f"ledger, {_name}, terminal wealth",
        guarantee_ref=f"{_GUARANTEE}; fixed n",
        dependence="martingale",
        nested_in_alpha=False,
        translation_equivariant=True,
        scale_equivariant=True,
        cost_tier="T3",
        endpoint_tol=1.0 / 128.0,
        replace_existing=True,
        notes=(
            f"{_how} The set is {{m : log W_n(m) < log(1/alpha)}}, the hull of the accepted candidates. The second "
            "grid spans the coarse bracket widened by one coarse step, so its spacing is that span over 128: at "
            "most 1/128, about 1e-3 at n = 40. Each end sits on a rejected grid point, so the set contains the one "
            "ledger_intervals returns, by at most one fine step per side. The second grid depends on alpha, so "
            "sets at two levels need not nest. About n x 66,000 log evaluations per interval."
        ),
    )(_interval_member(_variant))
    bench.register(
        f"ecs-ledger-{_variant}-cs",
        kind="sequence",
        guarantee="time-uniform",
        assumes=("bounded",),
        needs=("bounds",),
        reference=f"{_SRC}; {_PRIOR_ART}",
        implementation=(
            "native: the paper's reproduction folder, reproduce/_ledger_grid.ledger_grid at its running maximum, "
            f"inverted on one grid of {SEQUENCE_GRID} candidate means with each end moved to its rejected neighbour"
        ),
        label=f"ledger, {_name}, running maximum",
        guarantee_ref=f"{_SRC}: Ville's inequality on the running maximum of the wealth, an e-process under every "
        "law on [0, 1] with mean m",
        dependence="martingale",
        all_levels=True,
        translation_equivariant=True,
        scale_equivariant=True,
        running_intersection=True,
        cost_tier="T3",
        endpoint_tol=(1.0 - 2.0 * _FLOOR) / (SEQUENCE_GRID - 1),
        replace_existing=True,
        notes=(
            f"{_how} The set after t observations is {{m : max_(s <= t) log W_s(m) < log(1/alpha)}}, a running "
            "intersection; one statistic serves every level. One grid of candidate means serves every t, so the "
            f"resolution is the grid spacing, about {1.0 / (SEQUENCE_GRID - 1):.4f}: rounding outward widens each "
            f"set by at most that much per side. About T x {SEQUENCE_GRID} x 256 log evaluations per path; a long "
            "horizon is expensive."
        ),
    )(_sequence_member(_variant))
