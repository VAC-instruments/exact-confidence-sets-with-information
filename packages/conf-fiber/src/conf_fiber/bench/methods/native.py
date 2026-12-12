"""The package's own confidence sets, registered with the guarantees their source states.

Balsubramani (2026), "Exact confidence sets spend information budgets", reads a
confidence set as a sublevel set of an e-process and treats the threshold as a
choice between two guarantees. Markov's ``1/alpha``, applied to an e-process
fixed in advance, is valid at every level and every sample size. A threshold
calibrated to the null law is valid at one level and one sample size, with
coverage exactly ``1 - alpha`` on a continuous null law and at least ``1 - alpha``
on a lattice. This module
registers the members the package implements. Each wraps a public function and
declares the guarantee stated for that function in the paper.

Registered methods (``ecs`` abbreviates the paper's title, so no name carries the
package name):

* ``ecs-once``: :func:`confidence_interval` with ``look="once"``, the package's
  own choice at a fixed n. It returns the exact lattice threshold on binary data
  and the extremal two-point bet, randomized, otherwise.
* ``ecs-monitored``: :func:`confidence_interval` with ``look="monitored"``, read
  after every observation. This is the Krichevsky-Trofimov kl-ball at the granted
  budget, a sequence.
* ``ecs-exact-lattice``: :func:`bounded_mean_interval` with ``threshold="exact"``,
  binary data.
* ``ecs-markov-mixture``: :func:`bounded_mean_interval` with
  ``threshold="markov"``, read at a fixed n.
* ``ecs-extremal-2pt``: :func:`extremal_two_point_interval` with
  ``randomized=True``.
* ``ecs-gaussian-calibrated`` and ``ecs-gaussian-markov``: :func:`interval` at the
  true sigma, at the calibrated and at the Markov threshold.
* ``ecs-markov-proxy``: :func:`interval` with ``threshold="markov"`` at a
  sub-Gaussian proxy.
* ``ecs-conjugate-mixture-cs``: the Gaussian-conjugate mixture sequence, whose
  overhead is :func:`sequential_surcharge`.

:func:`interval` at the Markov threshold re-tunes its tilt at each n and each
level, so it is valid at a fixed n and level only; it is registered with
``all_levels=False`` and ``stopping_times=False``. :func:`bounded_mean_interval`
at the Markov threshold charges the regret realized by the Krichevsky-Trofimov
mixture at the observed count. Its set is then the mixture's Ville set on binary
data and contains that set on ``[0, 1]`` data, so the sequence is registered as
valid at every time and every level. Exact recursion over Bernoulli paths checks
its time-uniform coverage (see the tests).

Each set is computed on ``[0, 1]`` after rescaling the support ``[a, b]`` that
``Context.bounds`` supplies, and mapped back. Members that read only the count of
ones on binary data call the public function once per distinct count. Two members
are too slow at one call per replicate, so they run every replicate in lockstep:
the kl-ball of the monitored member, inverted for every (replicate, t) by the
package's bisection, and the extremal bet, whose wealth and inversion are
evaluated as :mod:`betting` evaluates them, one array operation per scalar one.
The tests check both against the public functions.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy.special import bdtrc, bdtrik, gammaln, xlog1py, xlogy

from ...betting import _EPS, _TINY, predictable_variance
from ...interval import _kl_bernoulli, bounded_mean_interval, interval, sequential_surcharge
from ...select import confidence_interval
from ...threshold import budget_nats, z_star
from ..registry import Context, register

__all__ = [
    "conjugate_mixture_radius",
    "extremal_two_point_batch",
    "markov_kl_ball",
]

_PKG = __name__.split(".")[0]
_SRC = 'Balsubramani (2026), "Exact confidence sets spend information budgets"'
_RB = "Ryu and Bhatt (2024), IEEE Trans. Inform. Theory 70:7143-7161"
_RM = "Ramdas and Manole (2026), Statist. Sci. 41:121-142"
_KT = "Krichevsky and Trofimov (1981), IEEE Trans. Inform. Theory 27:199-207"
_RTOL = 1.0 - 1e-9  # a wealth within this factor of its threshold counts as reaching it, as in the package
_BLOCK = 2_000_000  # a batch of paths is processed in row blocks of about this many entries


# ── shared pieces ───────────────────────────────────────────────────────────
def _to_unit(x: np.ndarray, bounds: tuple[float, float]) -> tuple[np.ndarray, float, float]:
    a, b = (float(v) for v in bounds)
    span = b - a
    if not span > 0.0:
        msg = f"the support {bounds} must satisfy a < b."
        raise ValueError(msg)
    u = (np.atleast_2d(np.asarray(x, dtype=np.float64)) - a) / span
    if not np.all(np.isfinite(u)):
        msg = "x contains non-finite values; the package's members refuse them, and so do these wrappers."
        raise ValueError(msg)
    return np.clip(u, 0.0, 1.0), a, span


def _binary_rows(x: np.ndarray) -> np.ndarray:
    return np.all((x == 0.0) | (x == 1.0), axis=1)


def _by_count(x: np.ndarray, rows: np.ndarray, call: Callable[[np.ndarray], tuple[float, float]], lo, hi) -> None:
    # On a binary row the member reads only the count of ones, so one call serves every row with that count.
    counts = np.rint(x[rows].sum(axis=1)).astype(np.int64)
    for c in np.unique(counts):
        members = rows[counts == c]
        lo[members], hi[members] = call(x[members[0]])


def _rng(ctx: Context) -> np.random.Generator:
    return ctx.rng if ctx.rng is not None else np.random.default_rng(0)


# ── the kl-ball at the Markov threshold ─────────────────────────────────────
def _bisect(f: Callable[[np.ndarray], np.ndarray], lo: np.ndarray, hi: np.ndarray, *, decreasing: bool,
            iters: int = 200) -> np.ndarray:
    # interval._bisect_monotone elementwise: the end of the bracket when f <= 0 on both ends, else 200 halvings.
    # A pass that moves no bracket is a fixed point, so stopping there returns what 200 passes return.
    flat = (f(lo) <= 0.0) & (f(hi) <= 0.0)
    edge = lo.copy() if decreasing else hi.copy()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        move_lo = (f(mid) > 0.0) == decreasing
        new_lo = np.where(move_lo, mid, lo)
        new_hi = np.where(move_lo, hi, mid)
        if np.array_equal(new_lo, lo) and np.array_equal(new_hi, hi):
            break
        lo, hi = new_lo, new_hi
    return np.where(flat, edge, 0.5 * (lo + hi))


def _realized_regret(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    # interval._kt_regret elementwise, in its order of operations: log P_ML - log P_KT at the count s
    log_ml = xlogy(s, s) + xlogy(t - s, t - s) - xlogy(t, t)
    log_kt = gammaln(s + 0.5) + gammaln(t - s + 0.5) - gammaln(t + 1.0) - math.log(math.pi)
    return log_ml - log_kt


def markov_kl_ball(mu, t, alpha: float, *, regret=None, count=None) -> tuple[np.ndarray, np.ndarray]:
    """The kl-ball of :func:`bounded_mean_interval` at the Markov threshold, elementwise.

    ``{m : t kl(mu, m) < log(1/alpha) + R}``. Unless ``regret`` is given, ``R`` is
    the package's charge: the regret ``log P_ML - log P_KT`` realized by the
    Krichevsky-Trofimov mixture at the count ``s``, computed in the package's
    order of operations. Each endpoint is found by the package's bisection: 200
    halvings on ``[0, mu]`` and on ``[mu, 1]``, or the end of the bracket when
    the budget admits the whole side.

    Parameters
    ----------
    mu : array_like
        Empirical means in ``[0, 1]``.
    t : array_like of int
        Sample sizes, broadcast against ``mu``.
    alpha : float
        Level.
    regret : array_like, optional
        A charge ``R`` in nats in place of the package's, broadcast against ``mu``.
    count : array_like, optional
        The sums ``s`` of the observations, broadcast against ``mu``; ``mu * t``
        by default. The package charges the regret at ``sum(x)``, so the sums
        reproduce its floats where ``mu * t`` can differ in the last bits. Has no
        effect alongside ``regret``.

    Returns
    -------
    lower, upper : ndarray
        The endpoints, broadcast over ``mu`` and ``t``.

    Examples
    --------
    One observation equal to one: the realized regret is ``log 2``, so the set
    is ``(alpha / 2, 1]``.

    >>> lo, hi = markov_kl_ball(np.array([1.0]), np.array([1]), 0.05)
    >>> round(float(lo[0]), 12), float(hi[0])
    (0.025, 1.0)
    """
    t = np.asarray(t)
    mu = np.asarray(mu, dtype=np.float64)
    mu, t = np.broadcast_arrays(mu, t)
    tf = t.astype(np.float64)
    if regret is None:
        s = mu * tf if count is None else np.broadcast_to(np.asarray(count, dtype=np.float64), mu.shape)
        regret = _realized_regret(tf, s)
    budget = budget_nats(alpha) + np.broadcast_to(np.asarray(regret, dtype=np.float64), mu.shape)

    def excess(m):
        return tf * _kl_bernoulli(mu, m) - budget

    lower = _bisect(excess, np.zeros(mu.shape), mu.copy(), decreasing=True)
    upper = _bisect(excess, mu.copy(), np.ones(mu.shape), decreasing=False)
    return lower, upper


# ── the extremal two-point bet, every replicate in lockstep ─────────────────
def _atoms(mm: np.ndarray, v: np.ndarray):
    # betting.two_point_atoms, elementwise
    v = np.clip(v, 1e-12, mm * (1.0 - mm) - 1e-12)
    h = np.sqrt(v)
    a, b = mm - h, mm + h
    low = a < 0.0
    a = np.where(low, 0.0, a)
    b = np.where(low, mm + v / mm, b)
    high = b > 1.0
    b = np.where(high, 1.0, b)
    a = np.where(high, mm - v / (1.0 - mm), a)
    a = np.clip(a, 0.0, mm)
    b = np.clip(b, mm, 1.0)
    return a, b, (mm - a) / np.maximum(b - a, _TINY)


def _sf(k: np.ndarray, n: int, w: np.ndarray) -> np.ndarray:
    # betting._sf: P(X > k) for X ~ Bin(n, w), defined at k < 0 and k >= n
    val = bdtrc(np.clip(k, 0.0, max(n - 1, 0)), n, w)
    return np.where(k < 0.0, 1.0, np.where(k >= n, 0.0, val))


def _pmf(k: np.ndarray, n: int, w: np.ndarray) -> np.ndarray:
    # betting._pmf: P(X = k), zero outside the support, in the same order of operations
    inside = (k >= 0.0) & (k <= n)
    kk = np.where(inside, k, 0.0)
    log_p = gammaln(n + 1.0) - gammaln(kk + 1.0) - gammaln(n - kk + 1.0) + xlogy(kk, w) + xlog1py(n - kk, -w)
    return np.where(inside, np.exp(log_p), 0.0)


def _lattice_inverse(p: np.ndarray, n_left: int, w: np.ndarray):
    # betting._randomized_lattice_inverse: P(S > j) + gamma P(S = j) = p for S ~ Bin(n_left, w)
    j = np.clip(np.ceil(bdtrik(1.0 - p, n_left, w)), 0, n_left)
    if np.isnan(j).any():
        msg = "the binomial quantile of the extremal bet is undefined (bdtrik returned NaN)."
        raise ValueError(msg)
    pk = _pmf(j, n_left, w)
    above = _sf(j, n_left, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        gam = np.where(pk > 0.0, np.clip((p - above) / pk, 0.0, 1.0), 0.0)
    return j, gam


def _extremal_wealth(y: np.ndarray, v: np.ndarray, mm: np.ndarray, alpha: float) -> np.ndarray:
    # betting._extremal_wealth for each row: y the (reflected) observations, mm the (reflected) candidate
    reps, n = y.shape
    side_alpha = alpha / 2.0
    cap = 1.0 / side_alpha
    wealth = np.ones(reps)
    live = np.ones(reps, dtype=bool)
    for t in range(n):
        n_left = n - t
        p = np.clip(side_alpha * wealth, _TINY, 1.0)
        live &= (p > 0.0) & (p < 1.0)  # a row whose p reaches 1 stops betting, as the scalar loop breaks
        if not live.any():
            break
        p = np.where(live, p, 0.5)
        a, b, w = _atoms(mm, v[:, t])
        j, gam = _lattice_inverse(p, n_left, w)
        if n_left > 1:
            up = _sf(j - 1.0, n_left - 1, w) + gam * _pmf(j - 1.0, n_left - 1, w)
            dn = _sf(j, n_left - 1, w) + gam * _pmf(j, n_left - 1, w)
        else:
            up = (j - 1.0 < 0.0) + gam * (j - 1.0 == 0.0)
            dn = (j < 0.0) + gam * (j == 0.0)
        frac = np.clip((up - dn) / (p * np.maximum(b - a, _TINY)), 0.0, 1.0 / mm)
        wealth = np.where(live, np.maximum(wealth * (1.0 + frac * (y[:, t] - mm)), 0.0), wealth)
    return np.minimum(wealth, cap * 1e6)


def _smallest_accepted(reject: Callable[[np.ndarray, np.ndarray], np.ndarray], reps: int,
                       tol: float = 1e-9, iters: int = 48) -> np.ndarray:
    # betting._smallest_accepted for every row; reject(m, rows) evaluates the rows named
    lo = np.full(reps, _EPS)
    hi = np.full(reps, 1.0 - _EPS)
    out = np.empty(reps)
    rows = np.arange(reps)
    r = reject(lo, rows)
    out[~r] = _EPS
    rows = rows[r]
    if rows.size:
        r = reject(hi[rows], rows)
        out[rows[r]] = 1.0 - _EPS
        rows = rows[~r]
    for _ in range(iters):
        if rows.size == 0:
            break
        mid = 0.5 * (lo[rows] + hi[rows])
        r = reject(mid, rows)
        lo[rows] = np.where(r, mid, lo[rows])
        hi[rows] = np.where(r, hi[rows], mid)
        done = hi[rows] - lo[rows] < tol
        out[rows[done]] = hi[rows[done]]
        rows = rows[~done]
    out[rows] = hi[rows]
    return out


def extremal_two_point_batch(
    x: np.ndarray, alpha: float, *, randomized: bool = True, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`extremal_two_point_interval` for every row of ``x``, in lockstep.

    The wealth, the two-point atoms, the binomial boundary and the bisection are
    the package's, applied to one array element per replicate where the package
    applies them to one float. A row's result equals the public function's on that
    row, called with a generator that has made the same earlier draws: the draws
    are taken in row order, two per row (upper-tail test, then lower-tail test).

    Parameters
    ----------
    x : ndarray, shape (reps, n)
        Samples in ``[0, 1]``.
    alpha : float
        Level; each side spends ``alpha / 2``.
    randomized : bool
        The uniformly randomized Markov calibration (thresholds ``2 U / alpha``)
        when true, the deterministic one (``2 / alpha``) when false.
    rng : numpy.random.Generator, optional
        Source of the uniforms; default ``numpy.random.default_rng()``, as in the
        package.

    Returns
    -------
    lower, upper : ndarray, shape (reps,)
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if x.shape[1] == 0:
        msg = "x must contain at least one observation."
        raise ValueError(msg)
    if np.any(x < 0.0) or np.any(x > 1.0):
        msg = "the extremal two-point bet needs observations in [0, 1]; got a value outside."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    reps = x.shape[0]
    v = np.vstack([predictable_variance(row) for row in x])
    if randomized:
        u = (np.random.default_rng() if rng is None else rng).random((reps, 2))
    else:
        u = np.ones((reps, 2))
    thr_plus = 2.0 * u[:, 0] / alpha
    thr_minus = 2.0 * u[:, 1] / alpha
    mirrored = 1.0 - x

    def reject_up(m, rows):
        mm = np.clip(m, _EPS, 1.0 - _EPS)
        return _extremal_wealth(x[rows], v[rows], mm, alpha) >= thr_plus[rows] * _RTOL

    def reject_down(z, rows):
        mm = 1.0 - np.clip(1.0 - z, _EPS, 1.0 - _EPS)
        return _extremal_wealth(mirrored[rows], v[rows], mm, alpha) >= thr_minus[rows] * _RTOL

    lower = _smallest_accepted(reject_up, reps)
    upper = 1.0 - _smallest_accepted(reject_down, reps)
    return lower, np.maximum(upper, lower)


# ── the Gaussian-conjugate mixture ──────────────────────────────────────────
def conjugate_mixture_radius(t, s: float, alpha: float) -> np.ndarray:
    """Half-width of the Gaussian-conjugate mixture sequence at intrinsic time ``V_t = s**2 t``.

    ``sqrt(2 (V_t + V_0) (log(1/alpha) + r_t)) / t``, with prior precision
    ``V_0 = s**2`` and overhead ``r_t = sequential_surcharge(V_t, V_0) =
    0.5 log(1 + V_t/V_0)``: Theorem "Exact one-dimensional confidence interval",
    part 3, of the source, with the Gaussian variance replaced by the proxy.

    Parameters
    ----------
    t : array_like of int
        Numbers of observations, each at least one.
    s : float
        Known sub-Gaussian proxy.
    alpha : float
        Level, for both sides together.

    Returns
    -------
    ndarray
        The half-widths, in the shape of ``t``.

    Examples
    --------
    >>> r = conjugate_mixture_radius([1, 100], 1.0, 0.05)
    >>> [round(float(v), 6) for v in r]
    [3.656395, 0.327302]
    """
    t = np.asarray(t)
    v0 = s * s
    out = [math.sqrt(2.0 * (v0 * int(k) + v0) * (budget_nats(alpha) + sequential_surcharge(v0 * int(k), v0)))
           / int(k) for k in t.ravel()]
    return np.asarray(out, dtype=np.float64).reshape(t.shape)


# ── registrations ───────────────────────────────────────────────────────────
_CALIBRATED = 'Proposition "The calibrated-threshold fiber"'
_MARKOV_1D = 'Theorem "Exact one-dimensional confidence interval" (2) and Proposition "Width comparison" (2)'
_GUIDE = 'the member guide of Section "The budget with the null law withheld"'

_MONITORED_NOTES = (
    "The set after t observations is {m : t kl(mean_t, m) < log(1/alpha) + rho_t(s)} on the rescaled data, with "
    "s the sum of the first t observations and rho_t(s) = log P_ML - log P_KT the regret realized by the "
    "Krichevsky-Trofimov mixture of Ryu and Bhatt's two-horse wealth. The set is that mixture's Ville set on "
    "binary data and contains that set on [0, 1] data. The statistic exp(t kl(mean_t, m) - rho_t(s)) is at most "
    "the mixture's wealth, with equality on binary data, so the sets at all levels are sublevel sets of one "
    "e-process and all_levels is True. Measured by exact recursion over Bernoulli paths, the sequence's "
    "time-uniform miscoverage stays at most 0.043 by t = 1000 at alpha = 0.05; the tests check the level by "
    "t = 200. The realized regret exceeds 0.5 log t at every count (its minimum is about 0.5 log(pi t / 2)). "
    "Charged 0.5 log t instead, the same kl-ball is not certified by Ville's inequality, and its miscoverage "
    "exceeds alpha: at alpha = 0.05 and p = 0.049 it is 0.0513 by t = 3, 0.064 by t = 200 and 0.068 by "
    "t = 1000. By t = 200 it exceeds alpha on 39 percent of a 200-point grid of p, and at alpha = 0.1 it "
    "reaches 0.137. No running intersection is taken. Each kl-ball is inverted for every (replicate, t) at "
    "once by the package's bisection (200 halvings, stopped at a fixed point); the tests check it against the "
    "public function."
)

_EXTREMAL_NOTES = (
    "The bet matches the candidate mean and the predictable variance to a two-point law, the extreme point of "
    "the moment class, and bets the exact finite difference of the most powerful terminal test's conditional "
    "rejection probability. Each side rejects when its wealth reaches (2 U / alpha)(1 - 1e-9), with its own "
    "uniform U from ctx.rng (columns: upper-tail test, then lower-tail test), as the package draws them. "
    "Endpoints are bisected to 1e-9 and reported on the accepted side, as the package reports them. The bet "
    "itself depends on alpha, so sets at two levels need not nest. Computed for every replicate in lockstep: "
    "a row equals the public function's output on that row with a generator that has made the same draws."
)


@register(
    "ecs-once",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_SRC}, {_GUIDE}; constructions of {_RB}",
    implementation=(
        f"native: {_PKG}.confidence_interval(x, alpha, look='once', rng=ctx.rng) on the rescaled data; binary "
        "rows once per count, other rows through the lockstep extremal bet"
    ),
    label="package choice, read once",
    vectorized=True,
    randomized=True,
    guarantee_ref=(
        f"{_SRC}: on binary data {_CALIBRATED} (1)-(2), the threshold enumerated on the binomial lattice at this "
        "n and alpha; otherwise the extremal bet, valid by construction under the uniformly randomized Markov "
        f"inequality ({_RM})"
    ),
    dependence="iid",
    nested_in_alpha=False,
    translation_equivariant=True,
    scale_equivariant=True,
    cost_tier="T3",
    endpoint_tol=1e-9,
    notes=(
        "The router the package offers someone with an array and a level. On a row of zeros and ones it returns "
        "ecs-exact-lattice, and it equals that registration there; on any other row it returns the randomized "
        "extremal two-point bet (ecs-extremal-2pt). A row's uniforms are drawn only if the row is not binary, "
        "as the package draws them. The exact route assumes independent observations; the bet holds under a "
        "constant conditional mean."
    ),
)
def ecs_once(x, alpha, ctx):
    """The package's choice at a fixed n; see :func:`confidence_interval`."""
    u, a, span = _to_unit(x, ctx.bounds)
    lo = np.empty(u.shape[0])
    hi = np.empty(u.shape[0])
    rows = np.arange(u.shape[0])
    binary = _binary_rows(u)
    if binary.any():
        _by_count(u, rows[binary], lambda r: confidence_interval(r, alpha, look="once").as_tuple(), lo, hi)
    if not binary.all():
        other = rows[~binary]
        lo[other], hi[other] = extremal_two_point_batch(u[other], alpha, randomized=True, rng=_rng(ctx))
    return a + span * lo, a + span * hi


@register(
    "ecs-monitored",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_SRC}; the two-horse construction of {_RB}; the mixture of {_KT}",
    implementation=(
        f"native: {_PKG}.confidence_interval(x[:t], alpha, look='monitored') for every t, on the rescaled data; "
        f"the kl-ball of {_PKG}.bounded_mean_interval(threshold='markov') inverted for every (replicate, t) at once"
    ),
    label="package choice, monitored (KT kl-ball, realized regret)",
    vectorized=True,
    guarantee_ref=(
        f"{_RB}, Theorem 9 (a): Ville's inequality for the Krichevsky-Trofimov mixture wealth, which is "
        "exp(t kl(mean_t, m) - rho_t(s)) on binary data with a constant conditional mean. In their Section IV "
        "each two-horse factor is bounded below by Jensen's inequality, so the set at the real count s is valid "
        f"on [0, 1] data. On binary data the same set is the anytime set of {_SRC} at K = 2 "
        '(Section "The budget in d dimensions", the paragraph "The simplex"), valid at every stopping time'
    ),
    dependence="iid",
    all_levels=True,
    translation_equivariant=True,
    scale_equivariant=True,
    cost_tier="T1a",
    endpoint_tol=1e-12,
    notes=_MONITORED_NOTES,
)
def ecs_monitored(x, alpha, ctx):
    """The monitored member read after every observation; see :func:`markov_kl_ball`."""
    u, a, span = _to_unit(x, ctx.bounds)
    t = np.arange(1, u.shape[1] + 1)
    rows = max(1, _BLOCK // max(1, u.shape[1]))
    lo = np.empty(u.shape)
    hi = np.empty(u.shape)
    for i in range(0, u.shape[0], rows):
        s = np.cumsum(u[i : i + rows], axis=1)
        lo[i : i + rows], hi[i : i + rows] = markov_kl_ball(s / t, t[None, :], alpha, count=s)
    return a + span * lo, a + span * hi


@register(
    "ecs-exact-lattice",
    kind="interval",
    guarantee="conservative",
    assumes=("binary",),
    reference=f"{_SRC}; the two-horse construction of {_RB}",
    implementation=f"native: {_PKG}.bounded_mean_interval(x, alpha, threshold='exact'), once per count",
    label="exact lattice threshold",
    vectorized=True,
    guarantee_ref=(
        f"{_SRC}, {_CALIBRATED} (1)-(2): the null law of the Krichevsky-Trofimov statistic is the binomial "
        "pushforward, enumerated at each candidate mean; valid at this n and this alpha only"
    ),
    dependence="iid",
    translation_equivariant=False,
    depends_on_count=True,
    cost_tier="T1a",
    endpoint_tol=1e-9,
    notes=(
        "The smallest attained log-wealth whose upper tail under Bin(n, m) is at most alpha, with tied lattice "
        "values grouped. The threshold moves with m, so the accepted set can carry an island; the interval is "
        "the hull of the whole set, found without a grid. The counts at least as extreme as the observed one "
        "change only at closed-form breakpoints of logit(m), and between two breakpoints each boundary is the "
        "one crossing of a monotone function. A comparison with alpha too close for floating point is decided "
        "in exact rational arithmetic, and each end lies within 1e-9 of the set's infimum or supremum, rounded "
        "outward, as the package returns them. Only the count of ones enters, so each distinct count is "
        "computed once. The tests compute its coverage exactly by summing over counts."
    ),
)
def ecs_exact_lattice(x, alpha, ctx):
    """The exact lattice threshold; see :func:`bounded_mean_interval`."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if not _binary_rows(x).all():
        msg = "ecs-exact-lattice needs observations in {0, 1}; the exact threshold enumerates the binomial lattice."
        raise ValueError(msg)
    lo = np.empty(x.shape[0])
    hi = np.empty(x.shape[0])
    _by_count(x, np.arange(x.shape[0]),
              lambda r: bounded_mean_interval(r, alpha, threshold="exact").as_tuple(), lo, hi)
    return lo, hi


@register(
    "ecs-markov-mixture",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_SRC}; the two-horse construction of {_RB}; the mixture of {_KT}",
    implementation=(
        f"native: {_PKG}.bounded_mean_interval(x, alpha, threshold='markov') on the rescaled data; binary rows "
        "once per count"
    ),
    label="KT kl-ball, Markov threshold (realized regret)",
    vectorized=True,
    guarantee_ref=(
        f"{_RB}, Theorem 9 (a) and Section IV, as for ecs-monitored: the set is the monitored member at t = n, so "
        "its coverage holds by Ville's inequality at every n, at every level and at a stopping time"
    ),
    dependence="iid",
    all_levels=True,
    stopping_times=True,
    translation_equivariant=True,
    scale_equivariant=True,
    cost_tier="T1a",
    endpoint_tol=1e-12,
    notes=(
        "The set {m : n kl(mean, m) < log(1/alpha) + rho_n(s)}, read once at the planned n, with s the sum of the "
        "rescaled observations and rho_n(s) = log P_ML - log P_KT the regret realized by the Krichevsky-Trofimov "
        "mixture: the monitored member at t = n. The sets at all levels are sublevel sets of one e-process, so "
        "all_levels is True, and the set read at a stopping time keeps the level. Exact summation over counts on "
        "Bernoulli laws, in the tests, finds no fixed-n miscoverage above alpha at n = 1, 2, 3, 4, 10 and 30."
    ),
)
def ecs_markov_mixture(x, alpha, ctx):
    """The Markov kl-ball at a fixed n; see :func:`bounded_mean_interval`."""
    u, a, span = _to_unit(x, ctx.bounds)
    lo = np.empty(u.shape[0])
    hi = np.empty(u.shape[0])
    rows = np.arange(u.shape[0])
    binary = _binary_rows(u)

    def call(r):
        return bounded_mean_interval(r, alpha, threshold="markov").as_tuple()

    if binary.any():
        _by_count(u, rows[binary], call, lo, hi)
    for i in rows[~binary]:
        lo[i], hi[i] = call(u[i])
    return a + span * lo, a + span * hi


@register(
    "ecs-extremal-2pt",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_SRC}, {_GUIDE}; the two-horse construction of {_RB}",
    implementation=(
        f"native: {_PKG}.extremal_two_point_interval(x, alpha, randomized=True, rng=ctx.rng) on the rescaled "
        "data, every replicate in lockstep"
    ),
    label="extremal two-point bet, randomized",
    vectorized=True,
    randomized=True,
    guarantee_ref=(
        f"{_SRC}, {_GUIDE}: the betting fraction is predictable and nonnegative, so every factor has mean one "
        "under every law with the candidate mean; each side at 2U/alpha by the uniformly randomized Markov "
        f"inequality ({_RM}); fixed n only"
    ),
    dependence="martingale",
    nested_in_alpha=False,
    translation_equivariant=True,
    scale_equivariant=True,
    cost_tier="T3",
    endpoint_tol=1e-9,
    notes=_EXTREMAL_NOTES,
)
def ecs_extremal_2pt(x, alpha, ctx):
    """The extremal two-point bet; see :func:`extremal_two_point_batch`."""
    u, a, span = _to_unit(x, ctx.bounds)
    lo, hi = extremal_two_point_batch(u, alpha, randomized=True, rng=_rng(ctx))
    return a + span * lo, a + span * hi


@register(
    "ecs-gaussian-calibrated",
    kind="interval",
    guarantee="exact",
    assumes=("gaussian",),
    needs=("sigma",),
    reference=_SRC,
    implementation=f"native: {_PKG}.interval(x, alpha, sigma=ctx.sigma, threshold='exhausted')",
    label="calibrated threshold, known sigma (Wald)",
    guarantee_ref=(
        f"{_SRC}, {_CALIBRATED} (3): on Gaussian data the calibrated threshold is alpha cosh(c z_(alpha/2)) and "
        "the fiber is the Wald interval, with coverage exactly 1 - alpha at this n and alpha"
    ),
    translation_equivariant=True,
    scale_equivariant=True,
    identical_to=("z-known-sigma",),
    examples=(
        {"x": [0.0, 1.0, 2.0, 3.0], "alpha": 0.05, "ctx": {"sigma": 2.0},
         "lower": 1.5 - 1.959963984540054, "upper": 1.5 + 1.959963984540054, "tol": 1e-12},
    ),
    notes=(
        "Half-width sigma z_(alpha/2)/sqrt(n): the Wald interval, reached by solving the coverage identity for "
        "the threshold. It reads the true standard deviation, so it is an oracle. Valid at this level and n only."
    ),
)
def ecs_gaussian_calibrated(x, alpha, ctx):
    """The calibrated-threshold Gaussian interval; see :func:`interval`."""
    return interval(x, alpha, sigma=ctx.sigma, threshold="exhausted").as_tuple()


_ZSTAR_05 = z_star(0.05)


@register(
    "ecs-gaussian-markov",
    kind="interval",
    guarantee="conservative",
    assumes=("gaussian",),
    needs=("sigma",),
    reference=_SRC,
    implementation=f"native: {_PKG}.interval(x, alpha, sigma=ctx.sigma, threshold='markov')",
    label="Markov threshold, known sigma (z*)",
    guarantee_ref=(
        f"{_SRC}, {_MARKOV_1D}: Markov's inequality on the symmetric e-value at the one-shot tilt "
        "sqrt(2 log(1/alpha))/(sigma sqrt(n)). The tilt is re-tuned at each n and alpha, so the set is valid "
        "at a fixed n and level only"
    ),
    all_levels=False,
    stopping_times=False,
    translation_equivariant=True,
    scale_equivariant=True,
    examples=(
        {"x": [0.0, 1.0, 2.0, 3.0], "alpha": 0.05, "ctx": {"sigma": 2.0},
         "lower": 1.5 - _ZSTAR_05, "upper": 1.5 + _ZSTAR_05, "tol": 1e-12},
    ),
    notes=(
        "Half-width sigma z_*/sqrt(n), z_* = arccosh(alpha^-2)/sqrt(2 log(1/alpha)), z_* = 2.7309 at alpha = 0.05. "
        "Its coverage on Gaussian data is 1 - 2 Phi(-z_*), 0.9937 at alpha = 0.05; the width over Wald's is the "
        "package's price_of_anytime_validity. The e-value's tilt depends on n and alpha, so neither a "
        "post-hoc level nor a stopping time keeps the guarantee. An oracle: it reads the true sigma."
    ),
)
def ecs_gaussian_markov(x, alpha, ctx):
    """The Markov-threshold Gaussian interval at the true sigma; see :func:`interval`."""
    return interval(x, alpha, sigma=ctx.sigma, threshold="markov").as_tuple()


@register(
    "ecs-markov-proxy",
    kind="interval",
    guarantee="conservative",
    assumes=("subgaussian",),
    needs=("proxy",),
    reference=_SRC,
    implementation=f"native: {_PKG}.interval(x, alpha, sigma=ctx.proxy, threshold='markov')",
    label="Markov threshold, proxy s (z*)",
    guarantee_ref=(
        f"{_SRC}, {_MARKOV_1D}, with the cumulant generating function replaced by its majorant s^2 eta^2/2 "
        '(Proposition "Majorant domination"): the symmetric e-value then has mean at most one under every '
        "law that is s-sub-Gaussian about its mean, and Markov's inequality holds at a fixed n"
    ),
    dependence="martingale",
    all_levels=False,
    stopping_times=False,
    translation_equivariant=True,
    scale_equivariant=True,
    examples=(
        {"x": [0.0, 1.0, 2.0, 3.0], "alpha": 0.05, "ctx": {"proxy": 2.0},
         "lower": 1.5 - _ZSTAR_05, "upper": 1.5 + _ZSTAR_05, "tol": 1e-12},
    ),
    notes=(
        "Half-width s z_*/sqrt(n) at the proxy s. Valid at a fixed n for every law that is s-sub-Gaussian about "
        "its mean, conditionally so under martingale dependence. The calibrated threshold at s would be "
        "s z_(alpha/2)/sqrt(n), which no such guarantee covers (Rademacher data at n = 4 cover 0.875), so it is "
        "not registered."
    ),
)
def ecs_markov_proxy(x, alpha, ctx):
    """The Markov-threshold interval at a sub-Gaussian proxy; see :func:`interval`."""
    return interval(x, alpha, sigma=ctx.proxy, threshold="markov").as_tuple()


@register(
    "ecs-conjugate-mixture-cs",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("subgaussian",),
    needs=("proxy",),
    reference=f"{_SRC}; Robbins (1970), Ann. Math. Statist. 41:1397-1409",
    implementation=(
        f"native: {_PKG}.sequential_surcharge(V_t, V_0), half-width sqrt(2 (V_t + V_0)(log(1/alpha) + "
        "surcharge))/t with V_t = s^2 t and V_0 = s^2"
    ),
    label="Gaussian-conjugate mixture CS, prior precision s^2",
    vectorized=True,
    guarantee_ref=(
        f'{_SRC}, Theorem "Exact one-dimensional confidence interval" (3), for Gaussian data; for a sub-Gaussian '
        "proxy the mixture of the natural supermartingales is a nonnegative supermartingale (Robbins 1970), "
        "and Ville's inequality holds"
    ),
    dependence="martingale",
    all_levels=True,
    translation_equivariant=True,
    scale_equivariant=True,
    identical_to=("normal-mixture-cs",),
    notes=(
        "Centered at the running mean. The prior precision V_0 = s^2 makes this the normal-mixture baseline of "
        "Ramdas and Martinez-Taboada (2026), arXiv:2610.42058, so the two registrations agree to rounding; the "
        "tests check it. The overhead 0.5 log(1 + t) grows as O(log t), not at the iterated-logarithm rate. One "
        "mixture e-process serves both signs and every level. No running intersection is taken."
    ),
)
def ecs_conjugate_mixture_cs(x, alpha, ctx):
    """The Gaussian-conjugate mixture sequence; see :func:`conjugate_mixture_radius`."""
    t = np.arange(1, x.shape[1] + 1)
    mean = np.cumsum(x, axis=1) / t
    r = conjugate_mixture_radius(t, ctx.proxy, alpha)
    return mean - r, mean + r
