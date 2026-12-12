"""Time-uniform confidence sequences for a bounded mean: confseq's, and ports of the source.

Waudby-Smith and Ramdas (2024) build confidence sequences for the mean of
observations in ``[0, 1]`` by betting: the predictable plug-in (PrPl) Hoeffding
and empirical-Bernstein sequences (Proposition 1, Theorem 2) and the
hedged-capital sequence (Theorem 3). Howard, Ramdas, McAuliffe and Sekhon (2021)
give the conjugate-mixture Hoeffding and empirical-Bernstein sequences. The
published implementations of all five are in ``confseq``, which this module
calls. It also keeps ports of audited transcriptions of the source's equations
for the PrPl empirical-Bernstein and hedged-capital sequences, so that the
published code and the equations can be checked against each other.

Registered methods. Every one is a sequence: entry ``t - 1`` is the set after
``t`` observations, and every one reports the running intersection of its sets.

* ``wsr-hedged-cs``: ``confseq.betting.hedged_cs`` with every default
  (the max form, ``theta = 1/2``, truncation ``c = 1/2``, a 1001-point grid).
* ``wsr-hedged-cs-mixture``: the same call through ``confseq.betting.betting_cs``
  with ``convex_comb=True``: the mixture ``theta K+ + (1 - theta) K-``, which is
  never smaller than the maximum, so its sets are never wider.
* ``wsr-prpl-eb-cs``: ``confseq.predmix.predmix_empbern_twosided_cs``, truncation 1/2.
* ``wsr-prpl-hoeffding-cs``: ``confseq.predmix.predmix_hoeffding_cs``, truncation 1.
* ``conjmix-hoeffding-cs``: ``confseq.conjmix_bounded.conjmix_hoeffding_twosided_cs``,
  tuned to the horizon.
* ``conjmix-empbern-cs``: ``confseq.conjmix_bounded.conjmix_empbern_twosided_cs``,
  tuned to the horizon. As shipped it spends ``alpha/2`` (see below).
* ``conjmix-empbern-cs-full-alpha``: the same boundary at ``alpha/2`` per side.
* ``wsr-prpl-eb-cs-port``, ``wsr-hedged-cs-port``, ``wsr-hedged-cs-mixture-port``:
  ports of the transcriptions, linked to their confseq counterparts by
  ``variant_of``.

Conventions.

* Observations are mapped to ``[0, 1]`` by the known support ``[a, b]``
  (``Context.bounds``), and the sets are mapped back, so every method is
  translation and scale equivariant and treats ``x -> -x`` symmetrically.
* The running intersection leaves the time-uniform miscoverage unchanged, since
  a path leaves the intersected sequence at some time exactly when it leaves the
  original one at some time, and it never widens a set. ``hedged_cs`` takes it by
  default. The predmix and conjmix functions default to
  ``running_intersection=False``; switching it on is their one departure from the
  package defaults, and those registrations carry ``variant="favorable"``.
* confseq inverts the hedged capital on the grid ``0, 0.001, ..., 1`` and widens
  the hull of the accepted points by one grid step on each side, so its sets are
  rounded outward. The ports invert it on 4001 points of ``[1e-6, 1 - 1e-6]`` and
  report the outermost accepted points, rounded inward by less than one grid step
  (2.5e-4).
* An empty set is reported with its lower end above its upper end, which the
  benchmark's metrics read as an empty set (a miss). confseq's running
  intersection does this by itself once the sets it intersects stop overlapping.
  The ports, once every candidate is rejected, hold an inverted pair built from
  the last set (its upper end below, its lower end above, apart by 1e-9 of the
  range at least), so both ends stay monotone; :func:`hedged_capital_bounds` can
  report NaN instead, as the grid routine does.
* The bets, and the conjugate mixtures' tuning, depend on ``alpha``, so no method
  here promises that its sets nest across levels (``nested_in_alpha=False``). In
  the tests they nest at levels a factor 2 and 10 apart on every path tried.

How the published and ported versions relate (tested in
``tests/test_bench_bounded_sequences.py``):

* Hedged capital, max form: each set is an interval, so confseq's set contains
  the port's and exceeds it at each end by less than one step of each grid
  (1/1000 + 1/4000).
* Hedged capital, mixture form: the same relation whenever each per-time set is
  an interval. confseq intersects the per-time hulls; the port takes the hull of
  the intersection, which can only be smaller.
* PrPl empirical Bernstein: the bets agree to rounding. The variance terms
  differ. The source writes ``v_i = 4 (X_i - mu_{i-1})**2`` with the regularized
  mean ``mu_t = (1/2 + sum_{i <= t} X_i) / (t + 1)``; confseq centers them at the
  plain running mean, started at 0 for each side. Both are valid. Given the
  source's centering, confseq's ``predmix_lower_cs`` reproduces the port to
  rounding.
* ``conjmix_empbern_twosided_cs`` passes ``alpha/2`` to
  ``conjmix_empbern_lower_cs``, which halves it again for its boundary, so each
  side is set at ``alpha/4``. The gamma-exponential boundary at level ``a`` is
  where the one-sided mixture reaches ``1/a``, so the shipped sequence has level
  ``alpha/2``. ``conjmix-empbern-cs-full-alpha`` sets each side at ``alpha/2``.
* On ``[0, 1]`` data, ``conjmix-hoeffding-cs`` is the running intersection of
  ``confseq-normal-mixture-horizon-cs`` at proxy 1/2, clipped to ``[0, 1]``.
"""

from __future__ import annotations

import numpy as np

from ..registry import register

__all__ = ["HEDGED_GRID", "hedged_capital_bounds", "prpl_eb_bounds", "wsr_bets"]

#: Number of candidate means, equally spaced on ``[1e-6, 1 - 1e-6]``, of the ported hedged capital.
HEDGED_GRID = 4001

_WSR = "Waudby-Smith and Ramdas (2024), J. R. Stat. Soc. Ser. B 86:1-27, arXiv:2010.09686"
_HRMS = "Howard, Ramdas, McAuliffe and Sekhon (2021), Ann. Statist. 49:1055-1080, arXiv:1810.08240"
_ROBBINS = "Robbins (1970), Ann. Math. Statist. 41:1397-1409"
_V7 = "the equation numbers of arXiv:2010.09686v7"
_AUDITED = "ported from an audited transcription that was checked against the source by independent routes"
_CONFSEQ = "confseq==0.0.11"
_EDGE = 1e-6  # the ported grid's distance from 0 and 1
_BLOCK = 2_000_000  # paths are processed in row blocks of about this many entries
_V_FLOOR = 1e-6  # intrinsic-time floor where confseq's gamma-exponential root finder fails (_conjmix_side)
_TOL = 1e-9
_GAP = 1e-9  # an emptied port's held upper end sits this far below its last lower end (unit scale)
_SMOKE = {"smoke_n": 30, "smoke_reps": 40}  # a cost-aware contract smoke should use this size (n = horizon)


# ── shared pieces ───────────────────────────────────────────────────────────
def _unit(x, bounds) -> tuple[np.ndarray, float, float]:
    a, b = float(bounds[0]), float(bounds[1])
    if not b > a:
        msg = f"the support [a, b] must have a < b; got {bounds}."
        raise ValueError(msg)
    w = b - a
    z = (np.asarray(x, dtype=np.float64) - a) / w
    if z.size and (z.min() < -_TOL or z.max() > 1.0 + _TOL):
        msg = f"observations fall outside the stated support [{a:g}, {b:g}]."
        raise ValueError(msg)
    return np.clip(z, 0.0, 1.0), a, w


def _back(lo, hi, a: float, w: float) -> tuple[np.ndarray, np.ndarray]:
    return a + w * np.asarray(lo, dtype=np.float64), a + w * np.asarray(hi, dtype=np.float64)


def _rows(x: np.ndarray) -> int:
    return max(1, _BLOCK // max(1, x.shape[1]))


def _wsr_mean_var(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # eq (15) of v7: mu_t = (1/2 + sum X_i)/(t + 1), sigma2_t = (1/4 + sum (X_i - mu_i)^2)/(t + 1)
    t = np.arange(1, z.shape[-1] + 1, dtype=np.float64)
    muhat = (0.5 + np.cumsum(z, axis=-1)) / (t + 1.0)
    sig = (0.25 + np.cumsum((z - muhat) ** 2, axis=-1)) / (t + 1.0)
    return muhat, sig


def _lag(a: np.ndarray, first: float) -> np.ndarray:
    return np.concatenate((np.full(a.shape[:-1] + (1,), first), a[..., :-1]), axis=-1)


def wsr_bets(z, alpha: float) -> np.ndarray:
    """The predictable plug-in bets of Waudby-Smith and Ramdas (2024), before truncation.

    ``lambda_t = sqrt(2 log(2/alpha) / (sigma2_{t-1} t log(1 + t)))`` (eqs. (15)
    and (26) of arXiv:2010.09686v7), with ``sigma2_0 = 1/4``. The empirical-Bernstein
    sequence truncates it at ``c``; the hedged capital truncates it at ``c/m`` and
    ``c/(1 - m)`` for each candidate mean ``m``.

    Parameters
    ----------
    z : array_like, shape (T,) or (reps, T)
        Observations in ``[0, 1]``.
    alpha : float
        Error level, in ``(0, 1)``.

    Returns
    -------
    ndarray
        The bets, shaped like ``z``; entry ``t - 1`` uses the first ``t - 1`` observations.
    """
    z = np.asarray(z, dtype=np.float64)
    _, sig = _wsr_mean_var(z)
    t = np.arange(1, z.shape[-1] + 1, dtype=np.float64)
    return np.sqrt(2.0 * np.log(2.0 / alpha) / (_lag(sig, 0.25) * t * np.log1p(t)))


# ── the PrPl empirical-Bernstein sequence, ported ───────────────────────────
def _prpl_eb_block(z, alpha, c, intersect):
    muhat, sig = _wsr_mean_var(z)
    t = np.arange(1, z.shape[1] + 1, dtype=np.float64)
    lam = np.minimum(np.sqrt(2.0 * np.log(2.0 / alpha) / (_lag(sig, 0.25) * t * np.log1p(t))), c)
    v = 4.0 * (z - _lag(muhat, 0.5)) ** 2
    psi = (-np.log1p(-lam) - lam) / 4.0  # psi_E, eq (14)
    num = np.cumsum(lam * z, axis=1)
    den = np.cumsum(lam, axis=1)
    marg = (np.log(2.0 / alpha) + np.cumsum(v * psi, axis=1)) / den
    lo = num / den - marg
    hi = num / den + marg
    if intersect:
        lo = np.maximum.accumulate(lo, axis=1)
        hi = np.minimum.accumulate(hi, axis=1)
    return np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)


def prpl_eb_bounds(z, alpha: float, *, c: float = 0.5, intersect: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The PrPl empirical-Bernstein sequence of Waudby-Smith and Ramdas (2024), Theorem 2.

    ``C_t = sum lambda_i X_i / sum lambda_i +/- (log(2/alpha) + sum v_i psi_E(lambda_i)) / sum lambda_i``,
    with ``v_i = 4 (X_i - mu_{i-1})**2``, ``psi_E(l) = (-log(1 - l) - l)/4`` and the bets of
    :func:`wsr_bets` truncated at ``c`` (eqs. (14)-(15) of arXiv:2010.09686v7).

    Parameters
    ----------
    z : array_like, shape (T,) or (reps, T)
        Observations in ``[0, 1]``.
    alpha : float
        Error level, for both sides together.
    c : float
        Truncation of the bets, in ``(0, 1)``; the source suggests 1/2 or 3/4.
    intersect : bool
        Report the running intersection (the default) or the sets ``C_t`` themselves.

    Returns
    -------
    lower, upper : ndarray, shape (reps, T)
        Clipped to ``[0, 1]``.
    """
    z = np.atleast_2d(np.asarray(z, dtype=np.float64))
    if not 0.0 < c < 1.0:
        msg = f"the truncation c must lie in (0, 1); got {c}."
        raise ValueError(msg)
    step = _rows(z)
    parts = [_prpl_eb_block(z[i : i + step], alpha, c, intersect) for i in range(0, z.shape[0], step)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


# ── the hedged-capital sequence, ported ─────────────────────────────────────
def _hedged_block(z, alpha, c, theta, mixture, grid):
    # The grid inversion of hedged_capital_bounds' docstring, without the full (T, grid) table. For each
    # candidate the statistic's running maximum only grows, so the accepted candidates shrink over time and
    # the first and last of them move monotonically. Each end keeps its candidate's partial sums and running
    # maximum, updates them in O(1) per observation, and moves only when its candidate is rejected,
    # recomputing the whole history at each candidate it tries. The partial sums accumulate in the order of
    # a cumulative sum over the whole table, so every entry equals the table's.
    k, horizon = z.shape
    lam = wsr_bets(z, alpha)
    ms = np.linspace(_EDGE, 1.0 - _EDGE, grid)
    cap = (c / ms, c / (1.0 - ms))
    thr = np.log(1.0 / alpha)
    log_w = (np.log(theta), np.log1p(-theta))

    def factors(rows, js, t, side):  # log bet factors at candidates js (n, w) over t observations: (n, w, t)
        d = z[rows, None, :t] - ms[js][:, :, None]
        b = np.minimum(lam[rows, None, :t], cap[side][js][:, :, None])
        return np.log1p(b * d) if side == 0 else np.log1p(-b * d)

    def factor_now(rows, js, t, side):  # the factor of observation t alone, at candidates js (n,)
        d = z[rows, t - 1] - ms[js]
        b = np.minimum(lam[rows, t - 1], cap[side][js])
        return np.log1p(b * d) if side == 0 else np.log1p(-b * d)

    def one_side(rows, js, t, side):
        s = np.cumsum(factors(rows, js[:, None], t, side), axis=2)[:, 0, :]
        return s[:, -1], (log_w[side] + s).max(axis=1)

    def both(rows, js, t):
        sp = np.cumsum(factors(rows, js, t, 0), axis=2)
        sm = np.cumsum(factors(rows, js, t, 1), axis=2)
        return sp[:, :, -1], sm[:, :, -1], np.logaddexp(log_w[0] + sp, log_w[1] + sm).max(axis=2)

    # The max form accepts a candidate when both one-sided running maxima are below log(1/alpha). The
    # upward one is nonincreasing in m and the downward one nondecreasing, so the accepted set is
    # [jb[0], jb[1]]: the first index accepted upward and the last accepted downward.
    jb = np.array([np.zeros(k, dtype=np.int64), np.full(k, grid - 1, dtype=np.int64)])
    sb = np.zeros((2, k))
    rb = np.full((2, k), -np.inf)
    # The mixture's first and last accepted indices lie inside the max form's set.
    q = jb.copy()
    qp = np.zeros((2, k))
    qm = np.zeros((2, k))
    qr = np.full((2, k), -np.inf)
    alive = np.ones(k, dtype=bool)
    lo = np.full((k, horizon), np.nan)
    hi = np.full((k, horizon), np.nan)

    def move_max_form(rows, side, t):
        # gallop from the rejected end toward the far end of the grid, then bisect (the side is monotone)
        step, far = (1, grid - 1) if side == 0 else (-1, 0)
        rej = jb[side, rows].copy()
        acc = np.full(rows.size, -1, dtype=np.int64)
        s_acc = np.zeros(rows.size)
        r_acc = np.zeros(rows.size)
        width = 1
        todo = np.arange(rows.size)
        while todo.size:
            probe = rej[todo] + step * width
            probe = np.minimum(probe, far) if side == 0 else np.maximum(probe, far)
            s, r = one_side(rows[todo], probe, t, side)
            ok = r < thr
            acc[todo[ok]], s_acc[todo[ok]], r_acc[todo[ok]] = probe[ok], s[ok], r[ok]
            rej[todo[~ok]] = probe[~ok]
            todo = todo[~ok & (probe != far)]
            width *= 2
        todo = np.flatnonzero((acc >= 0) & (np.abs(acc - rej) > 1))
        while todo.size:
            mid = (rej[todo] + acc[todo]) // 2
            s, r = one_side(rows[todo], mid, t, side)
            ok = r < thr
            acc[todo[ok]], s_acc[todo[ok]], r_acc[todo[ok]] = mid[ok], s[ok], r[ok]
            rej[todo[~ok]] = mid[~ok]
            todo = todo[np.abs(acc[todo] - rej[todo]) > 1]
        jb[side, rows] = np.where(acc >= 0, acc, far + step)  # far + step: nothing is accepted on this side
        sb[side, rows] = s_acc
        rb[side, rows] = r_acc

    def move_mixture(rows, side, t):
        # the mixture need not be monotone: scan every candidate inward, in chunks that double
        step = 1 if side == 0 else -1
        width = 1
        while rows.size:
            rem = jb[1, rows] - q[0, rows] if side == 0 else q[1, rows] - jb[0, rows]
            width = max(1, min(width, _BLOCK // (rows.size * t)))
            off = np.arange(1, width + 1)
            cand = np.clip(q[side, rows][:, None] + step * off[None, :], 0, grid - 1)
            sp, sm, r = both(rows, cand, t)
            ok = (off[None, :] <= rem[:, None]) & (r < thr)
            found = ok.any(axis=1)
            first = ok.argmax(axis=1)
            f = np.flatnonzero(found)
            q[side, rows[f]] = cand[f, first[f]]
            qp[side, rows[f]], qm[side, rows[f]], qr[side, rows[f]] = sp[f, first[f]], sm[f, first[f]], r[f, first[f]]
            nf = np.flatnonzero(~found)
            spent = rem[nf] <= width
            alive[rows[nf[spent]]] = False
            rest = nf[~spent]
            q[side, rows[rest]] += step * width
            rows = rows[rest]
            width *= 2

    for t in range(1, horizon + 1):
        rows = np.flatnonzero(alive)
        if not rows.size:
            break
        for side in (0, 1):
            sb[side, rows] += factor_now(rows, jb[side, rows], t, side)
            rb[side, rows] = np.maximum(rb[side, rows], log_w[side] + sb[side, rows])
            moving = rows[rb[side, rows] >= thr]
            if moving.size:
                move_max_form(moving, side, t)
        alive[rows[(jb[0, rows] > jb[1, rows]) | (jb[0, rows] >= grid) | (jb[1, rows] < 0)]] = False
        if mixture:
            for side in (0, 1):
                rows = np.flatnonzero(alive)
                js = q[side, rows]
                qp[side, rows] += factor_now(rows, js, t, 0)
                qm[side, rows] += factor_now(rows, js, t, 1)
                qr[side, rows] = np.maximum(
                    qr[side, rows], np.logaddexp(log_w[0] + qp[side, rows], log_w[1] + qm[side, rows])
                )
                behind = rows[q[side, rows] < jb[side, rows]] if side == 0 else rows[q[side, rows] > jb[side, rows]]
                if behind.size:  # the max form's end passed the mixture's: restart from it
                    q[side, behind] = jb[side, behind]
                    sp, sm, r = both(behind, jb[side, behind][:, None], t)
                    qp[side, behind], qm[side, behind], qr[side, behind] = sp[:, 0], sm[:, 0], r[:, 0]
                move_mixture(rows[qr[side, rows] >= thr], side, t)
        ends = q if mixture else jb
        rows = np.flatnonzero(alive)
        lo[rows, t - 1] = ms[ends[0, rows]]
        hi[rows, t - 1] = ms[ends[1, rows]]
    return lo, hi


def _invert_empty(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # From the first empty time on, hold an inverted pair: the lower end at the last set's upper end, the upper
    # end _GAP below the last set's lower end. It is inverted even after a one-point set, and both ends stay
    # monotone.
    lo, hi = lo.copy(), hi.copy()
    for i in np.flatnonzero(np.isnan(lo).any(axis=1)):
        f = int(np.argmax(np.isnan(lo[i])))
        top, bottom = (hi[i, f - 1], lo[i, f - 1]) if f else (1.0 - _EDGE, _EDGE)
        lo[i, f:], hi[i, f:] = top, bottom - _GAP
    return lo, hi


def hedged_capital_bounds(
    z,
    alpha: float,
    *,
    c: float = 0.5,
    theta: float = 0.5,
    mixture: bool = False,
    grid: int = HEDGED_GRID,
    empty: str = "nan",
) -> tuple[np.ndarray, np.ndarray]:
    """The hedged-capital confidence sequence of Waudby-Smith and Ramdas (2024), Theorem 3, at every time.

    For a candidate mean ``m``, ``K+_t(m) = prod_{i <= t} (1 + min(lambda_i, c/m)(X_i - m))`` and
    ``K-_t(m) = prod_{i <= t} (1 - min(lambda_i, c/(1 - m))(X_i - m))``, with the bets of
    :func:`wsr_bets` (eqs. (24)-(26) of arXiv:2010.09686v7). The statistic is
    ``max(theta K+, (1 - theta) K-)``, or ``theta K+ + (1 - theta) K-`` with ``mixture=True``
    (Remark 2). A candidate on the grid is accepted at time ``t`` while the running maximum of the
    statistic up to ``t`` stays below ``1/alpha``, and the set is the hull of the accepted
    candidates: the first and the last. Entry ``t - 1`` equals the endpoints of that grid routine
    applied to the first ``t`` observations, which the tests check at every ``t``.

    Parameters
    ----------
    z : array_like, shape (T,) or (reps, T)
        Observations in ``[0, 1]``.
    alpha : float
        Error level.
    c : float
        Truncation constant, in ``(0, 1)``; the source suggests 1/2 or 3/4.
    theta : float
        Weight of the upward bet, in ``(0, 1)``.
    mixture : bool
        Use the mixture ``theta K+ + (1 - theta) K-`` instead of the maximum.
    grid : int
        Number of candidate means, equally spaced on ``[1e-6, 1 - 1e-6]``.
    empty : {"nan", "inverted"}
        How a set is reported once every candidate is rejected: ``"nan"``, as the grid routine
        returns it, or ``"inverted"``: from then on the lower end is held at the last set's upper
        end and the upper end 1e-9 below the last set's lower end. The lower end then lies above the
        upper end (an empty set, as confseq's running intersection and the benchmark's metrics read
        it), even after a one-point set, and both ends stay monotone.

    Returns
    -------
    lower, upper : ndarray, shape (reps, T)
        The outermost accepted candidates.
    """
    z = np.atleast_2d(np.asarray(z, dtype=np.float64))
    if not (0.0 < c < 1.0 and 0.0 < theta < 1.0 and grid >= 2):
        msg = f"need 0 < c < 1, 0 < theta < 1 and grid >= 2; got c={c}, theta={theta}, grid={grid}."
        raise ValueError(msg)
    if empty not in ("nan", "inverted"):
        msg = f"empty must be 'nan' or 'inverted'; got {empty!r}."
        raise ValueError(msg)
    step = _rows(z)
    parts = [_hedged_block(z[i : i + step], alpha, c, theta, mixture, grid) for i in range(0, z.shape[0], step)]
    lo, hi = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    return _invert_empty(lo, hi) if empty == "inverted" else (lo, hi)


# ── confseq ─────────────────────────────────────────────────────────────────
def _hedged_bets(alpha, theta):
    from confseq.predmix import lambda_predmix_eb

    # the bets hedged_cs hands to betting_cs, with its default prior mean, prior variance and fake_obs
    def upward(y, m):
        return lambda_predmix_eb(y, alpha=alpha * theta, prior_mean=0.5, prior_variance=0.25, fake_obs=1)

    def downward(y, m):
        return lambda_predmix_eb(y, alpha=alpha * (1 - theta), prior_mean=0.5, prior_variance=0.25, fake_obs=1)

    return [upward], [downward]


def _conjmix_floored_lower(z, v_opt, a):
    # conjmix_empbern_lower_cs(z, v_opt, alpha=a, running_intersection=True) line by line, with the intrinsic
    # time held at or above _V_FLOOR, where confseq's root finder succeeds
    from confseq.boundaries import gamma_exponential_mixture_bound

    t = np.arange(1, len(z) + 1)
    mu = np.cumsum(z) / t
    mu_prev = np.append(1 / 2, mu[0 : (len(mu) - 1)])
    v = np.maximum(np.cumsum(np.power(z - mu_prev, 2)), _V_FLOOR)
    bdry = gamma_exponential_mixture_bound(v, alpha=a / 2, v_opt=v_opt, c=1, alpha_opt=a / 2) / t
    return np.maximum.accumulate(np.maximum(mu - bdry, 0))


def _conjmix_side(z, v_opt, a):
    from confseq.conjmix_bounded import conjmix_empbern_lower_cs

    try:
        return conjmix_empbern_lower_cs(z, v_opt=v_opt, alpha=a, running_intersection=True)
    except RuntimeError:  # an intrinsic time of 0 (or below about 1e-12) at some t
        return _conjmix_floored_lower(z, v_opt, a)


_PROPS = {
    "dependence": "martingale",
    "nested_in_alpha": False,
    "translation_equivariant": True,
    "scale_equivariant": True,
    "symmetric": True,
    "running_intersection": True,
}
_RI_NOTE = (
    "Running intersection: on. The package default is off; switching it on leaves the time-uniform miscoverage "
    "unchanged and never widens a set. "
)
_ALPHA_NOTE = "The bets depend on alpha, so sets at two levels need not nest. "
_GRID_NOTE = (
    "Inverted on confseq's grid 0, 0.001, ..., 1, with the hull of the accepted points widened by one grid step "
    "on each side (rounded outward). A time whose grid set is empty contributes [0, 1], and an empty running "
    "intersection is reported with its lower end above its upper end. About 0.1 s per path at T = 60 to 200 on "
    "one laptop core: a Python loop over the 1001 candidates."
)


@register(
    "wsr-hedged-cs",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 3",
    implementation=(
        f"published: confseq.betting.hedged_cs ({_CONFSEQ}), every default: breaks=1000, theta=1/2, "
        "trunc_scale=1/2, running_intersection=True"
    ),
    label="hedged capital CS (confseq)",
    requires=("confseq",),
    guarantee_ref=f"{_WSR}, Theorem 3",
    variant="published-default",
    cost_tier="T2a",
    endpoint_tol=1e-3,
    notes=(
        "The max form max(K+/2, K-/2). Bets sqrt(2 log(2/alpha) / (sigma2_{t-1} t log(1 + t))) from "
        "confseq.predmix.lambda_predmix_eb at alpha/2 per side, truncated at c/m and c/(1 - m) with c = 1/2 "
        f"(eqs. (24)-(26) in {_V7}). Running intersection: on (the package default). " + _ALPHA_NOTE + _GRID_NOTE
    ),
    extra={"grid_resolution": 1e-3, **_SMOKE},
    **_PROPS,
)
def wsr_hedged_cs(x, alpha, ctx):
    """WSR's hedged-capital sequence, by ``confseq.betting.hedged_cs`` at its defaults."""
    from confseq.betting import hedged_cs

    z, a, w = _unit(x, ctx.bounds)
    return _back(*hedged_cs(z, alpha=alpha), a, w)


@register(
    "wsr-hedged-cs-mixture",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 3 and Remark 2",
    implementation=(
        f"published: confseq.betting.betting_cs ({_CONFSEQ}) with hedged_cs's bets and truncation "
        "(theta=1/2, trunc_scale=1/2, m_trunc=True, breaks=1000), convex_comb=True, running_intersection=True"
    ),
    label="hedged capital CS, mixture (confseq)",
    requires=("confseq",),
    guarantee_ref=f"{_WSR}, Theorem 3 and Remark 2",
    variant_of="wsr-hedged-cs",
    variant="favorable",
    cost_tier="T2a",
    endpoint_tol=1e-3,
    notes=(
        "The mixture (K+ + K-)/2 of Remark 2, a martingale at least as large as the max form, so each set lies "
        "inside wsr-hedged-cs's. Otherwise the call hedged_cs makes, with convex_comb=True. Running intersection: "
        "on. " + _ALPHA_NOTE + _GRID_NOTE
    ),
    extra={"grid_resolution": 1e-3, **_SMOKE},
    **_PROPS,
)
def wsr_hedged_cs_mixture(x, alpha, ctx):
    """WSR's hedged-capital sequence, mixture form, by ``confseq.betting.betting_cs``."""
    from confseq.betting import betting_cs

    z, a, w = _unit(x, ctx.bounds)
    up, down = _hedged_bets(alpha, 0.5)
    out = betting_cs(
        z,
        lambdas_fns_positive=up,
        lambdas_fns_negative=down,
        alpha=alpha,
        breaks=1000,
        running_intersection=True,
        convex_comb=True,
        theta=0.5,
        trunc_scale=0.5,
        m_trunc=True,
    )
    return _back(*out, a, w)


@register(
    "wsr-prpl-eb-cs",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 2",
    implementation=(
        f"published: confseq.predmix.predmix_empbern_twosided_cs ({_CONFSEQ}), truncation=1/2, "
        "running_intersection=True"
    ),
    label="PrPl-EB CS (confseq)",
    requires=("confseq",),
    guarantee_ref=f"{_WSR}, Theorem 2",
    variant="favorable",
    cost_tier="T0",
    notes=(
        _RI_NOTE + "alpha/2 per side; bets min(sqrt(2 log(2/alpha) / (sigma2_{t-1} t log(1 + t))), 1/2) with the "
        "source's regularized variance. The variance terms are centered at the plain running mean, started at 0 "
        "for each side, where the source centers them at (1/2 + sum X_i)/(t + 1); both are valid, and "
        "wsr-prpl-eb-cs-port follows the source. " + _ALPHA_NOTE
    ),
    **_PROPS,
)
def wsr_prpl_eb_cs(x, alpha, ctx):
    """WSR's PrPl empirical-Bernstein sequence, by confseq."""
    from confseq.predmix import predmix_empbern_twosided_cs

    z, a, w = _unit(x, ctx.bounds)
    return _back(*predmix_empbern_twosided_cs(z, alpha=alpha, truncation=0.5, running_intersection=True), a, w)


@register(
    "wsr-prpl-hoeffding-cs",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Proposition 1",
    implementation=(
        f"published: confseq.predmix.predmix_hoeffding_cs ({_CONFSEQ}), truncation=1, running_intersection=True"
    ),
    label="PrPl-Hoeffding CS (confseq)",
    requires=("confseq",),
    guarantee_ref=f"{_WSR}, Proposition 1",
    variant="favorable",
    cost_tier="T0",
    notes=(
        _RI_NOTE + "alpha/2 per side; bets min(sqrt(8 log(2/alpha) / (t log(1 + t))), 1), the package's "
        "truncation; psi(lambda) = lambda^2/8. " + _ALPHA_NOTE
    ),
    **_PROPS,
)
def wsr_prpl_hoeffding_cs(x, alpha, ctx):
    """WSR's PrPl Hoeffding sequence, by confseq."""
    from confseq.predmix import predmix_hoeffding_cs

    z, a, w = _unit(x, ctx.bounds)
    return _back(*predmix_hoeffding_cs(z, alpha=alpha, truncation=1, running_intersection=True), a, w)


@register(
    "conjmix-hoeffding-cs",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("bounded",),
    needs=("bounds", "horizon"),
    reference=f"{_ROBBINS}; {_HRMS}",
    implementation=(
        f"published: confseq.conjmix_bounded.conjmix_hoeffding_twosided_cs ({_CONFSEQ}), t_opt = horizon, "
        "running_intersection=True"
    ),
    label="conjugate-mixture Hoeffding CS (confseq)",
    requires=("confseq",),
    guarantee_ref=(
        f"{_HRMS}, the two-sided normal-mixture boundary for a sub-Gaussian process with intrinsic time t/4"
    ),
    variant="favorable",
    horizon_tuned=True,
    cost_tier="T0",
    notes=(
        _RI_NOTE + "The running mean +/- u(t/4)/t, clipped to [0, 1], with u confseq's two-sided normal-mixture "
        "boundary at alpha, tuned to intrinsic time t_opt/4 at alpha_opt = alpha, t_opt = Context.horizon: the "
        "reported horizon, which favors this sequence there. The tuning depends on alpha, so sets at two levels "
        "need not nest. On [0, 1] data it is the running intersection of confseq-normal-mixture-horizon-cs at "
        "proxy 1/2, clipped to [0, 1]."
    ),
    **_PROPS,
)
def conjmix_hoeffding_cs(x, alpha, ctx):
    """The conjugate-mixture Hoeffding sequence, by confseq, tuned to the horizon."""
    from confseq.conjmix_bounded import conjmix_hoeffding_twosided_cs

    z, a, w = _unit(x, ctx.bounds)
    out = conjmix_hoeffding_twosided_cs(z, t_opt=int(ctx.horizon), alpha=alpha, running_intersection=True)
    return _back(*out, a, w)


_CONJMIX_EB_NOTE = (
    "The running mean minus u(V_t)/t on each side, clipped to [0, 1], with V_t = sum (X_i - mu_{i-1})^2, "
    "mu_0 = 1/2, and u confseq's one-sided gamma-exponential mixture boundary at scale c = 1, tuned to intrinsic "
    "time v_opt = Context.horizon/4 at alpha_opt equal to its level: the worst-case variance 1/4 at the reported "
    "horizon, the tuning open to a method that knows only the support. The tuning depends on alpha, so sets at "
    "two levels need not nest. confseq's root finder raises when V_t is 0, which happens while the first "
    "observations sit exactly at the midpoint of the support; on such a side the boundary is evaluated as "
    "confseq composes it but at max(V_t, 1e-6), which is valid because u does not decrease in V, and moves it "
    "by under 1e-9 relative. "
)


@register(
    "conjmix-empbern-cs",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("bounded",),
    needs=("bounds", "horizon"),
    reference=f"{_HRMS}, Theorem 4",
    implementation=(
        f"published: confseq.conjmix_bounded.conjmix_empbern_twosided_cs ({_CONFSEQ}), v_opt = horizon/4, "
        "running_intersection=True"
    ),
    label="conjugate-mixture EB CS (confseq, as shipped)",
    requires=("confseq",),
    guarantee_ref=f"{_HRMS}, Theorem 4",
    variant="favorable",
    horizon_tuned=True,
    cost_tier="T1a",
    notes=(
        _RI_NOTE + _CONJMIX_EB_NOTE + "As shipped, the two-sided function passes alpha/2 to the one-sided one, which "
        "sets its boundary at half that, so each side is at alpha/4 and the sequence has level alpha/2: valid at "
        "alpha, and wider than required at level alpha. conjmix-empbern-cs-full-alpha spends alpha."
    ),
    **_PROPS,
)
def conjmix_empbern_cs(x, alpha, ctx):
    """The conjugate-mixture empirical-Bernstein sequence, by confseq, as shipped."""
    from confseq.conjmix_bounded import conjmix_empbern_twosided_cs

    z, a, w = _unit(x, ctx.bounds)
    v_opt = float(ctx.horizon) / 4.0
    try:
        out = conjmix_empbern_twosided_cs(z, v_opt=v_opt, alpha=alpha, running_intersection=True)
    except RuntimeError:  # an intrinsic time of 0; see _CONJMIX_EB_NOTE
        out = _conjmix_side(z, v_opt, alpha / 2), 1 - _conjmix_side(1 - z, v_opt, alpha / 2)
    return _back(*out, a, w)


@register(
    "conjmix-empbern-cs-full-alpha",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("bounded",),
    needs=("bounds", "horizon"),
    reference=f"{_HRMS}, Theorem 4",
    implementation=(
        f"published: confseq.conjmix_bounded.conjmix_empbern_lower_cs ({_CONFSEQ}) on x and on 1 - x, each "
        "called at alpha so that its boundary is at alpha/2, v_opt = horizon/4, running_intersection=True"
    ),
    label="conjugate-mixture EB CS (confseq, full alpha)",
    requires=("confseq",),
    guarantee_ref=f"{_HRMS}, Theorem 4: a one-sided boundary at alpha/2 on each side, and a union bound",
    variant_of="conjmix-empbern-cs",
    variant="favorable",
    horizon_tuned=True,
    cost_tier="T1a",
    notes=(
        _RI_NOTE + _CONJMIX_EB_NOTE + "Each side's boundary is at alpha/2, so the sequence spends alpha, where the "
        "shipped two-sided function spends alpha/2. Each set lies inside conjmix-empbern-cs's."
    ),
    **_PROPS,
)
def conjmix_empbern_cs_full_alpha(x, alpha, ctx):
    """The conjugate-mixture empirical-Bernstein sequence at ``alpha/2`` per side, by confseq."""
    z, a, w = _unit(x, ctx.bounds)
    v_opt = float(ctx.horizon) / 4.0
    return _back(_conjmix_side(z, v_opt, alpha), 1 - _conjmix_side(1 - z, v_opt, alpha), a, w)


# ── the ports ───────────────────────────────────────────────────────────────
_HEDGED_NOTE = (
    "Bets sqrt(2 log(2/alpha) / (sigma2_{t-1} t log(1 + t))) truncated at c/m and c/(1 - m), c = 1/2, theta = "
    "1/2. Inverted on 4001 points of [1e-6, 1 - 1e-6]: a candidate is kept while the running maximum of the "
    "statistic stays below log(1/alpha), which is the running intersection, and the set is the hull of the "
    "kept candidates, rounded inward by less than one grid step (2.5e-4). Once every candidate is rejected, the "
    "lower end is held at the last set's upper end and the upper end 1e-9 of the range below the last set's "
    "lower end (an empty set), where the grid routine returns NaN. "
    "Exact for that grid; each end moves only when its candidate is rejected, about 1 ms (max form) to 2 ms "
    "(mixture) per path at T = 200 on one laptop core. " + _ALPHA_NOTE
)


@register(
    "wsr-prpl-eb-cs-port",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 2",
    implementation=f"transcribed: {_WSR}, Theorem 2, eqs. (14)-(15) in {_V7}; {_AUDITED}",
    label="PrPl-EB CS (port)",
    vectorized=True,
    guarantee_ref=f"{_WSR}, Theorem 2",
    variant_of="wsr-prpl-eb-cs",
    variant="replication",
    cost_tier="T0",
    notes=(
        "As the source writes it: bets min(sqrt(2 log(2/alpha) / (sigma2_{t-1} t log(1 + t))), 1/2), variance "
        "terms 4 (X_t - mu_{t-1})^2 psi_E(lambda_t) centered at the regularized mean (1/2 + sum X_i)/(t + 1), "
        "alpha/2 per side, the running intersection, clipped to [0, 1]. " + _ALPHA_NOTE
    ),
    **_PROPS,
)
def wsr_prpl_eb_cs_port(x, alpha, ctx):
    """WSR's PrPl empirical-Bernstein sequence; see :func:`prpl_eb_bounds`."""
    z, a, w = _unit(x, ctx.bounds)
    return _back(*prpl_eb_bounds(z, alpha), a, w)


@register(
    "wsr-hedged-cs-port",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 3",
    implementation=f"transcribed: {_WSR}, Theorem 3, eqs. (24)-(26) in {_V7}; {_AUDITED}; max form, 4001-point grid",
    label="hedged capital CS (port)",
    vectorized=True,
    guarantee_ref=f"{_WSR}, Theorem 3",
    variant_of="wsr-hedged-cs",
    variant="replication",
    cost_tier="T1a",
    notes="The max form max(K+/2, K-/2). " + _HEDGED_NOTE,
    extra={"grid_resolution": (1.0 - 2.0 * _EDGE) / (HEDGED_GRID - 1), "rounding": "inward"},
    **_PROPS,
)
def wsr_hedged_cs_port(x, alpha, ctx):
    """WSR's hedged-capital sequence, max form; see :func:`hedged_capital_bounds`."""
    z, a, w = _unit(x, ctx.bounds)
    return _back(*hedged_capital_bounds(z, alpha, empty="inverted"), a, w)


@register(
    "wsr-hedged-cs-mixture-port",
    kind="sequence",
    guarantee="time-uniform",
    assumes=("bounded",),
    needs=("bounds",),
    reference=f"{_WSR}, Theorem 3 and Remark 2",
    implementation=(
        f"transcribed: {_WSR}, Theorem 3, eqs. (24)-(26) in {_V7}, and Remark 2; {_AUDITED}; mixture form, "
        "4001-point grid"
    ),
    label="hedged capital CS, mixture (port)",
    vectorized=True,
    guarantee_ref=f"{_WSR}, Theorem 3 and Remark 2",
    variant_of="wsr-hedged-cs-mixture",
    variant="replication",
    cost_tier="T1a",
    notes="The mixture (K+ + K-)/2 of Remark 2. " + _HEDGED_NOTE,
    extra={"grid_resolution": (1.0 - 2.0 * _EDGE) / (HEDGED_GRID - 1), "rounding": "inward"},
    **_PROPS,
)
def wsr_hedged_cs_mixture_port(x, alpha, ctx):
    """WSR's hedged-capital sequence, mixture form; see :func:`hedged_capital_bounds`."""
    z, a, w = _unit(x, ctx.bounds)
    return _back(*hedged_capital_bounds(z, alpha, mixture=True, empty="inverted"), a, w)
