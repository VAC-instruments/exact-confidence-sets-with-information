"""The variance-matched surrogate threshold on a two-point law, in closed form.

On a two-point law with atoms ``a < b`` every wealth factor of the mixture statistic is affine
in the observation, so the terminal log-wealth depends on the sample only through the count
``K`` of up-atoms. The mixture over the betting fraction is integrated by Gauss-Jacobi
quadrature against the Jeffreys (arcsine) prior, exact for polynomials of degree below ``2 NQ``.
The member's threshold at a variance ``v`` is read from the exact binomial null law of the
statistic under the symmetric two-point law matched to the candidate mean and to ``v``, with
one atom moved to the boundary where the symmetric pair would leave [0, 1]. The interpolated
threshold takes the survival function linearly between attained values.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, roots_jacobi
from scipy.stats import binom

ALPHA = 0.05
TIE = 1e-9
NQ = 160
_X, _W = roots_jacobi(NQ, -0.5, -0.5)
BQ = (_X + 1) / 2
LW = np.log(_W / _W.sum())


def logwealth(counts_up: np.ndarray, n: int, a: float, b: float, m: float) -> np.ndarray:
    """Terminal log-wealth of the mixture statistic at mean ``m`` for each up-atom count."""
    fa = np.log(BQ * a / m + (1 - BQ) * (1 - a) / (1 - m))
    fb = np.log(BQ * b / m + (1 - BQ) * (1 - b) / (1 - m))
    k = np.asarray(counts_up, float)
    return logsumexp(k[:, None] * fb[None, :] + (n - k)[:, None] * fa[None, :] + LW[None, :], axis=1)


def symmetric_atoms(m: float, v: float) -> tuple[float, float, float]:
    """The symmetric two-point law at mean ``m`` and variance ``v``, clipped to [0, 1]."""
    v = min(max(v, 1e-12), m * (1 - m) - 1e-12)
    h = np.sqrt(v)
    a, b = m - h, m + h
    if a < 0:
        a, b = 0.0, m + v / m
    if b > 1:
        a, b = m - v / (1 - m), 1.0
    return a, b, (m - a) / (b - a)


def interpolated_threshold(n: int, m: float, v: float, alpha: float = ALPHA) -> float:
    """The smallest attained value with upper tail at most alpha, interpolated in the tail."""
    a, b, wb = symmetric_atoms(m, v)
    k = np.arange(n + 1)
    s = logwealth(k, n, a, b, m)
    p = binom.pmf(k, n, wb)
    order = np.argsort(-s, kind="stable")
    vals, pv = s[order], p[order]
    uniq, tails = [], []
    cum, i = 0.0, 0
    while i < vals.size:
        j = i
        while j + 1 < vals.size and vals[j + 1] >= vals[i] - TIE:
            j += 1
        cum += pv[i:j + 1].sum()
        uniq.append(vals[j])
        tails.append(cum)
        i = j + 1
    uniq, tails = np.array(uniq), np.array(tails)
    ok = np.flatnonzero(tails <= alpha + 1e-15)
    if ok.size == 0:
        return float(vals[0] + 1e-9)
    jd = ok[-1]
    if jd + 1 >= uniq.size:
        return float(uniq[jd])
    t = (alpha - tails[jd]) / (tails[jd + 1] - tails[jd])
    return float(uniq[jd] - t * (uniq[jd] - uniq[jd + 1]))


def no_jump_reading(n: int, m0: float, a: float, b: float, p_up: float) -> dict:
    """On the sample with every observation at the bulk atom: the statistic and the threshold."""
    k = np.arange(n + 1)
    s = logwealth(k, n, a, b, m0)
    vreg = (0.25 + k * (n - k) / n * (b - a) ** 2) / (n + 1)
    k0 = n if p_up > 0.5 else 0
    t0 = interpolated_threshold(n, m0, float(vreg[k0]))
    pk = binom.pmf(k, n, p_up)
    return {"count_up": int(k0), "probability": float(pk[k0]), "statistic": float(s[k0]),
            "regularized_variance": float(vreg[k0]), "threshold": t0, "accepted": bool(s[k0] < t0 - TIE)}
