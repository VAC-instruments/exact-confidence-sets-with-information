"""Merging e-values, exactly.

Turning several e-values into one p-value is the operation this field performs
constantly, and the universal fallback is Markov on the product,
``p = 1 / prod_i e_i``. The Dirichlet-average merger

    K_n(x) = P_D( sum_i x_i D_i <= 1 ),    (D_0, ..., D_n) ~ Dirichlet(1, ..., 1)

dominates it pointwise, and :func:`merger_residues` says exactly where the
improvement comes from: Markov's answer, corrected by **one signed residue per
e-value that argues against rejection**. Where no e-value dissents the
correction is empty and the merger *is* Markov.

Attribution
-----------
The Dirichlet-average merger and its domination of the Markov rule are **not
this library's construction** — they are due to Gaffke, in the form studied by
Ming; the demi-supermartingale property behind :func:`randomized_symmetric_merge`
is likewise Ming's. What is added here is the residue decomposition and the
reading of it as a ledger. ``e-BH`` is Wang & Ramdas (JRSS-B 2022).

The merging rule for *arbitrarily dependent* e-values is weighted averaging, and
that is not a limitation of any implementation: Vovk & Wang established
admissibility and Wang (Biometrika 2025) proved nothing better exists. This
module exposes the distinction rather than papering over it — see
:func:`merge_arbitrary_dependence`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import false_discovery_control

__all__ = [
    "MergerLedger",
    "merge_to_pvalue",
    "merger_residues",
    "markov_merge",
    "merge_arbitrary_dependence",
    "randomized_symmetric_merge",
    "e_bh",
    "bh_reject",
]


@dataclass(frozen=True)
class MergerLedger:
    """The Dirichlet merger, decomposed.

    Attributes
    ----------
    pvalue : float
        ``K_n(x)``, the merged p-value.
    markov_term : float
        ``prod_i 1 / x_i``, what Markov alone returns for the product e-value.
    residues : ndarray
        One signed correction per e-value strictly below 1, in input order
        (zero for e-values at or above 1). Individual residues may be of either
        sign; it is their **sum** that is non-positive, which is what makes the
        merger dominate the Markov term.
    n_dissenting : int
        How many e-values argued against rejection.
    """

    pvalue: float
    markov_term: float
    residues: np.ndarray
    n_dissenting: int

    @property
    def improvement_nats(self) -> float:
        """``log(markov_term / pvalue) >= 0``: what the correction bought, in nats."""
        if self.pvalue <= 0.0:
            return float("inf")
        return float(math.log(self.markov_term / self.pvalue))

    def __repr__(self) -> str:  # pragma: no cover - presentation only
        return (
            f"MergerLedger(p={self.pvalue:.6g}, markov={self.markov_term:.6g}, "
            f"dissenting={self.n_dissenting}, gain={self.improvement_nats:.4f} nats)"
        )


def markov_merge(evalues: np.ndarray) -> float:
    """``1 / prod_i e_i``, capped at 1: the universal Markov fallback.

    Examples
    --------
    >>> round(markov_merge(np.array([2.0, 5.0])), 6)
    0.1
    """
    e = _check_evalues(evalues)
    return float(min(1.0, np.exp(-np.sum(np.log(e)))))


def merger_residues(evalues: np.ndarray) -> MergerLedger:
    r"""Decompose the Dirichlet merger into Markov plus one residue per dissenter.

    With ``c_0 = -1`` and ``c_i = x_i - 1``,

        K_n(x) = prod_i (1 / x_i)  +  sum_{i : x_i < 1} prod_{k != i} 1 / (1 - c_k / c_i)

    and the residue **sum** is non-positive, so ``K_n(x) <= prod_i 1/x_i``
    always. Individual residues can be of either sign. When every ``x_i >= 1``
    the sum is empty and the merger equals Markov exactly.

    Requires the ``n + 1`` coefficients to be pairwise distinct; ties are a
    measure-zero coincidence in continuous e-values but do occur with rounded
    inputs, and are reported rather than silently perturbed.

    Parameters
    ----------
    evalues : ndarray, shape (n,)
        Strictly positive e-values.

    Returns
    -------
    MergerLedger

    Raises
    ------
    ValueError
        If any coefficients coincide.

    Examples
    --------
    All e-values above 1: no dissenters, so the merger is Markov exactly.

    >>> led = merger_residues(np.array([2.0, 3.0, 5.0]))
    >>> led.n_dissenting, round(led.pvalue, 12) == round(led.markov_term, 12)
    (0, True)

    One dissenter drags the p-value strictly below Markov's.

    >>> led = merger_residues(np.array([8.0, 0.4]))
    >>> bool(led.pvalue < led.markov_term)
    True
    """
    x = _check_evalues(evalues)
    n = x.size
    c = np.concatenate([[-1.0], x - 1.0])  # c_0 = -1, then c_i = x_i - 1

    for i in range(n + 1):
        for j in range(i + 1, n + 1):
            if abs(c[i] - c[j]) < 1e-14:
                msg = (
                    f"the residue expansion needs pairwise-distinct coefficients, but "
                    f"c[{i}] and c[{j}] coincide at {c[i]!r}. This happens when two "
                    "e-values are equal, or when one equals 0. Perturb the inputs or "
                    "use merge_to_pvalue(..., method='mc')."
                )
                raise ValueError(msg)

    markov = float(np.exp(-np.sum(np.log(x))))
    residues = np.zeros(n, dtype=np.float64)
    for i in range(1, n + 1):
        if x[i - 1] >= 1.0:
            continue
        term = 1.0
        for k in range(n + 1):
            if k == i:
                continue
            term /= 1.0 - c[k] / c[i]
        residues[i - 1] = term

    pvalue = float(min(1.0, max(0.0, markov + residues.sum())))
    return MergerLedger(
        pvalue=pvalue,
        markov_term=markov,
        residues=residues,
        n_dissenting=int(np.sum(x < 1.0)),
    )


def merge_to_pvalue(
    evalues: np.ndarray,
    *,
    method: str = "exact",
    n_mc: int = 200000,
    rng: np.random.Generator | None = None,
) -> float:
    """Merge independent e-values into a p-value via the Dirichlet average.

    Parameters
    ----------
    evalues : ndarray, shape (n,)
        Strictly positive e-values, independent.
    method : {'exact', 'mc'}, optional
        ``'exact'`` uses the residue expansion (:func:`merger_residues`);
        ``'mc'`` estimates ``P_D(sum x_i D_i <= 1)`` by simulation, which is
        the fallback when coefficients tie.
    n_mc : int, optional
    rng : numpy.random.Generator, optional

    Returns
    -------
    float
        The merged p-value.

    Examples
    --------
    >>> round(merge_to_pvalue(np.array([3.0, 4.0])), 6)
    0.083333
    """
    x = _check_evalues(evalues)
    if method == "exact":
        return merger_residues(x).pvalue
    if method == "mc":
        rng = np.random.default_rng() if rng is None else rng
        # Write D_i = G_i / sum_j G_j with G iid Exp(1). The event
        # sum_i x_i D_i <= 1 is then sum_i (x_i - 1) G_i - G_0 <= 0, which needs
        # no division and so cannot overflow when a draw underflows to zero.
        g = rng.exponential(size=(n_mc, x.size + 1))
        stat = g[:, 1:] @ (x - 1.0) - g[:, 0]
        return float(np.mean(stat <= 0.0))
    msg = f"method must be 'exact' or 'mc'; got {method!r}."
    raise ValueError(msg)


def merge_arbitrary_dependence(
    evalues: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Merge e-values of **arbitrary dependence** into one e-value: the weighted mean.

    This is the only admissible rule under arbitrary dependence — not the best
    known one, the only one (Vovk & Wang 2021; Wang, Biometrika 2025). Averaging
    is much weaker than multiplying, and the gap is real and permanent, not an
    engineering gap awaiting a cleverer merge.

    Use :func:`merge_to_pvalue` when the e-values are genuinely independent.

    Parameters
    ----------
    evalues : ndarray, shape (n,)
    weights : ndarray, shape (n,), optional
        Non-negative, summing to 1. Uniform when omitted.

    Returns
    -------
    float
        A merged e-value.

    Examples
    --------
    >>> round(merge_arbitrary_dependence(np.array([10.0, 0.5])), 6)
    5.25
    """
    e = _check_evalues(evalues, allow_zero=True)
    if weights is None:
        w = np.full(e.size, 1.0 / e.size)
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.shape != e.shape:
            msg = f"weights must match evalues in shape; got {w.shape} vs {e.shape}."
            raise ValueError(msg)
        if np.any(w < 0.0) or abs(float(w.sum()) - 1.0) > 1e-9:
            msg = f"weights must be non-negative and sum to 1; got sum={float(w.sum())!r}."
            raise ValueError(msg)
    return float(np.dot(w, e))


def randomized_symmetric_merge(
    evalues: np.ndarray,
    u: float,
) -> float:
    r"""``min( 1 / max_k A_k(X), u / prod_i X_i )``, a p-value.

    With ``A_k = e_k(x) / C(n, k)`` the normalized elementary symmetric
    polynomials, ``(A_k)`` is a non-negative demi-supermartingale whenever
    ``E[X_i | X_{-i}] <= 1`` — strictly weaker than independence — so Ville's
    inequality extends to it and optional stopping makes the randomized rule
    valid unconditionally.

    Never larger than the unrandomized ``1 / max_k A_k``. On the upper orthant
    (all ``x_i >= 1``) the max is at ``k = n`` and this reduces to the randomized
    reciprocal of the product.

    Parameters
    ----------
    evalues : ndarray, shape (n,)
    u : float
        An independent uniform draw on ``[0, 1]``. Passed in rather than drawn
        internally so the randomization is auditable and reproducible.

    Returns
    -------
    float

    Examples
    --------
    >>> p = randomized_symmetric_merge(np.array([3.0, 4.0]), u=0.5)
    >>> bool(0.0 <= p <= 1.0)
    True
    """
    x = _check_evalues(evalues)
    if not 0.0 <= u <= 1.0:
        msg = f"u must be a uniform draw in [0, 1]; got {u!r}."
        raise ValueError(msg)
    n = x.size
    # elementary symmetric polynomials via the generating polynomial prod(1 + x_i t)
    coeffs = np.ones(1, dtype=np.float64)
    for xi in x:
        coeffs = np.convolve(coeffs, np.array([1.0, xi]))
    e_k = coeffs[::-1]  # e_k[k] = e_k(x)
    a_k = np.array([e_k[k] / math.comb(n, k) for k in range(n + 1)], dtype=np.float64)
    unrandomized = 1.0 / float(a_k.max())
    product = float(np.exp(np.sum(np.log(x))))
    return float(min(1.0, min(unrandomized, u / product)))


def e_bh(evalues: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """e-BH: FDR control at level ``alpha`` under **arbitrary dependence**.

    Run BH on the reciprocals: sort the e-values decreasing and reject the top
    ``k* = max{k : E_[k] >= K / (alpha * k)}``. No PRDS condition, no
    correction factor. (Wang & Ramdas, JRSS-B 2022.)

    Parameters
    ----------
    evalues : ndarray, shape (K,)
        Non-negative e-values, one per hypothesis. May be dependent in any way.
    alpha : float, optional
        Target FDR level.

    Returns
    -------
    ndarray of bool, shape (K,)
        Rejection mask, in the input order.

    Examples
    --------
    >>> mask = e_bh(np.array([100.0, 60.0, 0.5, 0.1]), alpha=0.05)
    >>> mask.tolist()
    [True, True, False, False]
    >>> e_bh(np.array([1.0, 1.0, 1.0]), alpha=0.05).any()
    np.False_
    """
    e = _check_evalues(evalues, allow_zero=True)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    k_total = e.size
    order = np.argsort(-e, kind="stable")
    sorted_e = e[order]
    ranks = np.arange(1, k_total + 1, dtype=np.float64)
    eligible = sorted_e >= k_total / (alpha * ranks)
    mask = np.zeros(k_total, dtype=bool)
    if eligible.any():
        k_star = int(np.flatnonzero(eligible).max()) + 1
        mask[order[:k_star]] = True
    return mask


def bh_reject(p: np.ndarray, alpha: float = 0.05, *, method: str = "bh") -> np.ndarray:
    """BH / BY step-up on p-values: the classical counterpart of :func:`e_bh`.

    Delegates the adjusted p-values to :func:`scipy.stats.false_discovery_control`
    — the standard implementation of the step-up; nothing is reimplemented here —
    and returns the rejection mask ``adjusted <= alpha``. ``method='bh'`` is
    Benjamini & Hochberg (JRSS-B 1995), controlling the FDR at ``alpha`` under
    independence or positive regression dependence (PRDS); ``method='by'`` is
    Benjamini & Yekutieli (Ann. Statist. 2001), which pays the harmonic factor
    ``sum_{k <= K} 1/k`` for validity under arbitrary dependence on the p-value
    scale. On the e-value scale :func:`e_bh` carries no such factor.

    Parameters
    ----------
    p : ndarray, shape (K,)
        p-values in ``[0, 1]``, one per hypothesis.
    alpha : float, optional
        Target FDR level.
    method : {'bh', 'by'}, optional
        Step-up variant.

    Returns
    -------
    ndarray of bool, shape (K,)
        Rejection mask, in the input order.

    Examples
    --------
    >>> p = np.array([0.01, 0.02, 0.03])
    >>> bh_reject(p, alpha=0.05).tolist()
    [True, True, True]
    >>> bh_reject(p, alpha=0.05, method="by").tolist()
    [False, False, False]
    """
    ps = np.asarray(p, dtype=np.float64).ravel()
    if ps.size == 0:
        msg = "p must contain at least one value."
        raise ValueError(msg)
    if not np.all(np.isfinite(ps)) or np.any(ps < 0.0) or np.any(ps > 1.0):
        msg = "p must be p-values in [0, 1]; got a value outside."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    if method not in ("bh", "by"):
        msg = f"method must be 'bh' or 'by'; got {method!r}."
        raise ValueError(msg)
    adjusted = false_discovery_control(ps, method=method)
    return np.asarray(adjusted) <= alpha


def _check_evalues(evalues: np.ndarray, *, allow_zero: bool = False) -> np.ndarray:
    e = np.asarray(evalues, dtype=np.float64).ravel()
    if e.size == 0:
        msg = "evalues must contain at least one value."
        raise ValueError(msg)
    if not np.all(np.isfinite(e)):
        msg = "evalues must all be finite."
        raise ValueError(msg)
    floor = 0.0 if allow_zero else np.nextafter(0.0, 1.0)
    if np.any(e < floor):
        kind = "non-negative" if allow_zero else "strictly positive"
        msg = f"evalues must be {kind}; got a value below {floor!r}."
        raise ValueError(msg)
    return e
