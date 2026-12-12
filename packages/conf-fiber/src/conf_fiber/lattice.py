"""The exact threshold on binary data, by enumeration of the null lattice.

The exhausted threshold, spelled ``threshold="exact"`` in
:func:`conf_fiber.bounded_mean_interval`, solves the coverage identity for the
threshold instead of bounding it by Markov. That needs the null law of the e-process, which is
closed-form on Gaussian data (:mod:`conf_fiber.interval`) and, on ``{0, 1}``
observations, a **lattice enumeration**: the terminal log-wealth of the
Krichevsky-Trofimov mixture depends on the sample through its success count
alone, so under ``Binomial(n, m)`` the statistic takes ``n + 1`` values with
known probabilities and its ``(1 - alpha)``-quantile is exact by summation.
The lattice is discrete, so coverage at that quantile is at least ``1 - alpha``.

This module is that enumeration.

One hazard, and it is not incidental
------------------------------------
Mathematically tied lattice values must be grouped and their tails compared
**together**. At ``m = 1/2`` the lattice is symmetric under ``s <-> n - s``, so
``kl(s/n || 1/2)`` and ``kl((n-s)/n || 1/2)`` are the same real number reached
down different floating-point paths; they differ by a few ULP, which
``np.unique`` does not collapse. At ``n = 100`` that returns 95 distinct values
where 51 are mathematically distinct, and selecting the lower copy of a split
pair yields a threshold that passes its own test only because the ``>=``
comparison excludes its twin: its true tail is ``0.056888`` against a nominal
``0.05``. Grouping at ``TIE_TOL`` is what makes the threshold valid, and the
tolerance is safe by three orders of magnitude at both ends (tied pairs sit
within ``9.3e-15``; the smallest genuinely distinct gap is ``1.1e-6``).

Attribution
-----------
The two-horse construction and the universal-portfolio mixture over the bet are
Ryu & Bhatt (IEEE Trans. Inform. Theory 70(10):7143-7161, 2024). The exact
threshold at which the e-process is inverted is this library's.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln
from scipy.stats import binom

__all__ = [
    "TIE_TOL",
    "is_binary",
    "kt_regret_binary",
    "lattice_logwealth",
    "exact_threshold_binary",
]

#: Grouping tolerance for mathematically tied lattice values. See the module
#: docstring: this is not a convenience, it is what makes the threshold valid.
TIE_TOL = 1e-9


def is_binary(x: np.ndarray) -> bool:
    """True when every observation is exactly ``0`` or ``1``.

    The exact threshold is available on this data and nowhere else in ``[0, 1]``,
    so this predicate is what separates the guide's first row from its others.

    Examples
    --------
    >>> import numpy as np
    >>> is_binary(np.array([0.0, 1.0, 1.0]))
    True
    >>> is_binary(np.array([0.0, 0.5, 1.0]))
    False
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    return bool(np.all((x == 0.0) | (x == 1.0)))


def _kl_bernoulli(p: np.ndarray, q: float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    q = float(np.clip(q, 1e-300, 1.0 - 1e-300))
    with np.errstate(divide="ignore", invalid="ignore"):
        left = np.where(p > 0.0, p * np.log(np.where(p > 0.0, p, 1.0) / q), 0.0)
        right = np.where(
            p < 1.0,
            (1.0 - p) * np.log(np.where(p < 1.0, 1.0 - p, 1.0) / (1.0 - q)),
            0.0,
        )
    return left + right


def kt_regret_binary(n: int) -> np.ndarray:
    r"""The Krichevsky-Trofimov regret ``log P_ML - log P_KT`` at each count ``s``.

    The KT mixture is ``Beta(1/2, 1/2)``-averaged, so for a sequence of ``n``
    observations with ``s`` ones it depends on the sample only through ``s``:

        log P_KT = lgamma(s + 1/2) + lgamma(n - s + 1/2) - lgamma(n + 1) - log(pi).

    Returned as an array over ``s = 0 .. n``. The same regret is subtracted at
    every count of the lattice by the exact member, and charged at the observed
    count by :func:`conf_fiber.bounded_mean_interval` at the Markov threshold.

    Examples
    --------
    >>> import numpy as np
    >>> r = kt_regret_binary(100)
    >>> r.shape
    (101,)
    >>> bool(r[50] > 0)          # the mixture pays to not know the bet
    True
    """
    n = int(n)
    if n < 1:
        msg = f"n must be a positive integer; got {n!r}."
        raise ValueError(msg)
    s = np.arange(n + 1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ml = np.where(s > 0.0, s * np.log(np.where(s > 0.0, s / n, 1.0)), 0.0) + np.where(
            s < n, (n - s) * np.log(np.where(s < n, (n - s) / n, 1.0)), 0.0
        )
    log_kt = gammaln(s + 0.5) + gammaln(n - s + 0.5) - gammaln(n + 1.0) - np.log(np.pi)
    return log_ml - log_kt


def lattice_logwealth(n: int, m: float, regret: np.ndarray | None = None) -> np.ndarray:
    """Terminal log-wealth ``n * kl(s/n, m) - R(n, s)`` at every count ``s``.

    Examples
    --------
    >>> import numpy as np
    >>> lk = lattice_logwealth(100, 0.3)
    >>> lk.shape
    (101,)
    >>> bool(np.argmin(lk) == 30)      # cheapest at the candidate's own mean
    True
    """
    n = int(n)
    r = kt_regret_binary(n) if regret is None else np.asarray(regret, dtype=np.float64)
    s = np.arange(n + 1, dtype=np.float64)
    return n * _kl_bernoulli(s / n, m) - r


def exact_threshold_binary(
    n: int, m: float, alpha: float, regret: np.ndarray | None = None
) -> float:
    """The smallest attained log-wealth whose upper tail under ``Bin(n, m)`` is ``<= alpha``.

    Exact by enumeration: no Monte Carlo, no bound. Ties are grouped at
    :data:`TIE_TOL` and their tails compared together, which is what makes the
    returned value a valid level-``alpha`` threshold (see the module docstring).

    The candidate set is the terminal row only. A value attained solely at some
    ``t < n`` defines the same acceptance set as the next terminal value above
    it, so admitting it changes which representative is reported and overstates
    the recovered nats.

    Examples
    --------
    >>> t = exact_threshold_binary(100, 0.5, 0.05)
    >>> bool(t < 2.995732)      # strictly below the granted budget log(1/alpha)
    True
    """
    n = int(n)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    lk = lattice_logwealth(n, m, regret)
    pmf = binom.pmf(np.arange(n + 1), n, m)

    order = np.argsort(-lk, kind="stable")          # descending log-wealth
    lk_desc, pmf_desc = lk[order], pmf[order]
    tail = np.cumsum(pmf_desc)

    # A value's tail is the cumulative mass through the LAST member of its tie
    # group, so a split pair is never scored on half of itself.
    is_group_end = np.empty(lk_desc.size, dtype=bool)
    is_group_end[:-1] = np.diff(lk_desc) < -TIE_TOL
    is_group_end[-1] = True

    ok = is_group_end & (tail <= alpha)
    if not np.any(ok):
        # Even the largest attained value carries tail > alpha: no threshold on
        # this lattice rejects at level alpha, so nothing is excluded.
        return float(np.inf)
    return float(lk_desc[np.max(np.flatnonzero(ok))])
