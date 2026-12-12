"""The fiber: a confidence set as the sublevel set of an e-process.

    C(alpha) = { theta : log E(theta) < budget }

This is the operation the whole library is about, and it is one function:
:func:`invert_eprocess` takes any parameterized e-process and any grid of
candidate parameters, and returns the members whose accumulated log-evidence
has not exceeded the budget.

It is deliberately grid-based rather than closed-form, because the closed forms
exist only for particular families and the point of the object is that it does
not care which family you brought. Where a closed form *does* exist
(:func:`conf_fiber.interval` on Gaussian data) the library uses it and says so.

The duality this implements is the field's own: a level-alpha e-CI is by
definition ``C(alpha) = {theta : E(theta, alpha) < 1/alpha}`` (Ramdas & Wang,
*Hypothesis Testing with E-values*, Definition 13.1), and the sequential form
``C_t = {theta : E_t^theta < 1/alpha}`` is its Chapter 13.1 construction. What
this library adds is the accounting on top: what the set spends, and what it
leaves unspent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from .eprocess import EProcess
from .threshold import budget_nats

if TYPE_CHECKING:  # pragma: no cover
    from numpy.typing import NDArray

__all__ = ["Fiber", "invert_eprocess"]

ThresholdRule = Literal["markov", "exhausted"]


@dataclass(frozen=True)
class Fiber:
    """A sublevel set of an e-process, with the ledger that produced it.

    Attributes
    ----------
    grid : ndarray, shape (m,) or (m, d)
        The candidate parameters that were evaluated.
    log_evidence : ndarray, shape (m,)
        ``log E(theta)`` at each candidate, in nats.
    members : ndarray of bool, shape (m,)
        Whether each candidate is in the set.
    budget : float
        ``log(1 / alpha)`` plus any surcharge, in nats: the ceiling
        ``log_evidence`` is compared against.
    alpha : float
        The level the budget was derived from.
    rule : str
        Which threshold rule produced the budget.
    contiguous : bool
        Whether the accepted candidates form a single run along the grid. On a
        1-D grid ``lower``/``upper`` summarize the set exactly when this is
        ``True``; a ``False`` means the accepted set is disconnected, which is
        permitted by the inversion.

    Notes
    -----
    ``grid`` is exhaustive: a candidate that was never evaluated is not
    "outside the set", it is unknown. Widen or refine the grid rather than
    reading absence as exclusion.
    """

    grid: NDArray[np.float64]
    log_evidence: NDArray[np.float64]
    members: NDArray[np.bool_]
    budget: float
    alpha: float
    rule: str
    contiguous: bool

    @property
    def lower(self) -> float:
        """Smallest accepted candidate (1-D grids only)."""
        return float(self._accepted_1d().min())

    @property
    def upper(self) -> float:
        """Largest accepted candidate (1-D grids only)."""
        return float(self._accepted_1d().max())

    @property
    def width(self) -> float:
        """``upper - lower`` (1-D grids only)."""
        return self.upper - self.lower

    def interval(self) -> tuple[float, float]:
        """``(lower, upper)`` (1-D grids only)."""
        return self.lower, self.upper

    @property
    def unspent_nats(self) -> NDArray[np.float64]:
        """``budget - log_evidence``: nats still unspent at each candidate.

        Positive inside the set, negative outside. At the boundary it is zero,
        which is the statement that the boundary is where the accumulated
        evidence exactly reaches the budget.
        """
        return self.budget - self.log_evidence

    def _accepted_1d(self) -> NDArray[np.float64]:
        if self.grid.ndim != 1:
            msg = (
                f"lower/upper/width summarize a 1-D grid; this fiber's grid has shape "
                f"{self.grid.shape}. Use .members against .grid for a d-dimensional set."
            )
            raise ValueError(msg)
        if not self.members.any():
            msg = (
                f"the fiber is empty at alpha={self.alpha!r}: every candidate on the grid "
                "spent more than the budget. Widen the grid, or check that the e-process "
                "is centered on the data you think it is."
            )
            raise ValueError(msg)
        return self.grid[self.members]

    def __repr__(self) -> str:  # pragma: no cover - presentation only
        head = f"Fiber(alpha={self.alpha:g}, rule={self.rule!r}, budget={self.budget:.4f} nats"
        if self.grid.ndim == 1 and self.members.any():
            gap = "" if self.contiguous else ", DISCONNECTED"
            return f"{head}, [{self.lower:.6g}, {self.upper:.6g}]{gap})"
        return f"{head}, {int(self.members.sum())}/{self.members.size} members)"


def invert_eprocess(
    e_process: EProcess,
    grid: NDArray[np.float64],
    alpha: float = 0.05,
    *,
    threshold: ThresholdRule | float = "markov",
    surcharge: float = 0.0,
) -> Fiber:
    r"""Invert an e-process into its confidence set: the core operation.

    Parameters
    ----------
    e_process : EProcess
        Any unit-mean e-process over the candidate parameter.
    grid : ndarray, shape (m,) or (m, d)
        Candidate parameters to evaluate. Exhaustive — see :class:`Fiber`.
    alpha : float, optional
        The level. The budget is ``log(1 / alpha)``.
    threshold : {'markov', 'exhausted'} or float, optional
        Default ``'markov'``; name it anyway. ``'markov'`` thresholds at
        ``1/alpha`` and is valid at every level and every sample size for an
        e-process fixed in advance. With a tilt re-tuned to ``n`` and ``alpha``,
        the guarantee holds at that ``n`` and that level only. ``'exhausted'``
        needs the null law of the e-process and is not available generically, so
        passing it raises; supply the threshold yourself as a float instead. A
        float is taken as an explicit threshold ``T`` on the natural (not log)
        scale.
    surcharge : float, optional
        Extra nats added to the budget, in nats. This is where a sequential
        mixture surcharge such as ``0.5 * log(1 + V_n / V_0)`` enters: it is
        additive on the boundary scale.

    Returns
    -------
    Fiber

    Raises
    ------
    ValueError
        If ``threshold='exhausted'`` is requested: this function takes no null law.

    Examples
    --------
    >>> import numpy as np
    >>> from conf_fiber import gaussian_eprocess, invert_eprocess
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(0.0, 1.0, size=400)
    >>> e = gaussian_eprocess(x, sigma=1.0, alpha=0.05)
    >>> f = invert_eprocess(e, np.linspace(-0.5, 0.5, 20001), alpha=0.05, threshold="markov")
    >>> bool(f.lower < 0.0 < f.upper)
    True
    """
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)
    if surcharge < 0.0:
        msg = f"surcharge must be non-negative (it is a cost); got {surcharge!r} nats."
        raise ValueError(msg)

    grid = np.asarray(grid, dtype=np.float64)
    if grid.size == 0:
        msg = "grid must contain at least one candidate parameter."
        raise ValueError(msg)

    if isinstance(threshold, str):
        if threshold == "markov":
            budget = budget_nats(alpha) + surcharge
            rule = "markov"
        elif threshold == "exhausted":
            msg = (
                "threshold='exhausted' needs the null law of this e-process, which is "
                "closed-form only on Gaussian data (see conf_fiber.interval) and a lattice "
                "enumeration on binary data. There is no sound generic substitute: "
                "borrowing the Bernoulli-lattice threshold for general [0, 1] data was "
                "measured to exclude the truth with probability 0.56 against a nominal "
                "0.05. Pass an explicit float threshold if you have derived one."
            )
            raise ValueError(msg)
        else:
            msg = f"threshold must be 'markov', 'exhausted', or a float; got {threshold!r}."
            raise ValueError(msg)
    else:
        t = float(threshold)
        if not t > 0.0:
            msg = f"an explicit threshold must be positive; got {t!r}."
            raise ValueError(msg)
        budget = float(np.log(t)) + surcharge
        rule = "explicit"

    log_e = np.asarray(e_process(grid), dtype=np.float64)
    expected = grid.shape[0] if grid.ndim > 1 else grid.shape
    if log_e.shape != (expected if isinstance(expected, tuple) else (expected,)):
        msg = (
            f"e_process returned shape {log_e.shape} for a grid of shape {grid.shape}; "
            "expected one log-evidence value per candidate."
        )
        raise ValueError(msg)

    members = log_e < budget
    idx = np.flatnonzero(members)
    contiguous = bool(idx.size > 0 and idx.size == (idx[-1] - idx[0] + 1))

    return Fiber(
        grid=grid,
        log_evidence=log_e,
        members=members,
        budget=float(budget),
        alpha=float(alpha),
        rule=rule,
        contiguous=contiguous,
    )
