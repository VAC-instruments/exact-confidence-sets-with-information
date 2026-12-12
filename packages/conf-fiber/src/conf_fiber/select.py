"""One call, one question: :func:`confidence_interval`.

The rest of this library asks you to pick a family, a member and a threshold.
That is the right interface for someone who knows which they want, and the wrong
one for someone who has an array and a level. This module is the second
interface, and it is built on one principle:

    **the only question the data cannot answer is asked; everything else is
    inferred, and the reason for each inference is given.**

The question is ``look``. Whether you will read the interval once at a sample
size fixed in advance, or monitor it as data arrive, decides which guarantee you
need, and no amount of staring at ``x`` reveals it. It has no default: the two
answers differ in width by a factor that depends on the data and on ``n`` (1.61
on 30 successes in 100 at ``alpha = 0.05``), and picking one silently is how a
library ends up shipping a member whose record belongs to a different one.

What is inferred, and what it is inferred from
----------------------------------------------
======================  ==========================================  =============
data                    ``look="once"``                             ``look="monitored"``
======================  ==========================================  =============
``{0, 1}``              exact lattice threshold                     Markov, Ville
``[0, 1]``              extremal two-point bet                      Markov, Ville
real-valued             refused: needs a known ``sigma``            refused
======================  ==========================================  =============

Every route returns the best member **this library has** for its regime.
:attr:`Recommendation.cost` is reserved for a better member known to exist and
not implemented here; no route fills it in this release, and
``test_no_route_fills_cost`` pins that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .betting import extremal_two_point_interval
from .interval import Interval, bounded_mean_interval
from .lattice import is_binary

__all__ = ["confidence_interval", "Recommendation"]


@dataclass(frozen=True)
class Recommendation:
    """An interval, the member that produced it, and why it was chosen.

    Attributes
    ----------
    interval : Interval
        The interval itself. ``.lower``, ``.upper``, ``.as_tuple()``.
    member : str
        Which member of the family ran.
    why : str
        The inference that selected it, in one line.
    cost : str
        Reserved for a better member known to exist and not implemented here; no
        route fills it in this release.
    unspent_nats : float or None
        How many more nats the Markov-threshold member is granted than this
        one, ``markov.budget_nats - interval.budget_nats``. On binary data read
        once, this is the regret realized by the Krichevsky-Trofimov mixture at
        the observed count ``s``, ``kt_regret_binary(n)[s]``, up to
        floating-point rounding, since the field is computed as a difference of
        two budgets. Every other route leaves the field ``None``.
        Both budgets are granted thresholds. Neither is the log-wealth
        realized by a particular sample.
    """

    interval: Interval
    member: str
    why: str
    cost: str
    unspent_nats: float | None = None

    @property
    def lower(self) -> float:
        return self.interval.lower

    @property
    def upper(self) -> float:
        return self.interval.upper

    def as_tuple(self) -> tuple[float, float]:
        """``(lower, upper)``, for code that expects a plain pair."""
        return self.interval.as_tuple()

    def __repr__(self) -> str:  # pragma: no cover - presentation only
        tail = f" | cost: {self.cost}" if self.cost else ""
        return (
            f"Recommendation([{self.lower:.6g}, {self.upper:.6g}], "
            f"member={self.member!r}{tail})"
        )


def confidence_interval(
    x: np.ndarray,
    alpha: float = 0.05,
    *,
    look: str | None = None,
    rng: np.random.Generator | None = None,
) -> Recommendation:
    """A confidence interval for the mean of ``x``, with the member chosen for you.

    Parameters
    ----------
    x : ndarray, shape (n,)
        Observations. ``{0, 1}`` and ``[0, 1]`` are supported; real-valued data
        needs a known scale and is referred to :func:`conf_fiber.interval`.
    alpha : float, optional
    look : {"once", "monitored"}
        Required, and deliberately without a default. ``"once"`` means the
        sample size was fixed in advance and the interval is read once;
        ``"monitored"`` means it may be read as data arrive, at a stopping time,
        or at a level chosen after seeing it.
    rng : numpy.random.Generator, optional
        Only consulted on general ``[0, 1]`` data read once, where the member
        selected inverts at a randomized threshold and the set is therefore a
        random one. Pass a generator to make the call reproducible.

    Returns
    -------
    Recommendation

    Raises
    ------
    ValueError
        If ``look`` is absent, naming both guarantees; if the data is not
        bounded in ``[0, 1]``; or if ``look="once"`` and the data is binary
        with more than ``10**8`` observations, the limit of
        ``bounded_mean_interval(threshold="exact")``.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.concatenate([np.ones(30), np.zeros(70)])
    >>> rec = confidence_interval(x, 0.05, look="once")
    >>> rec.member
    'exact lattice threshold'
    >>> bool(rec.lower < 0.3 < rec.upper)
    True

    Monitoring costs width:

    >>> seq = confidence_interval(x, 0.05, look="monitored")
    >>> bool(seq.interval.half_width > rec.interval.half_width)
    True
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        msg = "x must contain at least one observation."
        raise ValueError(msg)
    if not np.all(np.isfinite(x)):
        msg = "x contains non-finite values; remove or impute them before asking for an interval."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
        raise ValueError(msg)

    if look is None:
        msg = (
            "confidence_interval needs look='once' or look='monitored', and has no "
            "default because the two answers guarantee different things and neither "
            "dominates.\n"
            "  look='once'      -- the sample size was fixed in advance and you read "
            "the interval once. Coverage is at least 1 - alpha, at this level and this n.\n"
            "  look='monitored' -- you may read it as data arrive, stop when it looks "
            "good, or pick the level afterwards. Coverage holds at every level and "
            "every sample size (Ville).\n"
            "  the monitored interval is wider, by a factor that depends on the data "
            "and on n."
        )
        raise ValueError(msg)
    if look not in ("once", "monitored"):
        msg = f"look must be 'once' or 'monitored'; got {look!r}."
        raise ValueError(msg)

    if np.any(x < 0.0) or np.any(x > 1.0):
        lo, hi = float(x.min()), float(x.max())
        msg = (
            f"confidence_interval covers bounded observations in [0, 1]; this sample "
            f"spans [{lo:.6g}, {hi:.6g}].\n"
            "  - If the data has a known range [a, b], rescale it to [0, 1] and "
            "rescale the returned interval back.\n"
            "  - If the data is real-valued with a KNOWN standard deviation, use "
            "conf_fiber.interval(x, alpha, sigma=...).\n"
            "  - If the scale is unknown, this library has no valid member for you "
            "yet. Substituting an estimate forfeits the guarantee, and was measured "
            "to cover 0.348 at nominal 0.95 in the worst cell of a 75-configuration "
            "sweep."
        )
        raise ValueError(msg)

    binary = is_binary(x)

    if look == "monitored":
        iv = bounded_mean_interval(x, alpha, threshold="markov")
        return Recommendation(
            interval=iv,
            member="mixture at the granted budget, Ville",
            why=(
                "monitoring requires a guarantee that holds at every sample size, "
                "which only the granted budget provides"
            ),
            cost="",
            unspent_nats=None,
        )

    if binary:
        iv = bounded_mean_interval(x, alpha, threshold="exact")
        markov = bounded_mean_interval(x, alpha, threshold="markov")
        return Recommendation(
            interval=iv,
            member="exact lattice threshold",
            why=(
                "binary observations at a fixed sample size: the null law of the "
                "statistic is a binomial pushforward, so the threshold is exact by "
                "enumeration"
            ),
            cost="",
            unspent_nats=float(markov.budget_nats - iv.budget_nats),
        )

    iv = extremal_two_point_interval(x, alpha, randomized=True, rng=rng)
    return Recommendation(
        interval=iv,
        member="extremal two-point bet, randomized inversion",
        why=(
            "general [0, 1] observations at a fixed sample size: no exact threshold "
            "exists, so the budget is spent by the bet instead. Matching the candidate "
            "mean and the predictable variance pins the extreme point of the moment "
            "class, and the betting fraction is the exact finite difference of its "
            "conditional rejection probability. Validity is by construction, so no "
            "certificate is needed; the set is randomized, so pass rng= to reproduce it"
        ),
        cost="",
        unspent_nats=None,
    )
