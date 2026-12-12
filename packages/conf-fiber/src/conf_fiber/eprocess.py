"""The one object: a nonnegative, unit-mean process indexed by the candidate
parameter, carried in **log space** because nats are the unit of account.

Every construction in this library except the BCa bootstrap of
:mod:`conf_fiber.resample` produces one of these, and everything
downstream — the fiber, the coverage identity, the pooling, the audit — takes
only this. The generating family changes; the object does not.

The unit-mean property is the precondition for the coverage identity: the
tilted measure ``dQ*/dP = E`` is a probability measure only if ``E[E] = 1``.
:meth:`EProcess.check_mean_one` is the audit, and it is worth running on any
hand-rolled construction before trusting a coverage number that came out of it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .cgf import CGF

if TYPE_CHECKING:  # pragma: no cover
    from numpy.typing import NDArray

__all__ = ["EProcess", "from_cgf", "gaussian_eprocess", "MeanOneReport"]


@dataclass(frozen=True)
class MeanOneReport:
    """What :meth:`EProcess.check_mean_one` found.

    Attributes
    ----------
    mean : float
        Monte-Carlo estimate of ``E_theta[E(theta)]``. Should be 1.
    stderr : float
        Standard error of that estimate.
    z : float
        ``(mean - 1) / stderr``. Large magnitude means the construction is not
        an e-process at all, and nothing downstream of it holds.
    ok : bool
        Whether ``|z| <= 4``.
    """

    mean: float
    stderr: float
    z: float
    ok: bool


@dataclass(frozen=True)
class EProcess:
    """A unit-mean e-process over the candidate parameter, in log space.

    Parameters
    ----------
    log_evalue : callable
        ``theta -> log E(theta)`` in nats. Must accept an array of candidate
        parameters and return an array of the same leading shape. For a
        ``d``-dimensional parameter, ``theta`` has shape ``(..., d)`` and the
        result has shape ``(...)``.
    name : str
        Short label used in error messages and reports.

    Notes
    -----
    The object is deliberately thin: it is a callable plus a name. It exists so
    that the fiber, the coverage identity and the audit have exactly one type
    to speak to, not so that it can accrete state.
    """

    log_evalue: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    name: str = "e-process"

    def __call__(self, theta: NDArray[np.float64] | float) -> NDArray[np.float64]:
        """``log E(theta)`` in nats."""
        return np.asarray(self.log_evalue(np.asarray(theta, dtype=np.float64)), dtype=np.float64)

    def evalue(self, theta: NDArray[np.float64] | float) -> NDArray[np.float64]:
        """``E(theta)`` on the natural scale. Prefer the log form when comparing
        against a budget; this is for reporting."""
        return np.exp(self(theta))

    def check_mean_one(
        self,
        sampler: Callable[[np.random.Generator], NDArray[np.float64]],
        theta_true: float | NDArray[np.float64],
        *,
        n_draws: int = 20000,
        rng: np.random.Generator | None = None,
    ) -> MeanOneReport:
        """Audit ``E_theta[E(theta_true)] == 1`` by Monte Carlo.

        Parameters
        ----------
        sampler : callable
            ``rng -> dataset``; must draw from the null at ``theta_true``.
        theta_true : float or ndarray
            The parameter the null is centered on.
        n_draws : int, optional
            Number of independent datasets.
        rng : numpy.random.Generator, optional
            Defaults to a fresh default_rng().

        Returns
        -------
        MeanOneReport
        """
        rng = np.random.default_rng() if rng is None else rng
        vals = np.empty(n_draws, dtype=np.float64)
        for i in range(n_draws):
            data = sampler(rng)
            vals[i] = float(np.exp(self.log_evalue_for(data, theta_true)))
        mean = float(vals.mean())
        stderr = float(vals.std(ddof=1) / math.sqrt(n_draws))
        z = (mean - 1.0) / stderr if stderr > 0 else 0.0
        return MeanOneReport(mean=mean, stderr=stderr, z=float(z), ok=bool(abs(z) <= 4.0))

    def log_evalue_for(self, data: NDArray[np.float64], theta: float | NDArray[np.float64]) -> float:
        """Hook for :meth:`check_mean_one` on data-dependent constructions.

        The base implementation ignores ``data`` and evaluates the stored
        callable, which is correct only when the process was built from the same
        dataset. Constructions that need to be rebuilt per dataset override this
        by closing over a builder; see :func:`from_cgf`.
        """
        return float(self(theta))


def from_cgf(
    x: NDArray[np.float64],
    cgf: CGF,
    eta: float,
    *,
    symmetric: bool = True,
    name: str | None = None,
) -> EProcess:
    r"""Build the exponential-tilt e-process from a centered CGF.

    One-sided:

        log E_n(theta; eta) = eta * sum_t (x_t - theta) - n * Lambda(eta)

    Symmetric (the default), the average of the ``+eta`` and ``-eta`` branches:

        E_n^sym = (E_n(theta; eta) + E_n(theta; -eta)) / 2

    Both have mean exactly one under the null: each factor is a compensated
    exponential, and a convex combination of unit-mean martingales is a
    unit-mean martingale.

    Parameters
    ----------
    x : ndarray, shape (n,)
        The observations.
    cgf : callable
        Centered per-observation CGF ``Lambda(eta) -> float``.
    eta : float
        The tilt. Positive.
    symmetric : bool, optional
        Symmetrize. Two-sided sets need this; a one-sided bound does not.
    name : str, optional

    Returns
    -------
    EProcess

    Examples
    --------
    >>> import numpy as np
    >>> from conf_fiber.cgf import gaussian_cgf
    >>> x = np.zeros(100)
    >>> e = from_cgf(x, gaussian_cgf(1.0), eta=0.3)
    >>> float(np.round(e(0.0), 12))     # at the truth with no deviation
    -4.5
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        msg = "x must contain at least one observation."
        raise ValueError(msg)
    if not eta > 0.0:
        msg = f"eta must be positive; got {eta!r}. Use symmetric=True for two-sided sets."
        raise ValueError(msg)

    n = x.size
    total = float(x.sum())
    comp_pos = n * cgf(eta)
    comp_neg = n * cgf(-eta)

    def _log_e(theta: NDArray[np.float64]) -> NDArray[np.float64]:
        theta = np.asarray(theta, dtype=np.float64)
        centered = total - n * theta
        pos = eta * centered - comp_pos
        if not symmetric:
            return pos
        neg = -eta * centered - comp_neg
        return np.logaddexp(pos, neg) - math.log(2.0)

    label = name or (f"symmetric CGF e-process (eta={eta:g})" if symmetric
                     else f"one-sided CGF e-process (eta={eta:g})")
    return EProcess(log_evalue=_log_e, name=label)


def gaussian_eprocess(
    x: NDArray[np.float64],
    sigma: float,
    *,
    alpha: float | None = None,
    eta: float | None = None,
    symmetric: bool = True,
) -> EProcess:
    r"""The Gaussian instance, at the one-sided optimal tilt for a given level.

    With ``eta`` left unset and ``alpha`` supplied, uses
    ``eta* = sqrt(2 log(1/alpha)) / (sigma sqrt(n))``, the tilt that minimizes
    the radius of the one-sided set, at which the symmetric process has the
    closed form ``alpha * cosh(sqrt(2 log(1/alpha)) * Z)`` with
    ``Z = sqrt(n) (xbar - theta) / sigma``.

    Parameters
    ----------
    x : ndarray, shape (n,)
    sigma : float
        Known standard deviation. Positive.
    alpha : float, optional
        Level the tilt is tuned to, at this ``n``. Exactly one of ``alpha``/``eta``.
    eta : float, optional
        An explicit tilt instead.
    symmetric : bool, optional

    Returns
    -------
    EProcess
    """
    from .cgf import gaussian_cgf

    x = np.asarray(x, dtype=np.float64).ravel()
    if (alpha is None) == (eta is None):
        msg = "supply exactly one of alpha (tune the tilt to this level and this n) or eta (fix it)."
        raise ValueError(msg)
    if not sigma > 0.0:
        msg = f"sigma must be positive; got {sigma!r}."
        raise ValueError(msg)
    if eta is None:
        assert alpha is not None
        if not 0.0 < alpha < 1.0:
            msg = f"alpha must lie strictly inside (0, 1); got {alpha!r}."
            raise ValueError(msg)
        eta = math.sqrt(2.0 * -math.log(alpha)) / (sigma * math.sqrt(x.size))
    return from_cgf(x, gaussian_cgf(sigma), eta, symmetric=symmetric,
                    name=f"Gaussian e-process (sigma={sigma:g})")
