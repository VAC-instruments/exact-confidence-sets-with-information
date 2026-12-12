"""Hermitian functional calculus: eigh-based matrix functions and shifted exponentials.

The float64-safe primitives of the operator confidence sets.  Every matrix
function goes through ``numpy.linalg.eigh`` -- never a general-matrix
``expm``/``logm``, whose branch returns non-Hermitian output on inputs that
are Hermitian only to float64 tolerance -- and every shifted exponential
(``e^x - 1``, ``cosh x - 1``) is evaluated in closed form without ever
exponentiating, so a spectrum of several hundred nats costs no accuracy.
Shared by the spectral fiber in :mod:`conf_fiber.operator` and the competitor
bounds in :mod:`conf_fiber.radii`, so the two sides of that comparison run on one
arithmetic.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

__all__ = [
    "assert_hermitian",
    "expmh",
    "logmh",
    "powmh",
    "lse_trace",
]

# Largest/smallest exponent float64 handles without overflow/underflow to zero.
_EXP_CLIP = 700.0
_LOG_FLOOR = 1e-300
_HERM_TOL = 1e-10


def assert_hermitian(A: np.ndarray, *, tol: float = _HERM_TOL, where: str = "") -> None:
    """Raise if ``A`` (or every matrix in a stack) is not Hermitian.

    Checks ``||A - A^*||_F <= tol * max(1, ||A||_F)``.  The relative form keeps
    the test meaningful for operators whose scale is far from one.

    Parameters
    ----------
    A : ndarray, shape (..., d, d)
        Operator or stack of operators.
    tol : float
        Relative Frobenius tolerance.
    where : str
        Call-site label reported in the exception, so a drift is localised to
        the routine that produced it rather than to the one that noticed.
    """
    A = np.asarray(A)
    dev = np.linalg.norm(A - np.conj(np.swapaxes(A, -1, -2)), axis=(-2, -1))
    scale = np.maximum(1.0, np.linalg.norm(A, axis=(-2, -1)))
    bad = np.asarray(dev > tol * scale)
    if bad.any():
        worst = float(np.max(dev / scale))
        msg = f"non-Hermitian input (relative ||A - A^*||_F = {worst:.3e} > {tol:.1e})"
        raise ValueError(f"{msg} at {where}" if where else msg)


def expmh(A: np.ndarray, *, check: bool = True) -> np.ndarray:
    """Matrix exponential of a Hermitian operator, ``e^A``, via ``eigh``.

    Computes ``V diag(exp(clip(w, -700, 700))) V^*`` from the eigendecomposition
    ``A = V diag(w) V^*``.  Eigenvalues are clipped before exponentiation
    because the trace exponential of a ``d``-dimensional operator overflows
    float64 as soon as the spectrum reaches ~710 nats, which happens at modest
    ``n * eta`` in this construction.  Use `lse_trace` when only
    ``log Tr e^A`` is wanted -- it never forms ``e^A`` at all.
    """
    if check:
        assert_hermitian(A, where="expmh")
    w, V = np.linalg.eigh(A)
    return V @ (np.exp(np.clip(w, -_EXP_CLIP, _EXP_CLIP))[..., None] * np.conj(np.swapaxes(V, -1, -2)))


def logmh(A: np.ndarray, *, check: bool = True) -> np.ndarray:
    """Matrix logarithm of a positive-definite Hermitian operator, via ``eigh``.

    Computes ``V diag(log(max(w, 1e-300))) V^*``.  The floor keeps a numerically
    zero eigenvalue from producing ``-inf``; a genuinely singular input is a
    caller error, and the floor is a guard rather than a license.
    """
    if check:
        assert_hermitian(A, where="logmh")
    w, V = np.linalg.eigh(A)
    return V @ (np.log(np.clip(w, _LOG_FLOOR, None))[..., None] * np.conj(np.swapaxes(V, -1, -2)))


def powmh(A: np.ndarray, p: float, *, check: bool = True) -> np.ndarray:
    """Real power ``A^p`` of a positive-semidefinite Hermitian operator."""
    if check:
        assert_hermitian(A, where="powmh")
    w, V = np.linalg.eigh(A)
    return V @ (np.power(np.clip(w, 0.0, None), p)[..., None] * np.conj(np.swapaxes(V, -1, -2)))


def lse_trace(A: np.ndarray, *, check: bool = True) -> float:
    """``log Tr e^A`` for Hermitian ``A``, by a shifted log-sum-exp.

    Equals ``m + log sum_j exp(w_j - m)`` with ``w`` the spectrum and
    ``m = max_j w_j``.  Never forms ``e^A``, so it is exact in the regime where
    a direct ``Tr expm`` overflows.
    """
    if check:
        assert_hermitian(A, where="lse_trace")
    return float(logsumexp(np.linalg.eigvalsh(A)))


# -- Primitives for the phi-substituted reference e^x - x - 1 ---------------
#
# Every one of these is a *shifted* exponential: ``e^x - 1`` or
# ``cosh x - 1``.  Forming the unshifted quantity and subtracting is
# catastrophic at small argument (the whole point of the substitution is that
# the shifted quantity vanishes there, so the subtraction cancels every
# significant digit) and overflows at large argument.  Both ends are handled
# in closed form below, and nothing here ever exponentiates.

def _log_expm1(x: np.ndarray | float) -> np.ndarray:
    """``log(e^x - 1)`` for ``x > 0``, accurate at both ends.

    Uses ``e^x - 1 = e^x (1 - e^{-x})``, so
    ``log(e^x - 1) = x + log(-expm1(-x))``.  For large ``x`` the second term
    tends to zero and the result is ``x``; for small ``x`` it tends to
    ``log x``.  ``numpy.expm1`` supplies ``1 - e^{-x}`` without cancellation,
    which ``1 - np.exp(-x)`` does not below ``x ~ 1e-8``.
    """
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore"):
        return x + np.log(-np.expm1(-x))


def _log_cosh_minus_one(x: np.ndarray | float) -> np.ndarray:
    """``log(cosh x - 1)``, accurate at both ends and free of overflow.

    Uses the half-angle identity ``cosh x - 1 = 2 sinh^2(x/2)`` -- **not**
    ``2 sinh^2(x)``, which is a different function and inflates the statistic
    by a factor that presents as a suspiciously exact ratio rather than as an
    error.  Expanding ``log(2 sinh^2(u/2))`` with ``u = |x|`` gives

        log(cosh x - 1) = u + 2 log(-expm1(-u)) - log 2,

    which is ``log(u^2 / 2)`` as ``u -> 0`` and ``u - log 2`` as ``u -> inf``.
    Nothing is exponentiated, so a spectrum of several hundred nats -- where
    ``np.cosh`` overflows to ``inf`` and the overflow presents as a spurious
    convexity violation -- costs no accuracy at all.

    Returns ``-inf`` at ``x = 0``: the shifted statistic is exactly zero there,
    which is the arithmetic content of the floor being gone.
    """
    u = np.abs(np.asarray(x, dtype=float))
    with np.errstate(divide="ignore"):
        return u + 2.0 * np.log(-np.expm1(-u)) - np.log(2.0)


def _log_trace_expm1(spec: np.ndarray, *, where: str = "") -> float:
    """``log( Tr e^A - d ) = log sum_j (e^{w_j} - 1)`` from the spectrum ``w``.

    The summands are **signed**: ``e^{w} - 1 < 0`` wherever ``w < 0``, so this
    is not a log-sum-exp.  The positive part is accumulated in the log domain
    (it is the part that can overflow), the negative part directly (each term
    lies in ``(-1, 0]``, so the whole of it is bounded by the number of
    nonpositive eigenvalues), and the two are combined by ``log1p``.

    The total is positive for any mean-zero noise law: Lieb's bound gives
    ``Tr e^{A_n} >= E Tr e^{eta S_n}``, and ``Tr e^M >= Tr e^{E M}`` gives
    ``E Tr e^{eta S_n} >= d``.  A nonpositive total therefore means the caller
    supplied a spectrum that is not a cumulant generating operator of a
    centered law, and is raised rather than returned as ``nan``.
    """
    spec = np.asarray(spec, dtype=float)
    if spec.size == 0:
        raise ValueError(f"empty spectrum at {where}" if where else "empty spectrum")
    pos, nonpos = spec[spec > 0.0], spec[spec <= 0.0]
    tail = f" at {where}" if where else ""
    if pos.size == 0:
        raise ValueError(
            f"Tr e^A - d <= 0{tail}: every eigenvalue of A is nonpositive, so A is "
            "not the cumulant generating operator of a centered law"
        )
    log_pos = float(logsumexp(_log_expm1(pos)))
    if nonpos.size == 0:
        return log_pos
    deficit = float(-np.expm1(nonpos).sum())  # in [0, nonpos.size)
    if deficit <= 0.0:
        return log_pos
    log_def = float(np.log(deficit))
    if log_def >= log_pos:
        raise ValueError(
            f"Tr e^A - d <= 0{tail}: the negative eigenvalues of A account for "
            f"{np.exp(log_def):.6e}, at or above the positive part "
            f"{np.exp(log_pos):.6e}"
        )
    return float(log_pos + np.log1p(-np.exp(log_def - log_pos)))
