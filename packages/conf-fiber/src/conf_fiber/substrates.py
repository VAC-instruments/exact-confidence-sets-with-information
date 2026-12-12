"""Substrates: the benchmark noise families of the operator comparison.

Variance spectra (power-law decay, spiked, exactly tied), bounded atom
constructions (commuting with the variance proxy exactly controlled,
GUE-shaped noncommuting, skewed), their exact summaries, and the Gaussian
location family whose cumulant generating operator is known in closed form.
Everything follows the uniform data contract of :mod:`conf_fiber.operator`: plain NumPy in and
out, and randomness explicit -- every sampler takes an ``rng``
(``numpy.random.Generator``); there is no module-level random state.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "decay_spectrum",
    "spiked_spectrum",
    "tied_spectrum",
    "commuting_atoms",
    "shaped_atoms",
    "skewed_atoms",
    "atom_variance_proxy",
    "atom_bound",
    "sample_atom_sums",
    "GaussianFamily",
]


def decay_spectrum(
    d: int, beta: float, *, normalize: str = "max", scale: float = 1.0
) -> np.ndarray:
    """Power-law variance spectrum ``lambda_j proportional to j^{-beta}``.

    ``beta`` is the primary sweep axis of the operator comparison: on a flat
    spectrum the entropic surcharge and the intrinsic dimension agree exactly,
    both returning ``d``, and the functionals separate only away from flatness.

    ``beta = 0`` is the **exactly flat** case and is a pre-registered null:
    ``Gamma_dim = log d`` by algebra, the intrinsic dimension is ``d``, and the
    fiber's worst-direction radius is analytically identical to the
    ambient-dimension bound's.  A measured separation there is an
    implementation error, not a finding.

    Parameters
    ----------
    d : int
        Dimension.
    beta : float
        Decay exponent; ``0`` is flat.
    normalize : {"max", "trace"}
        Fix ``||V||`` (so a change in ``beta`` is a change in *shape* and not
        in scale) or fix ``Tr V``.
    scale : float
        The fixed value.
    """
    lam = np.arange(1, d + 1, dtype=float) ** (-float(beta))
    if normalize == "max":
        return scale * lam / lam.max()
    if normalize == "trace":
        return scale * lam / lam.sum()
    raise ValueError(f"normalize must be 'max' or 'trace', got {normalize!r}")


def spiked_spectrum(
    d: int, rank: int = 2, *, ratio: float = 100.0, scale: float = 1.0
) -> np.ndarray:
    """Rank-``r`` spiked profile: ``r`` large eigenvalues over a small floor.

    ``ratio`` is the spike-to-floor ratio; the maximum is ``scale``.
    """
    if not 1 <= rank <= d:
        raise ValueError(f"rank must lie in [1, {d}], got {rank}")
    lam = np.full(d, scale / ratio)
    lam[:rank] = scale
    return lam


def tied_spectrum(d: int, multiplicities: Sequence[int], *, scale: float = 1.0) -> np.ndarray:
    """Exactly degenerate spectrum with the given multiplicities.

    Levels are equally spaced on a log scale from ``scale`` down to
    ``scale/10``, each repeated by its multiplicity.  Exact ties are the case
    where eigenvalue functionals lose differentiability, and they must live in
    the *population* spectrum rather than in an artifact of a discrete
    resampling law.
    """
    mult = list(multiplicities)
    if sum(mult) != d:
        raise ValueError(f"multiplicities sum to {sum(mult)}, not d={d}")
    levels = scale * np.logspace(0, -1, len(mult))
    return np.repeat(levels, mult)


def _gue(d: int, rng: np.random.Generator, size: int) -> np.ndarray:
    A = rng.standard_normal((size, d, d)) + 1j * rng.standard_normal((size, d, d))
    return (A + np.conj(np.swapaxes(A, -1, -2))) / 2.0


def commuting_atoms(
    d: int, spectrum: np.ndarray, K: int, rng: np.random.Generator, *, basis: np.ndarray | None = None
) -> np.ndarray:
    """Atoms that commute, with the variance proxy **exactly** the given spectrum.

    ``A_k = sum_j eps_{kj} sqrt(lambda_j) P_j`` over a fixed orthonormal frame,
    with the signs ``eps`` balanced in each coordinate.  Then ``A_k^2 = V``
    exactly for every ``k``, so ``E W^2 = diag(spectrum)`` with no fluctuation,
    and ``sum_k A_k = 0`` exactly, so the atoms are exactly centered.

    Exact control is what the flat-spectrum null and the commuting cross-check
    need: the operator identity must reduce to its scalar parent when the
    operators share an eigenbasis, and that reduction is only a clean test if
    the spectrum is exactly what it claims to be.  `shaped_atoms` is the
    noncommuting sibling, whose realized spectrum only tracks the target.

    ``K`` must be even so the signs can balance.
    """
    if K % 2 == 1:
        raise ValueError(f"K must be even so the signs balance exactly, got {K}")
    lam = np.asarray(spectrum, dtype=float)
    if lam.size != d:
        raise ValueError(f"spectrum has {lam.size} entries, expected d={d}")
    eps = np.ones((K, d))
    eps[K // 2 :, :] = -1.0
    for j in range(d):
        eps[:, j] = rng.permutation(eps[:, j])
    diag = eps * np.sqrt(lam)[None, :]
    if basis is None:
        atoms = np.zeros((K, d, d), dtype=complex)
        idx = np.arange(d)
        atoms[:, idx, idx] = diag
        return atoms
    return np.einsum("ij,kj,lj->kil", basis, diag, np.conj(basis))


def shaped_atoms(
    d: int,
    spectrum: np.ndarray,
    K: int,
    rng: np.random.Generator,
    *,
    R: float = 1.0,
) -> dict[str, np.ndarray | float]:
    """Noncommuting bounded atoms whose variance proxy tracks a target spectrum.

    ``A_k = Lambda^{1/2} H_k Lambda^{1/2}`` with ``H_k`` drawn from the
    Gaussian unitary ensemble and ``Lambda = diag(spectrum)``.  Since
    ``E[H M H] = Tr(M) I`` for that ensemble, ``E A^2 = Tr(Lambda) Lambda`` up
    to the fluctuation of a finite ``K``, so the realized variance spectrum is
    proportional to the target while the atoms genuinely do not commute.  The
    atoms are centered exactly (the shaping map is linear, so centering the
    ``H_k`` centers the ``A_k``) and rescaled so ``max_k ||A_k|| = R``.

    The **realized** spectrum is returned and is what should be reported: the
    target is a knob, the realized decay is the measurement.

    Returns
    -------
    dict
        ``atoms`` ``(K, d, d)``, ``variance_proxy`` ``E W^2``,
        ``variance_spectrum``, ``bound`` (``max_k ||A_k||``),
        ``sigma2`` (``||E W^2||``), ``intrinsic_dimension``, and
        ``centering_residual`` (``||sum_k A_k||_F``, which must be at float64
        noise).
    """
    lam = np.asarray(spectrum, dtype=float)
    if lam.size != d:
        raise ValueError(f"spectrum has {lam.size} entries, expected d={d}")
    root = np.sqrt(lam)
    H = _gue(d, rng, K)
    H = H - H.mean(axis=0)
    atoms = root[None, :, None] * H * root[None, None, :]
    atoms = atoms - atoms.mean(axis=0)
    s = float(np.abs(np.linalg.eigvalsh(atoms)).max())
    atoms = atoms / s * R
    return _atom_summary(atoms)


def skewed_atoms(
    d: int, K: int, rng: np.random.Generator, *, R: float = 1.0, boost: float = 6.0
) -> dict[str, np.ndarray | float]:
    """Bounded atoms with one dominant direction -- a strongly anisotropic profile.

    ``K`` Gaussian-unitary-ensemble draws with the first scaled by ``boost``,
    then centered and rescaled so ``max_k ||A_k|| = R``.  The result is far
    from Gaussian and far from isotropic, which is the regime where a
    two-moment surrogate cannot see the shape the exact cumulant generating
    operator sees.

    This reproduces the construction the pre-commission volume measurement used
    and is retained so those anchors remain checkable.
    """
    base = _gue(d, rng, K)
    base[0] *= boost
    atoms = base - base.mean(axis=0)
    s = float(np.abs(np.linalg.eigvalsh(atoms)).max())
    atoms = atoms / s * R
    return _atom_summary(atoms)


def _atom_summary(atoms: np.ndarray) -> dict[str, np.ndarray | float]:
    V = np.einsum("kij,kjl->il", atoms, atoms) / atoms.shape[0]
    spec = np.linalg.eigvalsh(V)
    return {
        "atoms": atoms,
        "variance_proxy": V,
        "variance_spectrum": spec,
        "bound": float(np.abs(np.linalg.eigvalsh(atoms)).max()),
        "sigma2": float(spec.max()),
        "intrinsic_dimension": float(spec.sum() / spec.max()),
        "centering_residual": float(np.linalg.norm(atoms.sum(axis=0), "fro")),
    }


def atom_variance_proxy(atoms: np.ndarray) -> np.ndarray:
    """``E W^2 = (1/K) sum_k A_k^2`` for a uniform atom law -- exact, not estimated."""
    atoms = np.asarray(atoms)
    return np.einsum("kij,kjl->il", atoms, atoms) / atoms.shape[0]


def atom_bound(atoms: np.ndarray) -> float:
    """``R = max_k ||A_k||``, the almost-sure operator-norm bound -- exact."""
    return float(np.abs(np.linalg.eigvalsh(np.asarray(atoms))).max())


def sample_atom_sums(
    atoms: np.ndarray, n: int, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw ``size`` independent copies of ``S_n = sum_{t=1}^n W_t``, ``W`` uniform on the atoms.

    Sampling multinomial *counts* over the ``K`` atoms and contracting is exact
    -- the count vector is precisely the law of how often each atom appears in
    ``n`` independent uniform draws -- and it avoids materialising an
    ``(size, n, d, d)`` array, which at ``size = 2e4``, ``n = 10``, ``d = 20``
    would be over a gigabyte.

    Returns
    -------
    ndarray, shape (size, d, d)
    """
    atoms = np.asarray(atoms)
    K, d = atoms.shape[0], atoms.shape[-1]
    counts = rng.multinomial(n, np.full(K, 1.0 / K), size=size).astype(float)
    return (counts @ atoms.reshape(K, d * d)).reshape(size, d, d)


@dataclass(frozen=True)
class GaussianFamily:
    """A Gaussian location-model noise family with an **exact** cumulant generating operator.

    ``W = sum_j g_j sqrt(lambda_j) P_j`` over a fixed orthonormal frame, with
    ``g`` standard normal.  The generators ``P_j`` commute, which is what makes

        log E e^{eta W} = (eta^2 / 2) V,     V = sum_j lambda_j P_j

    hold **exactly**; for noncommuting generators no such closed form is
    available, and the construction requires the cumulant generating operator
    to be known rather than merely finite.  The law of ``S_n`` is exactly known
    too, which is what lets the exactly-calibrated ball of
    `radius_exact_gaussian_ball` exist for this family.

    Attributes
    ----------
    spectrum : ndarray, shape (d,)
        The variance spectrum ``lambda_j``.
    basis : ndarray or None
        Unitary whose columns carry the frame; ``None`` means the standard
        basis, in which everything is diagonal.
    """

    spectrum: np.ndarray
    basis: np.ndarray | None = None

    @property
    def d(self) -> int:
        return int(np.asarray(self.spectrum).size)

    @property
    def variance_proxy(self) -> np.ndarray:
        """``V = E W^2``, exact."""
        lam = np.asarray(self.spectrum, dtype=float)
        if self.basis is None:
            return np.diag(lam).astype(complex)
        return self.basis @ np.diag(lam).astype(complex) @ np.conj(self.basis.T)

    def cgf(self, eta: float) -> np.ndarray:
        """``log E e^{eta W} = (eta^2 / 2) V``, exact in closed form."""
        return (eta * eta / 2.0) * self.variance_proxy

    def sample_sums(self, n: int, size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``size`` independent copies of ``S_n``, exactly.

        ``S_n`` is diagonal in the family's own frame with entries
        ``sqrt(n lambda_j) z_j``, ``z`` standard normal, so no eigen-solve is
        involved and the draw is exact rather than approximate.
        """
        lam = np.asarray(self.spectrum, dtype=float)
        z = rng.standard_normal(size=(size, lam.size)) * np.sqrt(n * lam)
        if self.basis is None:
            out = np.zeros((size, lam.size, lam.size), dtype=complex)
            idx = np.arange(lam.size)
            out[:, idx, idx] = z
            return out
        return np.einsum("ij,kj,lj->kil", self.basis, z, np.conj(self.basis))
