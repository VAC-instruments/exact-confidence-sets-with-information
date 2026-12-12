"""The ambient-dimension factor of matrix concentration, replaced by a surcharge bounded by an entropy.

The matrix concentration inequalities all carry a factor of the ambient
dimension: matrix Bernstein's bound is the scalar one with a ``d`` in front, so
its radius grows like ``sqrt(2 sigma^2 log(d / alpha))`` and every unused
direction charges the estimate whether or not any noise lives there.

Spending the budget across noncommuting directions replaces that factor with a
quantity that measures how many directions actually carry noise. The dimensional
surcharge

    Gamma_dim(A) = log Tr e^A - lambda_max(A)

lies in ``[0, log d]``. It equals ``log d`` exactly when the spectrum is flat --
which is the pre-registered null: on a flat profile the fiber and the
ambient-dimension bound agree analytically, and a measured separation there
would be an implementation error rather than a finding. Off flatness it is
strictly smaller, and it is bounded by the entropy of the Gibbs state
``e^A / Tr e^A``, which it equals on a flat spectrum.

Two demonstrations below:

* the surcharge against ``log d`` as the variance spectrum decays, including the
  flat null where the two must coincide;
* the fiber's worst-direction radius against matrix Bernstein at the same level
  and the same substrate, on atoms with an exactly known variance proxy and an
  exact almost-sure norm bound, so the comparison hands the baseline its best
  inputs rather than estimated ones.

The tilt is chosen by minimizing the radius over a grid fixed in advance, never
re-tuned per draw.

CPU only, under a minute.
"""

from __future__ import annotations

import numpy as np

from conf_fiber import operator as op

ALPHA = 0.05
SEED = 20260814
K_ATOMS = 8
ETA_GRID = np.geomspace(0.02, 40.0, 60)


def surcharge_is_an_entropy() -> None:
    """``Gamma_dim`` equals ``log d`` on a flat spectrum and falls away from it."""
    print("The dimensional surcharge against the ambient-dimension factor")
    print(f"  {'d':>4}  {'decay beta':>10}  {'Gamma_dim':>10}  {'log d':>8}  {'ratio':>7}")
    for d in (8, 32):
        for beta in (0.0, 0.5, 1.0, 2.0):
            spectrum = op.decay_spectrum(d, beta, normalize="max", scale=1.0)
            gamma = op.gamma_dim_from_spectrum(spectrum)
            log_d = float(np.log(d))
            flag = "   <- flat: equal by algebra" if beta == 0.0 else ""
            print(
                f"  {d:>4}  {beta:>10.1f}  {gamma:>10.6f}  {log_d:>8.6f}  "
                f"{gamma / log_d:>6.3f}{flag}"
            )
    print(
        "  The surcharge is bounded by the entropy of the Gibbs state of the\n"
        "  spectrum. A decaying profile pulls the charge below log d."
    )
    print()


def _fiber_radius_over_tilts(atoms: np.ndarray, d: int, n: int, threshold: float) -> tuple[float, float]:
    """Minimize the worst-direction radius over the fixed tilt grid.

    Returns ``(radius, eta)``. Both normalizers are computed and both are passed:
    the construction is symmetrized, and supplying only the positive one silently
    changes the statistic.
    """
    best_radius, best_eta = np.inf, np.nan
    # The grid deliberately runs past the useful range, so the largest tilts
    # overflow the matrix exponential. Those cells return a non-finite radius and
    # are discarded below; the overflow is expected rather than a failure.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for eta in ETA_GRID:
            log_z_pos = op.lse_trace(n * op.atom_cgf(atoms, float(eta)))
            log_z_neg = op.lse_trace(n * op.atom_cgf(atoms, -float(eta)))
            radius = op.worst_direction_radius(
                d, n, float(eta), threshold, log_z_pos, log_z_neg
            )
            if np.isfinite(radius) and 0.0 < radius < best_radius:
                best_radius, best_eta = float(radius), float(eta)
    if not np.isfinite(best_radius):
        raise RuntimeError("no tilt on the fixed grid gave a finite positive radius")
    return best_radius, best_eta


def fiber_against_matrix_bernstein() -> None:
    """The exact fiber's reach against the historical baseline, same substrate."""
    rng = np.random.default_rng(SEED)
    threshold = float(np.log(1.0 / ALPHA))

    print(f"Worst-direction radius against matrix Bernstein, alpha = {ALPHA}")
    print(
        f"  {'d':>4} {'beta':>5} {'n':>5}  {'fiber':>9}  {'m.Bernstein':>12}  "
        f"{'ratio':>7}  {'eta*':>7}"
    )
    for d in (8, 32):
        for beta in (0.0, 1.0, 2.0):
            spectrum = op.decay_spectrum(d, beta, normalize="max", scale=1.0)
            atoms = op.commuting_atoms(d, spectrum, K_ATOMS, rng)
            variance = op.atom_variance_proxy(atoms)
            sigma2 = float(np.linalg.eigvalsh(variance).max())
            norm_bound = op.atom_bound(atoms)
            for n in (50, 500):
                radius, eta = _fiber_radius_over_tilts(atoms, d, n, threshold)
                baseline = op.radius_matrix_bernstein(d, n, sigma2, norm_bound, ALPHA)
                print(
                    f"  {d:>4} {beta:>5.1f} {n:>5}  {radius:>9.5f}  "
                    f"{baseline.radius:>12.5f}  {baseline.radius / radius:>6.2f}x  "
                    f"{eta:>7.3f}"
                )
    print(
        "  At beta = 0 the spectrum is flat, the surcharge is exactly log d, and the\n"
        "  two constructions converge: the residual gap at n = 50 is the baseline's\n"
        "  bounded-range correction, and it shrinks as n grows. Away from flatness the\n"
        "  baseline keeps charging log d while the fiber charges at most the entropy, and the\n"
        "  separation persists at every n."
    )
    print()


def main() -> None:
    surcharge_is_an_entropy()
    fiber_against_matrix_bernstein()


if __name__ == "__main__":
    main()
