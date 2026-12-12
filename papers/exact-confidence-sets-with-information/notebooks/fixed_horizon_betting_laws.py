"""Increment laws on an arithmetic lattice, for the overshoot figure.

Each law is a centred, finitely supported law ``values[k] = y0 + k * delta`` with mass
``probs[k]``, rescaled to unit variance. The five synthetic laws are closed forms. The two
real laws are the centred empirical measures of two columns of the California-housing table,
standardized and pinned to a lattice. Only the support and the masses are built here; the
figure reads the largest upward step of each law, which is its largest atom with positive mass.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LatticeLaw:
    y0: float
    delta: float
    probs: np.ndarray

    @property
    def values(self) -> np.ndarray:
        return self.y0 + self.delta * np.arange(self.probs.size)

    @property
    def variance(self) -> float:
        v = self.values
        mu = float(v @ self.probs)
        return float((v * v) @ self.probs - mu * mu)

    def scaled(self, factor: float) -> LatticeLaw:
        return LatticeLaw(self.y0 * factor, self.delta * factor, self.probs)


def _normalise(law: LatticeLaw) -> LatticeLaw:
    return law.scaled(1.0 / np.sqrt(law.variance))


def rademacher(scale: float = 1.0) -> LatticeLaw:
    return LatticeLaw(-scale, 2 * scale, np.array([0.5, 0.5]))


def skewed_two_point(p_up: float) -> LatticeLaw:
    """Up-move sqrt((1-p)/p) with probability p, down-move -sqrt(p/(1-p)) otherwise."""
    q = 1.0 - p_up
    up, dn = np.sqrt(q / p_up), -np.sqrt(p_up / q)
    return LatticeLaw(dn, up - dn, np.array([q, p_up]))


def uniform_lattice(k: int) -> LatticeLaw:
    j = np.arange(k) - (k - 1) / 2.0
    sd = float(np.sqrt((j * j).mean()))
    return LatticeLaw(-(k - 1) / 2.0 / sd, 1.0 / sd, np.full(k, 1.0 / k))


def discretized_gaussian(half_width: float, step: float) -> LatticeLaw:
    v = np.arange(-half_width, half_width + step / 2, step)
    p = np.exp(-0.5 * v * v)
    p /= p.sum()
    mu = float(v @ p)
    sd = float(np.sqrt((v * v) @ p - mu * mu))
    return LatticeLaw((v[0] - mu) / sd, step / sd, p)


def lattice_from_population(x: np.ndarray, coarsen: float) -> LatticeLaw:
    """The empirical measure of ``x``, centred, on a lattice of spacing ``coarsen``."""
    q = np.round(np.asarray(x, dtype=float) / coarsen).astype(np.int64)
    lo, hi = int(q.min()), int(q.max())
    probs = np.bincount(q - lo, minlength=hi - lo + 1).astype(float)
    probs /= probs.sum()
    idx = np.arange(probs.size, dtype=float)
    mean_idx = float(idx @ probs)
    return LatticeLaw((0.0 - mean_idx) * coarsen, coarsen, probs)


def population_law(column: np.ndarray, coarsen: float) -> LatticeLaw:
    """A real column as an increment law: standardized, pinned to a lattice, unit variance."""
    x = np.asarray(column, dtype=float)
    x = (x - x.mean()) / x.std()
    return _normalise(lattice_from_population(x, coarsen))


def build_laws(house_age: np.ndarray, median_income: np.ndarray) -> dict[str, LatticeLaw]:
    """The seven increment laws of the overshoot study, each at unit variance."""
    return {
        "rademacher": _normalise(rademacher(1.0)),
        "skewed_p0.10": _normalise(skewed_two_point(0.10)),
        "skewed_p0.02": _normalise(skewed_two_point(0.02)),
        "uniform_21": _normalise(uniform_lattice(21)),
        "gauss_lattice": _normalise(discretized_gaussian(half_width=5.0, step=0.25)),
        # HouseAge is integer valued: its lattice spacing is one year over the column's sd.
        "ca_houseage": population_law(house_age, 1.0 / 12.5853),
        "ca_medinc": population_law(median_income, 0.1),
    }


def largest_upward_step(law: LatticeLaw) -> float:
    return float(law.values[law.probs > 0].max())
