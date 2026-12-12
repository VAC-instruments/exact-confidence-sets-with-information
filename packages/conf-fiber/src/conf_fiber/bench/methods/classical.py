"""Textbook intervals with closed forms: z, t, Wald, Hoeffding, Chernoff.

These need no package beyond SciPy's quantile functions. Bounded-data intervals
are intersected with the support, which keeps them valid and only narrows them.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, t

from ..registry import register


def _clip(lo: np.ndarray, hi: np.ndarray, bounds: tuple[float, float] | None) -> tuple[np.ndarray, np.ndarray]:
    if bounds is None:
        return lo, hi
    a, b = bounds
    return np.clip(lo, a, b), np.clip(hi, a, b)


@register(
    "z-known-sigma",
    kind="interval",
    guarantee="exact",
    assumes=("gaussian",),
    needs=("sigma",),
    reference="Neyman (1937); the Gaussian interval with known variance",
    implementation="published: scipy.stats.norm.ppf (closed form around SciPy's quantile)",
    label="z, known sigma",
    vectorized=True,
    notes="Reads the true standard deviation, which is supplied by the Gaussian known-variance model.",
)
def z_known_sigma(x, alpha, ctx):
    r = norm.ppf(1.0 - alpha / 2.0) * ctx.sigma / np.sqrt(x.shape[1])
    m = x.mean(axis=1)
    return m - r, m + r


@register(
    "student-t",
    kind="interval",
    guarantee="asymptotic",
    assumes=("finite-variance",),
    reference="Student (1908); exact for Gaussian data",
    implementation="published: scipy.stats.t.ppf (closed form around SciPy's quantile)",
    label="Student t",
    vectorized=True,
)
def student_t(x, alpha, ctx):
    n = x.shape[1]
    r = t.ppf(1.0 - alpha / 2.0, df=n - 1) * x.std(axis=1, ddof=1) / np.sqrt(n)
    m = x.mean(axis=1)
    return m - r, m + r


@register(
    "wald-z",
    kind="interval",
    guarantee="asymptotic",
    assumes=("finite-variance",),
    reference="Wald (1943); the normal approximation with the sample standard deviation",
    implementation="published: scipy.stats.norm.ppf (closed form around SciPy's quantile)",
    label="Wald z, plug-in sd",
    vectorized=True,
)
def wald_z(x, alpha, ctx):
    r = norm.ppf(1.0 - alpha / 2.0) * x.std(axis=1, ddof=1) / np.sqrt(x.shape[1])
    m = x.mean(axis=1)
    return m - r, m + r


@register(
    "hoeffding",
    kind="interval",
    guarantee="conservative",
    assumes=("bounded",),
    needs=("bounds",),
    reference="Hoeffding (1963), J. Amer. Statist. Assoc. 58:13-30, Theorem 2",
    implementation="transcribed: Hoeffding (1963), Theorem 2, two-sided by a union bound",
    label="Hoeffding",
    vectorized=True,
    notes="Intersected with the support.",
)
def hoeffding(x, alpha, ctx):
    a, b = ctx.bounds
    r = (b - a) * np.sqrt(np.log(2.0 / alpha) / (2.0 * x.shape[1]))
    m = x.mean(axis=1)
    return _clip(m - r, m + r, ctx.bounds)


@register(
    "chernoff-subgaussian",
    kind="interval",
    guarantee="conservative",
    assumes=("subgaussian",),
    needs=("proxy",),
    reference="Chernoff (1952); the interval inverted from the sub-Gaussian MGF bound",
    implementation=(
        "transcribed: Ramdas and Martinez-Taboada (2026), arXiv:2610.42058, Section 1 "
        "(mean +/- s sqrt(2 log(2/alpha)/n))"
    ),
    label="Chernoff, proxy s",
    vectorized=True,
)
def chernoff_subgaussian(x, alpha, ctx):
    r = ctx.proxy * np.sqrt(2.0 * np.log(2.0 / alpha) / x.shape[1])
    m = x.mean(axis=1)
    return m - r, m + r
