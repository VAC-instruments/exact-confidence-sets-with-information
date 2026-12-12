"""Data-generating laws with exactly known means, for measuring coverage.

A benchmark of confidence sets needs the truth, so every law here has a mean
known in closed form (or, for a finite real dataset, known exactly as the
dataset's own mean), and states which assumptions it satisfies and which side
information it can supply truthfully: its support, its standard deviation, a
valid sub-Gaussian proxy, and its central absolute moments.

Two families are provided:

* closed-form laws (Bernoulli, Beta, two-point, uniform, Gaussian, Student,
  lognormal, Lomax), parametrized so that one registry name is one law;
* :func:`parent_law`, the empirical law of a finite real dataset, sampled with
  replacement. Its mean is the dataset's mean exactly, so coverage is measured
  against the truth while the shape of the data is real.

The sub-Gaussian proxy supplied for bounded data is Hoeffding's ``(b - a) / 2``,
the proxy a practitioner knows from the support alone.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import integrate, special, stats

from .registry import ASSUMPTIONS, Context

__all__ = [
    "Law",
    "beta_law",
    "bernoulli_law",
    "gaussian_law",
    "get_law",
    "list_laws",
    "lognormal_law",
    "lomax_law",
    "parent_law",
    "register_law",
    "student_t_law",
    "two_point_law",
    "uniform_law",
]


@dataclass(frozen=True)
class Law:
    """One law of a single observation, with its mean and side information.

    Attributes
    ----------
    name : str
    mean : float
        The exact mean.
    sampler : callable
        ``sampler(rng, size) -> ndarray`` of i.i.d. draws.
    satisfies : tuple of str
        Members of :data:`conf_fiber.bench.ASSUMPTIONS` that hold.
    bounds, sigma, proxy, moments, kurtosis
        Side information, ``None`` when the law does not supply it.
    description : str
    tags : tuple of str
    dependence : {"iid", "independent", "martingale"}
        The weakest dependence the law's paths have; a method runs on the law
        only if its guarantee survives this dependence.
    """

    name: str
    mean: float
    sampler: Callable[[np.random.Generator, tuple[int, ...]], np.ndarray]
    satisfies: tuple[str, ...]
    bounds: tuple[float, float] | None = None
    sigma: float | None = None
    proxy: float | None = None
    moments: dict[float, float] | None = None
    kurtosis: float | None = None
    description: str = ""
    tags: tuple[str, ...] = field(default=())
    dependence: str = "iid"

    def sample(self, rng: np.random.Generator, reps: int, n: int) -> np.ndarray:
        """``reps`` independent samples of size ``n``, shape ``(reps, n)``."""
        return np.asarray(self.sampler(rng, (reps, n)), dtype=np.float64)

    def supplies(self, need: str) -> bool:
        if need in ("horizon", "rng", "law"):
            return True
        return getattr(self, need, None) is not None

    def context(self, *, rng: np.random.Generator | None = None, horizon: int | None = None) -> Context:
        return Context(
            bounds=self.bounds,
            sigma=self.sigma,
            proxy=self.proxy,
            moments=dict(self.moments) if self.moments else None,
            kurtosis=self.kurtosis,
            law=self,
            horizon=horizon,
            rng=rng,
        )

    def describe(self) -> dict:
        return {
            "name": self.name,
            "mean": self.mean,
            "satisfies": list(self.satisfies),
            "bounds": list(self.bounds) if self.bounds else None,
            "sigma": self.sigma,
            "proxy": self.proxy,
            "moments": {str(k): v for k, v in (self.moments or {}).items()},
            "kurtosis": self.kurtosis,
            "description": self.description,
            "tags": list(self.tags),
            "dependence": self.dependence,
        }

    def row_info(self) -> dict:
        """The facts a result row carries about its law: enough to filter and plot by."""
        return {
            "name": self.name,
            "mean": self.mean,
            "description": self.description,
            "satisfies": list(self.satisfies),
            "dependence": self.dependence,
            "tags": list(self.tags),
            "bounds": list(self.bounds) if self.bounds else None,
            "sigma": self.sigma,
            "proxy": self.proxy,
        }


_LAWS: dict[str, Law] = {}


def register_law(law: Law, *, replace_existing: bool = False) -> Law:
    """Add a law to the registry and return it."""
    bad = [a for a in law.satisfies if a not in ASSUMPTIONS]
    if bad:
        msg = f"law {law.name!r} claims unknown assumptions {bad}; known: {ASSUMPTIONS}"
        raise ValueError(msg)
    if not math.isfinite(law.mean):
        msg = f"law {law.name!r} has no finite mean; coverage cannot be measured against it."
        raise ValueError(msg)
    if law.name in _LAWS and not replace_existing:
        msg = f"a law named {law.name!r} is already registered."
        raise ValueError(msg)
    _LAWS[law.name] = law
    return law


def get_law(name: str) -> Law:
    """The registered law called ``name``."""
    _ensure_builtin_laws()
    try:
        return _LAWS[name]
    except KeyError:
        msg = f"no law named {name!r}; registered: {sorted(_LAWS)}"
        raise KeyError(msg) from None


def list_laws(*, satisfies: str | None = None, tag: str | None = None) -> list[Law]:
    """Registered laws, optionally those satisfying one assumption or carrying a tag."""
    _ensure_builtin_laws()
    out = [
        law
        for law in _LAWS.values()
        if (satisfies is None or satisfies in law.satisfies) and (tag is None or tag in law.tags)
    ]
    return sorted(out, key=lambda law: law.name)


# ── moments ─────────────────────────────────────────────────────────────────
_ORDERS = (2.0, 3.0, 4.0)


def _quad_moments(pdf: Callable[[float], float], mean: float, lo: float, hi: float, orders=_ORDERS) -> dict:
    out = {}
    for p in orders:
        val, _ = integrate.quad(lambda t, p=p: abs(t - mean) ** p * pdf(t), lo, hi, limit=200)
        out[p] = float(val)
    return out


def _discrete_moments(values: np.ndarray, probs: np.ndarray, orders=_ORDERS) -> dict:
    mu = float(np.dot(values, probs))
    return {p: float(np.dot(np.abs(values - mu) ** p, probs)) for p in orders}


def _kurtosis(m: dict) -> float | None:
    if m.get(2.0, 0.0) > 0 and 4.0 in m:
        return float(m[4.0] / m[2.0] ** 2)
    return None


_BOUNDED = ("bounded", "subgaussian", "moment", "finite-variance")


def _valid_proxy(hoeffding: float, proxy: float | None) -> float:
    if proxy is None:
        return float(hoeffding)
    if proxy < hoeffding - 1e-12:
        msg = f"proxy {proxy} is below the half-range {hoeffding}, which Hoeffding's lemma does not certify."
        raise ValueError(msg)
    return float(proxy)


# ── closed-form laws ────────────────────────────────────────────────────────
def bernoulli_law(p: float) -> Law:
    """Bernoulli(p) on ``{0, 1}``."""
    vals, probs = np.array([0.0, 1.0]), np.array([1.0 - p, p])
    m = _discrete_moments(vals, probs)
    return Law(
        name=f"bernoulli-{p:g}",
        mean=float(p),
        sampler=lambda rng, size, p=p: (rng.random(size) < p).astype(np.float64),
        satisfies=("binary", *_BOUNDED),
        bounds=(0.0, 1.0),
        sigma=math.sqrt(p * (1.0 - p)),
        proxy=0.5,
        moments=m,
        kurtosis=_kurtosis(m),
        description=f"Bernoulli({p:g})",
        tags=("binary", "bounded01"),
    )


def beta_law(a: float, b: float) -> Law:
    """Beta(a, b) on ``[0, 1]``."""
    mean = a / (a + b)
    dist = stats.beta(a, b)
    m = _quad_moments(dist.pdf, mean, 0.0, 1.0)
    return Law(
        name=f"beta-{a:g}-{b:g}",
        mean=float(mean),
        sampler=lambda rng, size, a=a, b=b: rng.beta(a, b, size),
        satisfies=_BOUNDED,
        bounds=(0.0, 1.0),
        sigma=math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1.0))),
        proxy=0.5,
        moments=m,
        kurtosis=_kurtosis(m),
        description=f"Beta({a:g}, {b:g})",
        tags=("bounded01",),
    )


def two_point_law(x0: float, x1: float, p1: float, *, name: str | None = None, proxy: float | None = None) -> Law:
    """``x1`` with probability ``p1``, else ``x0``. ``proxy`` defaults to Hoeffding's half-range."""
    vals, probs = np.array([x0, x1], dtype=float), np.array([1.0 - p1, p1])
    m = _discrete_moments(vals, probs)
    lo, hi = min(x0, x1), max(x0, x1)
    tags = ("bounded01",) if lo >= 0.0 and hi <= 1.0 else ()
    return Law(
        name=name or f"two-point-{x0:g}-{x1:g}-{p1:g}",
        mean=float(np.dot(vals, probs)),
        sampler=lambda rng, size, x0=x0, x1=x1, p1=p1: np.where(rng.random(size) < p1, x1, x0).astype(float),
        satisfies=_BOUNDED,
        bounds=(float(lo), float(hi)),
        sigma=math.sqrt(m[2.0]),
        proxy=_valid_proxy((hi - lo) / 2.0, proxy),
        moments=m,
        kurtosis=_kurtosis(m),
        description=f"{x1:g} w.p. {p1:g}, else {x0:g}",
        tags=tags,
    )


def uniform_law(a: float, b: float, *, name: str | None = None, proxy: float | None = None) -> Law:
    """Uniform on ``[a, b]``. ``proxy`` defaults to Hoeffding's half-range."""
    h = (b - a) / 2.0
    m = {p: h**p / (p + 1.0) for p in _ORDERS}
    tags = ("bounded01",) if a >= 0.0 and b <= 1.0 else ()
    return Law(
        name=name or f"uniform-{a:g}-{b:g}",
        mean=(a + b) / 2.0,
        sampler=lambda rng, size, a=a, b=b: rng.uniform(a, b, size),
        satisfies=_BOUNDED,
        bounds=(float(a), float(b)),
        sigma=math.sqrt(m[2.0]),
        proxy=_valid_proxy(h, proxy),
        moments=m,
        kurtosis=_kurtosis(m),
        description=f"Uniform[{a:g}, {b:g}]",
        tags=tags,
    )


def gaussian_law(sigma: float, *, proxy: float | None = None, mean: float = 0.0) -> Law:
    """N(mean, sigma^2), with a supplied sub-Gaussian proxy ``proxy >= sigma`` (default sigma)."""
    s = float(sigma if proxy is None else proxy)
    if s < sigma:
        msg = f"a sub-Gaussian proxy must be at least sigma={sigma}; got {s}."
        raise ValueError(msg)
    m = {p: sigma**p * 2.0 ** (p / 2.0) * special.gamma((p + 1.0) / 2.0) / math.sqrt(math.pi) for p in _ORDERS}
    return Law(
        name=f"gaussian-{sigma:g}-s{s:g}" + (f"-m{mean:g}" if mean else ""),
        mean=float(mean),
        sampler=lambda rng, size, sigma=sigma, mean=mean: mean + sigma * rng.standard_normal(size),
        satisfies=("gaussian", "subgaussian", "moment", "finite-variance"),
        sigma=float(sigma),
        proxy=s,
        moments=m,
        kurtosis=3.0,
        description=f"N({mean:g}, {sigma:g}^2), proxy s={s:g}",
        tags=("unbounded",),
    )


def student_t_law(nu: float, *, scale: float = 1.0) -> Law:
    """``scale`` times a Student t with ``nu > 2`` degrees of freedom (mean 0)."""
    if nu <= 2:
        msg = "nu must exceed 2 for a finite variance."
        raise ValueError(msg)
    orders = [p for p in (2.0, 3.0, 4.0) if p < nu]
    m = {
        p: scale**p
        * nu ** (p / 2.0)
        * special.gamma((p + 1.0) / 2.0)
        * special.gamma((nu - p) / 2.0)
        / (math.sqrt(math.pi) * special.gamma(nu / 2.0))
        for p in orders
    }
    return Law(
        name=f"student-{nu:g}" + (f"-x{scale:g}" if scale != 1.0 else ""),
        mean=0.0,
        sampler=lambda rng, size, nu=nu, scale=scale: scale * rng.standard_t(nu, size),
        satisfies=("moment", "finite-variance") if nu > 3 else ("finite-variance",),
        sigma=scale * math.sqrt(nu / (nu - 2.0)),
        moments=m,
        kurtosis=_kurtosis(m),
        description=f"{scale:g} x Student t({nu:g})",
        tags=("unbounded", "heavy"),
    )


def lognormal_law(s: float) -> Law:
    """exp(s Z), Z standard normal: skewed, every moment finite, no MGF."""
    mean = math.exp(s * s / 2.0)
    dist = stats.lognorm(s)
    hi = float(dist.ppf(1.0 - 1e-13))
    m = _quad_moments(dist.pdf, mean, 0.0, hi)
    return Law(
        name=f"lognormal-{s:g}",
        mean=mean,
        sampler=lambda rng, size, s=s: np.exp(s * rng.standard_normal(size)),
        satisfies=("moment", "finite-variance"),
        sigma=math.sqrt((math.exp(s * s) - 1.0) * math.exp(s * s)),
        moments=m,
        kurtosis=_kurtosis(m),
        description=f"LogNormal(0, {s:g}^2)",
        tags=("unbounded", "heavy", "skewed"),
    )


def lomax_law(shape: float) -> Law:
    """Lomax (Pareto II) with unit scale; moments exist below ``shape``."""
    if shape <= 2:
        msg = "shape must exceed 2 for a finite variance."
        raise ValueError(msg)
    mean = 1.0 / (shape - 1.0)
    dist = stats.lomax(shape)
    orders = tuple(p for p in _ORDERS if p < shape)
    m = _quad_moments(dist.pdf, mean, 0.0, np.inf, orders)
    return Law(
        name=f"lomax-{shape:g}",
        mean=mean,
        sampler=lambda rng, size, shape=shape: rng.pareto(shape, size),
        satisfies=("moment", "finite-variance") if shape > 3 else ("finite-variance",),
        sigma=math.sqrt(m[2.0]),
        moments=m,
        kurtosis=_kurtosis(m),
        description=f"Lomax({shape:g})",
        tags=("unbounded", "heavy", "skewed"),
    )


def parent_law(name: str, values: np.ndarray, *, description: str = "", tags: tuple[str, ...] = ()) -> Law:
    """The empirical law of a finite dataset, sampled with replacement.

    Draws are i.i.d. from the dataset's empirical distribution, so every i.i.d.
    method's assumptions hold and the true mean is ``values.mean()`` exactly.
    The support is the dataset's range; the proxy is Hoeffding's.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size < 2 or not np.all(np.isfinite(v)):
        msg = "a parent law needs at least two finite values."
        raise ValueError(msg)
    lo, hi = float(v.min()), float(v.max())
    mu = float(v.mean())
    m = {p: float(np.mean(np.abs(v - mu) ** p)) for p in _ORDERS}
    binary = bool(np.all((v == 0.0) | (v == 1.0)))
    sat = (("binary",) if binary else ()) + _BOUNDED
    return Law(
        name=name,
        mean=mu,
        sampler=lambda rng, size, v=v: v[rng.integers(0, v.size, size)],
        satisfies=sat,
        bounds=(lo, hi),
        sigma=math.sqrt(m[2.0]),
        proxy=(hi - lo) / 2.0,
        moments=m,
        kurtosis=_kurtosis(m),
        description=description or f"empirical law of {v.size} values",
        tags=("real", *tags) + (("bounded01",) if lo >= 0.0 and hi <= 1.0 else ()),
    )


_BUILTINS_LOADED = False


def _ensure_builtin_laws() -> None:
    global _BUILTINS_LOADED  # noqa: PLW0603
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    for p in (0.01, 0.05, 0.1, 0.3, 0.5):
        register_law(bernoulli_law(p), replace_existing=True)
    for a, b in ((1, 1), (2, 5), (0.5, 0.5), (10, 30), (0.5, 5)):
        register_law(beta_law(a, b), replace_existing=True)
    register_law(two_point_law(0.0, 1.0, 0.5, name="two-point-0-1-0.5"), replace_existing=True)
    register_law(uniform_law(0.0, 1.0), replace_existing=True)
    # The unbounded designs of Ramdas and Martinez-Taboada (arXiv:2610.42058, Sec. 2.6): proxy s = 1.
    for sigma in (0.25, 0.5, 1.0):
        register_law(gaussian_law(sigma, proxy=1.0), replace_existing=True)
    register_law(two_point_law(-0.5, 0.5, 0.5, name="two-point-pm0.5-s1", proxy=1.0), replace_existing=True)
    r3 = math.sqrt(3.0) / 2.0
    register_law(uniform_law(-r3, r3, name="uniform-sd0.5-s1", proxy=1.0), replace_existing=True)
    register_law(two_point_law(-0.2, 1.8, 0.1, name="shifted-bernoulli-0.1-s1", proxy=1.0), replace_existing=True)
    for nu in (3.5, 5.0, 10.0):
        register_law(student_t_law(nu), replace_existing=True)
    register_law(lognormal_law(1.0), replace_existing=True)
    register_law(lomax_law(4.5), replace_existing=True)
