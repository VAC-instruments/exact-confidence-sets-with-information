"""The method registry: one record per confidence interval or confidence sequence.

A method is a function plus the facts a fair comparison needs about it: what it
assumes, what it guarantees, what side information it reads, where its
implementation comes from, and the work it is cited from. Registering a method
is one decorator; every registered method is then run by :func:`conf_fiber.bench.run`
and checked by the parametrized contract tests in ``tests/test_bench_contract.py``.

Two call shapes exist, and the registry normalizes both:

* ``kind="interval"``: ``fn(x, alpha, ctx) -> (lower, upper)`` for one sample
  ``x`` of shape ``(n,)``. With ``vectorized=True`` the function instead takes
  ``x`` of shape ``(reps, n)`` and returns two arrays of shape ``(reps,)``.
* ``kind="sequence"``: ``fn(x, alpha, ctx) -> (lower, upper)`` for one path of
  shape ``(T,)``, returning two arrays of shape ``(T,)`` whose entry ``t - 1`` is
  the set after ``t`` observations. With ``vectorized=True`` it takes ``(reps,
  T)`` and returns ``(reps, T)`` arrays.

:meth:`Method.interval` and :meth:`Method.sequence` always take and return the
vectorized shapes, looping over rows when the function is not vectorized.
"""

from __future__ import annotations

import importlib.util
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

__all__ = [
    "ASSUMPTIONS",
    "DEPENDENCE",
    "GUARANTEES",
    "GUARANTEE_CLASSES",
    "KINDS",
    "KNOWLEDGE_TIERS",
    "SIDE_INFORMATION",
    "VARIANTS",
    "Context",
    "Method",
    "available_methods",
    "get_method",
    "guarantee_class",
    "list_methods",
    "register",
    "unregister",
]

#: What a method may assume about the data. A law states which of these it
#: satisfies, and a method runs on a law only when every assumption holds.
ASSUMPTIONS = (
    "binary",  # observations in {0, 1}
    "bounded",  # observations in a known interval [a, b]
    "subgaussian",  # a known sub-Gaussian proxy s about the mean
    "gaussian",  # Gaussian observations
    "moment",  # a known bound on a central moment of order p > 2
    "finite-variance",  # only a finite variance (asymptotic procedures)
)

#: The guarantee a method claims, which decides how it may be ranked. A
#: fixed-n interval and a time-uniform sequence are never ranked on one axis.
GUARANTEES = (
    "exact",  # coverage exactly 1 - alpha at each fixed n (possibly randomized)
    "conservative",  # coverage at least 1 - alpha at each fixed n
    "asymptotic",  # coverage tends to 1 - alpha as n grows
    "time-uniform",  # P(mean in C_t for every t) >= 1 - alpha
    "time-uniform-asymptotic",  # the time-uniform statement holds asymptotically
    "none",  # a control with no coverage guarantee: shown, never ranked
)

#: The classes a table ranks within. ``exact`` and ``conservative`` make one
#: promise (coverage at least 1 - alpha at a fixed n), so they share a class; a
#: guarantee that holds only conditionally on a pilot split gets its own.
GUARANTEE_CLASSES = (
    "fixed-n",
    "fixed-n|pilot",
    "asymptotic",
    "time-uniform",
    "time-uniform-asymptotic",
    "none",
)


def guarantee_class(guarantee: str, conditional_on_pilot: bool = False) -> str:
    """The class in which a method's widths may be ranked.

    Parameters
    ----------
    guarantee : str
        One of :data:`GUARANTEES`.
    conditional_on_pilot : bool
        Whether the guarantee holds only conditionally on a pilot split.

    Returns
    -------
    str
        ``"fixed-n"`` for exact and conservative intervals, otherwise the
        guarantee itself, with ``"|pilot"`` appended for a pilot-conditional one.

    Examples
    --------
    >>> guarantee_class("exact"), guarantee_class("conservative", True), guarantee_class("asymptotic")
    ('fixed-n', 'fixed-n|pilot', 'asymptotic')
    """
    if guarantee not in GUARANTEES:
        msg = f"guarantee {guarantee!r} is not one of {GUARANTEES}"
        raise ValueError(msg)
    base = "fixed-n" if guarantee in ("exact", "conservative") else guarantee
    return f"{base}|pilot" if conditional_on_pilot else base

#: Dependence levels under which a method's guarantee holds, weakest first. A
#: method runs on a law whose dependence is no stronger than the level tolerated
#: by the method.
DEPENDENCE = ("iid", "independent", "martingale")

#: How a registered construction relates to its source.
VARIANTS = ("published-default", "paper-tuned", "replication", "favorable")

KINDS = ("interval", "sequence")

#: Side information a method may read from :class:`Context`. The runner passes
#: only the fields a method declares, so no method sees what it did not ask for.
SIDE_INFORMATION = ("bounds", "sigma", "proxy", "moments", "kurtosis", "law", "horizon", "rng")

#: Knowledge tiers, from least to most: what a method must be told about the
#: data-generating law. A fair table never ranks methods across tiers silently.
KNOWLEDGE_TIERS = ("nothing", "range", "proxy", "moment", "variance", "law")
_TIER_OF_NEED = {"bounds": "range", "proxy": "proxy", "moments": "moment", "kurtosis": "moment",
                 "sigma": "variance", "law": "law"}


_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9.+-]*$")


@dataclass(frozen=True)
class Context:
    """The side information supplied to a method, truthfully, by the law.

    Attributes
    ----------
    bounds : (float, float) or None
        The support ``[a, b]`` of one observation.
    sigma : float or None
        The true standard deviation. A method that reads it is an oracle and is
        reported as one.
    proxy : float or None
        A sub-Gaussian proxy ``s`` about the mean:
        ``E exp(l (X - mu)) <= exp(l**2 s**2 / 2)`` for every real ``l``.
    moments : dict or None
        Central absolute moments ``{p: E |X - mu|**p}`` for the orders the law
        knows exactly (always including 2 when the variance is finite). A
        moment-bound method picks its order ``p > 2`` from the keys.
    kurtosis : float or None
        A bound ``K`` on ``E (X - mu)**4 / sigma**4``.
    law : Law or None
        The whole data-generating law (its sampler and exact mean). A method that
        reads it, for example to calibrate a threshold by simulating the null, is
        in the top knowledge tier and is reported as such.
    horizon : int or None
        A planned horizon, for sequences whose tuning names one.
    rng : numpy.random.Generator or None
        For randomized methods; seeded per cell, so a rerun reproduces it.
    """

    bounds: tuple[float, float] | None = None
    sigma: float | None = None
    proxy: float | None = None
    moments: dict[float, float] | None = None
    kurtosis: float | None = None
    law: Any = None
    horizon: int | None = None
    rng: np.random.Generator | None = None

    def restricted_to(self, fields: tuple[str, ...]) -> Context:
        """A copy carrying only ``fields``; every other field is ``None``."""
        keep = {f: getattr(self, f) for f in fields if f in SIDE_INFORMATION}
        return Context(**keep)


@dataclass(frozen=True)
class Method:
    """One registered confidence interval or confidence sequence.

    Attributes
    ----------
    name : str
        Unique identifier, lower case, e.g. ``"clopper-pearson"``.
    fn : callable
        The construction; see the module docstring for the call shapes.
    kind : {"interval", "sequence"}
    guarantee : str
        One of :data:`GUARANTEES`.
    assumes : tuple of str
        Members of :data:`ASSUMPTIONS`; all must hold for the method to run.
    needs : tuple of str
        Members of :data:`SIDE_INFORMATION` the method reads.
    reference : str
        The work the construction is cited from.
    implementation : str
        Where the code comes from: ``"published: <package>.<function> (<package>==<version>)"``,
        ``"transcribed: <reference>, <equation or page>"``, or ``"native: <module>.<function>"``.
    label : str
        A short display name.
    vectorized : bool
        Whether ``fn`` takes a batch of samples at once.
    randomized : bool
        Whether the set depends on ``ctx.rng`` as well as on the data.
    requires : tuple of str
        Import names of optional packages the method needs; a method whose
        packages are missing is listed but not run.
    oracle : bool
        True when the method reads the true ``sigma``. Reported, never hidden.
    all_levels : bool
        True when the sets for all levels are sublevel sets of one e-value, so a
        level chosen after seeing the data keeps its guarantee.
    stopping_times : bool
        True when the set stays valid if read at a data-dependent stopping time.
        Implied for a time-uniform sequence.
    nested_in_alpha, translation_equivariant, scale_equivariant, symmetric : bool or None
        Properties the contract tests check: the set at a smaller ``alpha``
        contains the set at a larger one; shifting the data (and the support) by
        ``c`` shifts the set by ``c``; scaling the data and the side information
        by ``c > 0`` scales the set by ``c``; ``x -> -x`` reflects the set.
        ``None`` means not declared.
    depends_on_count : bool
        True for a fixed-n binary method that reads only the count of ones, so
        its coverage can be computed exactly by summing over counts.
    running_intersection : bool
        True for a sequence whose lower bounds never decrease and whose upper
        bounds never increase.
    endpoint_tol : float
        The tolerance of numerically inverted endpoints (rounded outward); 0 for
        closed forms.
    examples : tuple
        Closed-form fixtures for the contract tests, each a dict such as
        ``{"x": [...], "alpha": 0.05, "ctx": {"bounds": (0, 1)}, "lower": ..., "upper": ..., "tol": ...}``.
    identical_to : tuple of str
        Registered methods this one must agree with exactly (an identity the
        contract tests check), for example a published implementation and its
        transcription.
    notes : str
        Tuning choices, and how ambiguities were resolved (in the method's favor).
    """

    name: str
    fn: Callable[..., Any]
    kind: str
    guarantee: str
    assumes: tuple[str, ...]
    needs: tuple[str, ...] = ()
    reference: str = ""
    implementation: str = ""
    label: str = ""
    vectorized: bool = False
    randomized: bool = False
    requires: tuple[str, ...] = ()
    oracle: bool = False
    guarantee_ref: str = ""
    guarantee_status: str = "proved-in-source"
    conditional_on_pilot: bool = False
    dependence: str = "iid"
    min_moment_order: float | None = None
    variant_of: str | None = None
    variant: str = "published-default"
    nested_in_alpha: bool = True
    translation_equivariant: bool | None = None
    horizon_tuned: bool = False
    cost_tier: str = "T0"
    all_levels: bool = False
    stopping_times: bool = False
    scale_equivariant: bool | None = None
    symmetric: bool | None = None
    depends_on_count: bool = False
    running_intersection: bool = False
    endpoint_tol: float = 0.0
    examples: tuple[Any, ...] = ()
    identical_to: tuple[str, ...] = ()
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    # ── availability ─────────────────────────────────────────────────────
    def missing_packages(self) -> tuple[str, ...]:
        """The optional packages this method needs that are not importable."""
        return tuple(p for p in self.requires if importlib.util.find_spec(p) is None)

    @property
    def available(self) -> bool:
        return not self.missing_packages()

    @property
    def knowledge(self) -> str:
        """The highest knowledge tier among the side information read by this method."""
        tiers = [_TIER_OF_NEED[n] for n in self.needs if n in _TIER_OF_NEED]
        return max(tiers, key=KNOWLEDGE_TIERS.index) if tiers else "nothing"

    @property
    def guarantee_class(self) -> str:
        """The class this method is ranked in; see :func:`guarantee_class`."""
        return guarantee_class(self.guarantee, self.conditional_on_pilot)

    # ── calling ──────────────────────────────────────────────────────────
    def _context(self, ctx: Context | None) -> Context:
        needs = tuple(self.needs) + (("rng",) if self.randomized else ())
        ctx = ctx or Context()
        for f in self.needs:
            if getattr(ctx, f) is None and f != "rng":
                msg = f"method {self.name!r} needs side information {f!r}, which the context does not supply."
                raise ValueError(msg)
        return ctx.restricted_to(needs)

    def interval(self, x: np.ndarray, alpha: float, ctx: Context | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper endpoints for each row of ``x`` (shape ``(reps, n)``)."""
        if self.kind != "interval":
            msg = f"{self.name!r} is a {self.kind}, not an interval; call .sequence()."
            raise TypeError(msg)
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        c = self._context(ctx)
        if self.vectorized:
            lo, hi = self.fn(x, alpha, c)
            return np.asarray(lo, dtype=np.float64).reshape(-1), np.asarray(hi, dtype=np.float64).reshape(-1)
        lo = np.empty(x.shape[0])
        hi = np.empty(x.shape[0])
        for i in range(x.shape[0]):
            a, b = self.fn(x[i], alpha, c)
            lo[i], hi[i] = float(a), float(b)
        return lo, hi

    def sequence(self, x: np.ndarray, alpha: float, ctx: Context | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper boundaries after each observation, shape ``(reps, T)``."""
        if self.kind != "sequence":
            msg = f"{self.name!r} is an {self.kind}, not a sequence; call .interval()."
            raise TypeError(msg)
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        c = self._context(ctx)
        if self.vectorized:
            lo, hi = self.fn(x, alpha, c)
            return np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        lo = np.empty_like(x)
        hi = np.empty_like(x)
        for i in range(x.shape[0]):
            a, b = self.fn(x[i], alpha, c)
            lo[i], hi[i] = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        return lo, hi

    def describe(self) -> dict[str, Any]:
        """The method's facts as a plain dict, for tables and result rows."""
        return {
            "name": self.name,
            "label": self.label or self.name,
            "kind": self.kind,
            "guarantee": self.guarantee,
            "assumes": list(self.assumes),
            "needs": list(self.needs),
            "reference": self.reference,
            "implementation": self.implementation,
            "randomized": self.randomized,
            "oracle": self.oracle,
            "knowledge": self.knowledge,
            "guarantee_class": self.guarantee_class,
            "guarantee_ref": self.guarantee_ref,
            "guarantee_status": self.guarantee_status,
            "conditional_on_pilot": self.conditional_on_pilot,
            "dependence": self.dependence,
            "min_moment_order": self.min_moment_order,
            "variant_of": self.variant_of,
            "variant": self.variant,
            "nested_in_alpha": self.nested_in_alpha,
            "translation_equivariant": self.translation_equivariant,
            "horizon_tuned": self.horizon_tuned,
            "cost_tier": self.cost_tier,
            "all_levels": self.all_levels,
            "stopping_times": self.stopping_times or self.guarantee.startswith("time-uniform"),
            "scale_equivariant": self.scale_equivariant,
            "symmetric": self.symmetric,
            "depends_on_count": self.depends_on_count,
            "running_intersection": self.running_intersection,
            "endpoint_tol": self.endpoint_tol,
            "n_examples": len(self.examples),
            "identical_to": list(self.identical_to),
            "requires": list(self.requires),
            "available": self.available,
            "notes": self.notes,
        }


_REGISTRY: dict[str, Method] = {}


def register(
    name: str,
    *,
    kind: str,
    guarantee: str,
    assumes: tuple[str, ...] | list[str],
    reference: str,
    implementation: str,
    needs: tuple[str, ...] | list[str] = (),
    label: str = "",
    vectorized: bool = False,
    randomized: bool = False,
    requires: tuple[str, ...] | list[str] = (),
    all_levels: bool = False,
    stopping_times: bool = False,
    guarantee_ref: str = "",
    guarantee_status: str = "proved-in-source",
    conditional_on_pilot: bool = False,
    dependence: str = "iid",
    min_moment_order: float | None = None,
    variant_of: str | None = None,
    variant: str = "published-default",
    nested_in_alpha: bool = True,
    translation_equivariant: bool | None = None,
    horizon_tuned: bool = False,
    cost_tier: str = "T0",
    scale_equivariant: bool | None = None,
    symmetric: bool | None = None,
    depends_on_count: bool = False,
    running_intersection: bool = False,
    endpoint_tol: float = 0.0,
    examples: tuple[Any, ...] | list[Any] = (),
    identical_to: tuple[str, ...] | list[str] = (),
    notes: str = "",
    extra: dict[str, Any] | None = None,
    replace_existing: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a confidence interval or sequence for benchmarking.

    Used as a decorator; returns the function unchanged. The keywords are the
    attributes of :class:`Method`, which documents each.

    Examples
    --------
    >>> import numpy as np
    >>> from conf_fiber.bench import register, Context
    >>> @register("my-hoeffding", kind="interval", guarantee="conservative",
    ...           assumes=("bounded",), needs=("bounds",), reference="Hoeffding (1963)",
    ...           implementation="native: example", vectorized=True, replace_existing=True)
    ... def my_hoeffding(x, alpha, ctx):
    ...     a, b = ctx.bounds
    ...     r = (b - a) * np.sqrt(np.log(2 / alpha) / (2 * x.shape[1]))
    ...     m = x.mean(axis=1)
    ...     return m - r, m + r
    >>> from conf_fiber.bench import get_method
    >>> lo, hi = get_method("my-hoeffding").interval(np.full((1, 100), 0.5), 0.05, Context(bounds=(0, 1)))
    >>> round(float(hi[0] - lo[0]), 4)
    0.2716
    """
    assumes = tuple(assumes)
    needs = tuple(needs)
    requires = tuple(requires)
    # A declared property may also arrive in ``extra`` (registrations written before it was a keyword);
    # the keyword wins when both are given.
    ex = dict(extra or {})
    if scale_equivariant is None:
        scale_equivariant = ex.get("scale_equivariant")
    if symmetric is None:
        symmetric = ex.get("symmetric")
    depends_on_count = depends_on_count or bool(ex.get("depends_on_count", False))
    running_intersection = running_intersection or bool(ex.get("running_intersection", False))
    horizon_tuned = horizon_tuned or bool(ex.get("horizon_tuned", False))
    if not endpoint_tol and ex.get("endpoint_tol"):
        endpoint_tol = ex["endpoint_tol"]
    examples = tuple(examples) or tuple(ex.get("examples", ()))
    identical_to = identical_to or ex.get("identical_to", ())
    identical_to = (identical_to,) if isinstance(identical_to, str) else tuple(identical_to)
    problems = []
    if not _NAME_RE.match(name):
        problems.append(f"name {name!r} must be lower case: letters, digits, '.', '+', '-'")
    if kind not in KINDS:
        problems.append(f"kind {kind!r} is not one of {KINDS}")
    if guarantee not in GUARANTEES:
        problems.append(f"guarantee {guarantee!r} is not one of {GUARANTEES}")
    if kind == "sequence" and not guarantee.startswith("time-uniform"):
        problems.append("a sequence must claim a time-uniform guarantee")
    bad = [a for a in assumes if a not in ASSUMPTIONS]
    if bad or not assumes:
        problems.append(f"assumes must be a non-empty subset of {ASSUMPTIONS}; got {assumes}")
    bad = [s for s in needs if s not in SIDE_INFORMATION]
    if bad:
        problems.append(f"needs {bad} not in {SIDE_INFORMATION}")
    if not reference.strip():
        problems.append("reference is required: name the work the construction is cited from")
    if dependence not in DEPENDENCE:
        problems.append(f"dependence {dependence!r} is not one of {DEPENDENCE}")
    if variant not in VARIANTS:
        problems.append(f"variant {variant!r} is not one of {VARIANTS}")
    if not (guarantee_status in ("proved-in-source", "claimed") or guarantee_status.startswith("disputed:")):
        problems.append("guarantee_status must be 'proved-in-source', 'claimed' or 'disputed: <lead>'")
    if not implementation.startswith(("published:", "transcribed:", "native:")):
        problems.append("implementation must start with 'published:', 'transcribed:' or 'native:'")
    if not (isinstance(endpoint_tol, (int, float)) and endpoint_tol >= 0):
        problems.append(f"endpoint_tol must be a nonnegative number; got {endpoint_tol!r}")
    if not all(isinstance(s, str) for s in identical_to):
        problems.append("identical_to must be a sequence of registered method names")
    if problems:
        msg = f"cannot register {name!r}: " + "; ".join(problems)
        raise ValueError(msg)

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        if name in _REGISTRY and not replace_existing:
            msg = f"a method named {name!r} is already registered; pass replace_existing=True to override it."
            raise ValueError(msg)
        _REGISTRY[name] = Method(
            name=name,
            fn=fn,
            kind=kind,
            guarantee=guarantee,
            assumes=assumes,
            needs=needs,
            reference=reference,
            implementation=implementation,
            label=label or name,
            vectorized=vectorized,
            randomized=randomized,
            requires=requires,
            oracle=bool({"sigma", "law"} & set(needs)),
            all_levels=all_levels,
            stopping_times=stopping_times or guarantee.startswith("time-uniform"),
            guarantee_ref=guarantee_ref,
            guarantee_status=guarantee_status,
            conditional_on_pilot=conditional_on_pilot,
            dependence=dependence,
            min_moment_order=min_moment_order,
            variant_of=variant_of,
            variant=variant,
            nested_in_alpha=nested_in_alpha and not extra_flag(extra, "no_alpha_nesting"),
            translation_equivariant=(False if extra_flag(extra, "no_translation") else translation_equivariant),
            horizon_tuned=horizon_tuned,
            cost_tier=cost_tier,
            scale_equivariant=scale_equivariant,
            symmetric=symmetric,
            depends_on_count=depends_on_count,
            running_intersection=running_intersection,
            endpoint_tol=float(endpoint_tol),
            examples=tuple(examples),
            identical_to=tuple(identical_to),
            notes=notes,
            extra=dict(extra or {}),
        )
        return fn

    return deco


def extra_flag(extra: dict[str, Any] | None, key: str) -> bool:
    return bool((extra or {}).get(key))


def unregister(name: str) -> None:
    """Remove a method (for tests and for replacing a built-in)."""
    _REGISTRY.pop(name, None)


def get_method(name: str) -> Method:
    """The registered method called ``name``."""
    _ensure_builtins()
    try:
        return _REGISTRY[name]
    except KeyError:
        close = [m for m in _REGISTRY if name.split("-")[0] in m]
        msg = f"no method named {name!r} is registered" + (f"; similar: {close[:5]}" if close else "")
        raise KeyError(msg) from None


def list_methods(
    *, kind: str | None = None, assumes: str | None = None, guarantee: str | None = None
) -> list[Method]:
    """Registered methods, optionally filtered, sorted by name."""
    _ensure_builtins()
    out = []
    for m in _REGISTRY.values():
        if kind is not None and m.kind != kind:
            continue
        if assumes is not None and assumes not in m.assumes:
            continue
        if guarantee is not None and m.guarantee != guarantee:
            continue
        out.append(m)
    return sorted(out, key=lambda m: m.name)


def available_methods(**filters: Any) -> list[Method]:
    """:func:`list_methods`, keeping only methods whose packages import."""
    return [m for m in list_methods(**filters) if m.available]


def with_metadata(method: Method, **changes: Any) -> Method:
    """A copy of ``method`` with fields changed (for variants of one construction)."""
    return replace(method, **changes)


_LOADED = False


def _ensure_builtins() -> None:
    global _LOADED  # noqa: PLW0603
    if _LOADED:
        return
    _LOADED = True
    from . import methods  # noqa: F401  (importing registers every built-in method)
