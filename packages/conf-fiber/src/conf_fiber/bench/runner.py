"""Run registered methods on registered laws and record one row per cell.

A cell is one (method, law, n or horizon, alpha). A block is one (law, n or
horizon): its data are drawn once and every method sees them (common random
numbers), so a width ratio between two methods is a paired comparison. Seeds
derive from the block's names through a stable hash, so a cell reproduces on
its own, in any order, on any machine, and in a worker process.

Each row is a plain dict with the keys of one-row-per-cell persistence:
``cell_id``, ``config``, ``measurements`` (always a dict), ``wall_s`` and
``exit_status`` (``"ok"``, ``"failed"`` or ``"skipped"``, with the reason in
``exit_reason``), plus ``schema``, an integer ``schema_version``, the method's
facts (``method``), the law's (``law``), ``per_call_s``, ``versions`` and
``host``. Rows are written as JSON lines and read back by :func:`load_rows`.

Every scored row is priced in nats (granted, demanded, unspent; see
:mod:`.metrics`). With ``references=`` it also carries paired width ratios
against each declared reference, under ``measurements["width_ratio"]``, keyed
``vs:<reference name>``.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import multiprocessing
import os
import platform
import time
import traceback
import zlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from .laws import Law, get_law, list_laws
from .metrics import (
    checkpoint_widths,
    interval_measurements,
    interval_widths,
    nats_measurements,
    paired_width_ratio,
    sequence_measurements,
    wilson_interval,
)
from .registry import DEPENDENCE, Context, Method, get_method, list_methods

__all__ = [
    "SCHEMA",
    "SCHEMA_VERSION",
    "UnavailableMethodError",
    "check_row",
    "compare",
    "compatible",
    "load_rows",
    "run",
    "summarize",
    "thread_limit",
    "write_rows",
]

#: The row schema's id. It names no package, so renaming the package leaves the
#: result corpus in one schema.
SCHEMA = "cs-bench/1"
#: The integer version of the row schema, bumped when the row layout changes.
SCHEMA_VERSION = 1

#: Exit statuses a row may carry.
EXIT_STATUSES = ("ok", "failed", "skipped")
_REQUIRED_ROW_KEYS = ("cell_id", "config", "measurements", "wall_s", "exit_status")
_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)
_PKG = __name__.split(".")[0]


class UnavailableMethodError(RuntimeError):
    """A run names a method whose optional packages are not installed."""


def _h(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF


def _rng(seed: int, *parts: str | int | float) -> np.random.Generator:
    key = tuple(_h(str(p)) for p in parts)
    return np.random.default_rng(np.random.SeedSequence(entropy=int(seed), spawn_key=key))


def compatible(method: Method, law: Law, *, check_packages: bool = True) -> tuple[bool, str]:
    """Whether ``method`` may run on ``law``, and if not, why.

    With ``check_packages=False`` a method whose optional packages are missing
    counts as compatible when everything else holds.
    """
    if DEPENDENCE.index(law.dependence) > DEPENDENCE.index(method.dependence):
        return False, f"law is {law.dependence}; method assumes {method.dependence}"
    if method.min_moment_order is not None and not any(
        p >= method.min_moment_order for p in (law.moments or {})
    ):
        return False, f"law supplies no central moment of order >= {method.min_moment_order}"
    missing = [a for a in method.assumes if a not in law.satisfies]
    if missing:
        return False, f"law does not satisfy {missing}"
    unsupplied = [n for n in method.needs if not law.supplies(n)]
    if unsupplied:
        return False, f"law does not supply {unsupplied}"
    if check_packages:
        pk = method.missing_packages()
        if pk:
            return False, f"missing optional packages {list(pk)}"
    return True, ""


def _resolve(items: Iterable[str | Any] | None, getter: Callable[[str], Any], default: list[Any]) -> list[Any]:
    if items is None:
        return default
    return [getter(i) if isinstance(i, str) else i for i in items]


def default_checkpoints(horizon: int) -> list[int]:
    pts = {1, horizon}
    t = 10
    while t < horizon:
        pts.update({t, 3 * t if 3 * t < horizon else horizon})
        t *= 10
    return sorted(pts)


# ── threads and versions ───────────────────────────────────────────────────
@contextlib.contextmanager
def thread_limit(threads: int | None) -> Iterator[dict[str, Any]]:
    """Limit numerical libraries to ``threads`` threads while the block runs.

    The environment variables read by OpenMP, OpenBLAS, MKL, Accelerate and
    numexpr are set (and restored afterwards); they bind every process started
    inside the block, such as the workers of ``run(jobs=...)``. In the current
    process a library that is already loaded is limited only when
    ``threadpoolctl`` is installed. Yields a dict saying how the limit was applied.
    """
    if threads is None:
        yield {"requested": None, "applied_by": "not limited"}
        return
    saved = {k: os.environ.get(k) for k in _THREAD_ENV}
    for k in _THREAD_ENV:
        os.environ[k] = str(int(threads))
    limiter = None
    try:
        try:
            from threadpoolctl import threadpool_limits

            limiter = threadpool_limits(limits=int(threads))
            how = "threadpoolctl"
        except ImportError:
            how = "environment variables (binds new processes; libraries already loaded here keep their pools)"
        yield {"requested": int(threads), "applied_by": how}
    finally:
        if limiter is not None:
            limiter.restore_original_limits()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


_VERSION_CACHE: dict[str, str | None] = {}


def _version_of(dist: str) -> str | None:
    if dist not in _VERSION_CACHE:
        try:
            _VERSION_CACHE[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            _VERSION_CACHE[dist] = None
    return _VERSION_CACHE[dist]


def _versions(requires: Sequence[str]) -> dict[str, str | None]:
    from .. import __version__

    out: dict[str, str | None] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": _version_of("scipy"),
        "package": __version__,
    }
    for p in requires:
        out[p] = _version_of(p)
    return out


# ── the run ────────────────────────────────────────────────────────────────
def run(
    methods: Sequence[str | Method] | None = None,
    laws: Sequence[str | Law] | None = None,
    *,
    kind: str = "interval",
    n: Sequence[int] = (100,),
    alpha: Sequence[float] = (0.05,),
    reps: int = 1000,
    seed: int = 0,
    horizon: int | None = None,
    checkpoints: Sequence[int] | None = None,
    t_min: int = 1,
    on_error: str = "record",
    progress: Callable[[dict[str, Any]], None] | None = None,
    references: Sequence[str | Method] | None = None,
    sampling: str = "independent",
    path_length: int | None = None,
    unavailable: str | None = None,
    jobs: int = 1,
    threads: int | None = 1,
    plugins: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Run every compatible (method, law) pair and return one row per cell.

    Parameters
    ----------
    methods, laws : sequence of names or objects, optional
        Default: every registered method of ``kind``, every registered law.
    kind : {"interval", "sequence"}
    n : sequence of int
        Sample sizes, for intervals.
    alpha : sequence of float
        Levels. Every level of a block is computed on the same data.
    reps : int
        Monte Carlo replications per cell.
    seed : int
    horizon : int
        Path length, for sequences (required when ``kind="sequence"``).
    checkpoints : sequence of int, optional
        Times at which sequence widths are reported; the horizon is always one.
    t_min : int
        Sequences are scored for misses from this time on (default 1).
    on_error : {"record", "raise"}
        Record a failing method's error in its row (``exit_status="failed"``), or raise it.
    progress : callable, optional
        Called with each finished row.
    references : sequence of names or objects, optional
        Methods every row is compared with: each row of a block gains a paired
        width ratio against each reference that ran in that block. References
        are run too, so their rows appear in the output.
    sampling : {"independent", "prefix"}
        ``"independent"`` draws a fresh sample for each ``n``. ``"prefix"`` draws
        one path per replicate, of length ``path_length``, and evaluates each
        interval on its first ``n`` observations. The paths are the ones a
        sequence run with ``horizon=path_length`` and the same seed draws, so a
        fixed-n interval at ``n`` is paired with a sequence read at ``n``. Each
        prefix row also reports ``peeking``: the fraction of paths on which the
        interval missed at some evaluated ``n`` up to this one, which no fixed-n
        guarantee covers.
    path_length : int, optional
        Path length in prefix mode; default ``horizon`` if given, else ``max(n)``.
    unavailable : {"raise", "skip", "record"}, optional
        What to do with a method whose optional packages are missing.
        ``"raise"`` refuses to start, ``"skip"`` leaves it out, ``"record"``
        writes a ``"skipped"`` row for each cell it would have run. Default:
        ``"raise"`` when ``methods`` names the methods, ``"skip"`` when it does
        not. A named reference that is unavailable always refuses the run.
    jobs : int
        Worker processes, one per block at a time. Workers find methods and laws
        by registered name, importing ``plugins`` first.
    threads : int or None
        Threads each worker (and this process) may give numerical libraries;
        default 1, so wall times are reproducible and workers do not
        oversubscribe the cores. ``None`` leaves them alone.
    plugins : sequence of str
        Modules to import before running, in this process and in each worker,
        so that methods and laws they register can be named.

    Returns
    -------
    list of dict
    """
    if kind not in ("interval", "sequence"):
        msg = f"kind must be 'interval' or 'sequence'; got {kind!r}."
        raise ValueError(msg)
    if kind == "sequence" and not horizon:
        msg = "a sequence benchmark needs horizon=T."
        raise ValueError(msg)
    if sampling not in ("independent", "prefix"):
        msg = f"sampling must be 'independent' or 'prefix'; got {sampling!r}."
        raise ValueError(msg)
    if on_error not in ("record", "raise"):
        msg = f"on_error must be 'record' or 'raise'; got {on_error!r}."
        raise ValueError(msg)
    for p in plugins:
        importlib.import_module(p)
    named = methods is not None
    meths = _resolve(methods, get_method, list_methods(kind=kind))
    meths = [m for m in meths if m.kind == kind]
    refs = [r for r in _resolve(references, get_method, []) if r.kind == kind]
    names = {m.name for m in meths}
    meths += [r for r in refs if r.name not in names]
    policy = unavailable or ("raise" if named else "skip")
    if policy not in ("raise", "skip", "record"):
        msg = f"unavailable must be 'raise', 'skip' or 'record'; got {policy!r}."
        raise ValueError(msg)
    missing = [m for m in meths if not m.available]
    refused = [m for m in missing if policy == "raise" or m.name in {r.name for r in refs}]
    if refused:
        detail = "; ".join(f"{m.name} needs {list(m.missing_packages())}" for m in refused)
        msg = (
            f"cannot start: {detail}. A run that names a method never drops it silently: "
            "install the packages, or leave the method out of the run."
        )
        raise UnavailableMethodError(msg)
    lws = _resolve(laws, get_law, list_laws())
    if kind == "sequence":
        sizes = [int(horizon)]
        cps = sorted({int(t) for t in (checkpoints or default_checkpoints(int(horizon)))} | {int(horizon)})
    else:
        sizes = [int(v) for v in n]
        cps = []
        if sampling == "prefix":
            sizes = sorted(set(sizes))
            path_length = int(path_length or horizon or max(sizes))
            if max(sizes) > path_length:
                msg = f"prefix sampling needs every n <= path_length={path_length}; got n={max(sizes)}."
                raise ValueError(msg)
    spec = {
        "kind": kind, "alpha": [float(a) for a in alpha], "reps": int(reps), "seed": int(seed),
        "checkpoints": cps, "t_min": int(t_min), "on_error": on_error, "sampling": sampling,
        "path_length": path_length if (kind == "interval" and sampling == "prefix") else None,
        "skip_unavailable": policy == "skip", "threads": threads, "jobs": int(jobs),
    }
    blocks = []
    for law in lws:
        if kind == "interval" and sampling == "prefix":
            blocks.append((law, sizes))
        else:
            blocks.extend((law, [size]) for size in sizes)
    rows: list[dict[str, Any]] = []
    with thread_limit(threads) as how:
        spec["threads_applied_by"] = how["applied_by"] if int(jobs) <= 1 else "process environment"
        if int(jobs) <= 1:
            for law, bsizes in blocks:
                for r in _run_block(meths, refs, law, bsizes, spec):
                    rows.append(r)
                    if progress is not None:
                        progress(r)
        else:
            _check_shippable(meths, lws)
            ctx = multiprocessing.get_context("spawn")
            try:
                with ProcessPoolExecutor(max_workers=int(jobs), mp_context=ctx, initializer=_worker_init,
                                         initargs=(threads, tuple(plugins))) as pool:
                    futures = [
                        pool.submit(_run_block_by_name, [m.name for m in meths], [r.name for r in refs],
                                    law.name, bsizes, spec)
                        for law, bsizes in blocks
                    ]
                    for fut in futures:
                        for r in fut.result():
                            rows.append(r)
                            if progress is not None:
                                progress(r)
            except BrokenProcessPool as exc:
                msg = (
                    "a worker process died before it could run. With jobs > 1 every worker re-imports the "
                    "calling script, so run it from a file with the benchmark call under "
                    "`if __name__ == '__main__':`, or use jobs=1."
                )
                raise RuntimeError(msg) from exc
    return rows


def _check_shippable(meths: list[Method], lws: list[Law]) -> None:
    from .laws import _LAWS
    from .registry import _REGISTRY

    loose = [m.name for m in meths if _REGISTRY.get(m.name) is not m]
    loose += [law.name for law in lws if _LAWS.get(law.name) is not law]
    if loose:
        msg = (
            f"jobs > 1 runs each block in a fresh process, which finds methods and laws by registered "
            f"name; {loose} are not registered under their names. Register them in a module named in "
            "plugins=, or run with jobs=1."
        )
        raise ValueError(msg)


def _worker_init(threads: int | None, plugins: tuple[str, ...]) -> None:
    if threads is not None:
        for k in _THREAD_ENV:
            os.environ[k] = str(int(threads))
        try:
            from threadpoolctl import threadpool_limits

            threadpool_limits(limits=int(threads))
        except ImportError:
            pass
    for p in plugins:
        importlib.import_module(p)


def _run_block_by_name(
    method_names: list[str], ref_names: list[str], law_name: str, sizes: list[int], spec: dict[str, Any]
) -> list[dict[str, Any]]:
    meths = [get_method(n) for n in method_names]
    refs = [get_method(n) for n in ref_names]
    return _run_block(meths, refs, get_law(law_name), sizes, spec)


def _base_row(m: Method, law: Law, kind: str, size: int, a: float, spec: dict[str, Any]) -> dict[str, Any]:
    size_key = "horizon" if kind == "sequence" else "n"
    cell_id = f"{kind}|{m.name}|{law.name}|{size_key}={size}|alpha={a:g}|seed={spec['seed']}"
    config: dict[str, Any] = {"kind": kind, "method": m.name, "law": law.name, size_key: size,
                              "alpha": a, "reps": spec["reps"], "seed": spec["seed"]}
    if kind == "sequence":
        config.update(sampling="path", checkpoints=list(spec["checkpoints"]), t_min=spec["t_min"])
    elif spec["sampling"] == "prefix":
        cell_id += f"|prefix={spec['path_length']}"
        config.update(sampling="prefix", path_length=spec["path_length"])
    else:
        config["sampling"] = "independent"
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "cell_id": cell_id,
        "config": config,
        "method": m.describe(),
        "law": law.row_info(),
        "measurements": {},
        "wall_s": 0.0,
        "per_call_s": 0.0,
        "exit_status": "ok",
        "versions": _versions(m.requires),
        "host": {"threads": spec["threads"], "threads_applied_by": spec.get("threads_applied_by"),
                 "jobs": spec["jobs"], "cpu_count": os.cpu_count()},
    }


def _run_block(
    meths: list[Method], refs: list[Method], law: Law, sizes: list[int], spec: dict[str, Any]
) -> list[dict[str, Any]]:
    kind, reps, seed = spec["kind"], spec["reps"], spec["seed"]
    runnable, skipped = [], []
    for m in meths:
        ok, why = compatible(m, law, check_packages=False)
        if not ok:
            continue
        if m.available:
            runnable.append(m)
        elif not spec["skip_unavailable"]:
            skipped.append((m, f"missing optional packages {list(m.missing_packages())}"))
    if not runnable and not skipped:
        return []
    prefix = kind == "interval" and spec["sampling"] == "prefix"
    path = None
    if prefix and runnable:
        path = law.sample(_rng(seed, "data", law.name, spec["path_length"]), reps, spec["path_length"])
    peek: dict[tuple[str, float], np.ndarray] = {}
    out: list[dict[str, Any]] = []
    for i, size in enumerate(sizes):
        x = None
        if runnable:
            x = path[:, :size] if prefix else law.sample(_rng(seed, "data", law.name, size), reps, size)
        block_rows: list[dict[str, Any]] = []
        widths: dict[tuple[str, float], np.ndarray] = {}
        for m in runnable:
            for a in spec["alpha"]:
                row, w, cov = _one_cell(m, law, x, size, a, spec)
                block_rows.append(row)
                if w is not None:
                    widths[(m.name, a)] = w
                if prefix and cov is not None:
                    key = (m.name, a)
                    peek[key] = peek.get(key, np.zeros(reps, dtype=bool)) | ~cov
                    row["measurements"]["peeking"] = _peeking(peek[key], sizes[: i + 1], a)
        for m, why in skipped:
            for a in spec["alpha"]:
                row = _base_row(m, law, kind, size, a, spec)
                row.update(exit_status="skipped", exit_reason=why)
                block_rows.append(row)
        if refs:
            for row in block_rows:
                if row["exit_status"] == "ok":
                    _attach_ratios(row, widths, refs, law, spec)
        out.extend(block_rows)
    return out


def _one_cell(
    m: Method, law: Law, x: np.ndarray, size: int, a: float, spec: dict[str, Any]
) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    kind = spec["kind"]
    row = _base_row(m, law, kind, size, a, spec)
    # A randomized method's generator is keyed by (method, law, n) and rebuilt for
    # every level, so all levels of a cell share one draw.
    ctx = law.context(
        rng=_rng(spec["seed"], "method", m.name, law.name, size) if m.randomized else None,
        horizon=size if kind == "sequence" else None,
    )
    widths = covered = None
    t0 = time.perf_counter()
    try:
        if kind == "interval":
            lo, hi = m.interval(x, a, ctx)
            row["measurements"] = interval_measurements(lo, hi, law.mean, alpha=a)
            widths = interval_widths(lo, hi)
            covered = ~(np.isnan(lo) | np.isnan(hi)) & (lo <= law.mean) & (law.mean <= hi)
        else:
            lo, hi = m.sequence(x, a, ctx)
            row["measurements"] = sequence_measurements(
                lo, hi, law.mean, checkpoints=spec["checkpoints"], t_min=spec["t_min"], alpha=a
            )
            widths = checkpoint_widths(lo, hi, _valid_checkpoints(spec, size))
    except Exception as exc:  # noqa: BLE001 - a failing comparator is recorded, not fatal
        if spec["on_error"] == "raise":
            raise
        row["measurements"] = {}
        row["exit_status"] = "failed"
        row["exit_reason"] = f"{type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc(limit=4)
        widths = covered = None
    row["wall_s"] = time.perf_counter() - t0
    row["per_call_s"] = row["wall_s"] / max(1, spec["reps"])
    return row, widths, covered


def _peeking(missed: np.ndarray, looks: list[int], a: float) -> dict[str, Any]:
    k = int(missed.sum())
    reps = missed.size
    lo, hi = wilson_interval(k, reps)
    nats = nats_measurements(reps - k, reps, a)
    return {
        "looks": [int(v) for v in looks],
        "missed": k,
        "miscoverage": k / reps if reps else None,
        "miscoverage_lo95": lo,
        "miscoverage_hi95": hi,
        "unspent_nats": nats["unspent_nats"],
        "unspent_nats_lo95": nats["unspent_nats_lo95"],
        "unspent_nats_hi95": nats["unspent_nats_hi95"],
        "note": "the fixed-n interval read at each listed n on one path per replicate; "
                "its guarantee covers one prespecified n, not this use",
    }


def _valid_checkpoints(spec: dict[str, Any], horizon: int) -> list[int]:
    return [int(t) for t in spec["checkpoints"] if 1 <= int(t) <= horizon]


def _relation(row_method: dict[str, Any], ref: Method) -> str:
    parts = []
    if row_method["guarantee_class"] != ref.guarantee_class:
        parts.append(f"cross-class ({row_method['guarantee_class']} vs {ref.guarantee_class})")
    if row_method["knowledge"] != ref.knowledge:
        parts.append(f"cross-tier ({row_method['knowledge']} vs {ref.knowledge})")
    return "; ".join(parts) or "same class and tier"


def _attach_ratios(
    row: dict[str, Any], widths: dict[tuple[str, float], np.ndarray], refs: list[Method],
    law: Law, spec: dict[str, Any],
) -> None:
    meas = row["measurements"]
    a = row["config"]["alpha"]
    mine = widths.get((row["config"]["method"], a))
    ratios: dict[str, Any] = {}
    missing: dict[str, str] = {}
    for ref in refs:
        key = f"vs:{ref.name}"
        rw = widths.get((ref.name, a))
        if rw is None or mine is None:
            ok, why = compatible(ref, law)
            missing[key] = why if not ok else "the reference produced no sets in this cell (it failed)"
            continue
        rel = _relation(row["method"], ref)
        if spec["kind"] == "interval":
            ratios[key] = {**paired_width_ratio(mine, rw), "relation": rel}
            continue
        cps = _valid_checkpoints(spec, row["config"]["horizon"])
        for j, t in enumerate(cps):
            entry = meas["widths"][str(t)].setdefault("width_ratio", {})
            entry[key] = {**paired_width_ratio(mine[:, j], rw[:, j]), "relation": rel}
        last = len(cps) - 1
        ratios[key] = {**paired_width_ratio(mine[:, last], rw[:, last]), "relation": rel, "at_t": cps[last]}
    meas["width_ratio"] = ratios
    if missing:
        meas["width_ratio_unavailable"] = missing


# ── one dataset ────────────────────────────────────────────────────────────
def compare(
    x: np.ndarray,
    alpha: float = 0.05,
    ctx: Context | None = None,
    *,
    assumes: Sequence[str] = ("finite-variance",),
    methods: Sequence[str | Method] | None = None,
) -> list[dict[str, Any]]:
    """Every compatible interval for ONE dataset, side by side.

    ``assumes`` names what you are willing to assume about the data; a method
    runs only if each of its assumptions is in that list and ``ctx`` supplies
    what it needs. Methods whose optional packages are missing are skipped.
    Returns one dict per method, narrowest first, with its guarantee class and
    knowledge tier, so widths from different classes are not read as a ranking.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    ctx = ctx or Context()
    meths = _resolve(methods, get_method, list_methods(kind="interval"))
    out = []
    for m in meths:
        if m.kind != "interval" or not set(m.assumes) <= set(assumes) or not m.available:
            continue
        if any(getattr(ctx, f) is None for f in m.needs if f not in ("horizon", "rng")):
            continue
        c = ctx if not m.randomized or ctx.rng is not None else Context(
            **{**ctx.__dict__, "rng": np.random.default_rng(0)}
        )
        try:
            lo, hi = m.interval(x[None, :], alpha, c)
            out.append({"method": m.name, "lower": float(lo[0]), "upper": float(hi[0]),
                        "width": float(hi[0] - lo[0]), "guarantee": m.guarantee,
                        "guarantee_class": m.guarantee_class, "knowledge": m.knowledge,
                        "implementation": m.implementation})
        except Exception as exc:  # noqa: BLE001
            out.append({"method": m.name, "error": f"{type(exc).__name__}: {exc}"})
    return sorted(out, key=lambda r: r.get("width", float("inf")))


# ── tables ─────────────────────────────────────────────────────────────────
def summarize(
    rows: Iterable[dict[str, Any]],
    *,
    reference: str | Sequence[str] | None = None,
    cross_class: bool = False,
) -> list[dict[str, Any]]:
    """Flatten rows to a table; with ``reference``, add each cell's width ratio to it.

    A ratio is taken only within one cell (kind, law, size, level, sampling), on
    the same data, and only between methods of one guarantee class and one
    knowledge tier. A ratio across classes or tiers is refused (``width_ratio``
    is ``None`` and ``width_ratio_note`` says why) unless ``cross_class=True``,
    in which case it is reported and labeled. With several references, each
    row uses the first that is in its cell and in its class and tier.
    The ratio is the paired ratio of mean widths when the run declared the
    reference (``run(references=...)``), else the ratio of the two rows' mean widths.
    """
    from .report import tidy

    keep = ("kind", "method", "law", "size", "alpha", "guarantee", "guarantee_class", "knowledge",
            "coverage", "miscoverage", "width", "granted_nats", "unspent_nats", "unspent_nats_lo95",
            "unspent_nats_hi95", "nats_bound")
    out = []
    for rec in tidy(rows, reference=reference, cross_class=cross_class):
        if rec["status"] != "ok":
            continue
        entry = {k: rec.get(k) for k in keep}
        if rec["kind"] == "interval":
            entry["miscoverage"] = None
        else:
            entry["coverage"] = None
        if reference is not None:
            entry.update(width_ratio=rec["width_ratio"], width_ratio_se=rec["width_ratio_se"],
                         reference=rec["reference"], width_ratio_basis=rec["ratio_basis"],
                         width_ratio_note=rec["ratio_note"])
        out.append(entry)
    return out


def _headline_width(r: dict[str, Any]) -> float | None:
    meas = r["measurements"] or {}
    if r["config"]["kind"] == "interval":
        return meas.get("mean_width")
    widths = meas.get("widths") or {}
    last = str(r["config"]["horizon"])
    return (widths.get(last) or {}).get("mean_width")


# ── persistence ────────────────────────────────────────────────────────────
def check_row(row: dict[str, Any]) -> None:
    """Raise ``ValueError`` unless ``row`` has the one-row-per-cell layout.

    Required: a non-empty string ``cell_id``, dict ``config`` and
    ``measurements``, a float ``wall_s``, ``exit_status`` in
    ``("ok", "failed", "skipped")``; ``exit_reason``, when present, a string;
    ``trajectory``, when present, a list; ``schema_version``, when present, an int.
    """
    if not isinstance(row, dict):
        msg = f"a row must be a dict; got {type(row).__name__}."
        raise ValueError(msg)
    missing = [k for k in _REQUIRED_ROW_KEYS if k not in row]
    if missing:
        msg = f"row is missing {missing}."
        raise ValueError(msg)
    problems = []
    if not isinstance(row["cell_id"], str) or not row["cell_id"]:
        problems.append("cell_id must be a non-empty str")
    if not isinstance(row["config"], dict):
        problems.append("config must be a dict")
    if not isinstance(row["measurements"], dict):
        problems.append("measurements must be a dict")
    if not isinstance(row["wall_s"], (int, float)) or isinstance(row["wall_s"], bool):
        problems.append("wall_s must be a number")
    if row["exit_status"] not in EXIT_STATUSES:
        problems.append(f"exit_status must be one of {EXIT_STATUSES}")
    if "exit_reason" in row and not isinstance(row["exit_reason"], str):
        problems.append("exit_reason must be a str")
    if row["exit_status"] != "ok" and not row.get("exit_reason"):
        problems.append("a row that is not ok needs an exit_reason")
    if "trajectory" in row and not isinstance(row["trajectory"], list):
        problems.append("trajectory must be a list")
    sv = row.get("schema_version")
    if sv is not None and (not isinstance(sv, int) or isinstance(sv, bool)):
        problems.append("schema_version must be an int")
    if problems:
        msg = f"row {row.get('cell_id')!r}: " + "; ".join(problems)
        raise ValueError(msg)


def write_rows(rows: Iterable[dict[str, Any]], path: str | Path) -> Path:
    """Check each row (:func:`check_row`), write them as JSON lines, and return the path."""
    rows = list(rows)
    for r in rows:
        check_row(r)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, default=_json_default) + "\n")
    return p


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read rows written by :func:`write_rows`."""
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
