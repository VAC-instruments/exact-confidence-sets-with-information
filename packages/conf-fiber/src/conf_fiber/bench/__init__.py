"""Benchmark any confidence interval or sequence for a mean against every other.

Every built-in method is registered with what it assumes, what it guarantees,
what side information it reads, the work it is cited from, and where its code
comes from. :func:`run` measures coverage and width on laws whose mean is known
exactly; :func:`compare` lays every applicable interval for one dataset side by
side.

Run a benchmark:

>>> from conf_fiber import bench
>>> rows = bench.run(["hoeffding", "student-t"], ["beta-2-5"], n=[50], reps=200, seed=1)
>>> sorted({r["config"]["method"] for r in rows})
['hoeffding', 'student-t']

Add a method in a few lines, and every benchmark and contract test picks it up:

>>> import numpy as np
>>> @bench.register("demo-wald", kind="interval", guarantee="asymptotic",
...                 assumes=("finite-variance",), reference="Wald (1943)",
...                 implementation="native: docs example", vectorized=True,
...                 replace_existing=True)
... def demo_wald(x, alpha, ctx):
...     m, s = x.mean(axis=1), x.std(axis=1, ddof=1)
...     r = 1.959963984540054 * s / np.sqrt(x.shape[1])
...     return m - r, m + r
>>> "demo-wald" in [m.name for m in bench.list_methods()]
True
>>> bench.unregister("demo-wald")

Every scored row is priced in nats: a level-``alpha`` set is granted
``log(1/alpha)``, demands ``log(1/m)`` at realized miscoverage ``m``, and leaves
``log(alpha/m)`` unspent (negative when it under-covers). Declare references and
each row also carries its width relative to them on the same data:

>>> rows = bench.run(["hoeffding", "student-t"], ["beta-2-5"], n=[50], reps=200, seed=1,
...                  references=["hoeffding"])
>>> round(rows[0]["measurements"]["granted_nats"], 3)
2.996
>>> sorted(rows[1]["measurements"]["width_ratio"])
['vs:hoeffding']

:mod:`.report` turns rows into tables ranked only within one guarantee class and
one knowledge tier; :mod:`.plots` draws the information plane (unspent nats
against relative width, every method at once) and three companion figures.

From the shell: ``python -m conf_fiber.bench list``, ``python -m conf_fiber.bench run --help``,
``python -m conf_fiber.bench plot rows.jsonl --figure information-plane --out plane.pdf``.

The benchmark calls each incumbent's published implementation where one exists.
Where none exists, the comparator is transcribed from its source, with the
equation cited in its registration, and ambiguities are resolved in the
comparator's favor.
"""

from __future__ import annotations

from .laws import (
    Law,
    bernoulli_law,
    beta_law,
    gaussian_law,
    get_law,
    list_laws,
    lognormal_law,
    lomax_law,
    parent_law,
    register_law,
    student_t_law,
    two_point_law,
    uniform_law,
)
from .metrics import (
    interval_measurements,
    nats_measurements,
    paired_width_ratio,
    sequence_measurements,
    wilson_interval,
)
from .registry import (
    ASSUMPTIONS,
    DEPENDENCE,
    GUARANTEE_CLASSES,
    GUARANTEES,
    KINDS,
    KNOWLEDGE_TIERS,
    SIDE_INFORMATION,
    VARIANTS,
    Context,
    Method,
    available_methods,
    get_method,
    guarantee_class,
    list_methods,
    register,
    unregister,
)
from .runner import (
    SCHEMA,
    SCHEMA_VERSION,
    UnavailableMethodError,
    check_row,
    compare,
    compatible,
    load_rows,
    run,
    summarize,
    thread_limit,
    write_rows,
)
from . import plots, report  # plots imports matplotlib only when a figure is drawn
from .report import budget_table, markdown_report, tables, tidy

__all__ = [
    "ASSUMPTIONS",
    "DEPENDENCE",
    "GUARANTEES",
    "GUARANTEE_CLASSES",
    "KINDS",
    "KNOWLEDGE_TIERS",
    "SCHEMA",
    "SCHEMA_VERSION",
    "SIDE_INFORMATION",
    "VARIANTS",
    "Context",
    "Law",
    "Method",
    "UnavailableMethodError",
    "available_methods",
    "bernoulli_law",
    "beta_law",
    "budget_table",
    "check_row",
    "compare",
    "compatible",
    "gaussian_law",
    "get_law",
    "get_method",
    "guarantee_class",
    "interval_measurements",
    "list_laws",
    "list_methods",
    "load_rows",
    "lognormal_law",
    "lomax_law",
    "markdown_report",
    "nats_measurements",
    "paired_width_ratio",
    "parent_law",
    "plots",
    "register",
    "register_law",
    "report",
    "run",
    "sequence_measurements",
    "student_t_law",
    "summarize",
    "tables",
    "thread_limit",
    "tidy",
    "two_point_law",
    "uniform_law",
    "unregister",
    "wilson_interval",
    "write_rows",
]
