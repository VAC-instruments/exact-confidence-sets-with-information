"""conf_fiber — confidence sets as informational fibers.

**The contract.** Every construction in this library except the BCa bootstrap
of :mod:`conf_fiber.resample` produces one object: a nonnegative, unit-mean
process ``E(theta)`` indexed by the candidate parameter.
A confidence set is its sublevel set, ``{theta : log E(theta) < budget}``, or a
superset of that set, and the budget is ``log(1 / alpha)`` nats plus any
surcharge.
Every answer the library gives is read off that object in nats — including what
a set spends, and what it leaves unspent.

The duality is the field's own: a level-alpha e-CI is by definition
``C(alpha) = {theta : E(theta, alpha) < 1/alpha}`` (Ramdas & Wang, *Hypothesis
Testing with E-values*, Definition 13.1). What is added here is the accounting
on top of it — the coverage identity, the Markov slack, and the nat-scale audit
that places any construction, this library's or anyone else's, on one scale.

Modules
-------
select
    ``confidence_interval``: one call, one question, the member chosen for you
    and the reason given. Start here if you have an array and a level.
audit
    Put an existing confidence set on the nat scale, from its coverage.
calculus
    Hermitian functional calculus: eigh-based matrix functions, float64-safe.
cgf
    Cumulant generating functions and the budget <-> half-width conjugate maps.
combine
    Composition across coordinates and across sources; the coincidence bonus.
coverage
    The coverage identity and its Markov slack.
eprocess
    The e-process type and its constructors.
fiber
    ``invert_eprocess``: the sublevel-set operation at the center of the library.
betting
    The extremal two-point bet: spending the budget through the bet where no
    exact threshold exists, with validity by construction.
interval
    Gaussian intervals in closed form, and bounded-mean intervals found
    without a grid, at either threshold.
lattice
    The exact threshold on ``{0, 1}`` data, by enumeration of the null lattice.
merge
    Exact e-value merging, e-BH beside the classical BH/BY step-up, and the
    arbitrary-dependence rule.
operator
    Hermitian-operator parameters: trace-exponential fibers and their ledger.
radii
    Competitor radii: the published bounds against which the spectral fiber is measured.
resample
    The BCa bootstrap interval for any scalar statistic.
substrates
    Benchmark noise families for the operator comparison.
threshold
    The two threshold rules and the exact constants they produce.

Quick start
-----------
>>> import numpy as np
>>> from conf_fiber import confidence_interval
>>> x = np.concatenate([np.ones(30), np.zeros(70)])
>>> rec = confidence_interval(x, 0.05, look="once")
>>> rec.member
'exact lattice threshold'

``look`` has no default. The two answers guarantee different things and neither
dominates, so omitting it raises a message that explains the choice instead of
making it.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _version

from . import (
    audit as audit_mod,
    calculus,
    cgf,
    combine,
    coverage,
    eprocess,
    fiber,
    betting,
    interval as interval_mod,
    lattice,
    select,
    merge,
    operator,
    radii,
    resample,
    substrates,
    threshold,
)
from .audit import BudgetLedger, audit, audit_by_simulation
from .cgf import (
    bernoulli_cgf,
    bounded_hoeffding_cgf,
    convex_conjugate_radius,
    gaussian_cgf,
    is_cgf_majorant,
    legendre_dual_budget,
    poisson_cgf,
)
from .combine import (
    PoolLedger,
    bonferroni_vs_ellipsoid_volume_ratio,
    coincidence_bonus,
    ellipsoid_radius,
    mixed_eprocess,
    pool_sources,
)
from .coverage import CoverageLedger, gaussian_coverage_identity, markov_slack_mc
from .eprocess import EProcess, MeanOneReport, from_cgf, gaussian_eprocess
from .fiber import Fiber, invert_eprocess
from .betting import (
    extremal_two_point_interval,
    predictable_variance,
    two_point_atoms,
)
from .interval import Interval, bounded_mean_interval, interval, sequential_surcharge
from .lattice import exact_threshold_binary, is_binary, kt_regret_binary
from .select import Recommendation, confidence_interval
from .merge import (
    MergerLedger,
    bh_reject,
    e_bh,
    markov_merge,
    merge_arbitrary_dependence,
    merge_to_pvalue,
    merger_residues,
    randomized_symmetric_merge,
)
from .resample import bca_bootstrap_ci
from .threshold import (
    budget_nats,
    exhausted_threshold_gaussian,
    markov_threshold,
    one_sided_radius_z,
    price_of_anytime_validity,
    z_star,
)

try:  # pragma: no cover
    __version__ = _version("conf-fiber")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0.dev0"

__all__ = [
    "__version__",
    # modules
    "audit_mod",
    "calculus",
    "cgf",
    "combine",
    "coverage",
    "eprocess",
    "fiber",
    "interval_mod",
    "merge",
    "operator",
    "radii",
    "resample",
    "substrates",
    "threshold",
    # the wedge: audit anything, including other libraries' output
    "audit",
    "audit_by_simulation",
    "BudgetLedger",
    # the core operation
    "invert_eprocess",
    "Fiber",
    "EProcess",
    "from_cgf",
    "gaussian_eprocess",
    "MeanOneReport",
    # closed forms
    "interval",
    "bounded_mean_interval",
    "betting",
    "extremal_two_point_interval",
    "predictable_variance",
    "two_point_atoms",
    "lattice",
    "select",
    "confidence_interval",
    "Recommendation",
    "exact_threshold_binary",
    "is_binary",
    "kt_regret_binary",
    "sequential_surcharge",
    "Interval",
    # thresholds and constants
    "budget_nats",
    "z_star",
    "one_sided_radius_z",
    "markov_threshold",
    "exhausted_threshold_gaussian",
    "price_of_anytime_validity",
    # the accounting
    "gaussian_coverage_identity",
    "markov_slack_mc",
    "CoverageLedger",
    # cgf / conjugate machinery
    "gaussian_cgf",
    "bernoulli_cgf",
    "poisson_cgf",
    "bounded_hoeffding_cgf",
    "legendre_dual_budget",
    "convex_conjugate_radius",
    "is_cgf_majorant",
    # composition
    "mixed_eprocess",
    "ellipsoid_radius",
    "bonferroni_vs_ellipsoid_volume_ratio",
    "coincidence_bonus",
    "pool_sources",
    "PoolLedger",
    # merging
    "merge_to_pvalue",
    "merger_residues",
    "markov_merge",
    "merge_arbitrary_dependence",
    "randomized_symmetric_merge",
    "e_bh",
    "bh_reject",
    "MergerLedger",
    # resampling
    "bca_bootstrap_ci",
]
