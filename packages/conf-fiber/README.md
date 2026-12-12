# conf-fiber

**Confidence sets as informational fibers — and an accounting of each set's cost in nats.**

Observations of a scalar go in as a NumPy array of shape `(n,)`, with a level
`alpha` in `(0, 1)`. A confidence set from `select`, `interval`, `betting` or
`fiber` comes back as a frozen record
(`Interval`, `Recommendation`, `Fiber`) of floats, strings and arrays, with
its budget in **nats**. The intervals of `select`, `interval`, `betting` and
`fiber` are read off an e-process: a nonnegative, unit-mean process over the
candidate parameter. Each interval is the set where that process lies below
its threshold, or a superset of that set. On `{0, 1}` data,
`bounded_mean_interval(threshold="exact")` returns the hull of the set, since
the set can carry an island. On general `[0, 1]` data,
`bounded_mean_interval(threshold="markov")` returns a kl-ball around the
sample mean that contains the set. In the benchmark, an interval method maps replicates of shape
`(reps, n)` to lower and upper endpoints of shape `(reps,)`, and a sequence
method maps paths of shape `(reps, T)` to endpoints of the same shape.
Randomized members draw from the `numpy.random.Generator` you pass. The core
needs only NumPy and SciPy.

The duality itself is the field's own, and no part of it is claimed by this
library: a level-`alpha` e-CI is *by definition*
`C(alpha) = {theta : E(theta, alpha) < 1/alpha}` (Ramdas & Wang, *Hypothesis
Testing with E-values*, Definition 13.1). What is added here is the accounting
on top — the coverage identity, the Markov slack made explicit by that identity, and a
nat-scale audit that places **any** construction, this library's or anyone
else's, on one scale.

## Install

```bash
pip install conf-fiber                # library only (NumPy + SciPy)
pip install "conf-fiber[plot]"        # + Matplotlib, for the benchmark figures
pip install "conf-fiber[bench]"       # + the incumbents, for benchmarking only
```

**Required:** Python >= 3.10, `numpy >= 1.24`, `scipy >= 1.11`. Importing
`conf_fiber` pulls in nothing else.

**Optional**, each lazily imported only where it is used:

- `[plot]` — Matplotlib, for `bench.plots` and `python -m conf_fiber.bench plot`.
- `[bench]` — `confseq` and friends. See [Benchmarking](#benchmarking).

## Quick start: get an interval

One call, and one question only you can answer.

```python
import numpy as np
from conf_fiber import confidence_interval

x = np.concatenate([np.ones(30), np.zeros(70)])   # 30 successes in 100

rec = confidence_interval(x, 0.05, look="once")
rec.as_tuple()      # (0.2142, 0.3986)
rec.member          # 'exact lattice threshold'
rec.unspent_nats    # 2.531, the regret charged at the Markov threshold, in nats

confidence_interval(x, 0.05, look="monitored").as_tuple()   # (0.1657, 0.4628)
```

`look` has **no default**. Omitting it raises a message that sets out the
choice for the caller: `once` is a sample size fixed in advance and read
once, `monitored` is anything you may read as data arrive, stop on, or pick the
level for afterwards. The second is wider by a factor that depends on the data
and on `n`: `1.61x` on the example above.

Everything else is inferred. General `[0, 1]` data read once gets the extremal
two-point bet, which spends the budget through the bet where no exact threshold
exists:

```python
rng = np.random.default_rng(0)
rec = confidence_interval(rng.beta(2, 5, 200), 0.05, look="once", rng=rng)
rec.as_tuple()      # (0.2716, 0.3118)
rec.member          # 'extremal two-point bet, randomized inversion'
rec.cost            # ''
```

That member inverts at a randomized threshold, so the set is a random one: pass
`rng=` to make a call reproducible.

`cost` is reserved for a better member known to exist and not implemented here;
no route fills it in this release.

## Audit the interval you already have

`audit` prices a confidence set that already exists, from its coverage and its
level alone. It needs no change to the code that produced the set.

```python
import numpy as np
from conf_fiber import audit, price_of_anytime_validity

# You measured your method's coverage at nominal 95% and got 99.37%.
led = audit(coverage=0.9937, alpha=0.05)

print(led.granted_nats)          # 2.996  — the grant at alpha=0.05
print(led.demanded_nats)         # 5.067  — the nats demanded by your boundary
print(led.unspent_nats)          # 2.071  — over-coverage, in nats
print(led.over_coverage_factor)  # 7.9x   — realized error prob. vs the level
print(led.verdict)
# 'spends 2.07 nats beyond its grant: the realized error probability is
#  7.9x below alpha=0.05, so the set is wider than required at this level.'

# The Markov-threshold half-width over the Wald half-width, at the same n. It is
# also the width premium of a confidence sequence at its design sample size:
price_of_anytime_validity(0.05)    # 1.3934  (width);  1.94x in sample size
price_of_anytime_validity(0.001)   # 1.1863  (width);  1.41x in sample size
```

`audit_by_simulation` takes a callable that produces an interval — from
`scipy`, `statsmodels`, `confseq`, or your own code — measures the coverage
attained by that interval, and prices it in nats.

## Building sets

```python
from conf_fiber import interval, invert_eprocess, gaussian_eprocess

x = np.random.default_rng(0).normal(size=500)

# Closed form, at the threshold you name (the default is "markov"):
interval(x, 0.05, sigma=1.0, threshold="markov")     # coverage >= 1-alpha at this level and this n (Markov)
interval(x, 0.05, sigma=1.0, threshold="exhausted")  # coverage exactly 1-alpha, this n only

# The general operation, for any family you can write a CGF for:
e = gaussian_eprocess(x, sigma=1.0, alpha=0.05)
f = invert_eprocess(e, np.linspace(-0.4, 0.4, 20001), alpha=0.05, threshold="markov")
f.interval(); f.unspent_nats        # the set, and the nats left over at each candidate
```

## The two thresholds

The low-level constructors default to `threshold="markov"`; name the threshold
anyway. For an e-process fixed in advance the two answers guarantee different
things and **neither dominates**. The closed-form Gaussian member at the Markov
threshold re-tunes its tilt to `n` and `alpha`, so its guarantee holds at one
level and one `n`, as Wald's does, and the interval is wider: on Gaussian data
the Wald interval dominates that member.

`confidence_interval` settles the choice with one question. Which threshold you
need is a fact about your protocol, not about your data, so it takes `look=` and
infers the rest. If you call `interval` or `invert_eprocess` directly, the
choice is yours: pass `threshold=`.

| | `threshold="markov"` | the exhausted budget (`threshold="exact"` on binary data) |
|---|---|---|
| Guarantee | coverage >= 1-alpha at **every** level and **every** n, for an e-process fixed in advance | coverage **exactly** 1-alpha on a continuous null law; at least 1-alpha on the binary lattice (see below) |
| Gives up | exactness — over-covers by a computable slack | both simultaneities; one level, one n |
| Gaussian half-width | `sigma * z_* / sqrt(n)`, `z_* = arccosh(alpha^-2)/sqrt(2 log(1/alpha))`; the tilt is re-tuned to n and alpha, so this half-width is valid at that n and that level only | `sigma * z_{alpha/2} / sqrt(n)` — the Wald interval |
| Computable? | always | needs the null law: closed-form Gaussian (`interval`), lattice enumeration on binary (`bounded_mean_interval(threshold="exact")`), **in general neither** |

`bounded_mean_interval(threshold="exact")` inverts the lattice threshold without
a grid over the candidate mean. The set of means accepted by the threshold can
carry an island, and the interval returned is the hull of the whole set, so its
coverage is at least 1-alpha at every true mean. Each end lies within 1e-9 of
the set's infimum or supremum and is rounded outward. A comparison with alpha
too close for floating point is made again with rigorous bounds at rising
precision. One still open at the highest precision is settled as acceptance,
which can only widen the interval. Measured at alpha down to 1e-12, a call took
under 1 s up to n = 10^6 and 4 to 8 s at n = 10^7. `threshold="exact"` accepts
at most 10^8 observations, the size up to which the error of its floating-point
binomial tails was measured, and raises above that.

Asking for `"exact"` where the null law is unavailable raises, and says why.
Substituting the Bernoulli-lattice threshold for general `[0,1]` data was
measured to exclude the truth with probability **0.56** against a nominal 0.05,
so the library will not do it quietly.

## Where the conservativeness comes from

Markov's inequality. Reaching `E = 100` needs `|Z| ~ 3.26` where `p = 0.01`
needs `|Z| ~ 2.58`, and that gap propagates into every set thresholded at
`1/alpha`. This library reports that gap in nats:

```python
from conf_fiber import gaussian_coverage_identity
led = gaussian_coverage_identity(0.05)
led.coverage      # 0.993684  — the coverage delivered by a nominal-0.95 fiber
led.slack         # 0.262207  — the expected overshoot past the threshold
led.wasted_nats   # 2.0690    — granted 3.00 nats, the boundary demands 5.06
```

## Composition

One budget, spent across coordinates, across sources, or across time.

```python
from conf_fiber import bonferroni_vs_ellipsoid_volume_ratio, pool_sources, sequential_surcharge

means = np.array([0.4, 0.6, 0.5])
variances = np.array([1.0, 2.0, 0.5])

bonferroni_vs_ellipsoid_volume_ratio(10, 0.05)   # 1.69e-01
bonferroni_vs_ellipsoid_volume_ratio(50, 0.05)   # 1.14e-08
sequential_surcharge(v_n=100.0, v_0=1.0)         # 2.3076 nats, additive on the boundary
pool_sources(means, variances, alpha=0.05)       # full pooled efficiency at one allowance
```

## Merging e-values

For independent e-values, the fallback is Markov on the product,
`1 / prod(e_i)`. The Dirichlet-average merger dominates it pointwise. Its
p-value is Markov's answer plus **one signed residue per e-value that argues
against rejection**.

```python
from conf_fiber import merge_to_pvalue, merger_residues, e_bh, merge_arbitrary_dependence

evalues = np.array([8.0, 0.4, 1.0, 3.0])

merge_to_pvalue(np.array([8.0, 0.4]))        # 0.1941  vs Markov's 0.3125
merger_residues(np.array([8.0, 0.4]))        # the decomposition, term by term
e_bh(evalues, alpha=0.05)                    # FDR under arbitrary dependence
merge_arbitrary_dependence(evalues)          # the weighted mean — the only admissible rule
```

**Attribution.** The Dirichlet merger and its domination of Markov are Gaffke's,
in the form studied by Ming; the demi-supermartingale behind the randomized
variant is Ming's; `e-BH` is Wang & Ramdas (JRSS-B 2022). The residue
decomposition and its reading as a ledger are this library's. Averaging being
the *only* admissible merge under arbitrary dependence is a theorem
(Vovk & Wang 2021; Wang, Biometrika 2025) — not an engineering gap.

## Measured comparisons

This library is **not** uniformly tighter than the state of the art. Every
loss below is named with its comparator.

| Regime | vs empirical-Bernstein family | vs WSR hedged capital | vs best exact classical |
|---|---|---|---|
| **Time-uniform** (confidence sequences, read through the running intersection) | binary: **win, 1.15–1.57x**; general [0,1]: loses in 12 of 20 cells, to 0.30x | binary: win in 7 of 9 cells; general [0,1]: **loses in 16 of 20 cells** | — |
| **Fixed n, binary**, `threshold="exact"` | **win, 1.5–3x** | win, 1.2–1.4x | **ties Blaker** (0.98–1.02x in expected width over 15 configurations) |
| **Fixed n, binary**, `threshold="markov"` | win in 7 of 12 cells; PrPl-EB narrower in 5, to 0.89x | **loses in all 12 measured cells** | **1.45–1.79x wider than Blaker** (in expected width over 15 configurations) |
| **Fixed n, general [0,1]**, `extremal_two_point_interval` | win | **win** | — |
| **Fixed n, general [0,1]**, granted budget | win in 6 of 20 cells; PrPl-EB narrower in 14, to 0.30x | **loses in all 20 measured cells** | — |

Both comparisons with Blaker are measured in expected width at alpha = 0.05
over 15 configurations: n = 25, 50, 100, 200 or 500, each at true mean 0.1,
0.3 or 0.5.

Against the randomized Gaussian-efficient betting interval of Martinez-Taboada
and Ramdas (arXiv:2608.21694; `ge-betting-randomized` in the benchmark),
`extremal_two_point_interval` is within 1% in mean width on five Beta laws,
Beta(1, 1), (2, 5), (0.5, 0.5), (10, 30) and (0.5, 5), at n = 100, 400 and
1000. On a more skewed Beta(0.5, 50), which the benchmark's registry does not
carry, it is about 5% narrower at n = 100, 3–4% wider at n = 300 and 400, and
within 1% at n = 1000.

Two readings of this table need care. The binary rows are split by threshold:
the tie with Blaker belongs to the exact threshold, and the Markov member runs
1.45–1.79x wider. In the granted-budget row, the empirical-Bernstein cell reads
"win in 6 of 20 cells" because the predictable-plug-in variant is narrower in
the other 14, to 0.30x. A table that omits the comparator you lose to is an
overclaim, and so is a table that reports only the aggregate; the counts for
that cell are given above.

The fixed-n general-data loss has two named causes. The granted-budget member
is a kl-ball around the sample mean, so it ignores the variance of the data: on
the 20 measured cells it is 1.0–6.6x as wide as the Krichevsky-Trofimov
mixture's set inverted on the data themselves, and 6.6x on Beta(10, 30) at
n = 300. The second cause is the threshold: no exact threshold exists there, so
the set spends none of the 1.7–4.3 nats recovered by the exact threshold on
binary data in the table's 15 configurations, while a betting method tunes to
the horizon.

An oracle threshold calibrated on the true law closes the gap and is not a
procedure. Between Markov and that oracle sit two implementable positions, and
**this release ships one of them**.

`extremal_two_point_interval` spends the budget through the bet, not through
the threshold: matching the candidate mean and the predictable variance pins the
extreme point of the moment class, and the betting fraction is the exact finite
difference of its conditional rejection probability. Validity is by construction
— the wealth is mean one under every law with the candidate mean — so there is no
certificate and no level split. It is 1.5–7.1x narrower than the granted-budget
member over 8 measured cells, at coverage 0.9497 against nominal 0.95 over 3,000
replicates on the tightest cell.

The second position is a threshold **certified** over the two-point extreme
points. It is not implemented here.

What this library offers that the alternatives do not is the accounting: which
nats went where, and how many were wasted.

## Benchmarking

> **The benchmark suite calls each incumbent's published implementation where
> one exists.**

Where no published implementation exists, the comparator is transcribed from the
source paper with the equation cited in its registration, and ambiguous cases
are resolved **in the comparator's favor**. Where both exist, both are
registered under distinct names, one names the other in `variant_of`, and a
test checks that they agree where they should. A comparison
table that omits the comparator you lose to is an overclaim.

`conf_fiber.bench` holds the registry, the laws, the runner, the reports, the
figures and the command line. Every method is registered with what it assumes
about the data, what it guarantees, the side information read by the method (which sets
its **knowledge tier**: `nothing`, `range`, `proxy`, `moment`, `variance`,
`law`), the work it is cited from, and where its code comes from (`published:`,
`transcribed:` or `native:`). Its guarantee sets its **guarantee class**: exact
and conservative fixed-n intervals share `fixed-n`; a pilot-conditional interval,
an asymptotic one, a time-uniform sequence, a time-uniform asymptotic one and
a control (`none`) each have their own. Widths are ranked only within one class
and one tier.

### Run a benchmark, place your method, draw the figure

One decorator registers a method. Every benchmark, table and figure made in a
process that imports the registering module then includes the method, with no
other edit, and the contract tests check the method once the test session imports
that module (for example from a `conftest.py`). The example runs in seconds on a
laptop; drawing needs the `plot` extra.

```python
import numpy as np
from conf_fiber import bench

@bench.register("my-interval", kind="interval", guarantee="conservative",
                assumes=("bounded",), needs=("bounds",),
                reference="Author (2027), arXiv:...",
                implementation="native: mypackage.my_interval", vectorized=True)
def my_interval(x, alpha, ctx):          # x: (reps, n); ctx.bounds = (a, b)
    a, b = ctx.bounds
    m = x.mean(axis=1)
    r = (b - a) * np.sqrt(np.log(2 / alpha) / (2 * x.shape[1]))   # replace with your construction
    return np.clip(m - r, a, b), np.clip(m + r, a, b)              # arrays of shape (reps,)

rows = bench.run(["my-interval", "hoeffding", "student-t", "wald-z"],
                 ["beta-2-5", "beta-0.5-5"], n=[25, 100, 400], reps=4000,
                 references=["hoeffding", "student-t"])
bench.write_rows(rows, "rows.jsonl")
bench.plots.information_plane(rows, reference="hoeffding", out="plane.pdf")
print(bench.markdown_report(rows, reference=["hoeffding", "student-t"]))
```

The same from the shell:

```bash
python -m conf_fiber.bench run --methods hoeffding student-t wald-z --laws beta-2-5 \
    --n 25 100 400 --reps 4000 --references hoeffding student-t --out rows.jsonl
python -m conf_fiber.bench report rows.jsonl --reference hoeffding student-t
python -m conf_fiber.bench plot rows.jsonl --figure information-plane --out plane.pdf
python -m conf_fiber.bench plot rows.jsonl --figure width-vs-n --out widths.pdf
python -m conf_fiber.bench list                       # every registered method, with its tier
python -m conf_fiber.bench laws --satisfies bounded   # the 15 laws on bounded support
```

Pass `--plugin mypackage.bench_methods` to `run`, and the module that
registers your methods is imported before the run.

### What a row holds

`bench.run` returns one row per cell (method, law, n or horizon, alpha). Within
a block (one law and one n), every method sees the same data, so ratios between
methods are paired. Seeds come from a stable hash of the block's names, so a
cell reproduces alone, in any order, and in a worker process (`jobs=`). Each
row is one JSON line:

- `cell_id`, `config`, `measurements` (always a dict), `wall_s`, and
  `exit_status`: `"ok"`, `"failed"` (the error in `exit_reason`, the run goes
  on) or `"skipped"`.
- `schema` (`"cs-bench/1"`), an integer `schema_version`, the method's facts,
  the law's facts, `per_call_s`, package `versions`, and `host` (threads and
  workers).

**The nat scale.** Every scored row is priced in nats through `conf_fiber.audit`.
A level-`alpha` set is granted `log(1/alpha)` nats. A set whose realized
miscoverage is `m` demands `log(1/m)`. The difference `log(alpha/m)` is its
**unspent budget**: positive when the set over-covers, negative when it
under-covers. Each comes with a 95% interval carried through from the Wilson
interval on coverage, together with the over-coverage factor `alpha/m`. When no
replicate missed, the point estimate is unbounded: the row reports the lower
bound only (`nats_bound: "lower-only"`) and says so in `nats_note`. For a
sequence the same numbers come from time-uniform miscoverage, and each
checkpoint also reports the miscoverage reached by that time.

**Paired ratios.** With `references=[...]`, each row carries
`width_ratio["vs:<reference>"]`: the ratio of mean widths and the mean of
per-replicate ratios, each with a paired standard error, and the fraction of
replicates left out (an infinite width, or a zero-width reference). The
references run too, so their rows appear. `bench.summarize` and the reports
refuse a ratio across guarantee classes or knowledge tiers unless
`cross_class=True`, and then label the classes or tiers spanned by the ratio.

**Randomized methods** draw from a generator keyed by method, law and n, so
every level of a cell shares one draw and the sets nest across levels as
designed.

**Prefix pairing.** `sampling="prefix"` draws one path per replicate and
evaluates each fixed-n interval on its first n observations. The paths are the
ones drawn by a sequence run with `horizon=path_length` and the same seed, so a
fixed-n interval at n is paired with a sequence read at n. Each prefix row also
reports `peeking`: how often the interval missed at some evaluated n up to this
one, a use covered by no fixed-n guarantee.

**A named method never drops out.** When a run names a method whose optional
package is missing, it refuses to start and says which package to install. With
no methods named, unavailable ones are left out (`unavailable="record"` writes
a `"skipped"` row for each cell instead). `list` marks them unavailable, and
`compare` skips them.

**Threads.** `run` limits numerical libraries to one thread per process by
default (`threads=1`), and `jobs=N` runs blocks in N single-threaded worker
processes. Wall times are then reproducible, and the workers do not oversubscribe
the cores. Workers start single-threaded through the environment; in the calling
process the limit needs `threadpoolctl`, and each row records the route that
applied the limit (`host.threads_applied_by`).
With `jobs > 1`, run the benchmark from a script, under
`if __name__ == "__main__":`, since each worker imports the module again.

### Figures

`bench.plots` (needs the `plot` extra) draws four figures from rows. Each
returns a matplotlib figure and saves it with `out=`:

- `information_plane`: unspent nats (x) against width relative to one
  reference on the same data (y), one point per method, color = knowledge tier,
  marker = guarantee class, one panel per law and sample size. A point right of zero
  over-covers; an open marker with an arrow never missed and sits at its lower
  bound.
- `width_vs_n`: the width ratio against n, one panel per tier and class, each
  against its own reference.
- `binary_coverage`: coverage against the Bernoulli mean with the nominal line,
  on an axis spaced by the nats demanded by each coverage.
- `sequence_widths`: confidence-sequence widths at the checkpoints, each line
  annotated with its time-uniform miscoverage in nats.

### The contract tests

`tests/test_bench_contract.py` is parametrized over the registry: complete
metadata, call shapes, `lower <= upper`, nesting in `alpha`, translation
equivariance where it applies, reproducibility of randomized sets, and a fast
coverage smoke on a law that satisfies the method's assumptions. A method that
fails one is broken or registered with the wrong assumptions. The coverage smoke
of a method in an expensive cost tier runs with the slow tests. The properties
read by the tests are declared at registration: `nested_in_alpha`,
`translation_equivariant`, `scale_equivariant`, `symmetric`,
`depends_on_count`, `running_intersection`, `endpoint_tol`, `examples` and
`identical_to`. `tests/test_bench_core.py` checks the rows, the nat-scale
arithmetic, the refusals, the sampling modes and the figures.

`python -m pytest` runs the fast tests in about a minute on one core. The checks
marked `slow`, long coverage sweeps and exact enumerations among them, run with
`python -m pytest -m slow`.

`.[bench]` pulls in the published implementations: `statsmodels` (proportion
intervals) and `confseq` (betting, predictable-mixture and conjugate-mixture
sequences). `confseq` 0.0.11 publishes wheels for CPython 3.7 to 3.10 only; on
a newer Python it builds from source and needs the Boost C++ headers
(`brew install boost`, or `apt install libboost-dev`). Its code uses
`np.float_`, which NumPy 2 removed, so run it with NumPy below 2. Four
proportion intervals come from `astropy`, which no extra installs:
`wilson-astropy`, `jeffreys-astropy`, `wald-binomial-astropy` and
`bayes-uniform`. Without `astropy` the method list marks the four unavailable,
and `pip install astropy` adds them.

## Module layout

| Module | Purpose |
|---|---|
| `audit` | Put any existing confidence set on the nat scale |
| `bench` | The benchmark: registry, laws with exact means, runner, contract tests, command line |
| `betting` | The extremal two-point bet: spending the budget on general `[0, 1]` data |
| `calculus` | Hermitian functional calculus: eigh-based matrix functions |
| `cgf` | CGFs and the budget <-> half-width convex-conjugate maps |
| `combine` | Composition across coordinates and sources; the coincidence bonus |
| `coverage` | The coverage identity and its Markov slack |
| `eprocess` | The e-process type and its constructors |
| `fiber` | `invert_eprocess` — the sublevel-set operation |
| `interval` | Gaussian intervals in closed form, and bounded-mean intervals found without a grid, at either threshold |
| `lattice` | The exact threshold on `{0, 1}` data, by enumeration of the null lattice |
| `merge` | Exact e-value merging, e-BH, arbitrary-dependence merging |
| `operator` | Hermitian-operator parameters: trace-exponential fibers and their ledger |
| `radii` | Competitor radii: the published bounds against which the spectral fiber is measured |
| `resample` | `bca_bootstrap_ci` — the BCa bootstrap interval |
| `select` | `confidence_interval` — one call, one question, the reason given |
| `substrates` | The benchmark noise families of the operator comparison |
| `threshold` | The two threshold rules and the exact constants |

## Attribution

The bounded-mean two-horse construction and the universal-portfolio mixture over
the bet are **Ryu & Bhatt** (IEEE Trans. Inform. Theory 70(10):7143–7161, 2024;
arXiv:2207.12382). Only the exact threshold at which the resulting e-process is
inverted is this library's. e-BH is Wang & Ramdas (JRSS-B 2022), as cited in
the `merge` module docstring.
Adjacent recent work on the same ground: de la Peña, Klass et al., *The Exact
Ville Identity with Applications to E-Values* (arXiv:2607.04620); Blier-Wong & Wang, *Improved thresholds for
e-values* (arXiv:2408.11307); Mathis & Waudby-Smith, *Confidence Horizons*
(arXiv:2608.03889).

## License

MIT.
