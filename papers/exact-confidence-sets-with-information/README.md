# Exact confidence sets spend information budgets

Reproduction code for the paper by Akshay Balsubramani. The paper's PDF is
[`paper/exact-confidence-sets-with-information.pdf`](paper/exact-confidence-sets-with-information.pdf);
it has no arXiv identifier yet. The PDF's version and checksum are recorded in
`paper/RELEASE.json`. To cite the paper, use `CITATION.cff`.

Every level-$(1-\alpha)$ confidence set is granted a fixed information budget of
$\log(1/\alpha)$ nats. A set that misses with probability $q \le \alpha$ has an unused
budget of exactly $\log(\alpha/q)$ nats, its over-coverage in nats. Any such set is
the fiber of an e-value, its non-coverage indicator divided by $\alpha$. For the
intervals here that threshold the e-process built from the exact cumulant
generating function at $1/\alpha$, the boundary is where accumulated log-evidence
first reaches the budget; the radius is the budget's convex-conjugate image for a
one-sided interval and its cosh-inverse image for a symmetric one. Exact,
asymptotic, adaptive and sequential constructions all land on this one nat scale,
whoever built them.

The budget is granted by Markov's inequality and used by solving the coverage
identity. The Markov threshold $1/\alpha$ on a fixed e-process controls error at every
stopping time for each fixed level and gives a separate, size-weighted
guarantee at a level chosen after the data. It pays for that in over-coverage.
Solving the coverage identity for the threshold instead gives exact coverage
when the statistic's null law is atomless. For a Gaussian mean with known
variance, this calibration of the symmetric statistic returns the Wald interval,
the family's calibrated member (`threshold="exhausted"` in the package). The factor
between the two widths is the closed-form price of the stronger guarantee.

The same accounting distinguishes the cost of calibration from the cost of
combining evidence across coordinates or sources. Across Gaussian coordinates with
known diagonal covariance the budget gives an ellipsoid, super-exponentially
smaller in the dimension than the Bonferroni hyperrectangle at matched nominal coverage.
In the Gaussian model, time-uniform validity adds a closed-form mixture surcharge.
Across independent sources the budget gives full pooled efficiency, plus, for
Gaussian sources with known variances, a coincidence bonus that is a
relative-entropy Jensen gap: zero at agreement and, for two sources of equal
variance, unbounded in the distance between their means. Across noncommuting
directions the dimensional surcharge is bounded by an entropy in place of the
ambient-dimension factor of the matrix concentration inequalities.

## The code

The confidence-set machinery lives in one library, conf-fiber, which is
installed as a dependency. The demonstrations in
`reproduce/` are thin scripts that call the library or the two local pieces
described below. The notebooks in
`notebooks/` draw the paper's figures and tables from stored results, without
importing the library. The library holds the budget audit, the coverage
identity, the e-process and its inversion into a fiber, the interval closed
forms, the pooling ledger, and the operator substrate under the matrix
comparison. The scripts import it as `conf_fiber`.

Two pieces are local. `reproduce/_ledger_grid.py` is this paper's own
bounded-mean ledger. It is specific to this paper, so it stays in this folder.
`reproduce/_comparators.py` holds the sequential comparators the
intervals are measured against (hedged-capital betting, predictable-plug-in
empirical Bernstein, Hoeffding, the Robbins normal mixture) and the exact path
enumeration used by the smoke test.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the tested version, `conf-fiber==0.1.0`, and pip
installs it from PyPI, where the package's name is `conf-fiber`
(`pip install conf-fiber`). Until that version is on PyPI, install the package
from this repository first. From this folder:

```bash
pip install ../../packages/conf-fiber
pip install -r requirements.txt
```

The pinned versions need Python 3.11 or later. Running the code needs no GPU and no more than a laptop.

## Start here

```bash
python3 smoke_test.py
```

Four checks, each against a value the mathematics fixes in advance: the budget identity, the Gaussian
coverage identity against simulation, the e-process being mean one, and the
fiber inversion round-tripping against the closed form. In the third, on binary
data of length $n$ there are $2^n$ paths with known
probabilities, so the expected wealth is an exact finite sum and must be $1$.
At $n = 8$ and three candidate means it comes out within $3.3\times10^{-16}$
of $1$, the rounding error of the sum.

## The scripts

| script | what it shows | runtime |
|---|---|---|
| `reproduce/budget_audit.py` | The central accounting. The budget a level grants, what over-coverage costs read straight off a coverage number, and the two thresholds on the same data: measured coverage $0.9939$ for the Markov rule against the identity's closed-form $0.993684$, and $0.9480$ for the exhausted rule against its nominal $0.95$. | ~1s |
| `reproduce/coverage_and_baselines.py` | The set as a fiber. Grid inversion agrees with the closed form to within one grid step; unspent nats are positive inside, zero at the boundary, negative outside; coverage tracks the identity at three levels; and the interval runs $1.05$–$1.15\times$ narrower than a normal-mixture sequence with the same anytime guarantee. | ~4s |
| `reproduce/bounded_mean_ledger.py` | The bounded-mean ledger's anytime and fixed-horizon members beside hedged capital, empirical Bernstein and Hoeffding on four laws and three horizons, with coverage on the same draws. The local hedged-capital sequence uses a conservative bet, at most $0.45$ and not tuned to the horizon, so it runs $1.7$–$4.5\times$ wider than the anytime ledger and wider than Hoeffding in 7 of the 12 cells. The anytime ledger's margin over Hoeffding is widest on the two lowest-variance laws. With rate, truncation and statistic all matched, the paper finds the ledger narrower than hedged capital, or wider by at most 1.2 percent, on every continuous real column at every size and level measured. | ~2min |
| `reproduce/coincidence_bonus_pooling.py` | Sharing one budget across independent sources. Pooling four Gaussian sources narrows the interval $1.37\times$ against the best single source at the one budget, where splitting the level across them would cost exactly $\log 4$ nats; the coincidence bonus is exactly zero when the sources agree and grows without bound with the separation, in nats, of two sources concentrated on opposite outcomes. | ~1s |
| `reproduce/ellipsoid_and_sequential.py` | The same budget in $d$ dimensions and over time. The ellipsoid-to-hyperrectangle volume ratio falls to $7\times10^{-20}$ by $d=100$; the mixture surcharge costs under a factor of two in width across a $10^5$-fold increase in intrinsic time. | ~1s |
| `reproduce/operator_fiber_demo.py` | The ambient-dimension factor replaced by a surcharge bounded by an entropy. The dimensional surcharge equals $\log d$ exactly on a flat spectrum and falls to $0.64\log d$ as the profile decays, with the fiber running $1.0$–$1.5\times$ inside matrix Bernstein on the same substrate. | ~1s |

## The notebook

```bash
python3 notebooks/eval_reproduction.py     # or open its .ipynb
```

The notebook runs 32 checks in a few seconds, on identities and closed forms
recomputed here and on the stored results of four studies. Re-derived checks
recompute a value here from first principles, so agreement is evidence about the
mathematics. There are 13 of them: three check the two simplex identities by
independent routes, and 10 check closed-form values printed in the paper, from
critical values and thresholds to ellipsoid volume ratios. One more check reads
the residual recorded by the large run. The remaining checks are verified against
the record: they come from searches and Monte-Carlo runs too large to repeat here,
so the paper's reported value is asserted against the stored result. Checks of
this kind establish that the paper reports the runs' outputs.
`results/README.md` lists the studies and the tolerances.

## The paper's figures and tables

The notebooks in `notebooks/` write the figures, the results tables and the
numbers reported from the paper's runs. There are 24 notebooks, counting
`eval_reproduction.py` above, which writes no file. Each is a Python script in
jupytext's percent format. Its executed `.ipynb` sits beside the script.

- `figures/<topic>/` holds the figures, as PDF.
- `tables/<topic>/` holds the results tables, each a LaTeX `tabular` fragment.
- `results/numbers_<topic>.json` holds the numbers.
- `results/comparator_benchmark/catalogue.csv` lists each method in the
  comparator benchmark, with its guarantee and its reference.

Each notebook reads only the stored results under `results/`, and some also
import helper modules from `notebooks/`. None re-runs an experiment. Each runs
on a CPU in seconds to minutes. Each recorded run took under half a minute (`wall_s` in `notebooks/OUTPUTS.json`).
The notebooks need only the packages in `requirements.txt`. None of them
imports `conf_fiber`.

Rerun a notebook from its folder:

```bash
cd notebooks && python <topic>.py
```

Or open its `.ipynb`. Opening it needs the optional Jupyter packages named in
`requirements.txt`.

`notebooks/OUTPUTS.json` records each run: the SHA-256 of the notebook source,
of every input it read and of every output it wrote, and the Python and package
versions of the run. Compare a rerun's outputs with these hashes to check that
the rerun reproduces the paper's files. `results/README.md` describes the stored
results.

| notebook | what it covers | figures | tables |
|---|---|---:|---:|
| `appendix_summary.py` | The appendices: the plug-in cumulant, the applications, the experimental detail and the summary tables. | 0 | 3 |
| `body_summary.py` | The numbers of the main text: the comparison figure, the applications and the experiments. | 0 | 0 |
| `bounded_mean_observations.py` | The bounded mean: fixed-sample intervals and general observations. | 0 | 8 |
| `comparator_benchmark.py` | The comparator benchmark: every registered interval and sequence for a mean beside this paper's members. | 3 | 8 |
| `cost_and_prediction.py` | Construction cost of the intervals, and a predictive-interval comparison. | 4 | 1 |
| `coverage_synthetic.py` | Coverage of exact and conservative confidence sets: levels, priors, lattices and real data. | 6 | 4 |
| `eval_reproduction.py` | Reproducing the headline results. | 0 | 0 |
| `experimental_detail.py` | The appendix on experimental detail: the two lead-figure captions and the findings by family. | 0 | 0 |
| `fixed_horizon_betting.py` | Fixed-horizon betting, the margin of the maximal inequality, and the split of the level. | 2 | 5 |
| `information_decomposition.py` | The information kept and discarded by each tail bound, on four synthetic increment laws and the S&P 500 daily returns. | 1 | 0 |
| `lattice_simplex_policy.py` | The lattice thresholds, the simplex, the bandit and the applications on real substrates. | 1 | 6 |
| `main_figures.py` | The paper's lead figures: budget fibers, tail regimes, the fixed-sample price, real-data fibers, coverage, bubbles and the coincidence bonus. | 8 | 0 |
| `meta_analysis_coincidence.py` | Exact combination on real meta-analyses, the between-domain statistic, and the plug-in fiber. | 3 | 6 |
| `multidimensional_sanov.py` | Calibrated ellipsoids on real clouds, and the sharp Sanov set on real discrete laws. | 5 | 4 |
| `operator_geometry.py` | The operator construction on real noise geometry. | 2 | 5 |
| `pac_bayes_glm_pool.py` | The multi-prior PAC-Bayes bound, the nested thresholds on a generalized linear null, and the geometric pool on real meta-analyses. | 4 | 0 |
| `real_betting_members.py` | The betting-side members on eight real columns, and off-policy value on two real tables. | 4 | 1 |
| `real_bimodal_geometry.py` | Non-convex fibers and irregular regions on real data, and the geometry spectrum at one budget. | 0 | 7 |
| `real_bounded_mean.py` | Bounded-mean intervals on real columns, and the two heavy-tailed real substrates. | 4 | 2 |
| `real_bounded_mean_followup.py` | The Kelly ledger and the Gaussian-form fiber on eight real columns. | 3 | 2 |
| `real_parent_followup.py` | Levels, proxy scales, large samples and long tails on eight real columns; two-dimensional fibers on real feature pairs. | 2 | 4 |
| `real_parent_ledger.py` | The information-budget ledger on eight real columns, and the budget identity on empirical cumulant generating functions. | 3 | 4 |
| `real_streams.py` | Sequential constructions on real streams. | 1 | 7 |
| `sequential_monitoring.py` | Sequential monitoring: A/B tests, a clinical trial with interim looks, and exact-CGF substitution. | 4 | 1 |
| total | | 60 | 78 |

## Layout

```
paper/                            the paper's PDF
smoke_test.py                     four closed-form anchors; exit 0 on pass
reproduce/                        the demonstrations listed under "The scripts", and bench_members.py
  _ledger_grid.py                 this paper's bounded-mean ledger (local by design)
  _comparators.py                 the sequential comparators and the path enumeration (local)
  bench_members.py                registers the ledger members with conf_fiber.bench (--plugin bench_members)
notebooks/eval_reproduction.py    the headline checks, with its .ipynb
notebooks/<topic>.py              the notebooks that write the figures, tables and numbers
notebooks/OUTPUTS.json            each notebook run's inputs, outputs and versions, with SHA-256
figures/<topic>/                  the paper's figures, as PDF
tables/<topic>/                   the paper's results tables, as LaTeX tabular fragments
results/                          stored study summaries, described in results/README.md
results/<topic>/                  the stored results read by the notebooks
results/numbers_<topic>.json      the numbers written by the notebooks
tests/test_smoke.py               runs the smoke test under pytest
tests/test_comparators.py         checks the local comparators against their definitions
```

## Tests

```bash
python3 -m pytest tests/ -q
```
