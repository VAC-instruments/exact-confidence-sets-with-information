# Exact confidence sets spend information budgets

This repository contains the paper *Exact confidence sets spend information budgets*, the code that reproduces its
figures, tables and reported numbers, and that code's package, `conf-fiber`. The paper is not yet on arXiv.
Its PDF is
[`papers/exact-confidence-sets-with-information/paper/exact-confidence-sets-with-information.pdf`](papers/exact-confidence-sets-with-information/paper/exact-confidence-sets-with-information.pdf).

## The paper

- Every level-(1 − α) confidence set is the fiber of an e-value at the budget log(1/α). A set that misses with
  probability q ≤ α has an over-coverage, in nats, of exactly log(α/q): the surprisal of a miss less the budget.
- Exact coverage at each level and validity at every level at once require different thresholds on the same
  statistic. The Markov threshold 1/α needs only the e-value or e-process guarantee. It controls error at every
  look for each fixed level and gives a separate, size-weighted guarantee at a level chosen after observing the
  stopped statistic.
- The fixed-horizon calibrated threshold solves the coverage identity, so for an atomless null law its set covers
  exactly at the nominal level. For a Gaussian mean with known variance and the symmetric statistic, that set is
  the Wald interval, narrower than the Markov-threshold set by a closed-form factor.
- When the running maximum has an atomless null law, calibration to that law at a fixed level and tilt gives a
  set that holds the parameter at every sample size at once with probability exactly 1 − α. A first-crossing
  identity for a nonnegative supermartingale starting at one expresses the crossing probability through the
  expected boundary overshoot, the expected capital on paths that never cross and the compensator up to the
  crossing. Ville's inequality follows from the nonnegativity of those three terms.
- For a bounded mean on independent binary observations, the statistic's null law is a binomial pushforward that
  is enumerated exactly, and the calibrated threshold is read from that enumeration. For independent bounded
  observations with only their mean specified, a two-point reduction gives classes of laws over which the
  threshold can be certified, by a covering or, where the bound is reached by search, modulo stated numerical
  margins.
- Across Gaussian coordinates with known diagonal covariance, the same budget gives a calibrated ellipsoid. It
  also gives a closed-form mixture surcharge across time in the Gaussian model, a bonus measuring disagreement
  across independent Gaussian sources with known variances and, across noncommuting directions, a surcharge
  bounded by an entropy in place of the ambient dimension.

## Reproducing the paper

The folder's notebooks read only stored results and run no experiment. They rewrite the folder's figures,
tables, numbers files and benchmark catalogue in place.

```bash
cd papers/exact-confidence-sets-with-information
pip install ../../packages/conf-fiber
pip install -r requirements.txt   # the pinned versions need Python 3.11 or later
python smoke_test.py
```

The [folder's README](papers/exact-confidence-sets-with-information/README.md) lists each notebook and
its outputs.

## The conf-fiber package

`conf-fiber` computes confidence intervals and confidence sequences for a mean and reports the nats spent by
each one. It also holds a benchmark that runs published confidence intervals and sequences on shared replicates.

Observations of a scalar go in as a NumPy array of shape `(n,)`, with a level `alpha` in `(0, 1)`. A confidence
set comes back as a frozen record, with its budget in nats. In the benchmark, an interval method maps
replicates of shape `(reps, n)` to endpoints of shape `(reps,)`, and a run returns one JSON-ready row for each
method, law, sample size and level.

```bash
pip install conf-fiber
# or, from a checkout of this repository:
pip install ./packages/conf-fiber
```

It needs only NumPy and SciPy, on Python 3.10 or later. The benchmark's figures need
`pip install "conf-fiber[plot]"`, and its published comparators need
`pip install "conf-fiber[bench]" "numpy<2"`. confseq's code needs NumPy below 2, and it installs from a wheel only on
Python 3.10 (Linux x86-64 and macOS); elsewhere it builds from source against the Boost headers.

```python
import numpy as np
from conf_fiber import confidence_interval

x = np.concatenate([np.ones(30), np.zeros(70)])  # 30 successes in 100
rec = confidence_interval(x, 0.05, look="once")
rec.as_tuple()      # (0.2142, 0.3986)
rec.member          # 'exact lattice threshold'
rec.unspent_nats    # 2.531 nats of regret: Markov cost recovered by the exact lattice threshold
```

To run methods on shared replicates, rank them and draw the information plane:

```bash
python -m conf_fiber.bench run --methods hoeffding student-t wald-z --laws beta-2-5 \
    --n 25 100 400 --reps 4000 --references hoeffding student-t --out rows.jsonl
python -m conf_fiber.bench report rows.jsonl --reference hoeffding student-t
python -m conf_fiber.bench plot rows.jsonl --figure information-plane --out plane.pdf
```

The benchmark registers 88 methods: 34 call a published implementation, 45 are transcribed from their source
papers, and 9 are the package's own. It draws from 23 laws with exactly known means, and every row is priced in
nats. The [package README](packages/conf-fiber/README.md) lists every module, the row schema and how to
register a method of your own.

## Volumes

A volume binds papers from this repository into one PDF behind its own title page, abstract and preface, and
leaves each paper unchanged. [`volumes/information-in-confidence-sets`](volumes/information-in-confidence-sets)
describes edition 1 of *Information in confidence sets*, whose one chapter is the paper above. Its README links the
volume's PDF, which is attached to the release `information-in-confidence-sets-edition-1`.

## Citing

To cite the paper, use the `CITATION.cff` in [its folder](papers/exact-confidence-sets-with-information). To cite
the software, use [`CITATION.cff`](CITATION.cff).

## Contributing

Bug reports and pull requests are welcome: see [`CONTRIBUTING.md`](CONTRIBUTING.md). To report a security
problem, follow [`SECURITY.md`](SECURITY.md).

## License

The code is under the [MIT license](LICENSE). The PDFs under `papers/*/paper/` and the volume PDFs attached to
this repository's releases fall outside that license: each stays the author's copyright.

By Akshay Balsubramani. [vac.bio](https://vac.bio)
