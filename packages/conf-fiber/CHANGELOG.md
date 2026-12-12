# Changelog

All notable changes to `conf-fiber` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## 0.1.0

Initial public release: confidence sets read off e-processes, the nats spent by
each one, and a benchmark of published confidence intervals and sequences for a mean.

### Added

- `select`: `confidence_interval`, which takes observations, a level and how the
  interval will be read (`look="once"` or `look="monitored"`), picks the member
  and says why. With `look="monitored"` it returns the Markov member of
  `bounded_mean_interval`. On binary data read once, `Recommendation.unspent_nats`
  is the regret charged at the Markov threshold.
- `audit`: `audit` places a confidence set on the nat scale from its measured
  coverage; `audit_by_simulation` measures the coverage of any callable that
  returns an interval.
- `eprocess` and `fiber`: the e-process type, its constructors, and
  `invert_eprocess`, which turns an e-process into its confidence set.
- `interval`: intervals for a Gaussian mean with known standard deviation, in
  closed form, and for a mean on `[0, 1]`, found without a grid. Each takes the
  Markov threshold or the exact one (`threshold="exhausted"` for the Gaussian
  mean, `threshold="exact"` on `{0, 1}` data).
  At the Markov threshold, `bounded_mean_interval` charges the regret realized by
  the Krichevsky-Trofimov mixture on the sample: `log P_ML - log P_KT` at the count
  `sum(x)`. On `{0, 1}` data the interval is the mixture's Ville set, and on
  `[0, 1]` data it contains that set. Its coverage holds at every sample size at
  once and at every level, so the interval may be read after every observation. The realized
  regret exceeds `0.5 log n` at every count, and a flat charge of `0.5 log n` gives
  a narrower interval that can miss the mean at some sample size with probability
  above `alpha`: 0.0513 by n = 3 on Bernoulli(0.049) data at `alpha = 0.05`.
  `regret_nats` sets the charge by hand. At the exact threshold on `{0, 1}` data,
  `bounded_mean_interval` returns the hull of every mean accepted by the threshold,
  found without a grid, with each end within `1e-9` of the set's infimum or
  supremum and rounded outward, for at most `10**8` observations.
- `lattice`: the exact threshold on `{0, 1}` data, by enumeration of the null
  lattice, and the Krichevsky-Trofimov regret.
- `betting`: the extremal two-point bet for a mean on `[0, 1]`.
- `threshold`, `coverage` and `cgf`: the two threshold rules and their constants,
  the coverage identity and its Markov slack, and cumulant generating functions
  with their conjugate maps.
- `combine`: confidence sets across coordinates and across sources.
- `merge`: e-value merging, e-BH, and the Benjamini-Hochberg and
  Benjamini-Yekutieli step-up procedures.
- `operator`, `calculus`, `radii` and `substrates`: confidence sets for
  Hermitian-operator parameters, the matrix functions used by those sets, the
  published radii compared with them, and the noise families of that comparison.
- `resample`: the BCa bootstrap interval.
- `bench`: a benchmark of confidence intervals and sequences for a mean. It holds
  a registry of 88 methods, 23 laws with exact means, a runner that draws one set
  of replicates per law and sample size for every method, nat-scale metrics,
  reports ranked within each guarantee class and knowledge tier, four figures and
  a command line (`python -m conf_fiber.bench`). Contract tests are parametrized
  over the registered methods, so a newly registered method is tested with no new test.
  The published implementations called by the benchmark are optional: install the
  `bench` extra. The members `ecs-monitored` and `ecs-markov-mixture` charge the
  realized Krichevsky-Trofimov regret, as `bounded_mean_interval` does at the
  Markov threshold, and are registered with Ville's guarantee.
