# Stored results

This folder holds three kinds of file:

- four study summaries directly under `results/`;
- one folder per topic, `results/<topic>/`, holding the stored results that `notebooks/<topic>.py` reads;
- the numbers files `results/numbers_<topic>.json`, which the notebooks write.

## The four study summaries

Four summaries, one per study whose full run is too large to repeat on a laptop.
The reproduction notebook, `notebooks/eval_reproduction.py`, asserts the paper's
reported values against the stored results of these four studies, so its checks
establish that the paper reports the runs' outputs. For the simplex sets,
best-arm identification and off-policy value it reads the runs reported in the
paper: `lattice_simplex_policy/simplex_sets_rerun.json`,
`lattice_simplex_policy/best_arm_rerun.json` and
`real_betting_members/betting_members_per_cell.jsonl.gz`. For the certified
composition thresholds it reads the summary below.

Most of the notebook's identity checks do not touch these files: the sequential
route, the divergence route and the projection identity are all recomputed from
first principles there, so their agreement is evidence about the mathematics
rather than about a stored number. One identity check is an exception and reads
`lattice_simplex_policy/simplex_sets_rerun.json`. It asserts that the residual
recorded by the large run sits at machine precision, which is a statement about
that run rather than a re-derivation, and it is reported as such.

These four files are small enough to read.

| file | what the study measured |
|---|---|
| `simplex_exact_sets.json` | Coverage and volume of the exact simplex set against the large-sample chi-square set, over 36 cells: alphabet size 3 to 20, sample size 25 to 1000, and three shapes of true law (uniform, Zipf, dominant). Also holds the three identity residuals recorded by the run, under `receipts`. The paper reports the later run of the same study, `lattice_simplex_policy/simplex_sets_rerun.json`, whose `legacy_keys` map this file's keys to its own. |
| `best_arm_pull_counts.json` | Pulls to identify the best arm, over four bandit configurations, comparing the exact interval against matched hedged-capital and empirical-Bernstein stopping rules and against lil'UCB. The paper reports the later run of the same study, `lattice_simplex_policy/best_arm_rerun.json`. |
| `policy_value_intervals.json` | Off-policy value interval widths across 16 cells: two sample sizes, two importance-weight caps, and four estimators, against the standard interval, at 400 replicates. The paper reports a different run, on two real labeled tables: `real_betting_members/betting_members_per_cell.jsonl.gz`. |
| `certified_composition_thresholds.json` | Certified thresholds over a 19-point grid, with the Monte-Carlo and search margins that were applied, and the payoff on four laws. |

### Tolerances

The notebook states a tolerance inline at every check.

* **Identity checks: `1e-9` and tighter.** These compare two routes to the same
  quantity, so only floating-point arithmetic separates them. The residuals
  recorded by the large run sit at `2.4e-13` and below, and the projection
  identity at `8.9e-16`, which is machine precision on a value of order one.
* **Printed values: the printed precision.** A value the paper prints is matched
  to within half its last digit. This covers the closed-form values, the
  fixed-sample recovery, the coverage of both simplex sets, the pull-count
  factors, and the off-policy width ratios and coverage. The paper rounds the
  running-maximum recovery and the gap between the certified composition
  threshold and the budget outward, so that each printed range covers every
  value. For these ranges, each stored end must lie inside the printed range and
  within `0.01` of its end.
* **Orderings.** Pull-count ratios are also checked against `1`, the lowest
  coverage of the large-sample set against the lowest of the calibrated set, the
  off-policy widths against one another and their coverage against `0.95`, and
  the largest certified composition threshold against the budget `log(1/α)`.

A tolerance that had to be loosened to make a check pass would be a finding, so
each is set by what the quantity is, not by what the number happened to be.

## The notebooks' stored results

`notebooks/<topic>.py` reads `results/<topic>/`. Some notebooks also read other
folders. `eval_reproduction`, `appendix_summary`, `body_summary` and
`experimental_detail` have no folder of their own. `eval_reproduction` reads
`certified_composition_thresholds.json` above and the runs reported in the paper,
in `lattice_simplex_policy/` and `real_betting_members/`. No notebook reads the
other three study summaries. `appendix_summary`, `body_summary` and
`experimental_detail` collect numbers from several sections and read the folders
of those sections. `notebooks/OUTPUTS.json` lists every file each
run read, with its SHA-256.

Most files are JSON (`.json`) or JSON Lines (`.jsonl`), and some of those are
gzip-compressed (`.gz`). Three are plain text (`.txt`), one is CSV (`comparator_benchmark/catalogue.csv`) and one is Markdown (`comparator_benchmark/README.md`).

| folder | what it holds | read by |
|---|---|---|
| `bounded_mean_observations/` | Fixed-sample intervals for a bounded mean and the general observations: the intervals, orderings by level, threshold certificates, composition thresholds, comparator benchmarks and per-cell rows on real columns (26 files). | `bounded_mean_observations`, `appendix_summary`, `body_summary` |
| `comparator_benchmark/` | The comparator benchmark: every registered interval and sequence for a mean beside this paper's members, as per-cell rows of seven runs (synthetic laws, synthetic paths, eight real columns, the fourfold re-run of eleven cells, the re-run of this paper's three repaired members and its fourfold repeat, and the range tier's re-run of the ledger sequences beside hedged capital), the width ratios printed in Table 2 of Ramdas and Martinez-Taboada (2026), arXiv:2610.42058, and the per-member catalogue written by the notebook (9 files, with a `README.md` describing them). | `comparator_benchmark` |
| `cost_and_prediction/` | Construction-time benchmarks, the quantile-curve trace, the predictive-interval comparison with split-conformal, timing rows on real columns, and five real data columns (5 files). | `cost_and_prediction`, `appendix_summary` |
| `coverage_synthetic/` | Coverage across levels, across the true mean and across priors; the coverage landscape for a proportion; the budget ledger across constructions; widths at matched coverage on real data (7 files). | `coverage_synthetic`, `experimental_detail` |
| `fixed_horizon_betting/` | Fixed-horizon betting comparators, the margin of the maximal inequality, the overshoot at the first crossing, the split of the level, and three California-housing columns (14 files). | `fixed_horizon_betting`, `appendix_summary`, `real_parent_followup` |
| `information_decomposition/` | The Monte Carlo of the S&P 500 tail: the per-path sums and their summary (2 files). | `information_decomposition` |
| `lattice_simplex_policy/` | The lattice thresholds and their cost, the simplex sets, best-arm identification, the applications on real substrates, and the diabetes feature matrix (13 files). | `lattice_simplex_policy`, `appendix_summary`, `body_summary`, `eval_reproduction`, `experimental_detail` |
| `main_figures/` | Inputs of the main-text figures: budget fiber surfaces, tail-regime coverage and width, coverage across the true mean, the coincidence-bonus sweep, S&P 500 daily log returns, four California-housing columns with subsamples of their rows, and the sign-ambiguity region summaries (8 files). | `main_figures`, `appendix_summary`, `experimental_detail`, `information_decomposition` |
| `meta_analysis_coincidence/` | Summaries of eight published meta-analyses, the random-effects correction, a between-domain statistic on image representations, the plug-in budget cells and the bootstrap-skewness cells (7 files). | `meta_analysis_coincidence`, `appendix_summary`, `body_summary`, `experimental_detail` |
| `multidimensional_sanov/` | Calibrated ellipsoids on real multivariate clouds, the Sanov normalizer on real discrete laws, the exact relative-entropy set against DKW, and two mechanism checks (4 files). | `multidimensional_sanov`, `appendix_summary`, `body_summary`, `experimental_detail` |
| `operator_geometry/` | The operator construction on real noise geometry: per-arm cells and the arms' normalizers, bootstrap Kolmogorov distances, two estimates of the Markov fiber's volume, the slack ledger with its reach re-run and operating-tilt normalizers, and real spectra with their per-batch thresholds and radii (16 files). | `operator_geometry`, `body_summary`, `experimental_detail`, `lattice_simplex_policy` |
| `pac_bayes_glm_pool/` | The multi-prior PAC-Bayes bound, the nested thresholds on a generalized linear null, and the geometric pool on eight meta-analyses (7 files). | `pac_bayes_glm_pool`, `appendix_summary`, `body_summary`, `experimental_detail` |
| `real_betting_members/` | Betting-side members and off-policy value on real data: per-cell rows, extremal-bet widths, the mean grids of the threshold tables, and two plain-text records, `failing_reading_routes.txt` (four routes re-checking the failing width readings) and `binary_column_mechanism_reads.txt` (the bet-clipping reads on the binary and dwelling-age columns) (5 files). | `real_betting_members`, `appendix_summary`, `eval_reproduction` |
| `real_bimodal_geometry/` | Non-convex fibers and the geometry spectrum on real data: the run summary, averaged merge budgets, the simulated transition grid, parent-subsample fibers, within-block disconnection and convex-construction cells (6 files). | `real_bimodal_geometry`, `experimental_detail` |
| `real_bounded_mean/` | Bounded-mean members on eight real columns, the columns' properties, two heavy-tailed real substrates, and the panels of the comparison figure (5 files). | `real_bounded_mean`, `appendix_summary`, `body_summary` |
| `real_bounded_mean_followup/` | The Kelly ledger and the Gaussian-form fiber on eight real columns: per-cell rows, the columns' summary, large-sample fixed widths, two exact miss probabilities and a certificate surface (5 files). | `real_bounded_mean_followup`, `appendix_summary`, `cost_and_prediction` |
| `real_parent_followup/` | Levels, proxy scales, large samples and long tails on eight real columns, and two-dimensional fibers on real feature pairs (5 files). | `real_parent_followup`, `appendix_summary`, `body_summary`, `real_bounded_mean_followup` |
| `real_parent_ledger/` | The information-budget ledger on eight real columns, a finer-lattice calibration, and radii from empirical cumulant generating functions (4 files). | `real_parent_ledger` |
| `real_streams/` | Sequential constructions on real streams: drift, online, stopping, stopping-rule, bandit, dependence, joint-ellipsoid and exact-index cells; a large-sample drift check; and the California-housing average-occupancy column (10 files). | `real_streams`, `appendix_summary`, `experimental_detail` |
| `sequential_monitoring/` | Summaries of the A/B detection study, the A/B monitoring study, the clinical trial with interim looks, and the CGF-substitution study (4 files). | `sequential_monitoring`, `appendix_summary`, `body_summary` |

## Public data stored here

These files store rows or columns of public datasets.

- California housing (20,640 block groups; Pace and Barry, 1997), from scikit-learn:
  `sklearn.datasets.fetch_california_housing()`. Its columns are stored in
  `cost_and_prediction/real_column_populations.json.gz` (median income, average occupancy),
  `fixed_horizon_betting/california_housing_columns.json.gz` (house age, median income,
  average occupancy), `main_figures/california_housing_columns.json.gz` (latitude, longitude,
  population, house age) and `real_streams/average_occupancy_column.json` (average occupancy).
  `main_figures/bimodal_fiber_subsamples.json.gz` stores row indices into the table.
  `real_parent_followup/average_occupancy_far_rows.txt` stores the six standardized values of
  average occupancy that lie above five standard deviations.
- Diabetes (442 patients; Efron, Hastie, Johnstone and Tibshirani, 2004), bundled with
  scikit-learn: `sklearn.datasets.load_diabetes()`. `lattice_simplex_policy/diabetes_features.json`
  stores the ten scaled features. `cost_and_prediction/real_column_populations.json.gz` stores the
  scaled body-mass-index column.
- Breast cancer Wisconsin, diagnostic (569 samples; UCI Machine Learning Repository), bundled with
  scikit-learn: `sklearn.datasets.load_breast_cancer()`.
  `cost_and_prediction/real_column_populations.json.gz` stores the mean-area column.
- Wine recognition (178 samples; UCI Machine Learning Repository), bundled with scikit-learn:
  `sklearn.datasets.load_wine()`. `cost_and_prediction/real_column_populations.json.gz` stores the
  malic-acid column.
- S&P 500 index (symbol `^GSPC`). `main_figures/sp500_daily_log_returns.json` stores 5,029 daily
  log returns over the closes from 2006-08-17 to 2026-08-17. The file names its source: the Yahoo
  Finance chart API, retrieved 2026-10-01.
- Eight published meta-analyses, from the study tables of the R package `metadat`: `dat.bcg`,
  `dat.egger2001`, `dat.hackshaw1998`, `dat.normand1999`, `dat.hine1989`, `dat.collins1985a`,
  `dat.collins1985b` and `dat.anand1999`. `pac_bayes_glm_pool/scalar_pool_per_cell.jsonl` stores
  the standard error of each study's effect estimate.
  `meta_analysis_coincidence/canonical_meta_analyses.json` names each dataset with its citation.

The other files store results computed on data, not the data's rows or columns.

## The numbers files

Each `numbers_<topic>.json` is written by `notebooks/<topic>.py` every time it runs. Do not edit
these files by hand. A numbers file holds every number the paper prints in the parts its
notebook covers, at full precision. The numbers are grouped by the part of the paper that prints
them. Each number records the words printed just before the number (`at`). There are 23 numbers files, one per
notebook other than `eval_reproduction.py`, which writes no file.

## Regenerating them

Only the numbers files and `comparator_benchmark/catalogue.csv` are rewritten, each by its
notebook. The study summaries and the other stored results under `results/<topic>/` hold the
outputs of runs that take far longer than the notebooks, so nothing here regenerates them. The
notebooks read them and do not re-run those runs. The scripts
in `reproduce/` are independent of all of them: they recompute the underlying quantities from
the packages directly, at sizes that finish on a laptop, and none of them reads or writes this
directory.
