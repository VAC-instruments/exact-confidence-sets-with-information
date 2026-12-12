# The comparator benchmark's stored rows

These files are the inputs of `notebooks/comparator_benchmark.py`, which draws the comparator
benchmark: 83 of the 88 confidence intervals and sequences for a mean that the package registers (all
but `bayes-uniform`, `ecs-once` and the three `-astropy` intervals) and this paper's four ledger
members, from the
literature and from this paper, run on one grid of laws, sizes and levels. Each row is one member
on one law, at one sample size (or horizon) and one level.

## The files

| file | what it holds | rows | source rows (sha256) |
|---|---|---:|---|
| `fixed_sample_run.json.gz` | The fixed-sample run, on synthetic laws with exact means. Panel A1: exact binary coverage by enumeration over 1,999 interior success probabilities, for the members that read only the count of ones, with each row's minimum and mean coverage and its mean and maximum expected width. Panels A2 (six Bernoulli laws), B (eight bounded laws on [0, 1]), D1 (eight sub-Gaussian laws with proxy 1) and E (ten heavy-tailed laws): coverage, width and unspent nats by Monte Carlo. | 8,200 | `acf088a5ca41281e4034aa55a42bd6775da7151f1096f8e20a2af2190c517985` |
| `sequential_run.json.gz` | The sequential run, on synthetic paths. Panel C: five bounded laws; panel D2: five sub-Gaussian laws with proxy 1, four of them the designs of Table 2 of Ramdas and Martinez-Taboada (2026), arXiv:2610.42058. Time-uniform miscoverage through the horizon (1,600 or 10,000) and mean widths at the checkpoints 25, 100, 400, 1,000, 1,600 and 10,000. | 502 | `742f4a5192e8f24c0982679e0a241eddf810870d768a383886daf45853981478` |
| `real_column_run.json.gz` | The real-column run: the same members on eight real columns, each rescaled to [0, 1] by its exact range and drawn i.i.d. with replacement, so the truth is the column mean. Panel B-real: fixed-sample intervals; panel C-real: sequences on three of the columns. | 2,021 | `9b2dcc6c77f6efffc25d50e899b8ff2fbc909f7a553c8150824e029b5ad2dafe` |
| `fourfold_rerun.json.gz` | The eleven cells of the three runs above whose 95% coverage interval lay wholly on the wrong side of the level, re-run at four times their replicates on fresh data. Each row names the cell it re-runs (`rerun_of`). One of them re-ran the monitored ball's row on the two-point law, which `repaired_members_run.json.gz` replaces; the notebook sets that row aside, and the repeat in `repaired_members_fourfold_rerun.json.gz` takes its place. | 11 | `88f08fb5e0d43562c5bdc7118958add74d254fed50ce674537e6626cf22e697b` |
| `repaired_members_run.json.gz` | This paper's three members built on its constructions (the exact lattice threshold, the Krichevsky-Trofimov ball with the Markov threshold, and the monitored ball), re-run with the repaired package on the draws of the rows of the three runs above that they replace: 88 rows of the fixed-sample run, 8 of the sequential run and 39 of the real-column run. Each row names the row it replaces (`replaces`: run, panel, member, law, size and level). The notebook reads these rows in their place; the files of the three runs are unchanged. | 135 | `f3f4010e8153a1ff2c234c9305295aabc5d5b54b88a8a660ed9c77e04243fd05` |
| `repaired_members_fourfold_rerun.json.gz` | The fourfold repeat of the re-run's row of the monitored ball on the two-point law (panel C, horizon 10,000), which was repeated whatever its first reading (that reading, 19 of 300 paths missed, does not fail), on the paths drawn for that cell by the fourfold re-run, which differ from the draws of the repeated row. The repeat set was fixed before the re-run ran: every row of the re-run whose 95% coverage interval lay wholly on the wrong side of the level (none did) and this cell, so that its repeat replaces the fourfold re-run's row of that cell. The row names the cell it re-runs (`rerun_of`) and the row of `fourfold_rerun.json.gz` it replaces (`replaces`). | 1 | `856ec5af0b504036ef80f3f3893e08320ca1ed11b4621525955eb33284d8dbd9` |
| `range_rerun.json.gz` | The range tier's re-run of this paper's two ledger sequences and of hedged capital in both its forms (the mixture and the max form), on the paths of the sequential run's block to t = 1,600: 256 from Bernoulli(0.08) and 128 from each of Beta(2, 5) and Beta(1/2, 5), the first 128 of each law those of the sequential run's ledger sequences. For each member, law and path it keeps the set at t = 25, 100, 400 and 1,600 (an empty ledger set as NaN) and the first time the mean leaves the set; for the ledger sequences also each end of the set located again to a 32nd of a grid step inside its last grid step, and the counts of accepted candidates among 16 points an eighth of a grid step apart beyond each rounded end. | 12 | `ef57ade66f7d0144f7ab0b5ec2efa8208204e92326a3ac045fb9963ad2f51708` |
| `table2_printed_ratios.json` | The width ratios printed in Table 2 of arXiv:2610.42058 (version 1), copied from the TeX source of its e-print, with the locator. | | |
| `catalogue.csv` | The full per-member catalogue: each member's family, guarantee, guarantee class, knowledge tier, flags, the runs and panels it appears in, whether it fails its guarantee, the cells in which an excluded member fails it (`excluded`; a member that fails its guarantee anywhere is excluded from every comparison), and its reference. Written by the notebook. | 87 | |

The fixed-sample, sequential and real-column runs were run on 2026-11-06, the fourfold re-run on
2026-11-07, the re-run of the three members and its fourfold repeat on 2026-11-11, and the range
tier's re-run on 2026-11-13 (Pacific time).
The sha256 in the last column is that of the full per-cell rows each file was cut from.

## The earlier version of the package

The runs of record computed this paper's three re-run members with an earlier version of the
package. Its exact lattice threshold could leave out of the binary interval an accepted candidate
mean separated from the other accepted means by rejected ones. In panel A1 the rows of record of
that member fall below 1 - alpha at 2 of the 18 pairs of n in {10, 25, 50, 100, 250, 1000} and alpha
in {0.01, 0.05, 0.10}: at n = 50 and alpha = 0.05 (minimum coverage 0.9486669), and at n = 1,000 and
alpha = 0.01 (0.9899862). The repaired member, the hull of every candidate mean its exact test
accepts, meets the level at all 18. The earlier version put (1/2) log n nats after n observations
in the radius of the Krichevsky-Trofimov ball with the Markov threshold, and (1/2) log t after t in
the radius of the monitored ball, in place of the mixture's realized regret. The label of each row
of the two balls names the term (`0.5 log n`, `0.5 log t` or `realized regret`).

All eleven Monte Carlo cells repeated at four times their replicates had a first 95% Wilson interval
wholly below the level. In the re-run of the repaired members, the eleventh, the monitored ball on the
two-point law, is repeated whatever its first reading because the ball failed there in the earlier version: its row of record
missed on 26 of 300 paths (Wilson interval for the miss rate [0.0598, 0.1240]) and its fourfold
re-run on 76 of 1,200 ([0.0509, 0.0786]), both wholly above alpha = 0.05. With the realized regret in
the radius, both of its runs reach the level: the re-run missed on 19 of 300 paths ([0.0409, 0.0968])
and its repeat on 48 of 1,200 ([0.0303, 0.0526]).

## What a row keeps

Each row keeps the member's slug and label, its guarantee (`exact`, `conservative`, `asymptotic` or
`time-uniform`), its guarantee class (`fixed-n`, `asymptotic` or `time-uniform`: exact and
conservative intervals share the fixed-n class), its knowledge tier (`nothing`, `range`, `proxy`,
`moment` or `variance`: what it must be told about the law), whether it is tuned to the horizon,
randomized or an oracle (reads the true standard deviation; the order-2 moment members, Catoni's
interval, median of means and p-Catoni at p = 2, also read the law's exact variance and are not
flagged), whether it is one of this paper's members, and
the work it is cited from; the law's name, description, mean and bounds; the sample size or the
horizon and checkpoints; the level; the replicates; whether the member ran (`status`, with the
reason where it did not); and the measurements the notebook uses. For an interval these are the
coverage with its 95% Wilson interval; the fractions of sets returned with the lower end above the
upper (`frac_empty`), of infinite sets, and of sets with NaN endpoints (`frac_nan`: this paper's
ledger members return an empty set that way, as `reproduce/bench_members.py` documents, and every
row counts such a set as a miss); the mean, median and standard deviation of the width over the sets
with defined endpoints; the granted and unspent nats with their intervals; and the paired width
ratios against the panel's two references (Hoeffding and the transcribed PrPl-EB interval in panels
A2, B and B-real; the sub-Gaussian Chernoff and variance-adaptive Chernoff intervals in D1; Catoni's
interval and Student's t in E) with their
standard errors. For a sequence they are the paths missed through the horizon with their Wilson
interval, the median time of the first miss, the nats, and the mean width at each checkpoint with
its paired ratios against the panel's references (the normal-mixture sequence, and the transcribed
PrPl-EB sequence in C and C-real or the LIL sequence of Ramdas and Martinez-Taboada in D2). The mean width at a checkpoint is the mean of the upper end less the lower end
over the paths whose set is defined there, so a set reported empty with its lower end above its
upper end enters it at a negative width; the paired ratios count such a set at width zero and leave
out a path whose set has NaN endpoints.

A row of `repaired_members_run.json.gz` also names the row it replaces (`replaces`). A row of either
fourfold file names the cell it re-runs (`rerun_of`) and its replicate factor (`reps_factor`).

The rows drop what a reader does not need to rerun the notebook: the host and package-version
blocks, the run's internal identifiers, its seeds, and file paths.

## A note on one law

The two-point law on {0.4, 0.6} carries its support as its range. A member of the range tier is told
that range, rescales the data to [0, 1], and so receives this law as Bernoulli(1/2) data. A member of
the sub-Gaussian tier is told the proxy 0.1.
