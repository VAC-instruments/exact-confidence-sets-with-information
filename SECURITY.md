# Security policy

## Report a vulnerability

Email akshay@vac.bio with "security" in the subject line. Please do not open a public issue for a security
problem.

Say which package or paper folder is affected, which version or commit, what an attacker could do, and the steps
to reproduce the problem.

## Supported versions

Fixes go into the latest release of `conf-fiber` on PyPI. The paper folder pins the versions used in its tests.

## What the code does

`conf-fiber` computes only on the arrays passed to its functions. Its benchmark writes rows, reports and figures
only to the paths named in its arguments. Neither makes a network request.

In `papers/exact-confidence-sets-with-information`, the notebooks read the folder's stored results and rewrite
its figures, tables and numbers files and the benchmark catalogue
`results/comparator_benchmark/catalogue.csv`. That folder's `smoke_test.py` only reads files.
