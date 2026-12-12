# Contributing

Bug reports, questions and pull requests are welcome.

## Report a problem

Open an issue at <https://github.com/VAC-instruments/exact-confidence-sets-with-information/issues>. Include:

- the code you ran, as a short script, with the input arrays if they are small;
- what you expected and what you got, with the full error message;
- your operating system, your Python version, and the versions of `conf-fiber`, NumPy and SciPy, from
  `python -m pip list`.

If a number in the paper does not reproduce, name the table, figure or number, and the notebook you ran.

For a security problem, follow [SECURITY.md](SECURITY.md) instead of opening an issue.

## Set up a checkout

```bash
git clone https://github.com/VAC-instruments/exact-confidence-sets-with-information.git
cd exact-confidence-sets-with-information
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python -m pip install -e "packages/conf-fiber[dev,plot]"
```

## Run the checks

The package's tests, from `packages/conf-fiber`:

```bash
python -m pytest -q             # the fast tests, under a minute on one core
python -m pytest -q -m slow     # the long-running coverage and enumeration checks
```

The tests of the published comparators run when the `bench` extra is installed. confseq's code needs NumPy
below 2, and on Python 3.11 or later confseq builds from source against the Boost headers. On Python 3.10 it
installs from a wheel on Linux (x86-64) and macOS; elsewhere it builds from source:

```bash
python -m pip install -e "packages/conf-fiber[dev,plot,bench]" "numpy<2"
```

The lint, from the repository root:

```bash
ruff check --select E4,E7,E9,F .
```

The paper folder's checks run from inside the folder, on Python 3.11 or later:

```bash
cd papers/exact-confidence-sets-with-information
python -m pip install -r requirements.txt
python smoke_test.py
python -m pytest -q tests
```

CI runs the package's fast tests on Linux, macOS and Windows against Python 3.10 to 3.14, and the paper
folder's checks against Python 3.11 to 3.14. It also runs the package's tests at the oldest NumPy and SciPy
allowed by `conf-fiber`, the tests of the published comparators on Python 3.10, the lint, and a spelling check
with [typos](https://github.com/crate-ci/typos). The long-running tests run once a month and by hand.

## What a pull request should include

- A test for each fix or new function. Where a closed form exists, test against that form.
- A NumPy-style docstring for each new public function, giving the array shapes and the formula.
- For a new benchmark method, its registration: what it assumes, what it guarantees, its side information,
  the work it is cited from, and the source of its code. The contract tests then run on the new method.
- A line in `packages/conf-fiber/CHANGELOG.md`, under a heading for the next version.

The paper folder reproduces one version of the paper, so a pull request leaves its printed numbers unchanged.
If you think a number is wrong, open an issue first.

## License

By opening a pull request, you agree that your contribution is licensed under the [MIT license](LICENSE) of this
repository.
