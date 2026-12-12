"""Intervals for a proportion, from binary data, through their published implementations.

``statsmodels.stats.proportion.proportion_confint`` supplies the Wald, Wilson,
Agresti-Coull, Clopper-Pearson, Jeffreys and inverted-binomial-test intervals;
``scipy.stats.binomtest`` supplies the continuity-corrected Wilson interval.
Only the count of ones enters, so each method is vectorized over replications
by calling the implementation on the vector of counts where it accepts one.
"""

from __future__ import annotations

import numpy as np

from ..registry import register

_SM = "statsmodels"


def _counts(x: np.ndarray) -> tuple[np.ndarray, int]:
    return np.rint(x.sum(axis=1)).astype(np.int64), x.shape[1]


def _statsmodels(method: str):
    def fn(x, alpha, ctx):
        from statsmodels.stats.proportion import proportion_confint

        k, n = _counts(x)
        # Only the count enters, so each distinct count is computed once.
        uniq, inv = np.unique(k, return_inverse=True)
        if method == "binom_test":  # scalar-only in statsmodels
            out = [proportion_confint(int(c), n, alpha=alpha, method=method) for c in uniq]
            lo, hi = (np.array(v, dtype=float) for v in zip(*out, strict=True))
        else:
            lo, hi = proportion_confint(uniq, n, alpha=alpha, method=method)
        lo = np.clip(np.asarray(lo, float), 0.0, 1.0)[inv]
        hi = np.clip(np.asarray(hi, float), 0.0, 1.0)[inv]
        return lo, hi

    return fn


_SM_METHODS = {
    "clopper-pearson": ("beta", "exact-tail inversion", "Clopper and Pearson (1934), Biometrika 26:404-413",
                        "conservative", "Clopper-Pearson"),
    "wilson": ("wilson", "score interval", "Wilson (1927), J. Amer. Statist. Assoc. 22:209-212",
               "asymptotic", "Wilson score"),
    "agresti-coull": ("agresti_coull", "adjusted Wald", "Agresti and Coull (1998), Amer. Statist. 52:119-126",
                      "asymptotic", "Agresti-Coull"),
    "jeffreys": ("jeffreys", "equal-tailed Jeffreys posterior interval",
                 "Brown, Cai and DasGupta (2001), Statist. Sci. 16:101-133", "asymptotic", "Jeffreys"),
    "wald-binomial": ("normal", "normal approximation", "Laplace (1812); see Brown, Cai and DasGupta (2001)",
                      "asymptotic", "Wald (binomial)"),
    "binom-test-inversion": ("binom_test", "inversion of the two-sided binomial test",
                             "Sterne (1954), Biometrika 41:275-278; implemented as statsmodels' binom_test inversion",
                             "conservative", "binomial-test inversion"),
}

for _name, (_m, _what, _ref, _g, _label) in _SM_METHODS.items():
    register(
        _name,
        kind="interval",
        guarantee=_g,
        assumes=("binary",),
        reference=_ref,
        implementation=f"published: statsmodels.stats.proportion.proportion_confint(method={_m!r})",
        label=_label,
        vectorized=True,
        requires=(_SM,),
        notes=f"The {_what}; clipped to [0, 1].",
        # a two-sided test inversion need not nest across levels at every count
        replace_existing=True,
    )(_statsmodels(_m))


@register(
    "wilson-cc",
    kind="interval",
    guarantee="asymptotic",
    assumes=("binary",),
    reference="Newcombe (1998), Statist. Med. 17:857-872, method 4",
    implementation="published: scipy.stats.binomtest(...).proportion_ci(method='wilsoncc')",
    label="Wilson, continuity-corrected",
    vectorized=True,
    replace_existing=True,
)
def wilson_cc(x, alpha, ctx):
    from scipy.stats import binomtest

    k = np.rint(x.sum(axis=1)).astype(np.int64)
    uniq, inv = np.unique(k, return_inverse=True)
    cis = [binomtest(int(c), x.shape[1]).proportion_ci(confidence_level=1.0 - alpha, method="wilsoncc") for c in uniq]
    return np.array([c.low for c in cis], float)[inv], np.array([c.high for c in cis], float)[inv]
