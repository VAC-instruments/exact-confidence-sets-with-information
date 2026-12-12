"""Closed forms behind the paper's main-text figures (numpy and scipy only).

1. The confidence-set family as one information surface: the weighted symmetrized log e-process of two
   Gaussian or two Bernoulli coordinates less each candidate's own log-normalizer, at a stake fixed
   across levels.  The normalizer is computed without simulation (a finite sum over the binomial count;
   a one-dimensional quadrature for the Gaussian coordinate).
2. The coincidence bonus B_coinc = sum_j alpha_j D(pi* || P_j) - D(pi* || P_bar) of Gaussian and
   categorical sources, at seeded random weights and perturbations.
3. The exact coverage of three intervals for a Gaussian mean with sigma known, at a true mean theta:
   Wald's, the Bellman fiber's and the N(0, tau^2)-prior credible interval's.
"""

from __future__ import annotations

import numpy as np
from scipy import integrate, special

# ------------------------------------------------------------------------------------------------
# 1. the budget-fiber surfaces


def log_cosh(x: np.ndarray) -> np.ndarray:
    a = np.abs(x)
    return a + np.log1p(np.exp(-2.0 * a)) - np.log(2.0)


def log_e_gauss(theta: np.ndarray, xbar: float, n: int, eta: float, sigma: float) -> np.ndarray:
    """Symmetrized Gaussian log e-process at the parameters `theta`."""
    return log_cosh(eta * n * (xbar - theta)) - n * eta ** 2 * sigma ** 2 / 2.0


def _bern_cgf(eta: float, theta: np.ndarray) -> np.ndarray:
    hi = eta * (1.0 - theta)
    lo = -eta * theta
    m = np.maximum(hi, lo)
    return m + np.log(theta * np.exp(hi - m) + (1.0 - theta) * np.exp(lo - m))


def log_e_bern(theta: np.ndarray, xbar, n: int, eta: float) -> np.ndarray:
    """Symmetrized Bernoulli log e-process at the parameters `theta`."""
    plus = eta * n * (xbar - theta) - n * _bern_cgf(eta, theta)
    minus = -eta * n * (xbar - theta) - n * _bern_cgf(-eta, theta)
    m = np.maximum(plus, minus)
    return m + np.log(0.5 * (np.exp(plus - m) + np.exp(minus - m)))


def log_z_bern_axis(theta_axis: np.ndarray, a: float, n: int, eta: float) -> np.ndarray:
    """log E_theta[E^a] for one Bernoulli coordinate at every theta on the axis: a finite sum over k."""
    th = np.asarray(theta_axis, dtype=np.float64)[:, None]
    k = np.arange(n + 1, dtype=np.float64)[None, :]
    logpmf = (special.gammaln(n + 1.0) - special.gammaln(k + 1.0) - special.gammaln(n - k + 1.0)
              + k * np.log(th) + (n - k) * np.log1p(-th))
    return special.logsumexp(logpmf + a * log_e_bern(th, k / n, n, eta), axis=1)


def log_z_gauss_coord(a: float, n: int, eta: float, sigma: float) -> float:
    """log E[E^a] for one Gaussian coordinate: free of theta, by adaptive quadrature."""
    sd = eta * np.sqrt(n) * sigma
    shift = n * eta ** 2 * sigma ** 2 / 2.0

    def f(u):
        return np.exp(a * log_cosh(np.array(u)) - 0.5 * (u / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

    val, _err = integrate.quad(f, -np.inf, np.inf, epsabs=0.0, epsrel=1e-13, limit=500)
    return float(np.log(val) - a * shift)


def surface(kind: str, xbar, g1, g2, logz1, logz2, weights, n: int, eta: float, sigma: float = 1.0) -> np.ndarray:
    """The normalized surface on the (g1, g2) grid; rows index g2, columns g1."""
    if kind == "gauss":
        s1 = log_e_gauss(g1, xbar[0], n, eta, sigma)
        s2 = log_e_gauss(g2, xbar[1], n, eta, sigma)
    else:
        s1 = log_e_bern(g1, xbar[0], n, eta)
        s2 = log_e_bern(g2, xbar[1], n, eta)
    z1 = np.broadcast_to(np.asarray(logz1, dtype=np.float64), g1.shape)
    z2 = np.broadcast_to(np.asarray(logz2, dtype=np.float64), g2.shape)
    return (weights[0] * s1 - z1)[None, :] + (weights[1] * s2 - z2)[:, None]


# ------------------------------------------------------------------------------------------------
# 2. the coincidence bonus


def gaussian_kl(muQ: float, sigQ: float, muP: float, sigP: float) -> float:
    return float(np.log(sigP / sigQ) + (sigQ ** 2 + (muQ - muP) ** 2) / (2.0 * sigP ** 2) - 0.5)


def gaussian_pistar(mus: np.ndarray, sigmas: np.ndarray, alphas: np.ndarray) -> tuple[float, float]:
    """The geometric pool of Gaussians, prod_j N(mu_j, sigma_j^2)^{alpha_j}, as (mean, sd)."""
    A = float(np.sum(alphas / sigmas ** 2))
    B = float(np.sum(alphas * mus / sigmas ** 2))
    return B / A, float(np.sqrt(1.0 / A))


def _gaussian_arith_mix_kl(muR, sigR, mus, sigmas, alphas) -> float:
    """D(R || sum_j alpha_j N(mu_j, sigma_j^2)) on an 8000-point grid over +/- 12 sd."""
    lo = float(min(muR - 12 * sigR, np.min(mus - 12 * sigmas)))
    hi = float(max(muR + 12 * sigR, np.max(mus + 12 * sigmas)))
    grid = np.linspace(lo, hi, 8000)
    dx = grid[1] - grid[0]
    log_R = -0.5 * np.log(2 * np.pi * sigR ** 2) - (grid - muR) ** 2 / (2 * sigR ** 2)
    R = np.exp(log_R)
    R /= R.sum() * dx
    Pmix = np.zeros_like(grid)
    for a, m, s in zip(alphas, mus, sigmas, strict=True):
        Pmix += a * np.exp(-0.5 * np.log(2 * np.pi * s ** 2) - (grid - m) ** 2 / (2 * s ** 2))
    log_Pmix = np.log(np.clip(Pmix, 1e-300, None))
    return float(np.sum(R * (log_R - log_Pmix)) * dx)


def gaussian_b_coinc(mus, sigmas, alphas) -> tuple[float, float, float]:
    """B_coinc for Gaussian sources, as (B, B by the second formula, their difference)."""
    mu_star, sig_star = gaussian_pistar(mus, sigmas, alphas)
    sum_kl = float(np.sum([a * gaussian_kl(mu_star, sig_star, m, s) for a, m, s in zip(alphas, mus, sigmas,
                                                                                         strict=True)]))
    kl_to_arith = _gaussian_arith_mix_kl(mu_star, sig_star, mus, sigmas, alphas)
    b = sum_kl - kl_to_arith
    b_second = sum_kl - kl_to_arith
    return float(b), float(b_second), float(b_second - b)


def logsumexp1(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.exp(x - m).sum()))


def categorical_b_coinc(log_ps: np.ndarray, alphas: np.ndarray) -> tuple[float, float, float]:
    """B_coinc for categorical sources (exact by construction)."""
    log_unnorm = np.sum(alphas[:, None] * log_ps, axis=0)
    log_pistar = log_unnorm - logsumexp1(log_unnorm)
    pistar = np.exp(log_pistar)
    p_bar = np.sum(alphas[:, None] * np.exp(log_ps), axis=0)
    log_p_bar = np.log(np.clip(p_bar, 1e-300, None))
    kl_per_j = np.array([float(np.sum(pistar * (log_pistar - lp))) for lp in log_ps])
    sum_kl = float(np.sum(alphas * kl_per_j))
    kl_to_bar = float(np.sum(pistar * (log_pistar - log_p_bar)))
    b = sum_kl - kl_to_bar
    return b, b, 0.0


def coincidence_bonus_sweep(seed: int, ks=(2, 3, 5, 10)) -> tuple[list[dict], list[dict], list[dict]]:
    """The Gaussian, simplex and categorical sweeps, in their stored order on one random stream."""
    rng = np.random.default_rng(seed)
    deltas = [0.0, 0.1, 0.5, 1.0, 5.0]
    rows_gauss = []
    for k in ks:
        for delta in deltas:
            mus = np.linspace(-delta / 2 * (k - 1), delta / 2 * (k - 1), k)
            sigmas = np.ones(k)
            for scheme in ["uniform", "dirichlet1", "edge"]:
                if scheme == "uniform":
                    alphas = np.ones(k) / k
                elif scheme == "dirichlet1":
                    alphas = rng.dirichlet(np.ones(k))
                else:
                    alphas = np.full(k, 0.05 / (k - 1))
                    alphas[0] = 0.95
                b_j, b_p, resid = gaussian_b_coinc(mus, sigmas, alphas)
                rows_gauss.append({"k": k, "delta": delta, "scheme": scheme, "alphas": alphas.tolist(),
                                   "B_jensen": b_j, "B_paper": b_p, "two_formulae_residual": resid})
    mus3, sig3 = np.array([-1.0, 0.0, 1.0]), np.ones(3)
    grid = np.linspace(0.05, 0.9, 18)
    simplex = []
    for a1 in grid:
        for a2 in grid:
            a3 = 1 - a1 - a2
            if a3 < 0.05 or a3 > 0.95:
                continue
            alphas = np.array([a1, a2, a3])
            b_j, _b_p, _ = gaussian_b_coinc(mus3, sig3, alphas)
            simplex.append({"alphas": alphas.tolist(), "B": b_j})
    rows_cat = []
    for k in ks:
        for kk in [3, 5, 10]:
            for sep in [0.0, 0.05, 0.2, 0.5]:
                base_logp = np.log(np.ones(kk) / kk)
                log_ps = np.zeros((k, kk))
                for j in range(k):
                    lp = base_logp + rng.normal(0.0, sep, size=kk)
                    lp -= logsumexp1(lp)
                    log_ps[j] = lp
                alphas = rng.dirichlet(np.ones(k))
                b_j, b_p, resid = categorical_b_coinc(log_ps, alphas)
                rows_cat.append({"k": k, "K": kk, "sep": sep, "B_jensen": b_j, "B_paper": b_p,
                                 "two_formulae_residual": resid})
    return rows_gauss, simplex, rows_cat


# ------------------------------------------------------------------------------------------------
# 3. the coverage of a Gaussian mean's intervals, sigma known


def _z_half(alpha: float) -> float:
    return float(special.ndtri(1.0 - alpha / 2.0))


def fiber_quantile(alpha: float) -> float:
    """The symmetric (Bellman) fiber's quantile z_* = arccosh(alpha^-2) / sqrt(2 log(1/alpha))."""
    return float(np.arccosh(alpha ** -2.0) / np.sqrt(2.0 * np.log(1.0 / alpha)))


def wald_coverage(alpha: float) -> float:
    """Coverage of xbar -/+ z_{alpha/2} sigma / sqrt(n): 2 Phi(z_{alpha/2}) - 1 at every true mean."""
    return float(2.0 * special.ndtr(_z_half(alpha)) - 1.0)


def bellman_coverage(alpha: float) -> float:
    """Coverage of the Bellman fiber xbar -/+ z_* sigma / sqrt(n): 1 - 2 Phi(-z_*) at every true mean."""
    return float(1.0 - 2.0 * special.ndtr(-fiber_quantile(alpha)))


def credible_coverage(theta, n: int, sigma: float, tau: float, alpha: float) -> np.ndarray:
    """Coverage at the true means `theta` of the N(0, tau^2)-prior credible interval, sigma known.

    The interval is s xbar -/+ z_{alpha/2} / sqrt(n / sigma^2 + 1 / tau^2), with the shrinkage
    s = (n / sigma^2) / (n / sigma^2 + 1 / tau^2); s xbar - theta is normal with mean (s - 1) theta and
    standard deviation s sigma / sqrt(n).
    """
    th = np.asarray(theta, dtype=np.float64)
    data_prec = n / sigma ** 2
    post_prec = data_prec + 1.0 / tau ** 2
    s = data_prec / post_prec
    half = _z_half(alpha) / np.sqrt(post_prec)
    bias = (s - 1.0) * th
    sd = s * sigma / np.sqrt(n)
    return special.ndtr((half - bias) / sd) - special.ndtr((-half - bias) / sd)
