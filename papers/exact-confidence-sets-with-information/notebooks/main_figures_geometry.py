"""Real-data geometry behind two of the paper's figures, recomputed from stored inputs.

1. Split-likelihood-ratio fibers on real bimodal data: the Cauchy fiber on 20 standardized
   California-housing latitudes (10 fit the location, 10 score the e-process) and the multivariate
   Student-t(3) fiber on 30 standardized (longitude, latitude) pairs in the coordinates whitened by the
   tied scatter (15 fit, 15 score).  The parent rows of each subsample are stored; the surface is a
   closed form of those rows.

2. The sign-ambiguity location model Y_i = s_i mu* + eps_i, s_i = +/-1 equiprobable, whose
   likelihood-ratio (Wilks) region is two bubbles around +/- mu_hat, against three convex certificates.
   The noise eps_i is drawn with replacement from the whitened (Population, HouseAge) rows of the
   California-housing data; one dataset is regenerated from its stored seed and analysed.

Only numpy and scipy are used.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, optimize, stats
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

# ------------------------------------------------------------------------------------------------
# shared helpers


def sym_inv_sqrt(V: np.ndarray) -> np.ndarray:
    w, Q = np.linalg.eigh(V)
    return Q @ np.diag(w ** -0.5) @ Q.T


def whiten_cloud(A: np.ndarray) -> np.ndarray:
    """Atoms (x - xbar) Sigma^{-1/2}: exact mean 0 and identity covariance over the finite set."""
    A = np.asarray(A, dtype=float)
    C = np.cov(A.T, bias=True)
    W = sym_inv_sqrt(C)
    return (A - A.mean(axis=0)) @ W.T


def label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Connected components of a pixel mask, 4-connectivity."""
    return ndimage.label(mask)


def bisect_last_transition(count_fn, lo: float, hi: float, iters: int = 60) -> float | None:
    """The budget at which the component count drops below two, on a bracket count(lo) >= 2 > count(hi)."""
    if not (count_fn(lo) >= 2 > count_fn(hi)):
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if count_fn(mid) >= 2:
            lo = mid
        else:
            hi = mid
    return float(hi)


# ------------------------------------------------------------------------------------------------
# 1-D split-likelihood-ratio fiber (scaled Student-t location model)


def log_density_scaled(x, theta: float, nu: float, s: float) -> np.ndarray:
    """log f(x; theta) of the location-scale Student-t(nu) (Gaussian when nu is infinite), scalar theta."""
    x_arr = np.asarray(x, dtype=float)
    if np.isinf(nu):
        return -0.5 * np.log(2.0 * np.pi * s * s) - (x_arr - theta) ** 2 / (2.0 * s * s)
    c_nu = float(gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(nu * np.pi))
    z = (x_arr - theta) / s
    return -np.log(s) + c_nu - (nu + 1.0) / 2.0 * np.log1p(z ** 2 / nu)


def _log_density_grid(d2: np.ndarray, theta_grid: np.ndarray, nu: float, s: float) -> np.ndarray:
    """log f(x; theta) for every (theta in grid, x in d2): shape (G, n)."""
    if np.isinf(nu):
        const = -0.5 * np.log(2.0 * np.pi * s * s)
        diffs = d2[None, :] - theta_grid[:, None]
        return const - diffs ** 2 / (2.0 * s * s)
    c_nu = float(gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(nu * np.pi))
    z = (d2[None, :] - theta_grid[:, None]) / s
    return -np.log(s) + c_nu - (nu + 1.0) / 2.0 * np.log1p(z ** 2 / nu)


def loge_grid_vectorized(d2: np.ndarray, mle: float, nu: float, s: float, theta_grid: np.ndarray) -> np.ndarray:
    """log E_n(theta) = sum over the scoring half of [log f(X; mle) - log f(X; theta)], on the grid."""
    lf_mle = log_density_scaled(d2, mle, nu, s)
    lf_theta = _log_density_grid(d2, theta_grid, nu, s)
    return (lf_mle[None, :] - lf_theta).sum(axis=1)


def mle_on_d1_scaled(d1: np.ndarray, nu: float, s: float) -> float:
    """Global maximizer of the fitting half's likelihood on a dense grid of step 1e-3."""
    grid = np.arange(-10.0, 10.0 + 1e-9, 1e-3)
    if np.isinf(nu):
        diffs = d1[None, :] - grid[:, None]
        ll = (-0.5 * np.log(2.0 * np.pi * s * s) - diffs ** 2 / (2.0 * s * s)).sum(axis=1)
    else:
        c_nu = float(gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(nu * np.pi))
        z = (d1[None, :] - grid[:, None]) / s
        ll = (-np.log(s) + c_nu - (nu + 1.0) / 2.0 * np.log1p(z ** 2 / nu)).sum(axis=1)
    return float(grid[int(np.argmax(ll))])


def loge_1d(d1: np.ndarray, d2: np.ndarray, nu: float, s: float, theta_grid: np.ndarray):
    """(mle, log E_n on the grid, scalar log E_n) of the split-likelihood-ratio e-process."""
    mle = mle_on_d1_scaled(d1, nu, s)
    grid_vals = loge_grid_vectorized(d2, mle, nu, s, theta_grid)
    lf_mle = log_density_scaled(d2, mle, nu, s)

    def scalar(th: float) -> float:
        return float(np.sum(lf_mle - log_density_scaled(d2, th, nu, s)))

    return mle, grid_vals, scalar


def gaussian_companion_1d(d2: np.ndarray, sigma: float, theta_grid: np.ndarray) -> np.ndarray:
    """The Gaussian construction on the same scoring half: n2 (xbar - theta)^2 / (2 sigma^2)."""
    xbar = float(np.mean(d2))
    return len(d2) * (xbar - theta_grid) ** 2 / (2.0 * sigma ** 2)


def _local_min_max(curve: np.ndarray):
    lo, mid, hi = curve[:-2], curve[1:-1], curve[2:]
    is_min = (mid < lo) & (mid < hi)
    is_max = (mid > lo) & (mid > hi)
    return np.where(is_min)[0] + 1, np.where(is_max)[0] + 1


def merge_budget(log_en: np.ndarray) -> float:
    """The interior saddle height between the two deepest wells: the exact two-to-one merge budget."""
    mins, maxs = _local_min_max(log_en)
    if len(mins) < 2 or len(maxs) == 0:
        return float("nan")
    order = np.argsort(log_en[mins])
    p1, p2 = int(mins[order[0]]), int(mins[order[1]])
    lo_i, hi_i = (p1, p2) if p1 < p2 else (p2, p1)
    interior = maxs[(maxs > lo_i) & (maxs < hi_i)]
    if len(interior) == 0:
        return float("nan")
    barrier = float(np.max(log_en[interior]))
    shallower = max(float(log_en[p1]), float(log_en[p2]))
    if not (barrier > shallower + 1e-9):
        return float("nan")
    return barrier


def intervals(theta: np.ndarray, curve: np.ndarray, level: float) -> list[tuple[float, float]]:
    """Maximal grid intervals of {theta : curve(theta) <= level}."""
    inside = curve <= level
    edges = np.diff(inside.astype(np.int8))
    starts = list(np.flatnonzero(edges == 1) + 1)
    ends = list(np.flatnonzero(edges == -1))
    if inside[0]:
        starts.insert(0, 0)
    if inside[-1]:
        ends.append(len(inside) - 1)
    return [(float(theta[a]), float(theta[b])) for a, b in zip(starts, ends, strict=True)]


def representative(reps: list, ai: int) -> int | None:
    """The replicate with the median convexity defect among those disconnected at alpha[ai]."""
    cand = [(r["per_alpha"][ai]["delta_conv"], i) for i, r in enumerate(reps)
            if r["per_alpha"][ai]["n_components"] >= 2 and r["per_alpha"][ai]["delta_conv"] is not None]
    if not cand:
        return None
    cand.sort()
    return cand[len(cand) // 2][1]


# ------------------------------------------------------------------------------------------------
# 2-D split-likelihood-ratio fiber (multivariate Student-t, whitened coordinates)

MAX_PIX_2D = 1_600_000


def _kernel(sq: np.ndarray, nu: float) -> np.ndarray:
    """Negative log-density kernel of the whitened multivariate-t(nu) in two dimensions, constants dropped."""
    if np.isinf(nu):
        return 0.5 * sq
    return 0.5 * (nu + 2.0) * np.log1p(sq / nu)


def negll_grid(X: np.ndarray, t1: np.ndarray, t2: np.ndarray, nu: float) -> np.ndarray:
    """Sum of the kernel over the points, on the (len(t2), len(t1)) grid (rows index theta_2)."""
    acc = np.zeros((len(t2), len(t1)))
    for x in X:
        acc += _kernel((t1[None, :] - x[0]) ** 2 + (t2[:, None] - x[1]) ** 2, nu)
    return acc


def negll_points(X: np.ndarray, P: np.ndarray, nu: float) -> np.ndarray:
    sq = ((P[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    return _kernel(sq, nu).sum(axis=1)


def window_2d(points: np.ndarray, h: float, margin: float, clip=None):
    """The sample's bounding box +/- margin, intersected with a clip box, at grid step h."""
    lo = points.min(axis=0) - margin
    hi = points.max(axis=0) + margin
    if clip is not None:
        lo = np.maximum(lo, np.asarray(clip[0]))
        hi = np.minimum(hi, np.asarray(clip[1]))
    nx, ny = (int(np.ceil((hi - lo)[k] / h)) + 1 for k in (0, 1))
    if nx * ny > MAX_PIX_2D:
        h = float(np.sqrt((hi - lo).prod() / MAX_PIX_2D))
        nx, ny = (int(np.ceil((hi - lo)[k] / h)) + 1 for k in (0, 1))
    return lo[0] + h * np.arange(nx), lo[1] + h * np.arange(ny), h


def mle_2d(D1: np.ndarray, nu: float, t1, t2) -> np.ndarray:
    """Grid argmax of the fitting half's likelihood, refined by Nelder-Mead."""
    if np.isinf(nu):
        return D1.mean(axis=0)
    G = negll_grid(D1, t1, t2, nu)
    i, j = np.unravel_index(int(np.argmin(G)), G.shape)
    x0 = np.array([t1[j], t2[i]])
    r = optimize.minimize(lambda th: float(negll_points(D1, th[None, :], nu)[0]), x0,
                          method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000})
    return r.x if r.fun <= G[i, j] else x0


def loge_2d(D1, D2, nu, t1, t2):
    th = mle_2d(D1, nu, t1, t2)
    base = float(negll_points(D2, th[None, :], nu)[0])
    return th, negll_grid(D2, t1, t2, nu) - base


# ------------------------------------------------------------------------------------------------
# the sign-ambiguity location model

ALPHA_SIGN = 0.05
MU_STAR = np.array([1.5, 0.0])
SIGMA = 1.0
N_SIGN = 60
GRID_LO, GRID_HI, NG = -3.2, 3.2, 320
CHI2 = float(stats.chi2.ppf(1 - ALPHA_SIGN, 2))
BUDGET = 0.5 * CHI2
Z_BONF = float(stats.norm.ppf(1 - ALPHA_SIGN / 4))


def sign_sample(atoms: np.ndarray, rng: np.random.Generator, n: int = N_SIGN) -> np.ndarray:
    """Y_i = s_i mu* + eps_i, with eps_i drawn with replacement from the whitened atoms."""
    s = rng.choice([-1.0, 1.0], size=n)
    idx = rng.integers(0, len(atoms), size=n)
    return s[:, None] * MU_STAR[None, :] + atoms[idx]


def _loglik_grid(Y, TT1, TT2, sigma=SIGMA):
    g1 = TT1.ravel()
    g2 = TT2.ravel()
    mu = np.stack([g1, g2], axis=1)
    d_plus = ((Y[None, :, 0] - mu[:, 0, None]) ** 2 + (Y[None, :, 1] - mu[:, 1, None]) ** 2)
    d_minus = ((Y[None, :, 0] + mu[:, 0, None]) ** 2 + (Y[None, :, 1] + mu[:, 1, None]) ** 2)
    c = -np.log(2.0 * np.pi * sigma ** 2)
    lp = c - d_plus / (2 * sigma ** 2)
    lm = c - d_minus / (2 * sigma ** 2)
    ll = np.logaddexp(lp, lm).sum(axis=1) - Y.shape[0] * np.log(2.0)
    return ll.reshape(TT1.shape)


def _ll_point(Y, mu, sigma=SIGMA):
    dp = ((Y[:, 0] - mu[0]) ** 2 + (Y[:, 1] - mu[1]) ** 2)
    dm = ((Y[:, 0] + mu[0]) ** 2 + (Y[:, 1] + mu[1]) ** 2)
    c = -np.log(2.0 * np.pi * sigma ** 2)
    return float(np.logaddexp(c - dp / (2 * sigma ** 2), c - dm / (2 * sigma ** 2)).sum() - Y.shape[0] * np.log(2.0))


def _grad_hess(Y, mu, sigma=SIGMA):
    s2 = sigma * sigma
    z = Y @ mu / s2
    th = np.tanh(z)
    sech2 = 1.0 - th * th
    g = -Y.shape[0] * mu / s2 + (th[:, None] * Y).sum(axis=0) / s2
    H = -Y.shape[0] * np.eye(2) / s2 + (sech2[:, None, None] * Y[:, :, None] * Y[:, None, :]).sum(axis=0) / (s2 * s2)
    return g, H


def refine_mle(Y, start):
    """Damped Newton from a grid maximizer; returns (mu_hat, n_iter, converged)."""
    mu = np.asarray(start, dtype=float).copy()
    f = _ll_point(Y, mu)
    for it in range(100):
        g, H = _grad_hess(Y, mu)
        evals = np.linalg.eigvalsh(H)
        step = np.linalg.solve(H, g) if evals.max() < 0 else -g / (np.abs(evals).max() + 1.0)
        t = 1.0
        for _ in range(60):
            cand = mu - t * step
            fc = _ll_point(Y, cand)
            if fc >= f - 1e-12:
                break
            t *= 0.5
        if np.max(np.abs(cand - mu)) < 1e-13:
            return cand, it + 1, True
        mu, f = cand, fc
    return mu, 100, bool(np.max(np.abs(_grad_hess(Y, mu)[0])) < 1e-8)


def canonical(mu):
    """The representative of {mu, -mu} with theta_1 >= 0 (theta_2 >= 0 on a tie)."""
    if mu[0] < 0 or (mu[0] == 0 and mu[1] < 0):
        return -mu
    return mu


def mahalanobis_certificate(Y):
    ybar = Y.mean(axis=0)
    S = np.cov(Y.T, ddof=1)
    Sinv = np.linalg.inv(S)
    area = float(np.pi * CHI2 * np.sqrt(np.linalg.det(S)) / Y.shape[0])
    return {"center": ybar, "Sinv": Sinv, "area": area}


def wald_box(mu_hat, info_inv):
    half = Z_BONF * np.sqrt(np.diag(info_inv))
    return {"center": mu_hat, "half": half, "area": float(4.0 * half[0] * half[1])}


def _b_of_a(a, rho):
    p = a * a - rho * rho - 1.0
    disc = p * p - 4.0 * rho * rho
    c = (p - np.sqrt(max(disc, 0.0))) / (2.0 * rho)
    c = min(max(c, -1.0), 1.0)
    return float(np.sqrt(a * a * (1.0 - c * c) / (a * a - (rho + c) ** 2)))


def sign_invariant_ellipse(mu_hat, info_inv):
    """Smallest ellipse centred at 0 containing the chi-square Wald ellipse around mu_hat."""
    Q = CHI2 * info_inv
    w, V = np.linalg.eigh(Q)
    Qh = V @ np.diag(np.sqrt(w)) @ V.T
    Qmh = V @ np.diag(1.0 / np.sqrt(w)) @ V.T
    m = Qmh @ mu_hat
    rho = float(np.linalg.norm(m))
    if rho < 1e-12:
        a = b = 1.0
        e = np.array([1.0, 0.0])
    else:
        res = minimize_scalar(lambda a: a * _b_of_a(a, rho), bounds=(rho + 1.0 + 1e-10, 20.0 * (rho + 1.0)),
                              method="bounded", options={"xatol": 1e-12})
        a = float(res.x)
        b = _b_of_a(a, rho)
        e = m / rho
    R = np.column_stack([e, [-e[1], e[0]]])
    Bw = R @ np.diag([1.0 / a ** 2, 1.0 / b ** 2]) @ R.T
    B = Qmh @ Bw @ Qmh
    area = float(np.pi * a * b * np.sqrt(np.linalg.det(Q)))
    t = np.linspace(0.0, 2.0 * np.pi, 2048, endpoint=False)
    pts = mu_hat[:, None] + Qh @ np.vstack([np.cos(t), np.sin(t)])
    worst = float(np.max(np.einsum("ij,ik,kj->j", pts, B, pts)))
    return {"B": B, "area": area, "a": a, "b": b, "rho": rho, "max_boundary_form": worst, "Qh": Qh}


def _min_enclosing_ellipse(pts, tol=1e-4):
    """Khachiyan minimum-volume enclosing ellipse of 2-D points: (center, A), {x : (x-c)^T A (x-c) <= 1}."""
    from scipy.spatial import ConvexHull

    pts = np.asarray(pts, dtype=float)
    try:
        pts = pts[ConvexHull(pts).vertices]
    except Exception:  # noqa: BLE001 -- a degenerate hull keeps all points
        pass
    P = pts.T
    d, n = P.shape
    Q = np.vstack([P, np.ones(n)])
    u = np.ones(n) / n
    for _ in range(5000):
        X = Q @ np.diag(u) @ Q.T + 1e-12 * np.eye(d + 1)
        M = np.einsum("ij,ji->i", Q.T, np.linalg.solve(X, Q))
        j = int(np.argmax(M))
        step = (M[j] - d - 1.0) / ((d + 1.0) * (M[j] - 1.0))
        new_u = (1 - step) * u
        new_u[j] += step
        if np.linalg.norm(new_u - u) < tol:
            u = new_u
            break
        u = new_u
    c = P @ u
    cov = (P @ np.diag(u) @ P.T) - np.outer(c, c) + 1e-9 * np.eye(d)
    return c, np.linalg.inv(cov) / d


def _enclosing(TT1, TT2, region, cell):
    pts = np.stack([TT1[region], TT2[region]], axis=1)
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    cen, A = _min_enclosing_ellipse(pts)
    vals = np.linalg.eigvalsh(A)
    return {"area": float(region.sum() * cell), "box": (x0, x1, y0, y1), "box_area": float((x1 - x0) * (y1 - y0)),
            "ellipse": (cen, A), "ellipse_area": float(np.pi / np.sqrt(vals.prod()))}


def analyse_dataset(Y, ng=NG):
    """The Wilks region on the grid, its refined maximum, and the three convex certificates."""
    t1 = np.linspace(GRID_LO, GRID_HI, ng)
    TT1, TT2 = np.meshgrid(t1, t1)
    ll = _loglik_grid(Y, TT1, TT2, SIGMA)
    ll_hat_grid = ll.max()
    cell = (t1[1] - t1[0]) ** 2
    idx = np.unravel_index(np.argmax(ll), ll.shape)
    start = canonical(np.array([TT1[idx], TT2[idx]]))
    mu_hat, n_it, conv = refine_mle(Y, start)
    mu_hat = canonical(mu_hat)
    ll_hat_ref = max(_ll_point(Y, mu_hat), float(ll_hat_grid))
    region = (ll_hat_ref - ll) <= BUDGET
    enc = _enclosing(TT1, TT2, region, cell)
    _, ncomp = ndimage.label(region)
    _, H = _grad_hess(Y, mu_hat)
    info_inv = np.linalg.inv(-H)
    maha = mahalanobis_certificate(Y)
    box = wald_box(mu_hat, info_inv)
    ell0 = sign_invariant_ellipse(mu_hat, info_inv)
    wald_ellipse_area = float(np.pi * CHI2 * np.sqrt(np.linalg.det(info_inv)))
    area_lr = enc["area"]
    areas = {"likelihood_ratio_region": area_lr, "enclosing_box": enc["box_area"],
             "enclosing_ellipse": enc["ellipse_area"], "mahalanobis_ybar_S": maha["area"],
             "wald_box": box["area"], "wald_ellipse_one_mode": wald_ellipse_area,
             "sign_invariant_wald_ellipse": ell0["area"]}
    return {"TT1": TT1, "TT2": TT2, "region": region, "mu_hat": mu_hat, "maha": maha, "wald_box": box,
            "ell0": ell0, "areas": areas,
            "ratios": {k: v / area_lr for k, v in areas.items() if k != "likelihood_ratio_region"},
            "n_components": int(ncomp), "newton_converged": conv}
