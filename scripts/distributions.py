# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Densities used in the paper: normal, generalized Gaussian (GG) and mixtures of Laplace distributions (scale mixtures), all normalised
to unit variance, with exact (closed-form) cell moments so that MSE and the Lloyd-Max optimum need no quadrature.

All functions work on the non-negative half line; the densities are symmetric, so MSE = 2 * (half-line sum)."""
import numpy as np
from math import sqrt, pi
from scipy.special import erfc

class Normal:
    name = "N(0,1)"
    def S(self, x): return 0.5 * erfc(np.asarray(x) / sqrt(2))                 # P(X > x), x >= 0
    def pdf(self, x): return np.exp(-np.asarray(x) ** 2 / 2) / sqrt(2 * pi)
    def M0(self, a, b): return self.S(a) - self.S(b)                            # int_a^b p
    def M1(self, a, b): return self.pdf(a) - self.pdf(b)                        # int_a^b t p
    def M2(self, a, b):                                                         # int_a^b t^2 p
        fa = np.where(np.isinf(a), 0, a * self.pdf(a)); fb = np.where(np.isinf(b), 0, b * self.pdf(b))
        return self.M0(a, b) + fa - fb
    def sample(self, rng, n): return rng.standard_normal(n)

class LaplaceMix:
    """p(x) = sum_i w_i / (2 b_i) exp(-|x| / b_i), rescaled to unit variance."""
    def __init__(self, w, b, name):
        w = np.asarray(w, float); w = w / w.sum(); b = np.asarray(b, float)
        s = sqrt(np.sum(w * 2 * b * b))
        self.w, self.b, self.name = w, b / s, name
    def S(self, x):
        x = np.asarray(x, float)[..., None]
        e = np.where(np.isinf(x), 0.0, np.exp(-np.where(np.isinf(x), 0, x) / self.b))
        return np.sum(self.w * 0.5 * e, axis=-1)
    def pdf(self, x):
        x = np.asarray(x, float)[..., None]
        return np.sum(self.w / (2 * self.b) * np.exp(-np.abs(x) / self.b), axis=-1)
    def _H(self, x):   # int_0^x t p  = (1/2)(b - (x + b) e^{-x/b})   (per component, summed)
        x = np.asarray(x, float)[..., None]
        fin = np.where(np.isinf(x), 0, x)
        e = np.where(np.isinf(x), 0.0, np.exp(-fin / self.b))
        val = 0.5 * (self.b - (np.where(np.isinf(x), 0, x) + self.b) * e)
        val = np.where(np.isinf(x), 0.5 * self.b, val)
        return np.sum(self.w * val, axis=-1)
    def _G(self, x):   # int_0^x t^2 p = b^2 - (1/2) e^{-x/b} (x^2 + 2 b x + 2 b^2)   (per component, summed)
        x = np.asarray(x, float)[..., None]
        fin = np.where(np.isinf(x), 0, x)
        e = np.exp(-fin / self.b)
        val = self.b ** 2 - 0.5 * e * (fin ** 2 + 2 * self.b * fin + 2 * self.b ** 2)
        val = np.where(np.isinf(x), self.b ** 2, val)
        return np.sum(self.w * val, axis=-1)
    def M0(self, a, b): return self.S(a) - self.S(b)
    def M1(self, a, b): return self._H(b) - self._H(a)
    def M2(self, a, b): return self._G(b) - self._G(a)
    def sample(self, rng, n):
        comp = rng.choice(len(self.w), size=n, p=self.w)
        return rng.laplace(0.0, self.b[comp])
    def excess_kurtosis(self):
        return float(np.sum(self.w * 24 * self.b ** 4) / np.sum(self.w * 2 * self.b ** 2) ** 2 - 3)

class GenGauss:
    """Generalized Gaussian p(x) = beta / (2 a G(1/beta)) exp(-(|x|/a)^beta), unit variance (a = sqrt(G(1/beta) / G(3/beta))). Excess kurtosis G(5/b) G(1/b) / G(3/b)^2 - 3:
    0 for beta = 2 (normal), 3 for beta = 1 (Laplace)."""
    def __init__(self, beta, name):
        from scipy.special import gamma
        self.beta, self.name = beta, name; self.a = sqrt(gamma(1 / beta) / gamma(3 / beta)); self.g1 = gamma(1 / beta)
    def _P(self, k, x):                          # int_0^x t^k p(t) dt (half line)
        from scipy.special import gamma, gammainc
        s = (k + 1) / self.beta; return self.a ** k / (2 * self.g1) * gamma(s) * gammainc(s, (np.asarray(x, float) / self.a) ** self.beta)
    def S(self, x): return 0.5 - self._P(0, x)
    def pdf(self, x): return self.beta / (2 * self.a * self.g1) * np.exp(-(np.abs(np.asarray(x, float)) / self.a) ** self.beta)
    def M0(self, a, b): return self._P(0, b) - self._P(0, a)
    def M1(self, a, b): return self._P(1, b) - self._P(1, a)
    def M2(self, a, b): return self._P(2, b) - self._P(2, a)
    def sample(self, rng, n):
        from scipy.stats import gennorm
        return gennorm.rvs(self.beta, scale=self.a, size=n, random_state=rng)
    def excess_kurtosis(self):
        from scipy.special import gamma
        return float(gamma(5 / self.beta) * gamma(1 / self.beta) / gamma(3 / self.beta) ** 2 - 3)

N01 = Normal()
M1 = LaplaceMix([0.6, 0.3, 0.1], [0.5, 1.0, 2.0], "M1")   # moderately heavy tails
M2 = LaplaceMix([0.6, 0.3, 0.1], [0.5, 1.0, 4.0], "M2")   # very heavy tails
GG = GenGauss(1.1676, "GG")                                  # excess kurtosis 1.9: the pooled weights of the evaluated layer
DISTS = [N01, GG, M1, M2]

def mse(dist, nodes):
    """MSE of rounding a unit-variance symmetric density to the grid {+-nodes} (nodes sorted, nodes[0] = 0)."""
    nodes = np.asarray(nodes, float)
    mid = np.r_[0.0, (nodes[1:] + nodes[:-1]) / 2, np.inf]          # cell i = [mid_i, mid_{i+1}] on the half line
    a, b = mid[:-1], mid[1:]
    m0, m1, m2 = dist.M0(a, b), dist.M1(a, b), dist.M2(a, b)
    return 2 * float(np.sum(m2 - 2 * nodes * m1 + nodes ** 2 * m0))

def sqnr_db(dist, nodes, scale=1.0):
    return -10 * np.log10(mse(dist, np.asarray(nodes) * scale))

def _init_levels(dist, n):
    """Start from the Panter-Dite compander: levels at quantiles of the density p^(1/3)."""
    xs = np.linspace(0, 60, 400001)
    w = dist.pdf(xs) ** (1 / 3)
    c = np.cumsum(w); c = c / c[-1]
    q = np.arange(n) / (n - 0.5)
    return np.interp(q, c, xs) * np.r_[0, np.ones(n - 1)]

def lloyd_max_levels(dist, L, tol=1e-12, max_iter=300000):
    """Optimal symmetric L-level quantizer (L odd, includes 0): returns the n = (L+1)/2 non-negative levels."""
    assert L % 2 == 1
    n = (L + 1) // 2
    y = _init_levels(dist, n)
    for _ in range(max_iter):
        mid = np.r_[0.0, (y[1:] + y[:-1]) / 2, np.inf]
        a, b = mid[1:-1], mid[2:]
        ny = y.copy()
        m0 = dist.M0(a, b)
        ny[1:] = np.where(m0 > 1e-300, dist.M1(a, b) / np.maximum(m0, 1e-300), y[1:])
        if np.max(np.abs(ny - y)) < tol:
            y = ny; break
        y = ny
    return y

def lloyd_max_db(dist, L):
    return sqnr_db(dist, lloyd_max_levels(dist, L))

def panter_dite_db(dist, L):
    """High-resolution limit MSE ~ (1/12) (int p^(1/3))^3 / L^2 (full axis)."""
    xs = np.linspace(0, 80, 800001)
    integral = 2 * np.trapezoid(dist.pdf(xs) ** (1 / 3), xs)
    return -10 * np.log10(integral ** 3 / 12 / L ** 2)
