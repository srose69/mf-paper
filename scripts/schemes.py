# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Helpers of the BSMF quantizers: the ceil-coded row scale on the 8-bit lattice, block maxima, the NVFP4 reference, SQNR, and the test activations
(iid Gaussian, and heavy-tailed per-channel gains with outlier channels)."""
import numpy as np
from mxref import SCALE_MF8, nvfp4

TOP = SCALE_MF8[-1]

def ceil_code(v):
    """8-bit lattice scale >= v (v relative to the largest value, which sits on the top node)."""
    t = v.max() / TOP
    idx = np.searchsorted(SCALE_MF8, v / t, side="left").clip(0, 255)
    return SCALE_MF8[idx] * t

def block_ideal(Wn, b):
    """Block maxima / 6 (the E2M1 maximum); callers rescale to the maximum node of their grid."""
    r, c = Wn.shape
    return np.abs(Wn.reshape(r, c // b, b)).max(axis=2) / 6.0            # (rows, nblk), element max lands on the top node

def expand(sb, b):
    return np.repeat(sb, b, axis=1)

def nv(W):
    nib, code, deq, _ = nvfp4(W.reshape(-1), 16)
    return deq.reshape(W.shape), 4 + 8 / 16 + 32 / W.size

def sqnr(ref, err): return 10 * np.log10(np.sum(ref ** 2) / np.sum(err ** 2))

def acts(cols, kind, rng, n=256):
    g = np.ones(cols)
    if kind == "outlier":                              # heavy-tailed channel gains and a few massive channels
        g = np.exp(rng.normal(0, 1.0, cols)); g[rng.random(cols) < 0.005] *= 30
    return rng.standard_normal((n, cols)) * g
