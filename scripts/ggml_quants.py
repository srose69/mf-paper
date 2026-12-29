# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""llama.cpp quantization formats, from the reference algorithms of ggml (float32, rounding to nearest even), on the GPU:
Q4_K: super-blocks of 256 values, 8 sub-blocks of 32, x ~ d sc q - dmin m with q in 0..15, 6-bit sc and m, FP16 d and dmin (4.5 bits per weight);
Q8_K: blocks of 256, d = max/(-127) in float32, int8 values (the activation format of the K-quants; 9.125 bits per value with the 16 int16 block sums).
Usage: import; q4_k(W), q8_k(X) take and return numpy float64 arrays (columns a multiple of 256); sqnr(X, Y) is the SQNR in dB of Y against X. python3 ggml_quants.py prints a self-test."""
import numpy as np, torch
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def sqnr(X, Y):
    """SQNR (dB) of Y as an approximation of X."""
    return 10 * np.log10(np.sum(X ** 2) / np.sum((X - Y) ** 2))

def _qkx2(x, nmax=15, rmin=-1.0, rdelta=0.1, nstep=20):
    """make_qkx2_quants for a batch of sub-blocks x (B, 32): weights av_x + |x|, least squares over nstep + 1 candidate scales. Returns scale (B,), the_min (B,) = -min >= 0."""
    w = torch.sqrt((x * x).mean(1, keepdim=True)) + x.abs(); sum_w = w.sum(1); sum_x = (w * x).sum(1)
    mn = x.min(1).values; mx = x.max(1).values; mn = torch.clamp(mn, max=0.0); flat = mx == mn
    span = torch.where(flat, torch.ones_like(mx), mx - mn)
    iscale = nmax / span; scale = 1 / iscale
    L = torch.clamp(torch.round(iscale[:, None] * (x - mn[:, None])), 0, nmax)
    best = (w * (scale[:, None] * L + mn[:, None] - x) ** 2).sum(1)
    for i in range(nstep + 1):
        isc = (rmin + rdelta * i + nmax) / span
        l = torch.clamp(torch.round(isc[:, None] * (x - mn[:, None])), 0, nmax)
        sl = (w * l).sum(1); sl2 = (w * l * l).sum(1); sxl = (w * l * x).sum(1); D = sum_w * sl2 - sl * sl
        ok = D > 0; Ds = torch.where(ok, D, torch.ones_like(D))
        ts = (sum_w * sxl - sum_x * sl) / Ds; tm = (sl2 * sum_x - sl * sxl) / Ds
        pos = tm > 0; tm = torch.where(pos, torch.zeros_like(tm), tm); ts = torch.where(pos, sxl / torch.where(sl2 > 0, sl2, torch.ones_like(sl2)), ts)
        mad = (w * (ts[:, None] * l + tm[:, None] - x) ** 2).sum(1); better = ok & (mad < best)
        best = torch.where(better, mad, best); scale = torch.where(better, ts, scale); mn = torch.where(better, tm, mn)
    scale = torch.where(flat, torch.zeros_like(scale), scale); return scale, -mn

def q4_k(W):
    """Q4_K quantization and dequantization of W (rows x cols, cols % 256 == 0)."""
    r, c = W.shape; x = torch.as_tensor(W, dtype=torch.float32, device=dev).reshape(r, c // 256, 8, 32); xb = x.reshape(-1, 32)
    sc, mi = _qkx2(xb); sc = sc.reshape(r, c // 256, 8); mi = mi.reshape(r, c // 256, 8)
    ms = sc.max(2, keepdim=True).values; mm = mi.max(2, keepdim=True).values
    inv_s = torch.where(ms > 0, 63 / torch.where(ms > 0, ms, torch.ones_like(ms)), torch.zeros_like(ms)); inv_m = torch.where(mm > 0, 63 / torch.where(mm > 0, mm, torch.ones_like(mm)), torch.zeros_like(mm))
    ls = torch.clamp(torch.round(inv_s * sc), 0, 63); lm = torch.clamp(torch.round(inv_m * mi), 0, 63)
    d = (ms / 63).half().float(); dmin = (mm / 63).half().float(); d_ = d * ls; dm = dmin * lm
    q = torch.clamp(torch.round((x + dm[..., None]) / torch.where(d_ > 0, d_, torch.ones_like(d_))[..., None]), 0, 15); q = torch.where((d_ > 0)[..., None], q, torch.zeros_like(q))
    return (d_[..., None] * q - dm[..., None]).reshape(r, c).double().cpu().numpy()

def q8_k(X):
    """Q8_K quantization and dequantization of X (rows x cols, cols % 256 == 0): d = max/(-127) with max the value of largest magnitude, q = min(127, round(x / d))."""
    r, c = X.shape; x = torch.as_tensor(X, dtype=torch.float32, device=dev).reshape(r, c // 256, 256)
    i = x.abs().argmax(2, keepdim=True); mx = torch.gather(x, 2, i); ok = mx != 0
    iscale = torch.where(ok, -127 / torch.where(ok, mx, torch.ones_like(mx)), torch.zeros_like(mx)); q = torch.clamp(torch.round(iscale * x), max=127)
    d = torch.where(ok, 1 / torch.where(ok, iscale, torch.ones_like(iscale)), torch.zeros_like(iscale)); return (d * q).reshape(r, c).double().cpu().numpy()

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    W = rng.standard_normal((512, 1024)); print("Q4_K on N(0,1): %.2f dB" % sqnr(W, q4_k(W))); X = rng.standard_normal((64, 1024)); print("Q8_K on N(0,1): %.2f dB" % sqnr(X, q8_k(X)))
    W = rng.laplace(size=(512, 1024)); print("Q4_K on Laplace: %.2f dB" % sqnr(W, q4_k(W)))
    q = q4_k(W[:4]); print("distinct values per sub-block of 32 (<= 16):", max(len(np.unique(q[0, i:i + 32])) for i in range(0, 1024, 32)))
