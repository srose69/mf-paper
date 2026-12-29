# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""BSMF: block-scaled MF. element grid (n bits) + row scale (8-bit lattice code) + per-block 4-bit relative code (integer table, its range q chosen per tensor).
Reference: MX formats (block 32, E8M0 scale, round to nearest even) for the same element widths."""
import numpy as np
from schemes import ceil_code, block_ideal, expand
import formats as F

REL_DENOM = 256                                            # relative block code: T[k] = round(256 * 2^(-q k / 60)), k = 0..15, a range of q / 4 octaves
REL_BITS = 4                                               # code width
REL_QS = range(3, 17)                                      # the ranges q the encoder tries, one byte per tensor (the format allows q = 1..32; range_search.py)
def rel_table(q, rb=REL_BITS):
    """T[k] = round(256 * 2^(-q k / (4 (2^rb - 1)))) for the codes k = 0 .. 2^rb - 1: a range of q / 4 octaves (rb = 4: 2^(-q k / 60))."""
    return np.round(REL_DENOM * 2.0 ** (-q * np.arange(2 ** rb) / (4 * (2 ** rb - 1))))

def quant_nodes(W, S, nodes, tie="zero"):
    """Round W/S to the nearest signed node (ties toward zero), return values * S."""
    mid = (nodes[1:] + nodes[:-1]) / 2; y = np.abs(W) / np.where(S > 0, S, 1.0)
    i = np.searchsorted(mid, y, side="left")
    if tie == "even":
        on = (i < len(mid)) & (y == mid[np.minimum(i, len(mid) - 1)]) & (i % 2 == 1); i = np.where(on, i + 1, i)
    return np.sign(W) * nodes[i] * S

def mx_ref(W, nodes, n, b=32, rule="ocp"):
    """OCP MX element format: scale 2^(floor(log2 amax) - floor(log2 max node)), ties to even code, saturation.
    rule="ceil": the scale is rounded up instead (amax / scale <= max node, no clipping), for comparison."""
    r, c = W.shape; Wb = W.reshape(r, c // b, b); am = np.abs(Wb).max(axis=2)
    e = np.floor(np.log2(np.where(am > 0, am, 1.0))) - np.floor(np.log2(nodes[-1])) if rule == "ocp" else np.ceil(np.log2(np.where(am > 0, am, 1.0) / nodes[-1]))
    S = expand(2.0 ** e, b).reshape(r, c)
    return quant_nodes(W, S, nodes, "even"), n + 8 / b

def opt_codes(W, nodes, Rhat, T, denom, b):
    """Relative code of every block that minimizes the squared error of the block (elements rounded to the nearest node): all 2^rb codes are tried.
    Encoder-only: the decoder is the same for every choice. Ties keep the smaller code (the larger scale)."""
    r, c = W.shape; nb = c // b; A = np.abs(W); mid = (nodes[1:] + nodes[:-1]) / 2
    best = np.full((r, nb), np.inf); kbest = np.zeros((r, nb), dtype=np.int64)
    for k in range(len(T)):
        S = (Rhat * T[k] / denom)[:, None]
        q = nodes[np.searchsorted(mid, A / S, side="left")] * S
        err = ((A - q) ** 2).reshape(r, nb, b).sum(axis=2); m = err < best
        best = np.where(m, err, best); kbest = np.where(m, k, kbest)
    return kbest

def rel_codes(W, nodes, b, Rhat, ideal, policy="opt", rb=REL_BITS, q=None):
    """The range q of the tensor and the relative code of every block (rows x blocks) under the row scales Rhat; ideal: the block maxima over the top node.
    policy: "opt" the code that minimizes the squared error of the block, "nearest" the nearest in the log domain, "ceil" the smallest scale not below the ideal one
    (no clipping). q = None: every q of REL_QS is tried and the one with the smallest squared error of the tensor is kept (ties: the smaller q)."""
    if q is None:
        best = None
        for qq in REL_QS:
            _, k = rel_codes(W, nodes, b, Rhat, ideal, policy, rb, qq)
            e = np.sum((W - quant_nodes(W, expand(Rhat[:, None] * rel_table(qq, rb)[k] / REL_DENOM, b), nodes)) ** 2)
            if best is None or e < best[0]: best = (e, qq, k)
        return best[1], best[2]
    T = rel_table(q, rb)
    if policy == "opt": return q, opt_codes(W, nodes, Rhat, T, REL_DENOM, b)
    rel = np.where(ideal > 0, ideal, 1e-30) / Rhat[:, None]
    if policy == "nearest": return q, np.abs(np.log2(rel)[..., None] - np.log2(T / REL_DENOM)[None, None, :]).argmin(axis=2)
    if policy == "ceil":
        ok = (T / REL_DENOM)[None, None, :] >= rel[..., None] * (1 - 1e-12)
        return q, np.where(ok.any(axis=2), (ok * np.arange(len(T))).max(axis=2), 0)
    raise ValueError(f"policy {policy!r}: expected 'opt', 'nearest' or 'ceil'")

def finite_weights(W):
    """W; a NaN or an infinity has no BSMF code, so it is an error (zero rows and an all-zero tensor are fine, see row_floor)."""
    if not np.isfinite(W).all(): raise ValueError("BSMF: the weights must be finite")
    return W

def row_floor(R):
    """The row scales R with every zero (an all-zero row) set to the smallest nonzero one, or to 1 if the whole tensor is zero: such a row encodes as zero codes."""
    p = R[R > 0]
    return np.where(R > 0, R, p.min() if p.size else 1.0)

def bsmf(W, nodes, b, n, policy="opt", ret_S=False, rb=REL_BITS, q=None):
    """Dequantized W and bit/element of BSMF with element nodes `nodes` (ascending, 0 first), blocks of b, an 8-bit row scale and a 4-bit relative code per block
    whose range q is chosen per tensor (rel_codes); with ret_S the scale of every element instead. policy: the choice of the relative code (rel_codes).
    rb (the width of the relative code) and a fixed q are ablations; the byte format has rb = 4 and q in the header."""
    r, c = W.shape
    ideal = block_ideal(finite_weights(W), b) * 6.0 / nodes[-1]   # block_ideal divides by 6: rescale to this grid's maximum
    Rrow = ideal.max(axis=1); Rhat = ceil_code(row_floor(Rrow))
    q, k = rel_codes(W, nodes, b, Rhat, ideal, policy, rb, q)
    sb = Rhat[:, None] * rel_table(q, rb)[k] / REL_DENOM
    if ret_S: return expand(sb, b)
    return quant_nodes(W, expand(sb, b), nodes), n + rb / b + 8 / c

def bsmf_range(W, nodes, b):
    """The range q that the encoder chooses for W (bsmf with policy "opt")."""
    ideal = block_ideal(finite_weights(W), b) * 6.0 / nodes[-1]; Rrow = ideal.max(axis=1)
    return rel_codes(W, nodes, b, ceil_code(row_floor(Rrow)), ideal)[0]

REF = {  # MX element formats (real FP grids), width
    "E2M1": (4, F.fp_nodes(2, 1, 1, False)), "E2M3": (6, F.fp_nodes(2, 3, 1, False)), "E3M2": (6, F.fp_nodes(3, 2, 3, False)),
    "E4M3": (8, F.fp_nodes(4, 3, 7, False, True)), "E5M2": (8, F.fp_nodes(5, 2, 15, True))}

# ---------------------------------------------------------------- widely supported references and the median-referenced variant
def ggml_q8_0(W, b=32):
    """llama.cpp Q8_0, and the quantization of Q8_1 (the activation format; Q8_1 stores one more FP16 per block, for the sum, so 9 bit/element at b = 32):
    block 32, d = amax/127 stored as FP16, int8 = round-to-nearest(x/d). Returns the dequantized W and the bit/element of Q8_0."""
    r, c = W.shape; Wb = W.reshape(r, c // b, b); am = np.abs(Wb).max(axis=2)
    d = (am / 127).astype(np.float16).astype(np.float64); dd = np.where(d > 0, d, 1.0)[..., None]
    q = np.clip(np.rint(Wb / dd), -127, 127)
    return (q * dd).reshape(r, c), 8 + 16 / b

def ggml_q4_0(W, b=32):
    """llama.cpp Q4_0: block 32, d = (signed value of largest magnitude) / -8 as FP16, q = clip(round(x/d) + 8, 0, 15)."""
    r, c = W.shape; Wb = W.reshape(r, c // b, b); i = np.abs(Wb).argmax(axis=2)
    mx = np.take_along_axis(Wb, i[..., None], 2)[..., 0]
    d = (mx / -8).astype(np.float16).astype(np.float64); dd = np.where(d != 0, d, 1.0)[..., None]
    q = np.clip(np.floor(Wb / dd + 8.5), 0, 15)
    return ((q - 8) * dd).reshape(r, c), 4 + 16 / b

def bsmf_median(W, nodes, b, n, policy="ceil", rb=REL_BITS, q=None):
    """Row scale = median of the block scales (ceil-coded); signed relative code k in [-2^(rb-1), 2^(rb-1)-1]: s = R * 2^(-k g), g = q / (4 (2^rb - 1)) octaves per code,
    the range q chosen per tensor as in rel_codes."""
    r, c = W.shape; half = 2 ** (rb - 1)
    ideal = block_ideal(finite_weights(W), b) * 6.0 / nodes[-1]
    Rrow = np.median(ideal, axis=1); Rhat = ceil_code(row_floor(Rrow))
    rel = np.where(ideal > 0, ideal, 1e-30) / Rhat[:, None]
    def scales(qq):
        g = qq / (4 * (2 ** rb - 1)); kk = -np.log2(rel) / g
        k = np.clip(np.rint(kk) if policy == "nearest" else np.floor(kk + 1e-9), -half, half - 1)
        return Rhat[:, None] * np.round(REL_DENOM * 2.0 ** (-k * g)) / REL_DENOM
    cands = [scales(qq) for qq in (REL_QS if q is None else (q,))]
    sb = min(cands, key=lambda sb_: np.sum((W - quant_nodes(W, expand(sb_, b), nodes)) ** 2))
    return quant_nodes(W, expand(sb, b), nodes), n + rb / b + 8 / c


def fit_table(W, S, init, iters=12):
    """Lloyd iteration on the interior nodes of the element table, weights S^2 (error in weight units); top node stays 1."""
    y = np.abs(W) / np.where(S > 0, S, 1.0); w = S ** 2; nodes = init.copy()
    for _ in range(iters):
        mid = (nodes[1:] + nodes[:-1]) / 2; idx = np.searchsorted(mid, y, side="left"); new = nodes.copy()
        for k in range(1, len(nodes) - 1):
            m = idx == k
            if m.any(): new[k] = (w * y * m).sum() / (w * m).sum()
        nodes = np.sort(new)
    return nodes
