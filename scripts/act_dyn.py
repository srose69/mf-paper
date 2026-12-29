# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Quantization of activations X (tokens x K) in a dynamic MF format: every block (or token) is scaled at run time by its own maximum (MF-A: the scale is a byte m 2^x), and the elements are MF-U or MF-Q.
References: BF16, FP12 (E5M6), FP11 (E5M5) and FP8 E4M3 with one static scale, llama.cpp Q8_1 and Q8_K. Metric: SQNR of X, for 256 tokens of K = 3584 values drawn as in wa_eval.py (iid, outlier channels).
Usage: python3 act_dyn.py  (no model needed) -> ../data/act_dyn.json, ../tables/act_qwen.tex (the tag in the name is the one the paper inputs); then python3 fmt_tables.py.
The helpers bf16, static_quant and dyn_a are shared with wa_eval.py and swiglu_one.py."""
import os, json, warnings, numpy as np
warnings.filterwarnings("ignore")
import formats as F
from schemes import acts
from bsmf import ggml_q8_0
from ggml_quants import q8_k, sqnr
from qtools import Emp, fit_steps, step_nodes
from unit_table_nodes import FORMATS
HERE = os.path.dirname(os.path.abspath(__file__)); K = 3584
NODES = {n: nd for n, w, nd in FORMATS}

def bf16(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64); r = ((u >> 16) & 1) + 0x7FFF
    return (((u + r) >> 16) << 16).astype(np.uint32).view(np.float32).astype(np.float64)
def static_quant(nodes, k):
    """Round to the nearest node of `nodes` * 2^k (ties toward zero, saturating)."""
    nd = nodes * 2.0 ** k; mid = (nd[1:] + nd[:-1]) / 2
    return lambda X: np.sign(X) * nd[np.searchsorted(mid, np.abs(X), side="left")]
def static(nodes, Xc):
    """Static quantizer with the power-of-two scale chosen on the calibration sample Xc."""
    return static_quant(nodes, Emp(Xc).best_pow2(nodes)[1])
def dyn(nodes, b):
    """Scale per block of b values (b = 0: per token) from the block maximum (float scale amax / top); elements round to the nearest node."""
    nd = nodes / nodes[-1]; mid = (nd[1:] + nd[:-1]) / 2
    def f(X):
        r, c = X.shape; bb = c if b == 0 else b; A = np.abs(X).reshape(r, c // bb, bb); am = A.max(axis=2, keepdims=True); s = np.where(am > 0, am, 1.0)
        return (np.sign(X).reshape(A.shape) * nd[np.searchsorted(mid, A / s, side="left")] * s).reshape(r, c)
    return f
def up_e4m3(am):
    """Smallest value m 2^x with an integer mantissa m in 8..15 that is not below am (E4M3 without sign, rounded up: nothing clips)."""
    r = np.clip(am, 1e-30, None); e = np.floor(np.log2(r)); m = r / 2.0 ** e; cand = 1 + np.arange(9) / 8; k = np.searchsorted(cand, m * (1 - 1e-12)); return cand[np.clip(k, 0, 8)] * 2.0 ** e

def dyn_a(nodes, b):
    """MF-A: a scale per block of b values (b = 0: per token) in the form m 2^x with a 4-bit integer mantissa (8 bits per scale), elements rounded to the nearest node."""
    nd = nodes / nodes[-1]; mid = (nd[1:] + nd[:-1]) / 2
    def f(X):
        r, c = X.shape; bb = c if b == 0 else b; A = np.abs(X).reshape(r, c // bb, bb); am = A.max(axis=2, keepdims=True); s = up_e4m3(np.where(am > 0, am, 1.0))
        return (np.sign(X).reshape(A.shape) * nd[np.searchsorted(mid, A / s, side="left")] * s).reshape(r, c)
    return f

def fit_q(Xc, b, H, R):
    """Step table of MF-Q for values normalized by their block maximum (the scale is dynamic, so there is no scale to search)."""
    A = np.abs(Xc).reshape(Xc.shape[0], -1, b); am = A.max(axis=2, keepdims=True); e = Emp((A / np.where(am > 0, am, 1.0)).ravel())
    D, _ = fit_steps(lambda nl: [e.sqnr(n / n[-1]) for n in nl], H, R); return step_nodes(D, R)

# the rows of the table: (key in act_dyn.json, name in the table, bits per value including the scale), in groups of ascending format width
GROUPS = [[("BF16", "BF16", 16), ("MF16-A tok", "MF16-A, one scale per token", 16), ("MF16-A b32", "MF16-A, block 32", 16.25)],
          [("E4M3", "FP8 E4M3, static scale", 8), ("MF8-A b32", "MF8-A, block 32", 8.25), ("MF8-A b16", "MF8-A, block 16", 8.5), ("Q8_1", "Q8_1, block 32, FP16 scale", 9), ("MF8-A b8", "MF8-A, block 8", 9),
           ("Q8_K", "Q8_K, block 256, float scale", 9.125), ("MF8-Q b8", "MF8-Q, block 8, FP16 scale", 10), ("FP11", "FP11 E5M5, static scale", 11), ("FP12", "FP12 E5M6, static scale", 12)]]

def formats(Xc):
    """Quantizer of every row of the table; the static formats take their scale from the calibration sample Xc."""
    u8, u16 = NODES["MF8-U"], NODES["MF16-U"]
    return {"BF16": bf16, "MF16-A tok": dyn_a(u16, 0), "MF16-A b32": dyn_a(u16, 32), "E4M3": static(NODES["FP8 E4M3"], Xc), "MF8-A b32": dyn_a(u8, 32), "MF8-A b16": dyn_a(u8, 16), "MF8-A b8": dyn_a(u8, 8),
            "Q8_1": lambda X: ggml_q8_0(X)[0], "Q8_K": q8_k, "MF8-Q b8": dyn(fit_q(Xc, 8, 16, 8), 8), "FP11": static(F.fp_nodes(5, 5, 15, True), Xc), "FP12": static(F.fp_nodes(5, 6, 15, True), Xc)}

if __name__ == "__main__":
    rng = np.random.default_rng(7); res = {}
    for kind in ("iid", "outlier"):
        Xc = acts(K, kind, rng, 256); X = acts(K, kind, rng, 256); res[kind] = {k: float(sqnr(X, f(X))) for k, f in formats(Xc).items()}
    json.dump(res, open(os.path.join(HERE, "..", "data", "act_dyn.json"), "w"), indent=1)
    lab = lambda n: n.replace("Q8_1", "\\texttt{Q8\\_1}").replace("Q8_K", "\\texttt{Q8\\_K}")
    t = "\\begin{tabular}{lrrr}\n\\toprule\nActivation format & bits & iid & outlier channels \\\\\n\\midrule\n"
    for gi, g in enumerate(GROUPS):
        if gi: t += "\\midrule\n"
        t += "".join(f"{lab(name)} & {b:.3f} & {res['iid'][k]:.1f} & {res['outlier'][k]:.1f} \\\\\n" for k, name, b in g)
    t += "\\bottomrule\n\\end{tabular}\n"
    open(os.path.join(HERE, "..", "tables", "act_qwen.tex"), "w").write(t)
    for k in res["iid"]: print(f"{k:12s}{res['iid'][k]:9.2f}{res['outlier'][k]:9.2f}")
