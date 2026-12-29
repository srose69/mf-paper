# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Weight tables of the paper: BSMF, MX and NVFP4 on the projection matrices of one decoder layer.
Usage: python3 make_results.py TAG MODEL [--layer N] [--rows R] [--tensors NAME ...]
  -> ../tables/{tensors,main,cover,ablate,fit,bytes,numbers}_<TAG>.tex and console output
Run the generators (this script, make_figs.py, ...), then main_ggml.py (it adds rows to main_<TAG>.tex), then fmt_tables.py last (styling and row order)."""
import os, sys, numpy as np, warnings
warnings.filterwarnings("ignore")
from safetensors import safe_open
from bsmf import REF, mx_ref, bsmf, bsmf_median, fit_table
from bsmf_bytes import element_table, encode
from schemes import nv, sqnr

LAYER = 11                                                         # the decoder layer of the paper
TABLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")

def _index(path):
    """name -> file for a .safetensors file or a directory (model.safetensors or model.safetensors.index.json shards)."""
    import json, glob
    if os.path.isdir(path):
        idx = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(idx): return {k: os.path.join(path, v) for k, v in json.load(open(idx))["weight_map"].items()}
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    else: files = [path]
    out = {}
    for f in files:
        with safe_open(f, "pt") as h:
            for k in h.keys(): out[k] = f
    return out

def select(path, layer=None, min_rows=64):
    """Names of the 2-D projection weights ('proj' in the name) of one decoder layer (default: LAYER), without the multi-token-prediction layers."""
    idx = _index(path); layer = LAYER if layer is None else layer
    names = []
    for k in sorted(idx):
        if f".layers.{layer}." in k and not k.startswith("mtp.") and k.endswith(".weight") and "proj" in k:
            with safe_open(idx[k], "pt") as f: shape = f.get_slice(k).get_shape()
            if len(shape) == 2 and shape[0] >= min_rows: names.append(k)
    return idx, names

def load(path, names, rows=None, idx=None):
    idx = idx or _index(path); out = []
    for n in names:
        with safe_open(idx[n], "pt") as f:
            sl = f.get_slice(n); shape = sl.get_shape(); r = shape[0] if rows is None else min(rows, shape[0])
            W = sl[:r].float().numpy().astype(np.float64)
        c = W.shape[1] // 32 * 32; out.append(W[:, :c])               # columns are cut to a multiple of 32 (the largest block size)
    return out

def short(n):
    p = n.split("."); return f"L{p[p.index('layers') + 1]} {p[-2].replace('_proj', '').replace('in_', '').replace('out', 'o')}" if "layers" in p else n[-18:]

def metrics(W, What, w=4):
    """Coverage thresholds of relative error: 2^-w, 2^(1-w), 2^(2-w) for elements of width w."""
    E = W - What; nz = W != 0; rel = np.abs(E[nz]) / np.abs(W[nz])
    return dict(sqnr=sqnr(W, E), mse=float(np.mean(E ** 2)), c1=np.mean(rel <= 2.0 ** -w), c2=np.mean(rel <= 2.0 ** (1 - w)), c3=np.mean(rel <= 2.0 ** (2 - w)), z=np.mean(What[nz] == 0))

def sci(x):
    m, e = f"{x:.1e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"

def tex(rows, header, align):
    s = "\\begin{tabular}{" + align + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n"
    for r in rows: s += (r if r.startswith("\\midrule") else r + " \\\\") + "\n"
    return s + "\\bottomrule\n\\end{tabular}\n"

def main(tag, path, names, rows=None):
    Ws = load(path, names, rows); cols = [short(n) for n in names]
    def kurt(W): z = (W - W.mean()) / W.std(); return np.mean(z ** 4) - 3
    desc = "; ".join(f"layer {n.split('.')[n.split('.').index('layers') + 1]} \\texttt{{{n.split('.')[-2].replace('_', chr(92) + '_')}}} (${W.shape[0]}\\times{W.shape[1]}$, excess kurtosis ${kurt(W):.1f}$)" for n, W in zip(names, Ws)) + ". "
    open(os.path.join(TABLES, f"tensors_{tag}.tex"), "w").write(desc)
    K4, K6, K8 = (element_table(n).astype(float) for n in (4, 6, 8))
    from par import pmap
    def run(fn): return pmap(fn, Ws)
    schemes = [  # (group, label, fn -> (What, bits))
        (4, "MXFP4 (block 32, E8M0)", lambda W: mx_ref(W, REF['E2M1'][1], 4)),
        (4, "NVFP4 (block 16, E4M3 + FP32)", nv),
        (4, "BSMF4, block 16", lambda W: bsmf(W, K4, 16, 4)),
        (4, "BSMF4, block 8", lambda W: bsmf(W, K4, 8, 4)),
        (6, "MXFP6 E2M3 (block 32, E8M0)", lambda W: mx_ref(W, REF['E2M3'][1], 6)),
        (6, "BSMF6, block 16", lambda W: bsmf(W, K6, 16, 6)),
        (6, "BSMF6, block 8", lambda W: bsmf(W, K6, 8, 6)),
        (8, "MXFP8 E4M3 (block 32, E8M0)", lambda W: mx_ref(W, REF['E4M3'][1], 8)),
        (8, "MXFP8 E4M3, scale rounded up (block 32)", lambda W: mx_ref(W, REF['E4M3'][1], 8, rule="ceil")),
        (8, "BSMF8, block 32", lambda W: bsmf(W, K8, 32, 8)),
        (8, "BSMF8, block 16", lambda W: bsmf(W, K8, 16, 8))]
    res = {}
    for g, lab, fn in schemes:
        out = run(fn); res[lab] = (out[0][1], [metrics(W, o[0], g) for W, o in zip(Ws, out)])
    # ---- main table
    rows = []
    for gi, gw in enumerate((4, 6, 8)):
        labs = [lab for g, lab, fn in schemes if g == gw]
        cells = [[m["sqnr"] for m in res[lab][1]] + [np.mean([m["sqnr"] for m in res[lab][1]])] for lab in labs]
        mses = [np.mean([m["mse"] for m in res[lab][1]]) for lab in labs]
        colf = [[f"{c[k]:.2f}" for c in cells] for k in range(len(cells[0]))]
        if gi: rows.append("\\midrule")
        for i, lab in enumerate(labs):
            rows.append(f"{lab} & {res[lab][0]:.3f} & " + " & ".join(c[i] for c in colf) + f" & {sci(mses[i])}")
    open(os.path.join(TABLES, f"main_{tag}.tex"), "w").write(tex(rows, "Scheme & bits/el & " + " & ".join(cols) + " & mean SQNR & mean MSE", "lr" + "r" * (len(cols) + 2)))
    # ---- coverage of the element grid: share of weights quantized with relative error below 2^-w, 2^(1-w), 2^(2-w), and flushed to zero
    rows = []
    for gw in (4, 6, 8):
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{gw}-bit elements, thresholds $t_1=2^{{-{gw}}}$, $t_2=2^{{{1 - gw}}}$, $t_3=2^{{{2 - gw}}}$}}}}")
        labs = [lab for g, lab, fn in schemes if g == gw]; f = lambda lab, k: 100 * np.mean([m[k] for m in res[lab][1]])
        for lab in labs: rows.append(f"{lab} & {res[lab][0]:.3f} & {np.mean([m['sqnr'] for m in res[lab][1]]):.2f} & {f(lab, 'c1'):.1f} & {f(lab, 'c2'):.1f} & {f(lab, 'c3'):.1f} & {f(lab, 'z'):.1f}")
        if gw != 8: rows.append("\\midrule")
    open(os.path.join(TABLES, f"cover_{tag}.tex"), "w").write(tex(rows, "Scheme & bits/el & SQNR (dB) & $\\le t_1$ (\\%) & $\\le t_2$ (\\%) & $\\le t_3$ (\\%) & flushed to 0 (\\%)", "lrrrrrr"))
    # ---- ablations around BSMF4 block 8 (default: best code per block, max reference, range chosen per tensor, 4-bit code, fixed table) and BSMF8 block 16
    base4 = lambda **kw: (lambda W: bsmf(W, K4, 8, 4, **kw))
    abl = [("BSMF4, block 8 (default: best code per block)", base4()),
           ("relative code nearest in the log domain", base4(policy="nearest")),
           ("relative code rounded up (never clips)", base4(policy="ceil")),
           ("fixed code range $2^3$ ($q=12$)", base4(q=12)),
           ("fixed code range $2^{2.25}$ ($q=9$)", base4(q=9)),
           ("3-bit relative code", base4(rb=3)),
           ("5-bit relative code", base4(rb=5)),
           ("6-bit relative code", base4(rb=6)),
           ("row reference = median of block scales", lambda W: bsmf_median(W, K4, 8, 4, policy="nearest")),
           ("block 16", lambda W: bsmf(W, K4, 16, 4)),
           ("block 32", lambda W: bsmf(W, K4, 32, 4)),
           ("BSMF8, block 16 (default: best code per block)", lambda W: bsmf(W, K8, 16, 8)),
           ("  relative code rounded up", lambda W: bsmf(W, K8, 16, 8, policy="ceil")),
           ("  relative code nearest in the log domain", lambda W: bsmf(W, K8, 16, 8, policy="nearest")),
           ("  row reference = median", lambda W: bsmf_median(W, K8, 16, 8))]
    rows = []; base = None; dl = []
    for lab, fn in abl:
        out = run(fn); bits = out[0][1]; sq = [sqnr(W, W - o[0]) for W, o in zip(Ws, out)]; m = np.mean(sq)
        if lab.startswith("BSMF"): base = m
        rows.append(f"{lab} & {bits:.3f} & {m:.2f} & {m - base:+.2f}"); dl.append(m - base)
    open(os.path.join(TABLES, f"ablate_{tag}.tex"), "w").write(tex(rows, "Variant & bits/el & mean SQNR & $\\Delta$", "lrrr"))
    abl_names = ["", "NearestFour", "CeilFour", "RangeThree", "", "ThreeBit", "FiveBit", "SixBit", "MedianFour", "BlockSixteen", "BlockThirtytwo", "", "CeilEight", "NearestEight", "MedianEight"]
    abl_macros = "".join(f"\\newcommand{{\\abl{n}}}{{{abs(v):.1f}}}\n" for n, v in zip(abl_names, dl) if n)      # magnitudes: the text says whether a variant gains or loses
    for n, v in zip(abl_names, dl):
        if n and (v > 0) != (n in ("FiveBit", "SixBit")): print(f"warning: ablation {n} changes the SQNR by {v:+.2f} dB; check the wording of the text")
    # ---- element table fitted to the tensor (encoder option), 4 bit, block 8
    rows = []
    for lab, fit in (("fixed table (default)", False), ("table fitted to the tensor, 7 numbers in the header", True)):
        sq = []
        for W in Ws:
            nd = K4 / K4[-1]; S = bsmf(W, nd, 8, 4, ret_S=True)
            if fit: nd = fit_table(W, S, nd)
            mid = (nd[1:] + nd[:-1]) / 2; y = np.abs(W) / np.where(S > 0, S, 1.0)
            sq.append(sqnr(W, W - np.sign(W) * nd[np.searchsorted(mid, y, side="left")] * S))
        rows.append(f"{lab} & " + " & ".join(f"{v:.2f}" for v in sq) + f" & {np.mean(sq):.2f}")
        if not fit: fixed_mean = np.mean(sq)
    open(os.path.join(TABLES, f"fit_{tag}.tex"), "w").write(tex(rows, "BSMF4, block 8 & " + " & ".join(cols) + " & mean", "l" + "r" * (len(cols) + 1)))
    fit_macro = f"\\newcommand{{\\fitGain}}{{{np.mean(sq) - fixed_mean:.2f}}}\n"
    # ---- stored bytes of the real tensors (exact, from the encoder)
    rows = []
    for n, b in ((4, 8), (4, 16), (6, 16), (8, 16), (8, 32)):
        tot = [len(encode(W, b, n)) for W in Ws]; el = sum(W.size for W in Ws)
        meta = sum(t - ((W.shape[1] * n + 7) // 8) * W.shape[0] for t, W in zip(tot, Ws))      # everything but the packed element codes: scales, headers, padding
        rows.append(f"BSMF{n}, block {b} & {sum(tot)} & {8 * sum(tot) / el:.4f} & {8 * meta / el:.4f} & {16 * el / (8 * sum(tot)):.2f}")
    rows.append(f"MXFP4 (OCP) & {sum(W.size // 2 + W.size // 32 for W in Ws)} & {4 + 8 / 32:.4f} & {8 / 32:.4f} & {16 / (4 + 8 / 32):.2f}")
    rows.append(f"NVFP4 & {sum(W.size // 2 + W.size // 16 + 4 for W in Ws)} & {4 + 8 / 16 + 32 / sum(W.size for W in Ws) * len(Ws):.4f} & {8 / 16 + 32 / sum(W.size for W in Ws) * len(Ws):.4f} & {16 / (4 + 8 / 16 + 32 / sum(W.size for W in Ws) * len(Ws)):.2f}")
    open(os.path.join(TABLES, f"bytes_{tag}.tex"), "w").write(tex(rows, "Scheme & stored bytes & bits/el & of which scales & smaller than BF16 by", "lrrrr"))
    mean = lambda lab: np.mean([m["sqnr"] for m in res[lab][1]])
    mk = {"MXFPfour": "MXFP4 (block 32, E8M0)", "NVFPfour": "NVFP4 (block 16, E4M3 + FP32)", "BSMFfourSixteen": "BSMF4, block 16", "BSMFfourEight": "BSMF4, block 8",
          "MXFPsix": "MXFP6 E2M3 (block 32, E8M0)", "BSMFsixSixteen": "BSMF6, block 16", "BSMFsixEight": "BSMF6, block 8",
          "MXFPeight": "MXFP8 E4M3 (block 32, E8M0)", "BSMFeightThirtytwo": "BSMF8, block 32", "BSMFeightSixteen": "BSMF8, block 16"}
    macros = "".join(f"\\newcommand{{\\v{k}}}{{{mean(v):.1f}}}\n" for k, v in mk.items())            # mean SQNR; mk_text.py derives the differences and ratios of the text from them
    macros += "".join(f"\\newcommand{{\\b{k}}}{{{res[v][0]:.2f}}}\n" for k, v in mk.items() if k not in ("MXFPsix", "BSMFsixEight", "MXFPeight"))
    macros += f"\\newcommand{{\\dFourNV}}{{{mean(mk['BSMFfourEight']) - mean(mk['NVFPfour']):.1f}}}\n\\newcommand{{\\dFourMX}}{{{mean(mk['BSMFfourSixteen']) - mean(mk['MXFPfour']):.1f}}}\n"
    macros += f"\\newcommand{{\\dFourMXeight}}{{{mean(mk['BSMFfourEight']) - mean(mk['MXFPfour']):.1f}}}\n"
    macros += f"\\newcommand{{\\dFourNVsixteen}}{{{mean(mk['BSMFfourSixteen']) - mean(mk['NVFPfour']):.1f}}}\n"
    macros += f"\\newcommand{{\\dSix}}{{{mean(mk['BSMFsixSixteen']) - mean(mk['MXFPsix']):.1f}}}\n\\newcommand{{\\dEight}}{{{mean(mk['BSMFeightSixteen']) - mean(mk['MXFPeight']):.1f}}}\n"
    macros += f"\\newcommand{{\\ntensors}}{{{len(Ws)}}}\n\\newcommand{{\\nelements}}{{{sum(W.size for W in Ws) / 1e6:.1f}}}\n"
    cov = lambda lab: 100 * np.mean([m["c1"] for m in res[lab][1]])
    macros += f"\\newcommand{{\\covEightBS}}{{{cov('BSMF8, block 32'):.0f}}}\n\\newcommand{{\\covEightMX}}{{{cov('MXFP8 E4M3 (block 32, E8M0)'):.0f}}}\n"
    macros += f"\\newcommand{{\\vMXFPeightCeil}}{{{mean('MXFP8 E4M3, scale rounded up (block 32)'):.1f}}}\n" + abl_macros + fit_macro
    open(os.path.join(TABLES, f"numbers_{tag}.tex"), "w").write(macros)
    print("tensors:", cols)
    for g, lab, fn in schemes: print(f"{lab:36s}{res[lab][0]:7.3f}" + "".join(f"{m['sqnr']:8.2f}" for m in res[lab][1]))

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Tables of the paper from a model: python3 make_results.py TAG model.safetensors [--layer N] [--rows R] [--tensors NAME ...]")
    ap.add_argument("tag"); ap.add_argument("model", help="model.safetensors, a shard, or a directory with a model (sharded or not)")
    ap.add_argument("--layer", type=int, default=LAYER, help=f"decoder layer (default: {LAYER})")
    ap.add_argument("--rows", type=int, default=1024, help="use at most this many rows of every tensor (0: all)")
    ap.add_argument("--tensors", nargs="*", help="explicit tensor names instead of the projections of one layer")
    a = ap.parse_args()
    names = a.tensors or select(a.model, a.layer)[1]
    if not names: sys.exit("no projection weights found; pass --tensors")
    print("tensors:", *names, sep="\n  ")
    main(a.tag, a.model, names, a.rows or None)
