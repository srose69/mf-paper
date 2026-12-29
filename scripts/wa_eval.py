# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Quality of the layer output Y = X W^T for weights and activations in low precision: W4A16, W4A8, W8A8.
Weights: block-scaled (BSMF; MXFP, NVFP4 and the llama.cpp formats Q4_K and Q8_0 as references). Activations are produced at run time, so they have no block scales: an MF or FP format with one static
power-of-two scale per tensor (calibrated on a separate sample; MF8-Q also fits its step table there), or a dynamic scale per block of 32 values (MF8-A, MF16-A, Q8_1). The accumulator is exact; the output is rounded once
to MF16-Q (step table and static scale calibrated on a separate sample), to MF16-A (a scale byte per block of 32 outputs) or to BF16.
Activations: 256 tokens of two distributions (iid Gaussian; heavy-tailed channel gains with outlier channels, schemes.acts); the calibration sample is a second draw of the same generator (the channel gains are drawn anew).
The step-table fits and the BSMF quantizer run on the GPU (gpuq.py).
Usage: CUDA_VISIBLE_DEVICES=0 python3 wa_eval.py <tag> <model.safetensors> [--layer N] [--rows R]  -> ../tables/wa_<tag>.tex, ../figs/fig_wa.pdf, ../data/wa_<tag>.json (any CUDA device)
       python3 wa_eval.py --redraw <tag>   (table and figure from ../data/wa_<tag>.json); then python3 fmt_tables.py"""
import os, sys, json, argparse, numpy as np, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bsmf import mx_ref, REF, ggml_q8_0
from bsmf_bytes import element_table, SCALE
from schemes import nv, acts
from make_results import select, load
from unit_table_nodes import FORMATS, H_EXP
import gpuq
import act_dyn as AD
from act_dyn import bf16, static_quant
from ggml_quants import q4_k, sqnr
from qtools import Emp, fit_steps, step_nodes

HERE = os.path.dirname(os.path.abspath(__file__))
K4, K8 = (element_table(n).astype(float) for n in (4, 8))

def calib_params(nodes_fn, Xc):
    e = Emp(Xc); nodes = nodes_fn(e); return nodes, e.best_pow2(nodes)[1]

def calibrated(nodes_fn, Xc):
    """Static activation quantizer: the power-of-two scale (and, for Q, the step table) chosen on the calibration sample Xc."""
    e = Emp(Xc); nodes = nodes_fn(e); return static_quant(nodes, e.best_pow2(nodes)[1])

NODES = {n: nd for n, w, nd in FORMATS}
def q16(e):
    """MF16-Q: step table fitted on the calibration data (GPU search)."""
    D, _ = fit_steps(gpuq.GEmp(sorted_abs=e.a).best_pow2_many, 32, 1024, dmax=8192, passes=8, starts=(4, 32)); return step_nodes(D, 1024) * 2.0 ** -H_EXP[16]
def q8(e): return step_nodes(fit_steps(gpuq.GEmp(sorted_abs=e.a).best_pow2_many, 16, 8)[0], 8) * 2.0 ** -H_EXP[8]
STATIC = {"MF8-U": lambda e: NODES["MF8-U"], "MF8-Q": q8, "MF16-Q": q16, "E4M3": lambda e: NODES["FP8 E4M3"]}       # static formats: step table (and scale) from the calibration sample

def act_quantizer(a, Xc):
    """Quantizer of the activation format a: dynamic formats need no calibration, static ones take the power-of-two scale (and the MF8-Q and MF16-Q step tables) from the calibration tensor Xc."""
    if a == "MF8-A": return AD.dyn_a(NODES["MF8-U"], 32)
    if a == "MF16-A": return AD.dyn_a(NODES["MF16-U"], 32)
    if a == "Q8_1": return lambda X: ggml_q8_0(X)[0]
    if a == "BF16": return bf16
    return calibrated(STATIC[a], Xc)

def gbsmf(W, K, b): return gpuq.bsmf_opt(gpuq.T(W), K, b, SCALE.astype(float)).cpu().numpy()
WQ = {"MXFP4": lambda W: mx_ref(W, REF["E2M1"][1], 4)[0], "NVFP4": lambda W: nv(W)[0], "BSMF4 b16": lambda W: gbsmf(W, K4, 16), "BSMF4 b8": lambda W: gbsmf(W, K4, 8),
      "MXFP8": lambda W: mx_ref(W, REF["E4M3"][1], 8)[0], "BSMF8 b32": lambda W: gbsmf(W, K8, 32), "BSMF8 b16": lambda W: gbsmf(W, K8, 16),
      "Q4_K": q4_k, "Q8_0": lambda W: ggml_q8_0(W)[0]}
CONFIGS = [("W4A16", [("MXFP4", "BF16"), ("NVFP4", "BF16"), ("BSMF4 b16", "MF16-Q"), ("BSMF4 b8", "MF16-Q"), ("BSMF4 b8", "MF16-A")]),
           ("W4A8", [("Q4_K", "Q8_1"), ("MXFP4", "E4M3"), ("NVFP4", "E4M3"), ("BSMF4 b16", "MF8-U"), ("BSMF4 b16", "MF8-Q"), ("BSMF4 b8", "MF8-U"), ("BSMF4 b8", "MF8-Q"), ("BSMF4 b16", "MF8-A"), ("BSMF4 b8", "MF8-A")]),
           ("W8A8", [("Q8_0", "Q8_1"), ("MXFP8", "E4M3"), ("BSMF8 b32", "MF8-U"), ("BSMF8 b32", "MF8-Q"), ("BSMF8 b16", "MF8-U"), ("BSMF8 b16", "MF8-Q"), ("BSMF8 b32", "MF8-A"), ("BSMF8 b16", "MF8-A")])]
BITS = {"Q4_K": 4.5, "Q8_0": 8.5, "MXFP4": 4.25, "NVFP4": 4.5, "BSMF4 b16": 4.25, "BSMF4 b8": 4.5, "MXFP8": 8.25, "BSMF8 b32": 8.125, "BSMF8 b16": 8.25}      # bits per weight with the scales
ABITS = {"MF8-A": 8.25, "MF16-A": 16.25, "Q8_1": 9, "BF16": 16, "MF16-Q": 16, "E4M3": 8, "MF8-U": 8, "MF8-Q": 8}                                                  # bits per activation with the scale
def bits(b): return f"{b:.2f}" if round(b, 2) == b else f"{b:.3f}"

def run(Ws):
    rng = np.random.default_rng(3); res = {}; names = list(WQ)
    flat = [WQ[n](W) for n in names for W in Ws]; wq = {n: flat[i * len(Ws):(i + 1) * len(Ws)] for i, n in enumerate(names)}
    for kind in ("iid", "outlier"):
        Xc = [acts(W.shape[1], kind, rng, 256) for W in Ws]; Xs = [acts(W.shape[1], kind, rng, 256) for W in Ws]; Ys = [X @ W.T for X, W in zip(Xs, Ws)]
        aq = {a: [act_quantizer(a, Xc[i])(Xs[i]) for i in range(len(Ws))] for a in sorted({a for _, pairs in CONFIGS for _, a in pairs})}
        outq = {"MF16d": [AD.dyn_a(NODES["MF16-U"], 32)] * len(Ws), "BF16": [bf16] * len(Ws), "MF16": [static_quant(*calib_params(q16, Xc[i] @ Ws[i].T)) for i in range(len(Ws))]}
        for cfg, pairs in CONFIGS:
            for w, a in pairs:
                acc = [Xq @ Wq.T for Xq, Wq in zip(aq[a], wq[w])]
                res[(kind, cfg, w, a, "acc")] = float(np.mean([sqnr(Y, A) for Y, A in zip(Ys, acc)]))
                for o in ("MF16", "MF16d", "BF16"): res[(kind, cfg, w, a, o)] = float(np.mean([sqnr(Y, f(A)) for Y, A, f in zip(Ys, acc, outq[o])]))
    return res

def table(res, tag):
    s = ("\\begin{tabular}{llr rrrr rrrr}\n\\toprule\n & & & \\multicolumn{4}{c}{iid activations} & \\multicolumn{4}{c}{outlier channels} \\\\\n\\cmidrule(lr){4-7}\\cmidrule(lr){8-11}\n"
         "Setting & weights + activations & bits (W+A) & exact & MF16 & MF16 dyn. & BF16 & exact & MF16 & MF16 dyn. & BF16 \\\\\n\\midrule\n")
    for gi, (cfg, pairs) in enumerate(CONFIGS):
        if gi: s += "\\midrule\n"
        for i, (w, a) in enumerate(pairs):
            cells = [f"{res[(kind, cfg, w, a, o)]:.2f}" for kind in ("iid", "outlier") for o in ("acc", "MF16", "MF16d", "BF16")]
            s += f"{cfg if i == 0 else ''} & {w} + {a} & {bits(BITS[w])} + {ABITS[a]} & " + " & ".join(cells) + " \\\\\n"
    open(os.path.join(HERE, "..", "tables", f"wa_{tag}.tex"), "w").write(s + "\\bottomrule\n\\end{tabular}\n")

def figure(res):
    BLUE, GREEN, RED = "#2166ac", "#1b7837", "#b2182b"
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "axes.axisbelow": True})
    fig, ax = plt.subplots(3, 1, figsize=(6.9, 6.0), gridspec_kw={"height_ratios": [6, 4, 5]})
    cfgs = sorted(CONFIGS, key=lambda c: (int(c[0][1]), int(c[0].split('A')[1])))
    for a, (cfg, pairs) in zip(ax, cfgs):
        pairs = sorted(pairs, key=lambda p: (BITS[p[0]], res[('iid', cfg, p[0], p[1], 'acc')]))
        ys = np.arange(len(pairs)); vals = {k: [res[(k, cfg, w, aa, "acc")] for w, aa in pairs] for k in ("iid", "outlier")}
        for k, (m, off) in {"iid": ("o", -0.22), "outlier": ("s", 0.22)}.items():
            for y, (w, aa), v in zip(ys, pairs, vals[k]):
                c = BLUE if w.startswith("MX") else (GREEN if w == "NVFP4" else ("#d6730d" if w.startswith("Q") else RED)); a.plot(v, y + off, m, color=c, ms=5, mec="white", mew=0.5, zorder=3)
                o = vals["outlier" if k == "iid" else "iid"][list(ys).index(y)]; right = v >= o     # the label goes to the side away from the other marker
                a.text(v + (0.18 if right else -0.18), y + off, f"{v:.1f}", va="center", ha="left" if right else "right", fontsize=6.2, color=c)
        for y, (w, aa) in zip(ys, pairs): a.hlines(y, min(vals["iid"][y], vals["outlier"][y]), max(vals["iid"][y], vals["outlier"][y]), color="#bbbbbb", lw=0.8)
        a.set_yticks(ys); a.set_yticklabels([f"{w} + {aa}" for w, aa in pairs], fontsize=7); a.invert_yaxis(); a.grid(axis="y", visible=False); a.set_title(cfg, fontsize=8.5, loc="left")
        lo = min(min(v) for v in vals.values()); hi = max(max(v) for v in vals.values()); a.set_xlim(lo - 2.2, hi + 2.2); a.set_ylim(len(pairs) - 0.5, -0.5)
    ax[2].set_xlabel("SQNR of the layer output $Y=XW^{\\top}$ (dB), exact accumulator")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", color="#555555", ls="", ms=5, label="iid activations"), Line2D([], [], marker="s", color="#555555", ls="", ms=5, label="activations with outlier channels"),
                        Line2D([], [], marker="o", color=BLUE, ls="", ms=5, label="MX weights"), Line2D([], [], marker="o", color=GREEN, ls="", ms=5, label="NVFP4 weights"), Line2D([], [], marker="o", color=RED, ls="", ms=5, label="BSMF weights"), Line2D([], [], marker="o", color="#d6730d", ls="", ms=5, label="llama.cpp weights")],
               loc="lower center", ncol=3, fontsize=6.6)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(HERE, "..", "figs", "fig_wa.pdf")); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("model", nargs="?"); ap.add_argument("--layer", type=int, default=None); ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--redraw", action="store_true", help="table and figure from the saved results ../data/wa_<tag>.json"); a = ap.parse_args()
    if a.redraw:
        res = {tuple(k.split("|")): v for k, v in json.load(open(os.path.join(HERE, "..", "data", f"wa_{a.tag}.json"))).items()}; table(res, a.tag); figure(res); sys.exit()
    if a.model is None: ap.error("the model is required unless --redraw is given")
    idx, names = select(a.model, a.layer); Ws = load(a.model, names, a.rows or None, idx)
    res = run(Ws); table(res, a.tag); figure(res)
    json.dump({"|".join(k): v for k, v in res.items()}, open(os.path.join(HERE, "..", "data", f"wa_{a.tag}.json"), "w"), indent=1)
    for k, v in res.items():
        if k[4] == "acc": print(k[:4], f"{v:.2f}")
