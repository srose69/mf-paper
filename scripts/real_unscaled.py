# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Formats without block scales on the weights of a model: every tensor with one power-of-two scale, round to the nearest node.
MF-Q: the step table is fitted to each tensor (H bytes in the tensor header). Optimum: Lloyd-Max nodes of the tensor with the same number of levels.
The step-table search runs on the GPU (gpuq.py).
Usage (any CUDA device, e.g. CUDA_VISIBLE_DEVICES=0): python3 real_unscaled.py TAG MODEL [--layer N] [--rows R]  -> ../data/real_unscaled_<TAG>.json, ../tables/real_<TAG>.tex
The data file is also read by figs_unscaled.py (Figure 4) and mk_text.py."""
import os, json, argparse, warnings, numpy as np
warnings.filterwarnings("ignore")
from make_results import select, load, short, LAYER
import gpuq
from qtools import Emp, fit_steps, step_nodes
from unit_table_nodes import FORMATS
from bsmf_bytes import LAYOUT

SEL = [(n, w) for n, w, _ in FORMATS if w < 16]                   # the formats evaluated (the MF-Q rows are fitted per tensor)

def one(W):
    e = Emp(W); ge = gpuq.GEmp(sorted_abs=e.a); nodes = {n: nd for n, w, nd in FORMATS}; out = {"sqnr": {}, "D": {}, "optimum": {}}
    for n, _ in SEL: out["sqnr"][n] = e.best_pow2(nodes[n])[0]
    for w in (4, 6, 8):
        H, R = LAYOUT[w]; D, s = fit_steps(ge.best_pow2_many, H, R)
        out["sqnr"][f"MF{w}-Q"] = s; out["D"][f"MF{w}"] = D
        starts = [nodes[n] * 2.0 ** e.best_pow2(nodes[n])[1] for n, ww in SEL if ww == w]
        starts += [step_nodes(D, R) * 2.0 ** e.best_pow2(step_nodes(D, R))[1]]
        out["optimum"][str(w)] = e.optimum(1 << (w - 1), starts)[0]
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("model"); ap.add_argument("--layer", type=int, default=LAYER, help=f"decoder layer (default: {LAYER})"); ap.add_argument("--rows", type=int, default=1024)
    a = ap.parse_args(); idx, names = select(a.model, a.layer); Ws = load(a.model, names, a.rows or None, idx)
    per = [one(W) for W in Ws]; H = os.path.dirname(os.path.abspath(__file__))
    mean = {k: float(np.mean([p["sqnr"][k] for p in per])) for k in per[0]["sqnr"]}; opt = {k: float(np.mean([p["optimum"][k] for p in per])) for k in per[0]["optimum"]}
    json.dump({"tensors": [short(n) for n in names], "mean": mean, "optimum": opt, "D": {short(n): p["D"] for n, p in zip(names, per)}, "per_tensor": [p["sqnr"] for p in per]},
              open(os.path.join(H, "..", "data", f"real_unscaled_{a.tag}.json"), "w"), indent=1)
    order = [(m, w) for n, w in SEL for m in ([n, n[:-1] + "Q"] if n.startswith("MF") else [n])]
    s = "\\begin{tabular}{lrrr}\n\\toprule\nFormat & bits & SQNR (dB) & below the optimum (dB) \\\\\n\\midrule\n"
    for gi, w in enumerate((4, 6, 8)):
        if gi: s += "\\midrule\n"
        names_w = [n for n, ww in order if ww == w]
        for n in names_w:
            v = mean[n]; s += f"{n}{'$^{*}$' if n.endswith('-Q') else ''} & {w} & {v:.2f} & {opt[str(w)] - v:.2f} \\\\\n"
        s += f"optimal nodes for the tensor & {w} & {opt[str(w)]:.2f} & 0 \\\\\n"
    open(os.path.join(H, "..", "tables", f"real_{a.tag}.tex"), "w").write(s + "\\bottomrule\n\\end{tabular}\n")
    for n, v in mean.items(): print(f"{n:14s} {v:6.2f}")
    print("optimum", opt)
