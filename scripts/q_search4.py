# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Exhaustive search of profile-Q step tables (1, d1, d2, d3), 1 <= d1 <= d2 <= 8, d2 <= d3 <= 16 (408 tables), for MF4 inside BSMF4 (block 8)
on the q, o, down and up projections of one layer of a model, on the GPU. The SQNR of a table is the mean over these four tensors, each cut to its first R rows.
Usage (any CUDA device, e.g. CUDA_VISIBLE_DEVICES=0): python3 q_search4.py MODEL [--layer N] [--rows R]  -> ../tables/qsearch.tex and console output
The GPU summation order moves the SQNR by about 1e-2 dB between devices; the console output of the paper's run is ../data/q_search4_qwen.txt (python3 q_search4.py MODEL | tee ../data/q_search4_qwen.txt)."""
import os, argparse, warnings, numpy as np, torch
from decimal import Decimal, ROUND_HALF_UP
warnings.filterwarnings("ignore")
import gpuq
from bsmf_bytes import SCALE
from make_results import select, load, LAYER
from qtools import step_nodes
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--layer", type=int, default=LAYER, help=f"decoder layer (default: {LAYER})")
ap.add_argument("--rows", type=int, default=256, help="use at most this many rows of every tensor (default: 256; 0: all)")
a = ap.parse_args()
idx, names = select(a.model, a.layer); names = [n for n in names if any(k in n for k in ("q_proj", "o_proj", "down_proj", "up_proj"))][:4]
Ws = [gpuq.T(W) for W in load(a.model, names, a.rows or None, idx)]; sc = SCALE.astype(float)
def score(D):
    nd = step_nodes(D, 2); return float(np.mean([10 * torch.log10((W ** 2).sum() / ((W - gpuq.bsmf_opt(W, nd, 8, sc)) ** 2).sum()).item() for W in Ws]))
cands = [(1, d1, d2, d3) for d1 in range(1, 9) for d2 in range(d1, 9) for d3 in range(d2, 17)]
res = sorted(((score(list(D)), D) for D in cands), reverse=True); default = score([1, 1, 1, 2])
r2 = lambda v: Decimal(f"{v:.3f}").quantize(Decimal("0.01"), ROUND_HALF_UP)         # two digits of the printed three, so that the macros add up and a device-dependent last digit cannot flip them
print("tensors:", *names, sep="\n  "); print(f"default (1,1,1,2): {default:.3f} dB")
for s, D in res[:5]: print(f"  D={D} nodes {[int(v) for v in step_nodes(list(D), 2)]}  mean SQNR {s:.3f} dB")
rank = [D for _, D in res].index((1, 1, 1, 2)) + 1; print(f"default ranks {rank} of {len(res)}")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables", "qsearch.tex"), "w").write(
    f"\\newcommand{{\\qsDefault}}{{{r2(default)}}}\n\\newcommand{{\\qsBest}}{{{r2(res[0][0])}}}\n\\newcommand{{\\qsBestTable}}{{({','.join(map(str, res[0][1]))})}}\n\\newcommand{{\\qsGain}}{{{r2(res[0][0]) - r2(default)}}}\n"
    f"\\newcommand{{\\qsRank}}{{{rank}}}\n\\newcommand{{\\qsCount}}{{{len(res)}}}\n")
