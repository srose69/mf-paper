# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Range of the 4-bit relative code of BSMF: T[k] = round(256 * 2^(-q k / 60)) over q / 4 octaves, for every q the encoder tries (bsmf.REL_QS), on the projection matrices
of every decoder layer of a model (each cut to its first R rows) and on iid samples of the four densities of the paper; BSMF4 with blocks of 8 and the best code per block,
on the GPU. Compared: the range chosen per tensor (the encoder), a fixed range of 3 octaves (q = 12), and the best fixed range (the largest mean gain over q = 12 that costs
no matrix more than 0.1 dB).
Usage (any CUDA device, e.g. CUDA_VISIBLE_DEVICES=0): python3 range_search.py MODEL [--rows R]  -> ../tables/rangevals.tex and console output
(the console output of the paper's run is ../data/range_search_qwen.txt: python3 range_search.py MODEL | tee ../data/range_search_qwen.txt)."""
import os, argparse, warnings, numpy as np, torch
warnings.filterwarnings("ignore")
import gpuq
import distributions as D
from bsmf import rel_table, REL_QS
from bsmf_bytes import SCALE, element_table
from make_results import select, load

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--rows", type=int, default=1024, help="use at most this many rows of every tensor (default: 1024; 0: all)")
a = ap.parse_args()
K4, sc, QS = element_table(4).astype(float), SCALE.astype(float), list(REL_QS)
def sqnr_all(W):
    W = gpuq.T(W); return [10 * torch.log10((W ** 2).sum() / ((W - gpuq.bsmf_opt(W, K4, 8, sc, Ttab=rel_table(q))) ** 2).sum()).item() for q in QS]
names, S, layer = [], [], 0
while True:
    idx, ns = select(a.model, layer)
    if not ns: break
    for n, W in zip(ns, load(a.model, ns, a.rows or None, idx)): names.append(f"layer {layer} {n.split('.')[-2]}"); S.append(sqnr_all(W))
    layer += 1
rng = np.random.default_rng(5); dens = {d.name: sqnr_all(d.sample(rng, 1024 * 4096).reshape(1024, 4096)) for d in D.DISTS}
S = np.array(S); i12 = QS.index(12); per = S.max(1) - S[:, i12]; chosen = [QS[i] for i in S.argmax(1)]
print(f"{len(names)} matrices of {layer} layers, BSMF4 block 8, mean SQNR at q = 12 (3 octaves): {S[:, i12].mean():.3f} dB")
print(f"range per tensor: mean gain {per.mean():+.3f} dB, worst matrix {per.min():+.3f} dB; chosen q: " + ", ".join(f"{q}: {chosen.count(q)}" for q in QS if q in chosen))
for i, q in enumerate(QS):
    d = S[:, i] - S[:, i12]; j = int(d.argmin())
    print(f"  fixed q = {q:2d} ({q / 4:.2f} octaves): mean gain {d.mean():+.3f} dB, worst matrix {d[j]:+.3f} dB ({names[j]})  densities " + " ".join(f"{k} {v[i] - v[i12]:+.2f}" for k, v in dens.items()))
fix = max((i for i in range(len(QS)) if (S[:, i] - S[:, i12]).min() >= -0.1), key=lambda i: (S[:, i] - S[:, i12]).mean())
dq = {k: QS[int(np.argmax(v))] for k, v in dens.items()}
print(f"best fixed range: q = {QS[fix]}; densities choose q " + ", ".join(f"{k} {q}" for k, q in dq.items()) + "; per-tensor gain on the densities " + ", ".join(f"{k} {max(v) - v[i12]:+.2f}" for k, v in dens.items()))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables", "rangevals.tex"), "w").write(
    f"\\newcommand{{\\rsCount}}{{{len(names)}}}\n\\newcommand{{\\rsLayers}}{{{layer}}}\n\\newcommand{{\\rsGain}}{{{per.mean():.2f}}}\n\\newcommand{{\\rsQLo}}{{{min(chosen)}}}\n\\newcommand{{\\rsQHi}}{{{max(chosen)}}}\n"
    f"\\newcommand{{\\rsFixedRange}}{{{QS[fix] / 4:g}}}\n\\newcommand{{\\rsGainFixed}}{{{(S[:, fix] - S[:, i12]).mean():.2f}}}\n"
    f"\\newcommand{{\\rsMoneFixed}}{{{dens['M1'][i12] - dens['M1'][fix]:.2f}}}\n\\newcommand{{\\rsMtwoFixed}}{{{dens['M2'][i12] - dens['M2'][fix]:.2f}}}\n"
    f"\\newcommand{{\\rsQMone}}{{{dq['M1']}}}\n\\newcommand{{\\rsQMtwo}}{{{dq['M2']}}}\n")
