# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Profile Q at a tensor scale: integer step table D (H entries) fitted to a density by coordinate search; SQNR at the best power-of-two scale. Widths 4, 6, 8, 16.
The search runs on the GPU (gpuq.py).
Usage (any CUDA device, e.g. CUDA_VISIBLE_DEVICES=0): python3 q_table.py  -> ../data/q_table.json (read by mk_unit_tex.py, figs_unscaled.py, mk_text.py)"""
import os, json, warnings
warnings.filterwarnings("ignore")
import distributions as Dn, gpuq
from bsmf_bytes import LAYOUT
from qtools import fit_steps

def layout(w): return (32, 1024) if w == 16 else LAYOUT[w]

if __name__ == "__main__":
    out = {}
    for w in (4, 6, 8, 16):
        for d in Dn.DISTS:
            H, R = layout(w); g = gpuq.GDist(d)
            D, s = fit_steps(g.best_pow2_many, H, R, dmax=8192 if w == 16 else 64, passes=12, starts=(1, 2, 4, 32) if w == 16 else (1, 2, 4))
            L = 2 * H * R - 1; gap = (Dn.lloyd_max_db(d, L) if L <= 4095 else Dn.panter_dite_db(d, L)) - s
            out[f"{w}|{d.name}"] = {"D": D, "sqnr": float(s), "gap": float(gap)}; print(f"MF{w}-Q {d.name:7s} SQNR {s:6.2f} gap {gap:5.2f}  D={D}", flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "q_table.json"), "w"), indent=1)
