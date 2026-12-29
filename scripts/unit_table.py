# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Number-level comparison at the best power-of-two tensor scale: every format of unit_table_nodes.FORMATS on the densities of distributions.DISTS,
with the gap to the Lloyd-Max optimum of the same number of levels.
Usage (any CUDA device, e.g. CUDA_VISIBLE_DEVICES=0): python3 unit_table.py  -> ../data/unit.json (read by mk_unit_tex.py, figs_unscaled.py, mk_text.py)"""
import os, json, warnings
warnings.filterwarnings("ignore")
import distributions as D, gpuq
from unit_table_nodes import FORMATS

if __name__ == "__main__":
    gd = {d.name: gpuq.GDist(d) for d in D.DISTS}; res = {}; cache = {}
    for name, w, nd in FORMATS:
        L = 2 * len(nd) - 1; out = {"nodes": L, "max": float(nd[-1])}
        for d in D.DISTS:
            best = float(gd[d.name].best_pow2_many([nd])[0])
            if (d.name, L) not in cache: cache[(d.name, L)] = D.lloyd_max_db(d, L) if L <= 4095 else D.panter_dite_db(d, L)
            out[d.name] = (best, cache[(d.name, L)] - best)
        res[name] = out; print(f"{name:14s} L={L:6d}  " + "  ".join(f"{out[d.name][0]:6.2f} ({out[d.name][1]:5.2f})" for d in D.DISTS), flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "unit.json"), "w"), indent=1)
