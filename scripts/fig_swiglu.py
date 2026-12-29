# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Figure of the SwiGLU chain: SQNR after the gate output, the SwiGLU product and the down output, input worst. Usage: python3 fig_swiglu.py <tag>  (after swiglu_one.py) -> ../figs/fig_swiglu.pdf"""
import os, sys, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from swiglu_defs import GROUPS
HERE = os.path.dirname(os.path.abspath(__file__)); tag = sys.argv[1] if len(sys.argv) > 1 else "qwen"
R = json.load(open(os.path.join(HERE, "..", "data", f"swiglu_{tag}.json")))
BLUE, GREEN, RED, ORANGE = "#2166ac", "#1b7837", "#b2182b", "#d6730d"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})
def style(s):
    w, a, o = s; dyn = a == "MF8-A" or not w.startswith("BSMF")
    return (BLUE if w.startswith("MX") else GREEN if w == "NVFP4" else ORANGE if w.startswith("Q") else RED), ("-" if dyn else "--"), ("o" if dyn else "s")
fig, ax = plt.subplots(2, 2, figsize=(6.9, 5.0), sharex=True)
for j, (cfg, schemes) in enumerate(GROUPS.items()):
    for i, kind in enumerate(("white", "worst")):
        a = ax[i, j]
        for s in schemes:
            c, ls, mk = style(s); a.plot(range(3), [R[f"{kind}|{'|'.join(s)}"][t]["sqnr"] for t in ("yg", "a", "yd")], color=c, ls=ls, marker=mk, ms=4.5, lw=1.4)
        a.set_title(f"{cfg}, input {kind}", fontsize=8.5, loc="left"); a.set_xticks(range(3)); a.set_xlim(-0.3, 2.3)
        if j == 0: a.set_ylabel("SQNR (dB)")
        if i == 1: a.set_xticklabels(["gate output", "SwiGLU product", "down output"])
h = [Line2D([], [], color=BLUE, marker="o", ms=4, label="MX weights, E4M3"), Line2D([], [], color=GREEN, marker="o", ms=4, label="NVFP4, E4M3"), Line2D([], [], color=ORANGE, marker="o", ms=4, label="llama.cpp, Q8_1"),
     Line2D([], [], color=RED, marker="o", ms=4, label="BSMF, MF8-A (dynamic)"), Line2D([], [], color=RED, marker="s", ls="--", ms=4, label="BSMF, MF8-Q (static)")]
fig.legend(handles=h, loc="lower center", ncol=3, fontsize=6.8, frameon=False); fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(os.path.join(HERE, "..", "figs", "fig_swiglu.pdf"))
