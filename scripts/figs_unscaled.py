# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Figures of the formats without block scales: node grids, resolution profile, distance to the optimum on four densities, real weights.
Usage: python3 figs_unscaled.py TAG   -> ../figs/fig_{grids,profile,gap,real}.pdf
Reads ../data/unit.json (unit_table.py), ../data/q_table.json (q_table.py) and ../data/real_unscaled_<TAG>.json (real_unscaled.py)."""
import os, json, argparse, warnings, numpy as np
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from bsmf_bytes import LAYOUT
from qtools import step_nodes
from unit_table_nodes import FORMATS, H_EXP, fp

BLUE, GREEN, RED, GREY = "#2166ac", "#1b7837", "#b2182b", "#777777"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "legend.frameon": False, "legend.fontsize": 7.2, "axes.titlesize": 8.5})
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "..", "figs"); DATA = os.path.join(HERE, "..", "data")
NODES = {n: nd for n, w, nd in FORMATS}
ORDER = [(m, w) for n, w, _ in FORMATS for m in ([n, n[:-1] + "Q"] if n.startswith("MF") else [n])]      # every format, the MF-U row followed by its MF-Q row

def q_nodes(w, dens):
    """Lattice integers of profile Q with the step table fitted to `dens` (data/q_table.json)."""
    D = json.load(open(os.path.join(DATA, "q_table.json")))[f"{w}|{dens}"]["D"]
    return step_nodes(D, 1024 if w == 16 else LAYOUT[w][1])

def fig_grids():
    """Where the nodes of every format lie: one row of ticks per format, on a linear axis (left) and on a logarithmic axis (right)."""
    NF4 = np.array([0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])
    FP, PO, NF, MFc = "#2166ac", "#1b7837", "#777777", "#b2182b"
    spec = {4: [("FP4 E2M1", NODES["FP4 E2M1"], FP), ("FP4 E3M0", fp(3, 0, 3), "#4393c3"), ("FP4 E1M2", fp(1, 2, 0), "#92c5de"), ("NF4 (table)", NF4, NF),
               ("MF4-U", NODES["MF4-U"], MFc), ("MF4-Q, fitted to $N(0,1)$", q_nodes(4, "N(0,1)"), "#e0787f"), ("MF4-Q, fitted to M2", q_nodes(4, "M2"), "#f4a6a6")],
            6: [("FP6 E2M3", NODES["FP6 E2M3"], FP), ("FP6 E3M2", NODES["FP6 E3M2"], "#4393c3"), ("FP6 E4M1", fp(4, 1, 7), "#92c5de"),
               ("MF6-U", NODES["MF6-U"], MFc), ("MF6-Q, fitted to $N(0,1)$", q_nodes(6, "N(0,1)"), "#e0787f"), ("MF6-Q, fitted to M2", q_nodes(6, "M2"), "#f4a6a6")],
            8: [("FP8 E4M3", NODES["FP8 E4M3"], FP), ("FP8 E5M2", NODES["FP8 E5M2"], "#4393c3"), ("FP8 E3M4", fp(3, 4, 3), "#92c5de"),
               ("posit8 es=0", NODES["posit8 es=0"], PO), ("posit8 es=1", NODES["posit8 es=1"], "#41ab5d"), ("posit8 es=2", NODES["posit8 es=2"], "#a1d99b"),
               ("MF8-U", NODES["MF8-U"], MFc), ("MF8-Q, fitted to $N(0,1)$", q_nodes(8, "N(0,1)"), "#e0787f"), ("MF8-Q, fitted to M2", q_nodes(8, "M2"), "#f4a6a6")]}
    fig, ax = plt.subplots(3, 2, figsize=(6.9, 7.6), gridspec_kw={"height_ratios": [len(spec[4]), len(spec[6]), len(spec[8])], "width_ratios": [1, 1]})
    lo = {4: -7, 6: -10, 8: -14}
    for r, w in enumerate((4, 6, 8)):
        rows = spec[w]
        for c in (0, 1):
            a = ax[r, c]
            for i, (lab, nd, col) in enumerate(rows):
                nd = np.unique(nd); nd = nd[nd > 0] / nd.max(); y = len(rows) - 1 - i
                x = nd if c == 0 else np.log2(nd)
                a.vlines(x, y - 0.38, y + 0.38, color=col, lw=0.45 if len(nd) > 100 else (0.8 if len(nd) > 30 else 1.6))
            a.set_ylim(-0.6, len(rows) - 0.4); a.grid(axis="y", visible=False); a.spines["left"].set_visible(False)
            if c == 0:
                a.set_yticks(range(len(rows))); a.set_yticklabels([f"{lab} ({16 if lab.startswith('NF4') else 2 * len(np.unique(nd)[np.unique(nd) > 0]) + 1})" for lab, nd, col in rows][::-1], fontsize=6.6); a.tick_params(axis="y", length=0)
                a.set_xlim(-0.02, 1.02); a.set_title(f"{w}-bit formats, linear axis", fontsize=8)
            else:
                a.set_yticks([]); a.set_xlim(lo[w], 0.3); a.set_title(f"{w}-bit formats, logarithmic axis", fontsize=8)
                a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$2^{{{int(round(v))}}}$"))
            if r == 2: a.set_xlabel("node value / largest node" if c == 0 else "node value / largest node (log scale)")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_grids.pdf"); plt.close(fig)


def profile(ax, series, xlim, ylim, title):
    """Coarsest relative spacing (step / value) of the nodes in every binade [2^j, 2^(j+1)): the worst relative resolution at that magnitude. Lower = finer."""
    for lab, nd, col, ls in series:
        nd = np.unique(nd); nd = nd[nd > 0]; rel = np.diff(nd) / nd[1:]; j = np.floor(np.log2(nd[1:])).astype(int)
        js = np.arange(j.min(), j.max() + 1); worst = np.array([rel[j == k].max() if np.any(j == k) else np.nan for k in js])
        ax.plot(js + 0.5, worst, color=col, ls=ls, lw=1.4, label=lab)
    ax.set_yscale("log"); ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_title(title); ax.set_xlabel("binade of the value, $\\log_2|x|$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.8, fontsize=6.4)

def fig_profile():
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 4.3))
    qn = lambda w, d: q_nodes(w, d) * 2.0 ** -H_EXP[w]
    profile(ax[0], [("MF8-U", NODES["MF8-U"], RED, "-"), ("MF8-Q fitted to $N(0,1)$", qn(8, "N(0,1)"), "#e0787f", "-"), ("MF8-Q fitted to M2", qn(8, "M2"), "#f4a6a6", "-"),
                    ("FP8 E4M3", NODES["FP8 E4M3"], BLUE, "-"), ("FP8 E5M2", NODES["FP8 E5M2"], "#6baed6", "-"),
                    ("posit8 es=0", NODES["posit8 es=0"], GREEN, "--"), ("posit8 es=1", NODES["posit8 es=1"], "#41ab5d", "--"), ("posit8 es=2", NODES["posit8 es=2"], "#a1d99b", "--")],
            (-26, 26), (0.002, 1.5), "8-bit formats")
    profile(ax[1], [("MF16-U", NODES["MF16-U"], RED, "-"), ("MF16-Q fitted to $N(0,1)$", qn(16, "N(0,1)"), "#e0787f", "-"), ("MF16-Q fitted to M2", qn(16, "M2"), "#f4a6a6", "-"),
                    ("FP16", NODES["FP16"], BLUE, "-"), ("BF16", NODES["BF16"], "#6baed6", "-"),
                    ("posit16 es=1", NODES["posit16 es=1"], GREEN, "--"), ("posit16 es=2", NODES["posit16 es=2"], "#a1d99b", "--")],
            (-58, 58), (5e-6, 1.5), "16-bit formats")
    ax[0].set_ylabel("coarsest spacing / value  (lower = finer)")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_profile.pdf"); plt.close(fig)

GROUPS = [(w, [n for n, ww in ORDER if ww == w]) for w in (4, 6, 8, 16)]
def colour(n): return RED if n.startswith("MF") else (GREEN if n.startswith("posit") else BLUE)

def fig_gap():
    u = json.load(open(os.path.join(DATA, "unit.json"))); q = json.load(open(os.path.join(DATA, "q_table.json")))
    dens = [("N(0,1)", "o", "$N(0,1)$"), ("GG", "D", "generalized Gaussian GG (kurtosis 1.9, as the weights)"), ("M1", "s", "mixture M1 (kurtosis 13)"), ("M2", "^", "mixture M2 (kurtosis 34)")]
    def gap(n, d): return q[f"{n[2:n.index('-')]}|{d}"]["gap"] if n.endswith("-Q") else u[n][d][1]
    fig, ax = plt.subplots(figsize=(6.9, 6.0)); y = 0; yt = []; bounds = []
    for w, ns in GROUPS:
        ns = sorted(ns, key=lambda n: -gap(n, "N(0,1)")); y0 = y
        for n in ns:
            g = [gap(n, d) for d, _, _ in dens]; ax.hlines(y, min(g), max(g), color=colour(n), lw=1.2, alpha=0.5)
            for (d, m, _), v in zip(dens, g): ax.plot(v, y, m, color=colour(n), ms=5.5, mec="white", mew=0.5, zorder=3)
            yt.append((y, n + ("*" if n.endswith("-Q") else ""))); y += 1
        bounds.append((y0, y - 1, w)); y += 0.8
    for i, (y0, y1, w) in enumerate(bounds):
        if i % 2 == 0: ax.axhspan(y0 - 0.5, y1 + 0.5, color="#f1f1f1", lw=0)
        ax.text(1.012, (y0 + y1) / 2, f"{w}-bit", transform=ax.get_yaxis_transform(), rotation=-90, va="center", ha="left", fontsize=8, color=GREY)
    ax.set_yticks([p for p, _ in yt]); ax.set_yticklabels([l for _, l in yt], fontsize=7.4); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xscale("log"); ax.set_xlim(0.06, 60); ax.set_xlabel("SQNR below the Lloyd-Max optimum with the same number of levels (dB; left is better)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker=m, color=GREY, ls="", ms=5, label=l) for _, m, l in dens], loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=6.8)
    for tk, (p, n) in zip(ax.get_yticklabels(), yt): tk.set_color(colour(n.rstrip("*")))
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_gap.pdf"); plt.close(fig)

def fig_real(tag):
    r = json.load(open(os.path.join(DATA, f"real_unscaled_{tag}.json"))); m, opt = r["mean"], r["optimum"]
    fig, ax = plt.subplots(3, 1, figsize=(6.9, 4.9))
    for a, (w, ns) in zip(ax, GROUPS[:3]):
        ns = sorted(ns, key=lambda n: m[n]); vals = [m[n] for n in ns]; ys = np.arange(len(ns))
        a.axvline(opt[str(w)], color="black", lw=1.0, ls="--"); a.annotate(f"optimal nodes {opt[str(w)]:.1f}", (opt[str(w)], -0.9), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=6.6)
        for yy, n, v in zip(ys, ns, vals):
            a.plot(v, yy, "o", color=colour(n), ms=6, mec="white", mew=0.5, zorder=3)
            near = opt[str(w)] - v < 0.12 * (opt[str(w)] - min(vals) + 2.5)
            a.text(v - 0.25 if near else v + 0.25, yy, f"{v:.1f}", va="center", ha="right" if near else "left", fontsize=6.8, color=colour(n))
        a.set_yticks(ys); a.set_yticklabels([n + ("*" if n.endswith("-Q") else "") for n in ns], fontsize=7.4); a.invert_yaxis(); a.set_ylim(len(ns) - 0.4, -1.4)
        for tk, n in zip(a.get_yticklabels(), ns): tk.set_color(colour(n))
        a.set_xlim(min(vals) - 2.5, opt[str(w)] + 1.2); a.grid(axis="y", visible=False); a.set_title(f"{w}-bit formats", fontsize=8, loc="left")
    ax[2].set_xlabel("SQNR of the weights of the evaluated layer (dB), one power-of-two scale per tensor, no blocks")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_real.pdf"); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); a = ap.parse_args()
    fig_grids(); fig_profile(); fig_gap(); fig_real(a.tag)
