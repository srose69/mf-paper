# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Figures of the weight evaluation: coverage, Pareto, distance to the optimum, scale quality.
Usage: python3 make_figs.py TAG MODEL [--layer N] [--rows R]
  -> ../figs/fig_{cover,pareto,optimum,scale}.pdf, ../tables/{optimum,scalecov,figvals}_<TAG>.tex
The quantizers are those of make_results.py (checked against them); the optimum is a weighted Lloyd-Max grid under the same scales."""
import os, argparse, numpy as np, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bsmf import REF, mx_ref, bsmf, bsmf_range, rel_table
from qtools import opt_scales
from bsmf_bytes import element_table
from make_results import select, load, LAYER
from mxref import nvfp4, E4M3
from schemes import nv, expand

BLUE, GREEN, RED, GREY, ORANGE = "#2166ac", "#1b7837", "#b2182b", "#777777", "#d6730d"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "legend.frameon": False, "legend.fontsize": 7.2, "axes.titlesize": 8.5})
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "..", "figs")

# ------------------------------------------------------------------------------------------------- schemes and scales
def scales(kind, W):
    """Dequantization scale matrix of a scheme (same shape as W) and the grid it uses."""
    r, c = W.shape
    if kind[0] == "mx":                                   # OCP MX: block 32, E8M0, grid = the FP element grid
        nodes, b = kind[1], 32
        am = np.abs(W.reshape(r, c // b, b)).max(axis=2); e = np.floor(np.log2(np.where(am > 0, am, 1.0))) - np.floor(np.log2(nodes[-1]))
        return expand(2.0 ** e, b).reshape(r, c), nodes, b
    if kind[0] == "nv":                                   # NVFP4: block 16, E4M3 block scale and an FP32 tensor scale
        _, code, _, aux = nvfp4(W.reshape(-1), 16)
        return np.repeat((E4M3[code] * float(aux["ts"])), 16).reshape(r, c), REF["E2M1"][1], 16
    _, K, b, w, pol = kind                                # BSMF
    return bsmf(W, K, b, w, policy=pol, ret_S=True), K, b

def quant_err(W, S, nodes):
    """Round |W| / S to the nearest node (ties toward zero, saturating at the top node): the reconstruction."""
    y = np.abs(W) / np.where(S > 0, S, 1.0); mid = (nodes[1:] + nodes[:-1]) / 2
    return np.sign(W) * nodes[np.searchsorted(mid, y, side="left")] * S

def lloyd(y, wgt, init, iters=25):
    """Weighted Lloyd-Max on the positive axis: node 0 stays at zero, the other nodes (including the top one) move to the weighted centroids."""
    nodes = init.astype(np.float64).copy()
    for _ in range(iters):
        idx = np.searchsorted((nodes[1:] + nodes[:-1]) / 2, y, side="left")
        num = np.bincount(idx, weights=wgt * y, minlength=len(nodes)); den = np.bincount(idx, weights=wgt, minlength=len(nodes))
        nodes[1:] = np.where(den[1:] > 0, num[1:] / np.where(den[1:] > 0, den[1:], 1), nodes[1:]); nodes = np.sort(nodes)
    return nodes

def sq(W, What): return 10 * np.log10(np.sum(W ** 2) / np.sum((W - What) ** 2))

def gaussian_lloyd(levels, n=2_000_000, iters=120):
    """SQNR (dB) of the optimal symmetric fixed-rate scalar quantizer of N(0,1) with `levels` reconstruction levels."""
    x = np.sort(np.random.default_rng(1).standard_normal(n)); nodes = np.linspace(-2.5, 2.5, levels)
    for _ in range(iters):
        idx = np.searchsorted((nodes[1:] + nodes[:-1]) / 2, x)
        nodes = np.where(np.bincount(idx, minlength=levels) > 0, np.bincount(idx, weights=x, minlength=levels) / np.maximum(np.bincount(idx, minlength=levels), 1), nodes)
    idx = np.searchsorted((nodes[1:] + nodes[:-1]) / 2, x); return 10 * np.log10(1 / np.mean((x - nodes[idx]) ** 2))

K4, K6, K8 = (element_table(n).astype(float) for n in (4, 6, 8))
SCHEMES = {"MXFP4": (4, ("mx", REF["E2M1"][1])), "NVFP4": (4, ("nv",)), "BSMF4 b16": (4, ("bsmf", K4, 16, 4, "opt")), "BSMF4 b8": (4, ("bsmf", K4, 8, 4, "opt")),
           "MXFP6": (6, ("mx", REF["E2M3"][1])), "BSMF6 b16": (6, ("bsmf", K6, 16, 6, "opt")), "BSMF6 b8": (6, ("bsmf", K6, 8, 6, "opt")),
           "MXFP8": (8, ("mx", REF["E4M3"][1])), "BSMF8 b32": (8, ("bsmf", K8, 32, 8, "opt")), "BSMF8 b16": (8, ("bsmf", K8, 16, 8, "opt"))}
KEY = {"MXFP4": "MXFPfour", "NVFP4": "NVFPfour", "BSMF4 b16": "BSMFfourSixteen", "BSMF4 b8": "BSMFfourEight", "MXFP6": "MXFPsix", "BSMF6 b16": "BSMFsixSixteen", "BSMF6 b8": "BSMFsixEight",
       "MXFP8": "MXFPeight", "BSMF8 b32": "BSMFeightThirtytwo", "BSMF8 b16": "BSMFeightSixteen"}

def _one(args):
    """One scheme on one tensor. C: the scheme. B: its stored block scales with the Lloyd-Max grid of the normalized weights. A: reference with a float scale per block
    chosen for minimum error (the stored scale is one of the candidates) and the Lloyd-Max grid, found by alternating the two. Ideal: the best float scale of every
    block for the scheme's own grid, against which the stored scale is compared."""
    kind, W = args
    S, nodes, b = scales(kind, W); What = quant_err(W, S, nodes); Aw = np.abs(W); nzw = Aw > 0
    if kind[0] != "bsmf":                                  # the stored scales must reproduce the quantizer of make_results (they differ only in the direction of exact ties)
        ref = mx_ref(W, nodes, 0)[0] if kind[0] == "mx" else nv(W)[0]; assert abs(sq(W, What) - sq(W, ref)) < 1e-6, f"scales() disagrees with the quantizer of make_results ({kind[0]})"
    nzs = nzw & (S > 0); y, wt = (Aw / S)[nzs], (S ** 2)[nzs]
    B = sq(W, quant_err(W, S, lloyd(y, wt, nodes)))
    g = nodes / nodes[-1]; Sb = S[:, ::b].copy(); Sg = Sb * nodes[-1]                       # stored scale in the units of the normalized grid
    for _ in range(3):
        sb = opt_scales(W, g, b, extra=Sg); Sx = np.repeat(sb, b, axis=1); m = nzw & (Sx > 0)
        g = lloyd((Aw / Sx)[m], (Sx ** 2)[m], g)
    sb = opt_scales(W, g, b, extra=Sg); A = sq(W, quant_err(W, np.repeat(sb, b, axis=1), g))
    ideal = opt_scales(W, nodes, b); ok = (Sb > 0) & (ideal > 0)
    rel = np.abs(W - What)[nzw] / Aw[nzw]
    return dict(sq=sq(W, What), mse=float(np.mean((W - What) ** 2)), B=B, A=A, rel=rel, ratio=(Sb[ok] / ideal[ok]), ideal=ideal[ok])

def collect(Ws):
    from par import pmap
    kinds = [(n, w, kind) for n, (w, kind) in SCHEMES.items()]
    tasks = [(kind, W) for _, _, kind in kinds for W in Ws]; done = pmap(_one, tasks); out = {}
    for i, (name, w, kind) in enumerate(kinds): out[name] = (w, done[i * len(Ws):(i + 1) * len(Ws)])
    return out

def fig_cover(res, W0):
    from matplotlib.ticker import FuncFormatter
    groups = {4: ["MXFP4", "NVFP4", "BSMF4 b16", "BSMF4 b8"], 6: ["MXFP6", "BSMF6 b16", "BSMF6 b8"], 8: ["MXFP8", "BSMF8 b32", "BSMF8 b16"]}
    colors = {"MX": BLUE, "NV": GREEN, "BS": RED}; styles = {"b8": "-", "b16": "--", "b32": ":"}
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 3.7), sharey=True)
    for a, (w, names) in zip(ax, groups.items()):
        xs = np.logspace(np.log10(2.0 ** -(w + 3)), 0, 400)
        for n in names:
            rel = np.concatenate([p["rel"] for p in res[n][1]]); rel.sort(); cdf = np.searchsorted(rel, xs, side="right") / rel.size * 100
            a.plot(xs, cdf, color=colors[n[:2]], ls=styles.get(n.split()[-1], "-") if n[:2] == "BS" else "-", lw=1.5, label=f"{n}  ({bits_of(n, W0):.2f} b)")
        for k, t in enumerate((2.0 ** -w, 2.0 ** (1 - w), 2.0 ** (2 - w))):
            a.axvline(t, color=GREY, lw=0.6, ls=(0, (2, 2))); a.text(t * 1.04, 2.5, f"$t_{k + 1}$", fontsize=6.5, color=GREY)
        a.set_xscale("log", base=2); a.set_xlim(xs[0], 1); a.set_ylim(0, 100); a.set_title(f"{w}-bit elements"); a.set_xlabel("relative error $|\\hat w-w|/|w|$")
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$2^{{{int(round(np.log2(v)))}}}$")); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=6.4, handlelength=1.8, title="scheme (bits per weight)", title_fontsize=6.4)
        a.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=2, numticks=6, subs=[1.0])); a.set_yticks(range(0, 101, 20))
    ax[0].set_ylabel("share of weights quantized to within $x$ (%)"); fig.text(0.5, 0.005, "higher and further left is better", ha="center", fontsize=6.8, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.subplots_adjust(bottom=0.36); fig.savefig(f"{FIG}/fig_cover.pdf"); plt.close(fig)

def bits_of(name, W):
    b = int(name.split()[-1][1:]) if " b" in name else (16 if name == "NVFP4" else 32); w = {"4": 4, "6": 6, "8": 8}[name[-1] if name[-1].isdigit() and " " not in name else name.split()[0][-1]]
    if name.startswith("MX"): return w + 8 / 32
    if name == "NVFP4": return 4 + 8 / 16 + 32 / W.size
    return w + 4 / b + 8 / W.shape[1]

def fig_pareto(res, W0):
    cols = {4: ["MXFP4", "NVFP4", "BSMF4 b16", "BSMF4 b8"], 6: ["MXFP6", "BSMF6 b16", "BSMF6 b8"], 8: ["MXFP8", "BSMF8 b32", "BSMF8 b16"]}
    xl = {4: (3.95, 5.35), 6: (5.95, 7.35), 8: (7.9, 9.0)}
    fig, ax = plt.subplots(2, 3, figsize=(6.9, 4.8), sharex="col")
    for j, w in enumerate((4, 6, 8)):
        R = np.linspace(*xl[w], 20); ax[0, j].plot(R, 6.0206 * R, color=GREY, lw=1, ls="--")
        g = gaussian_lloyd(2 ** w); ax[0, j].plot([w], [g], marker="_", ms=16, mew=1.8, color=ORANGE)
        for n in cols[w]:
            bits = bits_of(n, W0); mf = n.startswith("BS"); col = RED if mf else (GREEN if n == "NVFP4" else BLUE); per = res[n][1]
            s_ = np.mean([p["sq"] for p in per]); mse = np.mean([p["mse"] for p in per])
            for a_, v in ((ax[0, j], s_), (ax[1, j], mse)): a_.plot(bits, v, "o" if mf else "s", color=col, ms=5.5, mec="white", mew=0.6, zorder=3)
            dy = {"BSMF8 b32": (-6, 6), "BSMF8 b16": (5, -6)}.get(n, (0, 0))            # the two 8-bit BSMF points are close: their labels are pushed apart
            ax[0, j].annotate(f"{n}  {s_:.1f} dB", (bits, s_), textcoords="offset points", xytext=(7, dy[0]), fontsize=6.2, color=col, va="center")
            ax[1, j].annotate(f"{n}  {mse:.1e}".replace("e-0", "e-"), (bits, mse), textcoords="offset points", xytext=(7, dy[1]), fontsize=6.2, color=col, va="center")
        ax[0, j].set_title(f"{w}-bit elements"); ax[1, j].set_xlabel("stored bits per weight"); ax[1, j].set_yscale("log"); ax[0, j].set_xlim(*xl[w])
        ax[1, j].margins(y=0.15)
    ax[0, 0].set_ylabel("SQNR (dB), mean over tensors"); ax[1, 0].set_ylabel("MSE, mean over tensors")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", color=RED, ls="", ms=5, label="BSMF"), Line2D([], [], marker="s", color=BLUE, ls="", ms=5, label="MX (OCP)"), Line2D([], [], marker="s", color=GREEN, ls="", ms=5, label="NVFP4"),
          Line2D([], [], color=GREY, ls="--", lw=1, label="Gaussian rate-distortion bound, $6.02\\,R$ dB"), Line2D([], [], marker="_", color=ORANGE, ls="", ms=10, mew=1.8, label="optimal $2^w$-level scalar quantizer of N(0,1), no scales")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=6.8); fig.tight_layout(rect=(0, 0.085, 1, 1)); fig.savefig(f"{FIG}/fig_pareto.pdf"); plt.close(fig)

def fig_optimum(res, tag):
    names = list(res); fig, ax = plt.subplots(figsize=(6.9, 3.6)); x = np.arange(len(names)); sc, gr, tot, ref, act = [], [], [], [], []
    for n in names:
        per = res[n][1]; A = np.mean([p["A"] for p in per]); B = np.mean([p["B"] for p in per]); C = np.mean([p["sq"] for p in per])
        sc.append(A - B); gr.append(B - C); tot.append(A - C); ref.append(A); act.append(C)
    rows = [f"{n} & {c_:.2f} & {a_:.2f} & {s_:.2f} & {g_:.2f} & {t_:.2f}" for n, c_, a_, s_, g_, t_ in zip(names, act, ref, sc, gr, tot)]
    open(os.path.join(HERE, "..", "tables", f"optimum_{tag}.tex"), "w").write(
        "\\begin{tabular}{lrrrrr}\n\\toprule\nScheme & SQNR & reference & scale loss & grid loss & total \\\\\n\\midrule\n" + " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n")
    ax.bar(x, sc, color=BLUE, width=0.62, label="scale format: the stored block scale instead of the best float scale")
    ax.bar(x, gr, bottom=sc, color=RED, width=0.62, label="element grid: the format's nodes instead of the Lloyd-Max nodes (same scales)")
    top = max(tot) * 1.22
    for i in range(len(names)):
        if sc[i] > 0.2: ax.text(i, sc[i] / 2, f"{sc[i]:.2f}", ha="center", va="center", fontsize=6, color="white")
        if gr[i] > 0.2: ax.text(i, sc[i] + gr[i] / 2, f"{gr[i]:.2f}", ha="center", va="center", fontsize=6, color="white")
        ax.text(i, tot[i] + 0.04, f"{tot[i]:.2f}", ha="center", fontsize=6.8, fontweight="bold")
    for e in [i - 0.5 for i in range(1, len(names)) if res[names[i]][0] != res[names[i - 1]][0]]: ax.axvline(e, color=GREY, lw=0.7)
    ws = [res[n][0] for n in names]
    for w in (4, 6, 8): ax.text(np.mean([i for i, v in enumerate(ws) if v == w]), top * 0.97, f"{w}-bit elements", ha="center", va="top", fontsize=8, color=GREY)
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=7); ax.set_ylabel("SQNR below the reference (dB)"); ax.set_ylim(0, top)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=1, fontsize=6.8); fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f"{FIG}/fig_optimum.pdf"); plt.close(fig)
    return dict(zip(names, zip(sc, gr, tot, ref)))

def fig_scale(res, tag, q):
    """What a stored block scale can represent. Left: the scale values available inside one octave (one tick per value). Right: share of blocks whose stored scale
    is within x of the best float scale of the block (the scale that minimizes the block error with the scheme's own grid)."""
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.9), gridspec_kw={"width_ratios": [1.0, 1.15]}); stats = {}
    e4 = np.unique(np.log2(E4M3[(E4M3 >= 1) & (E4M3 < 2)]) % 1.0)
    rowsq = [("MXFP4, MXFP8: E8M0, 1 value", [0.0], BLUE), ("NVFP4: E4M3, 8 values", e4, GREEN), (f"BSMF: relative code, range q = {q}, {int((rel_table(q) > 128).sum())} values (row scale shifts them)", np.log2(rel_table(q)[rel_table(q) > 128]) % 1.0, RED),
             ("BSMF: row scale, 8-bit lattice", np.unique(np.log2(np.arange(64, 128) / 64.0) % 1.0), "#e0787f")]
    a = ax[0]
    for i, (lab, pos, col) in enumerate(rowsq):
        a.vlines(pos, i - 0.3, i + 0.3, color=col, lw=1.8)
        a.text(0.0, i - 0.42, lab, fontsize=6.6, color=col, va="bottom", ha="left")
    a.set_yticks([]); a.set_xlim(-0.02, 1.0); a.set_ylim(len(rowsq) - 0.3, -0.75); a.grid(axis="y", visible=False); a.spines["left"].set_visible(False)
    a.set_xlabel("$\\log_2$ of the scale inside one octave"); a.set_title("scale values a format can store", fontsize=8)
    a = ax[1]; xs = np.linspace(0, 60, 300)
    for n, col, ls in (("MXFP4", BLUE, "-"), ("NVFP4", GREEN, "-"), ("BSMF4 b16", RED, "--"), ("BSMF4 b8", RED, "-")):
        r = np.concatenate([p["ratio"] for p in res[n][1]]); dev = np.sort(np.abs(r - 1) * 100)
        a.plot(xs, np.searchsorted(dev, xs, side="right") / dev.size * 100, color=col, ls=ls, lw=1.5, label=n)
    a.set_xlabel("deviation from the best float scale (%)"); a.set_ylabel("blocks within the deviation (%)"); a.set_ylim(0, 100); a.set_xlim(0, 60)
    a.set_title("how close the stored scale is to the best one (4-bit)", fontsize=8); a.legend(loc="lower right", handlelength=2.2)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_scale.pdf"); plt.close(fig)
    for n, (_, per) in res.items():
        r = np.concatenate([p["ratio"] for p in per]); dev = np.abs(np.log2(r)) * 100 * np.log(2)
        stats[n] = (100 * np.mean(r < 1 - 1e-9), 100 * np.mean(r > 1 + 1e-9), float(np.median(dev)), float(np.quantile(dev, .9)))
    lab = {"MXFP4": "MXFP4 (E8M0, block 32)", "NVFP4": "NVFP4 (E4M3 + FP32, block 16)", "BSMF4 b16": "BSMF4 (row 8 bit + 4-bit code, block 16)", "BSMF4 b8": "BSMF4 (row 8 bit + 4-bit code, block 8)",
           "MXFP8": "MXFP8 (E8M0, block 32)", "BSMF6 b16": "BSMF6 (row 8 bit + 4-bit code, block 16)", "BSMF8 b16": "BSMF8 (row 8 bit + 4-bit code, block 16)"}
    bits = {"MXFP4": 0.25, "NVFP4": 0.5, "BSMF4 b16": 0.25, "BSMF4 b8": 0.5, "MXFP8": 0.25, "BSMF6 b16": 0.25, "BSMF8 b16": 0.25}
    rows = [f"{lab[n]} & {bits[n]:.2f} & {stats[n][0]:.1f} & {stats[n][1]:.1f} & {stats[n][2]:.1f} & {stats[n][3]:.1f}" for n in lab]
    open(os.path.join(HERE, "..", "tables", f"scalecov_{tag}.tex"), "w").write("\\begin{tabular}{lrrrrr}\n\\toprule\nScale format & bits/el & below the best (\\%) & above the best (\\%) & median $|$deviation$|$ (\\%) & 90th percentile (\\%)\\\\\n\\midrule\n" + " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n")
    return stats

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("model"); ap.add_argument("--layer", type=int, default=LAYER, help=f"decoder layer (default: {LAYER})")
    ap.add_argument("--rows", type=int, default=1024, help="use at most this many rows of every tensor (0: all)")
    a = ap.parse_args(); idx, names = select(a.model, a.layer); Ws = load(a.model, names, a.rows or None, idx)
    res = collect(Ws)
    qs = [bsmf_range(W, element_table(4).astype(float), 16) for W in Ws]; q = max(set(qs), key=qs.count)        # the range chosen most often for BSMF4, blocks of 16
    fig_cover(res, Ws[0]); fig_pareto(res, Ws[0]); opt = fig_optimum(res, a.tag); st = fig_scale(res, a.tag, q)
    # only the macros the paper reads
    skip = {"tot": {"BSMF6 b8"}, "scl": {"NVFP4", "BSMF4 b8", "MXFP6", "BSMF6 b16", "BSMF6 b8", "MXFP8", "BSMF8 b32", "BSMF8 b16"}, "grd": {"BSMF4 b8", "MXFP6", "BSMF6 b16", "BSMF6 b8", "MXFP8", "BSMF8 b32", "BSMF8 b16"}, "med": {"BSMF4 b8"}}
    vals = {"tot": lambda n: opt[n][2], "scl": lambda n: opt[n][0], "grd": lambda n: opt[n][1]}
    m = "".join(f"\\newcommand{{\\{k}{KEY[n]}}}{{{f(n):.2f}}}\n" for n in opt for k, f in vals.items() if n not in skip[k])
    m += "".join(f"\\newcommand{{\\med{KEY[n]}}}{{{st[n][2]:.1f}}}\n" for n in ("MXFP4", "NVFP4", "BSMF4 b16", "BSMF4 b8") if n not in skip["med"])
    bs = [n for n in opt if n.startswith("BSMF")]                                          # the extremes over the BSMF schemes, for the statements "at most" and "from ... to"
    m += f"\\newcommand{{\\grdBSMFmax}}{{{max(opt[n][1] for n in bs):.2f}}}\n\\newcommand{{\\sclBSMFmin}}{{{min(opt[n][0] for n in bs):.2f}}}\n\\newcommand{{\\sclBSMFmax}}{{{max(opt[n][0] for n in bs):.2f}}}\n"
    open(os.path.join(HERE, "..", "tables", f"figvals_{a.tag}.tex"), "w").write(m)
    for n, (_, per) in res.items(): print(f"{n:12s} SQNR {np.mean([p['sq'] for p in per]):6.2f}  reference {np.mean([p['A'] for p in per]):6.2f}  (stored scales, Lloyd grid) {np.mean([p['B'] for p in per]):6.2f}")
