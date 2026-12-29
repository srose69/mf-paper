# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Statistics of the evaluated tensors and of the reference densities: excess kurtosis, quantiles of |w|/sigma, maximum. -> ../tables/stats_<tag>.tex, ../tables/statvals_<tag>.tex
Usage: python3 layer_stats.py TAG MODEL [--layer N] [--rows R]"""
import os, argparse, warnings, numpy as np
warnings.filterwarnings("ignore")
import distributions as D
from make_results import select, load, short, LAYER
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("model"); ap.add_argument("--layer", type=int, default=LAYER, help=f"decoder layer (default: {LAYER})")
ap.add_argument("--rows", type=int, default=1024, help="use at most this many rows of every tensor (0: all); the rows of make_results.py")
a = ap.parse_args(); idx, names = select(a.model, a.layer); Ws = load(a.model, names, a.rows or None, idx)
def stats(x):
    x = np.asarray(x, np.float64).ravel(); z = (x - x.mean()) / x.std(); q = np.quantile(np.abs(z), [0.5, 0.99, 0.9999])
    return float(np.mean(z ** 4) - 3), q[0], q[1], q[2], float(np.abs(z).max())
rows = [(short(n), stats(W)) for n, W in zip(names, Ws)]
rng = np.random.default_rng(0); ref = []
for d in D.DISTS:
    r = list(stats(d.sample(rng, 4_000_000))); r[0] = d.excess_kurtosis() if hasattr(d, "excess_kurtosis") else 0.0; ref.append((d.name if d.name != "N(0,1)" else "$N(0,1)$", tuple(r)))
f = lambda r: " & ".join([f"{r[0]:.1f}", f"{r[1]:.2f}", f"{r[2]:.2f}", f"{r[3]:.1f}", f"{r[4]:.0f}"])
s = "\\begin{tabular}{lrrrrr}\n\\toprule\n & excess kurtosis & median $|w|/\\sigma$ & 99\\,\\% & 99.99\\,\\% & maximum \\\\\n\\midrule\n"
s += "".join(f"{n.replace('_', ' ')} & {f(r)} \\\\\n" for n, r in rows) + "\\midrule\n" + "".join(f"{n} & {f(r)} \\\\\n" for n, r in ref) + "\\bottomrule\n\\end{tabular}\n"
open(os.path.join(HERE, "..", "tables", f"stats_{a.tag}.tex"), "w").write(s)
ks = [r[0] for _, r in rows]; pooled = stats(np.concatenate([w.ravel() / w.std() for w in Ws]))
m = f"\\newcommand{{\\kurtMin}}{{{min(ks):.1f}}}\n\\newcommand{{\\kurtMax}}{{{max(ks):.1f}}}\n\\newcommand{{\\kurtPooled}}{{{pooled[0]:.1f}}}\n\\newcommand{{\\ggBeta}}{{{D.GG.beta:.2f}}}\n"
open(os.path.join(HERE, "..", "tables", f"statvals_{a.tag}.tex"), "w").write(m); print(s); print(m)
