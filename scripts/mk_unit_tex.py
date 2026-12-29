# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""../tables/unit.tex (number formats at a tensor scale, with profile Q rows) and ../tables/qtables.tex from ../data/unit.json and ../data/q_table.json.
Usage: python3 mk_unit_tex.py; run fmt_tables.py afterwards (styling and row order)."""
import os, json, numpy as np
from unit_table_nodes import FORMATS
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "data"); TABLES = os.path.join(HERE, "..", "tables")
u = json.load(open(os.path.join(DATA, "unit.json"))); q = json.load(open(os.path.join(DATA, "q_table.json")))
dists = ["N(0,1)", "GG", "M1", "M2"]
order = [(m, w) for n, w, _ in FORMATS for m in ([n, n[:-1] + "Q"] if n.startswith("MF") else [n])]      # every format, the MF-U row followed by its MF-Q row
s = "\\begin{tabular}{lrr rr rr rr rr}\n\\toprule\n & & & \\multicolumn{2}{c}{$N(0,1)$} & \\multicolumn{2}{c}{GG} & \\multicolumn{2}{c}{M1} & \\multicolumn{2}{c}{M2} \\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\nFormat & Levels & largest node & SQNR & gap & SQNR & gap & SQNR & gap & SQNR & gap \\\\\n\\midrule\n"
def cell(name, w, d):
    if name.endswith("-Q"): return q[f"{w}|{d}"]["sqnr"], q[f"{w}|{d}"]["gap"]
    return u[name][d][0], u[name][d][1]
groups = {}
for name, w in order: groups.setdefault(w, []).append(name)
for gi, (w, names) in enumerate(groups.items()):
    if gi: s += "\\midrule\n"
    for name in names:
        cells = []
        for d in dists:
            sq, gp = cell(name, w, d); cells += [f"{sq:.2f}", f"{gp:.2f}"]
        if name.endswith("-Q"):
            s += f"{name}$^{{*}}$ & {u[name[:-1] + 'U']['nodes']:,} & -- & " .replace(",", "\\,") + " & ".join(cells) + " \\\\\n"
        else:
            o = u[name]; mx = o["max"]
            mxs = f"{mx:.6g}" if mx < 1e5 else f"${mx / 10 ** int(np.floor(np.log10(mx))):.2f}\\times10^{{{int(np.floor(np.log10(mx)))}}}$"
            s += f"{name} & {o['nodes']:,} & {mxs} & ".replace(",", "\\,") + " & ".join(cells) + " \\\\\n"
s += "\\bottomrule\n\\end{tabular}\n"; open(os.path.join(TABLES, "unit.tex"), "w").write(s)
t = "\\begin{tabular}{llp{9.2cm}}\n\\toprule\nFormat & Density & Step table $D$ \\\\\n\\midrule\n"
for w in (4, 6, 8):
    for d in dists:
        t += f"MF{w}-Q & {d if d != 'N(0,1)' else '$N(0,1)$'} & $({', '.join(map(str, q[f'{w}|{d}']['D']))})$ \\\\\n"
    if w != 8: t += "\\midrule\n"
t += "\\bottomrule\n\\end{tabular}\n"; open(os.path.join(TABLES, "qtables.tex"), "w").write(t)
print(s)
