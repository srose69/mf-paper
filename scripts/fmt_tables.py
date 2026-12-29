# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Table styling after the generators (make_results, main_ggml, make_figs, wa_eval, act_dyn, mk_swiglu, ...; run it last): the name of every MF and BSMF row in bold, the best entry of every group underlined,
the rows of a group sorted by bits and quality, the llama.cpp names escaped. The rewrite is idempotent: running it again leaves the tables as they are.
Usage: python3 fmt_tables.py [tag]   (default qwen) -> rewrites ../tables/*.tex in place; the files of macros (textvals, numbers, ...) are left alone."""
import re, glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); tag = sys.argv[1] if len(sys.argv) > 1 else "qwen"

def cells_of(ln): return [c.strip() for c in ln.rstrip()[:-2].split(" & ")]          # the cells of a table row (without the closing \\)
def row_of(cells): return " & ".join(cells) + " \\\\"

def unbold(c):
    while "\\textbf{" in c:
        i = c.index("\\textbf{"); j = i + 8; d = 1
        while d: d += {"{": 1, "}": -1}.get(c[j], 0); j += 1
        c = c[:i] + c[i + 8:j - 1] + c[j:]
    return c
def unul(c):
    while "\\underline{" in c:
        i = c.index("\\underline{"); j = i + 11; d = 1
        while d: d += {"{": 1, "}": -1}.get(c[j], 0); j += 1
        c = c[:i] + c[i + 11:j - 1] + c[j:]
    return c
def num(c):
    c = c.strip().replace("\\,", "")
    m = re.match(r"\$(-?[0-9.]+)\\times10\^\{(-?\d+)\}\$", c)
    if m: return float(m.group(1)) * 10 ** int(m.group(2))
    m = re.match(r"^[+-]?[0-9.]+$", c)
    return float(c) if m else None
def mine(c): return bool(re.match(r"(BSMF|MF)\d", c.strip()))

# table (name without the tag) -> (label column, {column: "max"|"min"}, group rule: "midrule", "width" or "first4")
SPEC = {"main": (0, {k: "max" for k in range(2, 10)} | {10: "min"}, "midrule"), "cover": (0, {2: "max", 3: "max", 4: "max", 5: "max", 6: "min"}, "midrule"),
        "unit": (0, {3: "max", 4: "min", 5: "max", 6: "min", 7: "max", 8: "min", 9: "max", 10: "min"}, "midrule"), "real": (0, {2: "max"}, "midrule"),
        "optimum": (0, {5: "min"}, "width"), "scalecov": (0, {4: "min", 5: "min"}, "first4"), "wa": (1, {k: "max" for k in range(3, 11)}, "midrule"), "act": (0, {2: "max", 3: "max"}, "midrule"),
        "swiglu": (0, {k: "max" for k in range(2, 10)} | {10: "min"}, "midrule"), "bench_gpu": (0, {k: "max" for k in range(1, 7)}, "midrule"), "bench_cpu": (0, {k: "max" for k in range(1, 6)}, "midrule")}

# table -> (bits column or None, quality column) : rows sorted by bits, then by quality, inside every group
SORT = {"main": (1, 9), "cover": (1, 2), "optimum": (None, 1), "bytes": (2, 2), "unit": (None, 3), "real": (None, 2), "act": (1, 2)}

def first_num(c):
    m = re.search(r"[0-9.]+", c.replace("\\,", "")); return float(m.group()) if m else 0.0

def sort_groups(lines, name, groups, lab):
    """Sort the rows of every group (list of line indices) in place; returns the new groups."""
    if name not in SORT: return groups
    bc, qc = SORT[name]
    for g in groups:
        rows = [cells_of(lines[i]) for i in g]; fixed = [r for r in rows if "optimal nodes" in r[lab]]; rows = [r for r in rows if "optimal nodes" not in r[lab]]
        rows.sort(key=lambda r: ((first_num(r[bc]) if bc is not None else 0), first_num(r[qc]))); rows += fixed
        for i, r in zip(g, rows): lines[i] = row_of(r)
    return groups

def presort_wa(f):
    """The wa table: settings by (weight bits, activation bits), rows of a setting by (bits, quality); the setting label stays in the first row."""
    if not os.path.exists(f): return
    L = open(f).read().split("\n"); i0 = L.index("\\midrule"); head = L[:i0 + 1]; tail = [x for x in L if x.startswith("\\bottomrule") or x.startswith("\\end{tabular}")]
    blocks = []; cur = []
    for ln in L[i0 + 1:]:
        if ln.startswith("\\midrule"): blocks.append(cur); cur = []
        elif "&" in ln and ln.rstrip().endswith("\\\\"): cur.append(ln)
    if cur: blocks.append(cur)
    parsed = []
    for blk in blocks:
        rows = [cells_of(unul(unbold(x))) for x in blk]; st = rows[0][0]
        rows.sort(key=lambda r: (first_num(r[2].split("+")[0]), first_num(r[3])))
        for k, r in enumerate(rows): r[0] = st if k == 0 else " "
        parsed.append((int(re.match(r"W(\d+)A(\d+)", st).group(1)), int(re.match(r"W(\d+)A(\d+)", st).group(2)), rows))
    parsed.sort(key=lambda t: t[:2]); out = list(head)
    for k, (_, _, rows) in enumerate(parsed):
        if k: out.append("\\midrule")
        out += [row_of(r) for r in rows]
    open(f, "w").write("\n".join(out + tail) + "\n")

presort_wa(os.path.join(HERE, "..", "tables", f"wa_{tag}.tex"))
for f in glob.glob(os.path.join(HERE, "..", "tables", "*.tex")):
    name = os.path.basename(f)[:-4]
    if name.startswith(("textvals", "numbers", "figvals", "qsearch", "kernvals", "tensors", "ggmlvals", "statvals", "swivals", "rangevals")): continue
    base = name[:-len(tag) - 1] if name.endswith("_" + tag) else name
    lab, cols, rule = SPEC.get(base, (0, {}, "midrule"))
    lines = open(f).read().split("\n"); body = False; groups = []; cur = []
    for i, ln in enumerate(lines):
        if ln.startswith("\\midrule"):
            if body and cur: groups.append(cur); cur = []
            body = True; continue
        if body and "&" in ln and ln.rstrip().endswith("\\\\") and not ln.startswith(("\\multicolumn", "\\cmidrule")):
            cells = [unul(unbold(c)) for c in cells_of(ln)]
            if mine(cells[lab]): cells[lab] = "\\textbf{" + cells[lab] + "}"
            lines[i] = row_of(cells); cur.append(i)
    if cur: groups.append(cur)
    if rule != "width": groups = sort_groups(lines, base, groups, lab)
    if rule == "width":
        allr = [i for g in groups for i in g]; groups = [[i for i in allr if re.search(r"(\d)", lines[i]) and re.search(r"(\d)", lines[i]).group(1) == w] for w in "468"]
        groups = sort_groups(lines, base, groups, lab)
    if rule == "first4": groups = [groups[0][:4]] if groups else []
    for g in groups:
        for col, how in cols.items():
            vals = []
            for i in g:
                cells = cells_of(lines[i])
                if col < len(cells) and "optimal nodes" not in cells[lab]: v = num(cells[col]); vals.append((v, i)) if v is not None else None
            if not vals: continue
            best = (max if how == "max" else min)(v for v, _ in vals)
            for v, i in vals:
                if v == best:
                    cells = cells_of(lines[i]); cells[col] = "\\underline{" + cells[col] + "}"; lines[i] = row_of(cells)
    txt = "\n".join(lines)
    for q_ in ("Q4_0", "Q4_K", "Q8_0", "Q8_1", "Q8_K"): txt = txt.replace(q_, q_.replace("_", "\\_"))
    open(f, "w").write(txt)
