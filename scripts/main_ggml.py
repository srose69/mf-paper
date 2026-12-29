# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Rows of the llama.cpp weight formats (Q4_0, Q4_K, Q8_0) for the main table: per-tensor SQNR and mean MSE as in make_results.py. Needs ../tables/main_<tag>.tex, so run it after make_results.py (and before mk_text.py and fmt_tables.py):
CUDA_VISIBLE_DEVICES=0 python3 main_ggml.py <tag> <model.safetensors> [--layer N] [--rows R]  (any CUDA device)
-> inserts the rows into ../tables/main_<tag>.tex (end of the 4- and 8-bit groups), writes the mean SQNR of every format to ../tables/ggmlvals_<tag>.tex"""
import os, argparse, warnings, numpy as np
warnings.filterwarnings("ignore")
from make_results import select, load, sci
from ggml_quants import q4_k, sqnr
from bsmf import ggml_q4_0, ggml_q8_0
HERE = os.path.dirname(os.path.abspath(__file__))
# (name in the table, group = weight width, quantizer, bits per weight, macro of the mean SQNR)
FORMATS = [("llama.cpp Q4\\_0 (block 32, FP16 scale)", 4, lambda W: ggml_q4_0(W)[0], 4.5, "ggQfourZero"), ("llama.cpp Q4\\_K (blocks 32 in 256, 6-bit scale and min)", 4, q4_k, 4.5, "ggQfourK"),
           ("llama.cpp Q8\\_0 (block 32, FP16 scale)", 8, lambda W: ggml_q8_0(W)[0], 8.5, "ggQeightZero")]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("model"); ap.add_argument("--layer", type=int, default=None); ap.add_argument("--rows", type=int, default=1024); a = ap.parse_args()
    idx, names = select(a.model, a.layer); Ws = load(a.model, names, a.rows or None, idx)
    path = os.path.join(HERE, "..", "tables", f"main_{a.tag}.tex"); lines = [l for l in open(path).read().split("\n") if "llama.cpp" not in l]; macros = ""
    for lab, w, f, bits, macro in FORMATS:
        Q = [f(W) for W in Ws]; s = [sqnr(W, q) for W, q in zip(Ws, Q)]; mse = np.mean([np.mean((W - q) ** 2) for W, q in zip(Ws, Q)])
        row = f"{lab} & {bits:.3f} & " + " & ".join(f"{v:.2f}" for v in s) + f" & {np.mean(s):.2f} & {sci(mse)} \\\\"
        # insert at the end of the group of width w: the groups of the table (4, 6, 8 bit) end at the \midrule lines after the first and at the \bottomrule
        ends = [i for i, l in enumerate(lines) if l.startswith("\\midrule")][1:] + [i for i, l in enumerate(lines) if l.startswith("\\bottomrule")][:1]
        if len(ends) != 3: raise SystemExit(f"{path}: expected three groups (4, 6, 8 bit), found {len(ends)}")
        lines.insert(ends[{4: 0, 8: 2}[w]], row)
        macros += f"\\newcommand{{\\{macro}}}{{{np.mean(s):.2f}}}\n"
    open(path, "w").write("\n".join(lines)); open(os.path.join(HERE, "..", "tables", f"ggmlvals_{a.tag}.tex"), "w").write(macros); print(macros)

if __name__ == "__main__":
    main()
