# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Narrow-multiplier and accumulator tables for the MF-U element tables and the BSMF dot-product bounds.
Usage: python3 arith_table.py  -> ../tables/accum.tex, ../tables/bounds.tex and console output"""
import os, math
from bsmf_bytes import SCALE, LAYOUT, element_table
TABLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")
def table(n):
    H, R = (32, 1024) if n == 16 else LAYOUT[n]; K = element_table(n).reshape(H, R)      # A[g]: first node of range g, D[g]: its step
    return H, R, (K[:, 1] - K[:, 0]).tolist(), K[:, 0].tolist()
def ctz(v): return (v & -v).bit_length() - 1
rows = ["\\begin{tabular}{lrrrrrr}\n\\toprule\nFormat & $H\\times R$ & $K_{\\max}$ & $\\max|z|$ & $B(4096)$ & exact in int32 up to & exact in int64 up to \\\\\n\\midrule\n"]
info = {}
for n in (4, 6, 8, 16):
    H, R, D, A = table(n); kmax = R * sum(D) - D[-1]; zmax = 0
    for g in range(H):
        s = ctz(A[g] | D[g]); zmax = max(zmax, (A[g] >> s) + (R - 1) * (D[g] >> s))
    B = 1 + math.ceil(math.log2(4096 * kmax ** 2 + 1)); n32 = (2 ** 31 - 1) // kmax ** 2; n64 = (2 ** 63 - 1) // kmax ** 2
    f = lambda v: f"{v:,}".replace(",", "\\,")
    rows.append(f"MF{n}-U & ${H}\\times{R}$ & {f(kmax)} & {zmax} & {B} & {f(n32)} & {f(n64)} \\\\\n"); info[n] = (kmax, zmax, B)
    print(f"MF{n}: Kmax {kmax} max|z| {zmax} B(4096) {B} Nmax32 {n32} Nmax64 {n64}")
rows.append("\\bottomrule\n\\end{tabular}\n"); open(os.path.join(TABLES, "accum.tex"), "w").write("".join(rows))
# BSMF weights times MF8-A activations (blocks of 32 with a scale mu 2^x, mu <= 15, x <= 15): the weighted block sums, the activation block, the row of N elements, then Q_a and the mantissa of t
Qmax = int(SCALE[-1]); KX = info[8][0]; print("Qmax", Qmax, "log2 %.2f" % math.log2(Qmax))
rows = ["\\begin{tabular}{lrrrrrr}\n\\toprule\nWeights & $d_j$ & $T_ad_j$ & activation block, $\\times\\mu2^{\\xi}$ & row sum, $N=4096$ & $\\times Q_a$ & signed bits with $\\mu_t$ \\\\\n\\midrule\n"]
for n, b in ((4, 8), (4, 16), (6, 16), (8, 16), (8, 32)):
    K = info[n][0]; d = b * K * KX; p = d * 256; blk = (32 // b) * p * 15 * 2 ** 15; row = blk * (4096 // 32); q = row * Qmax; full = q * 2 ** 24
    rows.append(f"BSMF{n}, block {b} & $2^{{{math.log2(d):.1f}}}$ & $2^{{{math.log2(p):.1f}}}$ & $2^{{{math.log2(blk):.1f}}}$ & $2^{{{math.log2(row):.1f}}}$ & $2^{{{math.log2(q):.1f}}}$ & {math.ceil(math.log2(full)) + 1} \\\\\n")
    print(n, b, "d_j 2^%.1f  T d_j 2^%.1f  block 2^%.1f  row 2^%.1f  xQ 2^%.1f  total 2^%.1f" % (math.log2(d), math.log2(p), math.log2(blk), math.log2(row), math.log2(q), math.log2(full)))
rows.append("\\bottomrule\n\\end{tabular}\n"); open(os.path.join(TABLES, "bounds.tex"), "w").write("".join(rows))
