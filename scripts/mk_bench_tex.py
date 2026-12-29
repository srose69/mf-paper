# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""LaTeX tables and macros of the kernel measurements (tests/bench_bsmf, tests/bench_bsmf_cuda): GPU table from ../data/bench_bsmf_cuda.txt, CPU table from ../data/bench_bsmf_cpu.txt (M = 14336 rows, K = 4096), and the
macros of the throughput quoted in the text from these two files and from bench_bsmf_cuda_static.txt, bench_bsmf_cpu_static.txt (static activation scale). The best entry of every column is underlined by fmt_tables.py.
Usage: python3 mk_bench_tex.py; then python3 fmt_tables.py -> ../tables/bench_gpu.tex, bench_cpu.tex, kernvals.tex"""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "data"); TABLES = os.path.join(HERE, "..", "tables")
GPU = r"BSMF(\d) b(\d+)\s+(\d+)\s+(\d+)\s+4096\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"                       # scheme, rows M, tokens N, K = 4096, time, GB/s, Gop/s
CPU = r"BSMF(\d) b(\d+)\s+x \w+\s+(\d+)\s+(\d+)\s+4096\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"       # the CPU lines have the activation format and the block size in addition
READ_BW = 148                                                                                         # measured read bandwidth of the Tesla P4 in GB/s (caption of the GPU table)

def rows(name, pat):
    """{(weight bits, block, M, N): (time, GB/s, Gop/s)} of a benchmark file."""
    out = {}
    for l in open(os.path.join(DATA, name)):
        m = re.match(pat, l)
        if m: w, b, M, N, t, gb, go = m.groups(); out[(int(w), int(b), int(M), int(N))] = (float(t), float(gb), float(go))
    return out
def table(head, names, cols, align):
    """cols: list of columns of numbers (the styling is done by fmt_tables.py)."""
    s = "\\begin{tabular}{" + align + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n"
    for i, n in enumerate(names):
        s += n + "".join(f" & {c[i]:.0f}" for c in cols) + " \\\\\n"
    return s + "\\bottomrule\n\\end{tabular}\n"

M = 14336
cfg = ((4, 8), (4, 16), (4, 32), (6, 16), (6, 32)); cfgc = ((4, 8), (4, 16), (4, 32), (6, 16), (6, 32), (8, 16), (8, 32))
gd = rows("bench_bsmf_cuda.txt", GPU); cd = rows("bench_bsmf_cpu.txt", CPU)
cols = [[gd[(w, b, M, 1)][1] for w, b in cfg]] + [[gd[(w, b, M, n)][2] for w, b in cfg] for n in (2, 4, 8, 64, 512)]
open(os.path.join(TABLES, "bench_gpu.tex"), "w").write(table("Scheme & \\multicolumn{1}{c}{GB/s} & \\multicolumn{5}{c}{Gop/s} \\\\\n\\cmidrule(lr){2-2}\\cmidrule(lr){3-7}\n & $N=1$ & $N=2$ & $N=4$ & $N=8$ & $N=64$ & $N=512$", [f"BSMF{w}, block {b}" for w, b in cfg], cols, "lrrrrrr"))
cols = [[cd[(w, b, M, 1)][1] for w, b in cfgc]] + [[cd[(w, b, M, n)][2] for w, b in cfgc] for n in (4, 16, 64, 512)]
open(os.path.join(TABLES, "bench_cpu.tex"), "w").write(table("Scheme & \\multicolumn{1}{c}{GB/s} & \\multicolumn{4}{c}{Gop/s} \\\\\n\\cmidrule(lr){2-2}\\cmidrule(lr){3-6}\n & $N=1$ & $N=4$ & $N=16$ & $N=64$ & $N=512$", [f"BSMF{w}, block {b}" for w, b in cfgc], cols, "lrrrrr"))
print(open(os.path.join(TABLES, "bench_gpu.tex")).read()); print(open(os.path.join(TABLES, "bench_cpu.tex")).read())

# macros of the text: Top/s at N = 512 (best block size of the weight width 4 on the CPU, best kernel on the GPU) and the read rate at N = 1 as a share of the measured bandwidth
gs = rows("bench_bsmf_cuda_static.txt", GPU); cs = rows("bench_bsmf_cpu_static.txt", CPU)
kread = max(gd[(4, b, M, 1)][1] for _, b in cfg[:3]); ktops = max(gd[(w, b, M, 512)][2] for w, b in cfg) / 1000; kcpu = max(cd[(4, b, M, 512)][2] for _, b in cfgc[:3]) / 1000
kstat = max(gs[(w, b, M, 512)][2] for w, b in cfg) / 1000; kcpus = max(cs[(4, b, M, 512)][2] for _, b in cfgc[:3]) / 1000
open(os.path.join(TABLES, "kernvals.tex"), "w").write(f"\\newcommand{{\\kReadPct}}{{{100 * kread / READ_BW:.0f}}}\n\\newcommand{{\\kGpuTops}}{{{ktops:.1f}}}\n\\newcommand{{\\kCpuTops}}{{{kcpu:.1f}}}\n\\newcommand{{\\kGpuTopsStatic}}{{{kstat:.1f}}}\n\\newcommand{{\\kCpuTopsStatic}}{{{kcpus:.1f}}}\n")
