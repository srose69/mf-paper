# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Tables and macros of the SwiGLU study from ../data/swiglu_<tag>.json (swiglu_one.py): ../tables/swistats_<tag>.tex, swiglu_<tag>.tex, swivals_<tag>.tex (only the macros the paper reads). Usage: python3 mk_swiglu.py <tag>; then python3 fmt_tables.py."""
import os, sys, json
from swiglu_defs import KINDS, GROUPS, WBITS, OUT, OUTPUTS
HERE = os.path.dirname(os.path.abspath(__file__)); tag = sys.argv[1] if len(sys.argv) > 1 else "qwen"
R = json.load(open(os.path.join(HERE, "..", "data", f"swiglu_{tag}.json")))
r = lambda kind, s, st: R[f"{kind}|{'|'.join(s)}"][st]
m = []
def put(n, v, f=".1f"): m.append(f"\\newcommand{{\\{n}}}{{{format(v, f)}}}")
# statistics of the tensors of the chain
s = "\\begin{tabular}{l rr rr rr rr r}\n\\toprule\n & \\multicolumn{2}{c}{input $n$} & \\multicolumn{2}{c}{gate output} & \\multicolumn{2}{c}{SwiGLU product} & \\multicolumn{2}{c}{down output} & peak \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
s += "Input & kurt. & max & kurt. & max & kurt. & max & kurt. & max & share \\\\\n\\midrule\n"
for k in KINDS:
    st = R["stats"][k]; s += k + " & " + " & ".join(f"{st[t]['kurt']:.1f} & {st[t]['amax']:.0f}" for t in ("n", "yg", "a", "yd")) + f" & {st['n_peak']:.2f} \\\\\n"
open(os.path.join(HERE, "..", "tables", f"swistats_{tag}.tex"), "w").write(s + "\\bottomrule\n\\end{tabular}\n")
# SQNR along the chain
s = ("\\begin{tabular}{l l rrr rrr rr r}\n\\toprule\n & & \\multicolumn{3}{c}{white} & \\multicolumn{3}{c}{worst} & chan & massive & worst \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
     "Weights + activations & output & gate & SwiGLU & down & gate & SwiGLU & down & down & down & 99.9\\,\\% quantile \\\\\n\\midrule\n")
for gi, schs in enumerate(GROUPS.values()):
    if gi: s += "\\midrule\n"
    for sc in sorted(schs, key=lambda x: (WBITS[x[0]], r("worst", x, "yd")["sqnr"])):
        s += f"{sc[0]} + {sc[1]} & {sc[2]} & " + " & ".join(f"{r(k, sc, t)['sqnr']:.1f}" for k in ("white", "worst") for t in ("yg", "a", "yd")) + f" & {r('chan', sc, 'yd')['sqnr']:.1f} & {r('massive', sc, 'yd')['sqnr']:.1f} & {r('worst', sc, 'yd')['p999']:.2f} \\\\\n"
open(os.path.join(HERE, "..", "tables", f"swiglu_{tag}.tex"), "w").write(s + "\\bottomrule\n\\end{tabular}\n")
# macros
gn = R["gain"]; put("swGainLo", gn["p5"], ".2f"); put("swGainHi", gn["p95"], ".2f"); put("swGainMin", gn["min"], ".2f"); put("swGainMax", gn["max"], ".2f"); put("swColGate", gn["colnorm_gate"], ".1f"); put("swColUp", gn["colnorm_up"], ".1f")
put("swKurtAWhite", R["stats"]["white"]["a"]["kurt"], ".0f"); put("swAmaxAWhite", R["stats"]["white"]["a"]["amax"], ".0f")
put("swKurtNChan", R["stats"]["chan"]["n"]["kurt"], ".0f"); put("swKurtNWorst", R["stats"]["worst"]["n"]["kurt"], ".0f"); put("swPeakChan", 100 * R["stats"]["chan"]["n_peak"], ".0f"); put("swPeakWorst", 100 * R["stats"]["worst"]["n_peak"], ".0f")
# SQNR of the schemes quoted in the text: macro sw<scheme><input><stage>
NM = {"FourA": ("BSMF4 b8", "MF8-A", "MF16-A"), "FourQ": ("BSMF4 b8", "MF8-Q", "MF16"), "FourK": ("Q4_K", "Q8_1", "BF16"), "FourNV": ("NVFP4", "E4M3", "BF16"), "FourMX": ("MXFP4", "E4M3", "BF16"),
      "EightA": ("BSMF8 b16", "MF8-A", "MF16-A"), "EightQ": ("BSMF8 b16", "MF8-Q", "MF16"), "EightK": ("Q8_0", "Q8_1", "BF16"), "EightMX": ("MXFP8", "E4M3", "BF16")}
STAGE = {"Gate": "yg", "Swi": "a", "Down": "yd"}; WD = (("worst", "Down"),)
USED = {"FourA": (("white", "Gate"), ("white", "Swi"), ("white", "Down"), ("worst", "Down")), "FourQ": WD, "FourK": WD, "FourNV": WD, "FourMX": WD,
        "EightA": (("white", "Down"), ("worst", "Gate"), ("worst", "Swi"), ("worst", "Down")), "EightQ": (("white", "Down"), ("worst", "Gate"), ("worst", "Swi"), ("worst", "Down")), "EightK": WD, "EightMX": WD}
for nm, cells in USED.items():
    for kind, stage in cells: put(f"sw{nm}{kind.title()}{stage}", r(kind, NM[nm], STAGE[stage])["sqnr"])
for o, on in zip(OUTPUTS, ("Exact", "BF", "MFs", "MFd")): put(f"swoEightA{on}", R[f"worst|out|{OUT[0]}|{OUT[1]}|{o}"]["sqnr"])
open(os.path.join(HERE, "..", "tables", f"swivals_{tag}.tex"), "w").write("\n".join(m) + "\n"); print(len(m), "macros")
