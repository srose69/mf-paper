# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Numbers quoted in the text of the paper as LaTeX macros (only those mf.tex reads). Inputs: ../data/unit.json, q_table.json, real_unscaled_<tag>.json, act_dyn.json, wa_<tag>.json and the tables
../tables/numbers_<tag>.tex (make_results.py), main_<tag>.tex (make_results.py) and ggmlvals_<tag>.tex (main_ggml.py): run it after make_results.py and main_ggml.py, then fmt_tables.py.
Usage: python3 mk_text.py [tag]  (default qwen) -> ../tables/textvals_<tag>.tex"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..", "data"); T = os.path.join(HERE, "..", "tables"); tag = sys.argv[1] if len(sys.argv) > 1 else "qwen"
u = json.load(open(os.path.join(D, "unit.json"))); q = json.load(open(os.path.join(D, "q_table.json"))); r = json.load(open(os.path.join(D, f"real_unscaled_{tag}.json")))
ad = json.load(open(os.path.join(D, "act_dyn.json"))); w = json.load(open(os.path.join(D, f"wa_{tag}.json")))
KEY = {"FP4 E2M1": "FPfourEtwoMone", "MF4-U": "MFfourU", "MF4-Q": "MFfourQ", "FP6 E2M3": "FPsixEtwoMthree", "MF6-U": "MFsixU", "MF6-Q": "MFsixQ", "FP8 E4M3": "FPeightEfourMthree", "FP8 E5M2": "FPeightEfiveMtwo",
       "posit8 es=0": "PositEightZero", "posit8 es=1": "PositEightOne", "MF8-U": "MFeightU", "MF8-Q": "MFeightQ", "BF16": "BFsixteen", "FP16": "FPsixteen", "posit16 es=1": "PositSixteenOne", "MF16-U": "MFsixteenU"}
DENS = {"N(0,1)": "N", "GG": "Gg", "M1": "Mone", "M2": "Mtwo"}
out = []
def put(name, v, f=".1f"): out.append(f"\\newcommand{{\\{name}}}{{{v:{f}}}}")
def SQ(name, d):
    """SQNR of a format on a density: MF-Q rows come from q_table.json, the others from unit.json."""
    return q[f"{name[2:name.index('-')]}|{d}"]["sqnr"] if name.endswith("-Q") else u[name][d][0]
# formats without block scales: SQNR (sq) and distance to the optimum (gp) on a density
for pre, n, d in (("gp", "FP8 E4M3", "N(0,1)"), ("gp", "FP8 E5M2", "N(0,1)"), ("sq", "posit8 es=0", "N(0,1)"), ("gp", "posit8 es=0", "N(0,1)"), ("sq", "posit8 es=0", "M1"), ("gp", "posit8 es=0", "M1"), ("sq", "posit8 es=1", "M2"),
                  ("sq", "MF8-U", "N(0,1)"), ("sq", "BF16", "N(0,1)"), ("gp", "BF16", "N(0,1)"), ("sq", "FP16", "N(0,1)"), ("gp", "FP16", "N(0,1)"), ("sq", "posit16 es=1", "N(0,1)"), ("sq", "posit16 es=1", "M1"), ("sq", "posit16 es=1", "M2"), ("sq", "MF16-U", "N(0,1)")):
    put(pre + KEY[n] + DENS[d], u[n][d][0 if pre == "sq" else 1])
# the real tensors: mean SQNR of the formats and of the optimum of the width, and the gap of MF-Q to it
for n in ("FP4 E2M1", "MF4-U", "FP6 E2M3", "MF6-U", "FP8 E4M3", "posit8 es=0", "MF8-U", "MF4-Q", "MF6-Q", "MF8-Q"): put(f"rl{KEY[n]}", r["mean"][n])
for wd, nm in (("4", "Four"), ("6", "Six"), ("8", "Eight")): put(f"rlOpt{nm}", r["optimum"][wd])
for n, wd in (("MF4-Q", "4"), ("MF6-Q", "6"), ("MF8-Q", "8")): put(f"rg{KEY[n]}", r["optimum"][wd] - r["mean"][n])
# gap of MF-Q to the optimum of the width on the four densities
for nm_, w_ in (("Four", 4), ("Six", 6), ("Eight", 8), ("Sixteen", 16)):
    gaps = [q[f"{w_}|{d}"]["gap"] for d in DENS]; put(f"gqMax{nm_}", max(gaps))
    if w_ != 16: put(f"gqMin{nm_}", min(gaps))
put("qpEightMin", min(SQ("MF8-Q", d) - max(SQ(f"posit8 es={i}", d) for i in range(3)) for d in DENS)); put("qpEightMax", max(SQ("MF8-Q", d) - max(SQ(f"posit8 es={i}", d) for i in range(3)) for d in DENS))
put("dUfourGg", SQ("FP4 E2M1", "GG") - SQ("MF4-U", "GG")); put("dUsixGg", abs(SQ("FP6 E2M3", "GG") - SQ("MF6-U", "GG")), ".1f")
put("dUeightGgP", max(SQ(f"posit8 es={i}", "GG") for i in range(3)) - SQ("MF8-U", "GG")); put("dUsixteenGgP", max(SQ(f"posit16 es={i}", "GG") for i in (1, 2)) - SQ("MF16-U", "GG"))
put("dUfourN", SQ("FP4 E2M1", "N(0,1)") - SQ("MF4-U", "N(0,1)")); put("dUsixN", SQ("FP6 E2M3", "N(0,1)") - SQ("MF6-U", "N(0,1)"))
put("dUeightMtwoE", SQ("FP8 E4M3", "M2") - SQ("MF8-U", "M2")); put("dUeightMtwoP", max(SQ(f"posit8 es={i}", "M2") for i in range(3)) - SQ("MF8-U", "M2"))
put("dUsixteenMtwoP", max(SQ(f"posit16 es={i}", "M2") for i in (1, 2)) - SQ("MF16-U", "M2"))
# SQNR of activations (act_dyn.json): macro act<format>I (iid) and act<format>O (outlier channels)
AK = {"actBF": ("BF16", "I"), "actFPtwelve": ("FP12", "I"), "actFPeleven": ("FP11", "I"), "actMFeightAthirtytwo": ("MF8-A b32", "IO"), "actMFeightAsixteen": ("MF8-A b16", "IO"), "actMFeightAeight": ("MF8-A b8", "IO"),
      "actMFsixteenA": ("MF16-A b32", "IO"), "actMFsixteenAtok": ("MF16-A tok", "O"), "actMFeightQeight": ("MF8-Q b8", "IO")}
for nm, (k, sufs) in AK.items():
    for s in sufs: put(nm + s, ad["iid" if s == "I" else "outlier"][k])
put("dAvsQO", ad["outlier"]["MF8-A b32"] - ad["outlier"]["Q8_1"]); put("dAvsQIabs", abs(ad["iid"]["MF8-A b32"] - ad["iid"]["Q8_1"]))
put("dMFBFI", ad["iid"]["MF16-A b32"] - ad["iid"]["BF16"], ".0f"); put("dMFBFO", ad["outlier"]["MF16-A b32"] - ad["outlier"]["BF16"], ".0f")
# layer output (wa_<tag>.json): SQNR of the exact accumulator (X) and rounding losses
def wa(kind, cfg, wt, act, o="MF16"): return w[f"{kind}|{cfg}|{wt}|{act}|{o}"]
SETUP = {"AeightMX": ("W8A8", "MXFP8", "E4M3"), "AeightB": ("W8A8", "BSMF8 b16", "MF8-Q"), "AeightBU": ("W8A8", "BSMF8 b16", "MF8-U"), "AeightQ": ("W8A8", "Q8_0", "Q8_1"),
         "FeightMX": ("W4A8", "MXFP4", "E4M3"), "FeightNV": ("W4A8", "NVFP4", "E4M3"), "FeightQ": ("W4A8", "Q4_K", "Q8_1"), "FeightBd": ("W4A8", "BSMF4 b8", "MF8-A"), "AeightBd": ("W8A8", "BSMF8 b16", "MF8-A")}
XUSED = {"i": ("AeightMX", "AeightB", "AeightBU", "AeightQ", "FeightMX", "FeightNV", "FeightQ", "FeightBd", "AeightBd"), "o": ("AeightMX", "AeightB", "AeightBU", "AeightQ", "FeightNV", "FeightQ", "FeightBd", "AeightBd")}
for k, nms in XUSED.items():
    for nm in nms: put(f"wa{nm}{k}X", wa({"i": "iid", "o": "outlier"}[k], *SETUP[nm], "acc"))
rows_ = [k_[:-4] for k_ in w if k_.endswith("|acc")]                                                                  # every row of the layer-output table
put("waLossDynMax", max(w[r_ + "|acc"] - w[r_ + "|MF16d"] for r_ in rows_), ".2f")
losses = {k: [w[r_ + "|acc"] - w[r_ + "|MF16"] for r_ in rows_ if r_.startswith(k + "|")] for k in ("iid", "outlier")}
put("waLossBFOutMax", max(w[r_ + "|acc"] - w[r_ + "|BF16"] for r_ in rows_ if r_.startswith("outlier|")), ".2f")
put("waLossIidMax", max(losses["iid"]), ".2f"); put("waLossOutMin", min(losses["outlier"]), ".1f"); put("waLossOutMax", max(losses["outlier"]), ".1f")
put("waRoundBFloss", wa("iid", "W8A8", "BSMF8 b16", "MF8-A", "acc") - wa("iid", "W8A8", "BSMF8 b16", "MF8-A", "BF16"), ".2f")
put("waRoundExact", wa("iid", "W8A8", "BSMF8 b16", "MF8-A", "acc"), ".2f"); put("waRoundMF", wa("iid", "W8A8", "BSMF8 b16", "MF8-A", "MF16"), ".2f"); put("waRoundBF", wa("iid", "W8A8", "BSMF8 b16", "MF8-A", "BF16"), ".2f")
# block-scaled evaluation (make_results.py, main_ggml.py): the SQNR is read from the macros and the main table
def macro(path, n): return float(re.search(r"\\newcommand\{\\" + n + r"\}\{(-?[0-9.]+)\}", open(os.path.join(T, path)).read()).group(1))
def mac(n): return macro(f"numbers_{tag}.tex", n)
def gmac(n): return macro(f"ggmlvals_{tag}.tex", n)
for line in open(os.path.join(T, f"main_{tag}.tex")):
    c = [re.sub(r"\\(textbf|underline)|[{}]", "", x).strip() for x in line.rstrip().rstrip("\\").split(" & ")]
    if c[0].startswith("BSMF4, block 8"): rr = 100 * 10 ** (-float(c[-2]) / 20); put("reBSMFfourEight", rr, ".2f" if rr < 1 else ".1f")      # relative error of the mean SQNR of the row
put("dQfourK", mac("vBSMFfourEight") - gmac("ggQfourK")); put("dQeightZeroB", mac("vBSMFeightThirtytwo") - gmac("ggQeightZero"))
def times(better, worse): return 10 ** ((better - worse) / 10)          # ratio of the mean squared errors of two schemes on the same tensors, from the SQNR
put("xNVFPfour", times(mac("vBSMFfourEight"), mac("vNVFPfour"))); put("xQfourK", times(mac("vBSMFfourEight"), gmac("ggQfourK"))); put("xMXFPfour", times(mac("vBSMFfourSixteen"), mac("vMXFPfour")))
put("xMXFPsix", times(mac("vBSMFsixSixteen"), mac("vMXFPsix"))); put("xMXFPeight", times(mac("vBSMFeightSixteen"), mac("vMXFPeight")))
put("dEightCeil", mac("vBSMFeightSixteen") - mac("vMXFPeightCeil"))
open(os.path.join(T, f"textvals_{tag}.tex"), "w").write("\n".join(out) + "\n")
print(len(out), "macros")
