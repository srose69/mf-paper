# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""What the SwiGLU study is made of, shared by swiglu_one.py (computation), mk_swiglu.py (tables, macros) and fig_swiglu.py (figure); no heavy imports."""
KINDS = ["white", "chan", "massive", "worst"]            # the four inputs of the chain (swiglu_one.hard_acts)
# (weights, activations, outputs) of the schemes of the study, in the groups of the tables and the figure
GROUPS = {"W4A8": [("Q4_K", "Q8_1", "BF16"), ("MXFP4", "E4M3", "BF16"), ("NVFP4", "E4M3", "BF16"), ("BSMF4 b8", "MF8-Q", "MF16"), ("BSMF4 b8", "MF8-A", "MF16-A")],
          "W8A8": [("Q8_0", "Q8_1", "BF16"), ("MXFP8", "E4M3", "BF16"), ("BSMF8 b16", "MF8-Q", "MF16"), ("BSMF8 b16", "MF8-A", "MF16-A")]}
SCHEMES = [s for g in GROUPS.values() for s in g]
WBITS = {"Q4_K": 4.5, "MXFP4": 4.25, "NVFP4": 4.5, "BSMF4 b8": 4.5, "Q8_0": 8.5, "MXFP8": 8.25, "BSMF8 b16": 8.25}      # bits per weight of these formats, scales included (BITS of wa_eval.py)
OUT = ("BSMF8 b16", "MF8-A")                             # the scheme whose output formats are compared (input worst): exact accumulator, BF16, MF16 with a static scale, MF16-A
OUTPUTS = ("exact", "BF16", "MF16", "MF16-A")
