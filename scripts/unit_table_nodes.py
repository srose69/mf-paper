# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Node sets of the formats compared at a tensor scale (no side effects): FORMATS = [(name, width, ascending non-negative nodes)]."""
import formats as F
from bsmf_bytes import element_table

H_EXP = {4: 1, 6: 3, 8: 5, 16: 13}                         # format-wide lattice exponent h (value = K * 2^-h)
def mf_nodes(n): return element_table(n).astype(float) * 2.0 ** -H_EXP[n]

fp = lambda e, m, bias, inf=False, nan_top=False: F.fp_nodes(e, m, bias, inf, nan_top)
FORMATS = [("FP4 E2M1", 4, fp(2, 1, 1)), ("MF4-U", 4, mf_nodes(4)),
           ("FP6 E2M3", 6, fp(2, 3, 1)), ("FP6 E3M2", 6, fp(3, 2, 3)), ("MF6-U", 6, mf_nodes(6)),
           ("FP8 E4M3", 8, fp(4, 3, 7, False, True)), ("FP8 E5M2", 8, fp(5, 2, 15, True)), ("MF8-U", 8, mf_nodes(8)),
           ("posit8 es=0", 8, F.posit_nodes(8, 0)), ("posit8 es=1", 8, F.posit_nodes(8, 1)), ("posit8 es=2", 8, F.posit_nodes(8, 2)),
           ("BF16", 16, fp(8, 7, 127, True)), ("FP16", 16, fp(5, 10, 15, True)), ("posit16 es=1", 16, F.posit_nodes(16, 1)), ("posit16 es=2", 16, F.posit_nodes(16, 2)), ("MF16-U", 16, mf_nodes(16))]
