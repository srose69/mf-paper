# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Independent check of the C++ decoder: every code of every format, decoded in Python from the definitions of the paper
(K = A[G] + J*D[G]; profile U: K = m + max(0, m - m0)), against tests/dump_codes.cpp.
Every code decodes to a finite integer, so no code of an MF format is an infinity or a NaN.
Usage (repository root): make crosscheck, i.e.
  make tests/dump_codes && ./tests/dump_codes > tests/codes.txt && python3 paper/scripts/crosscheck.py tests/codes.txt"""
import sys
# order of the Format enum: MF4_Q, MF4_U, MF6_Q, MF6_U, MF8_Q, MF8_U, MF16_Q, MF16_U
W = [4, 4, 6, 6, 8, 8, 16, 16]; R = [2, 2, 4, 4, 8, 8, 1024, 1024]; H = [4, 4, 8, 8, 16, 16, 32, 32]
HEXP = [2, 1, 5, 3, 8, 5, 14, 13]
D_Q = {0: [1, 2, 5, 12], 2: [1, 2, 2, 3, 4, 7, 12, 28], 4: [1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 8, 11, 16, 27, 64],
       6: [1] * 9 + [2] * 8 + [4] * 15}
def K_of(f, m):
    if f % 2 == 1:                                          # profile U
        m0 = 2 ** (W[f] - 2) + R[f]
        return m + max(0, m - m0)
    D = D_Q[f]; A = [0]
    for g in range(len(D) - 1): A.append(A[g] + R[f] * D[g])
    return A[m // R[f]] + (m % R[f]) * D[m // R[f]]
if len(sys.argv) != 2:
    print(__doc__); sys.exit(2)
bad = n = 0
for line in open(sys.argv[1]):
    f, c, neg, I, h = map(int, line.split())
    m = c & (2 ** (W[f] - 1) - 1); s = c >> (W[f] - 1); K = K_of(f, m)
    ok = neg == s and I == (-K if s else K) and h == HEXP[f]
    bad += not ok; n += 1
    if not ok and bad < 10: print("mismatch", f, hex(c), I, K, h)
print(f"{n} codes compared, {bad} mismatches")
sys.exit(bad != 0)
