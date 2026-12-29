# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Value sets of the reference formats: binary floating point (IEEE and OCP definitions) and posits."""
import numpy as np

def fp_nodes(e_bits, m_bits, bias, has_inf, nan_top_mant_only=False):
    """Non-negative finite values of a binary FP format, ascending. has_inf: the top exponent is reserved (IEEE style).
    nan_top_mant_only: only the all-ones code is NaN (OCP E4M3); otherwise the top exponent holds finite values (E2M1, E2M3, E3M2)."""
    vals = set(); top = 2 ** e_bits - 1
    for E in range(2 ** e_bits):
        for M in range(2 ** m_bits):
            if has_inf and E == top: continue
            if nan_top_mant_only and E == top and M == 2 ** m_bits - 1: continue
            vals.add(M / 2 ** m_bits * 2.0 ** (1 - bias) if E == 0 else (1 + M / 2 ** m_bits) * 2.0 ** (E - bias))
    return np.array(sorted(vals))

def posit_nodes(n, es):
    """Non-negative values of the posit<n, es> format (Gustafson), ascending, zero included; the code 10...0 (NaR) is not a value.
    value = useed^k 2^e (1 + f), useed = 2^(2^es), regime k from the run of equal bits after the sign."""
    out = [0.0]
    for c in range(1, 2 ** (n - 1)):
        bits = [(c >> i) & 1 for i in range(n - 2, -1, -1)]                       # the n-1 bits after the sign, MSB first
        r0 = bits[0]; m = 1
        while m < len(bits) and bits[m] == r0: m += 1
        k = m - 1 if r0 == 1 else -m; rest = bits[m + 1:]                          # skip the terminating bit
        e = 0
        for i in range(es): e = 2 * e + (rest[i] if i < len(rest) else 0)
        frac = rest[es:]; f = sum(b * 2.0 ** -(i + 1) for i, b in enumerate(frac))
        out.append((2.0 ** (2 ** es)) ** k * 2.0 ** e * (1 + f))
    return np.array(sorted(out))
