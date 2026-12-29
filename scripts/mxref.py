# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Reference block-scaled 4-bit schemes: MXFP4 and NVFP4; byte-exact packing.

Element grid: E2M1 (FP4) magnitudes by code 0..7 = 0, .5, 1, 1.5, 2, 3, 4, 6.
  MXFP4 (OCP MX v1.0): block 32, scale E8M0 = 2^(floor(log2 amax) - 2), elements E2M1, round to nearest even, saturate.
  NVFP4:               block 16, scale E4M3 (positive, round to nearest even), plus one FP32 tensor scale
                       ts = amax / (6 * 448); element = E2M1 of x / (s_block * ts).
Byte layout used here: two elements per byte, element 2j in the low nibble (bit 3 of a nibble is the sign),
scales as separate byte arrays (one byte per block), element data and scale data each start on a 16-byte boundary.

Usage: python3 mxref.py selftest
"""
import sys, math
import numpy as np

MAG = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])                       # E2M1 magnitudes by code
MID = (MAG[1:] + MAG[:-1]) / 2

# ---------------------------------------------------------------- element rounding
def e2m1_code(x, tie="even"):
    """Nibble (sign<<3 | magnitude code) of x, saturating at 6. tie: 'even' (IEEE RNE) or 'zero' (MF RN-TZ)."""
    ax = np.abs(x); lo = np.searchsorted(MID, ax, side="left")      # ax == MID[i] -> lower node i
    if tie == "even":
        on = (lo < 7) & (ax == MID[np.minimum(lo, 6)]) & (lo % 2 == 1)  # tie and lower code odd -> take the upper node
        lo = np.where(on, lo + 1, lo)
    return (lo | np.where(np.signbit(x), 8, 0)).astype(np.uint8)

def e2m1_value(nib):
    v = MAG[nib & 7]
    return np.where(nib & 8, -v, v)

# ---------------------------------------------------------------- scale formats
def e4m3_nodes():
    """Positive finite E4M3 values by code 0..126 (code 127 is NaN)."""
    c = np.arange(127); e, m = c >> 3, c & 7
    return np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e.astype(float) - 7))
E4M3 = e4m3_nodes()

def round_nodes(v, nodes, tie="even"):
    """Code of the node nearest to v >= 0 (nodes increasing, code = index); ties to even code or to the smaller one."""
    mid = (nodes[1:] + nodes[:-1]) / 2; lo = np.searchsorted(mid, v, side="left")
    if tie == "even":
        on = (lo < len(mid)) & (v == mid[np.minimum(lo, len(mid) - 1)]) & (lo % 2 == 1)
        lo = np.where(on, lo + 1, lo)
    return lo

def mf_scale_nodes(H=32, R=8, s=2):
    """Unsigned 8-bit scale lattice: 256 magnitudes, K = A[G] + J*D[G], D[G] = 2^(max(0, G-1) // s) (for s = 2 the first three groups have D = 1)."""
    A, D = [0], []
    for g in range(H):
        d = 2 ** (max(0, g - 1) // s); D.append(d); A.append(A[g] + R * d)
    return np.array([A[g] + j * D[g] for g in range(H) for j in range(R)], dtype=np.float64)
SCALE_MF8 = mf_scale_nodes()

# ---------------------------------------------------------------- block schemes: each returns (nibbles, scale bytes, dequantized, aux)
def blocks_of(x, b):
    n = x.size // b * b
    return x[:n].reshape(-1, b)

def mxfp4(x, b=32, tie="even"):
    xb = blocks_of(x, b); am = np.abs(xb).max(axis=1)
    m, e = np.frexp(np.where(am > 0, am, 1.0)); exp = np.clip(e - 1 - 2, -127, 127)       # floor(log2 amax) - emax_elem
    scale = 2.0 ** exp; code = (exp + 127).astype(np.uint8)
    nib = e2m1_code(xb / scale[:, None], tie)
    return nib, code, e2m1_value(nib) * scale[:, None], {"sat": np.abs(xb / scale[:, None]) > 6}

def nvfp4(x, b=16):
    xb = blocks_of(x, b); am = np.abs(xb).max(axis=1); ts = np.float32(np.abs(xb).max() / (6 * 448))
    ideal = am / 6 / ts
    code = np.minimum(round_nodes(ideal, E4M3, "even"), 126).astype(np.uint8)
    sb = E4M3[code] * np.float64(ts)
    ok = sb > 0
    y = np.where(ok[:, None], xb / np.where(ok, sb, 1)[:, None], 0.0)
    nib = e2m1_code(y, "even")
    return nib, code, e2m1_value(nib) * sb[:, None], {"ts": ts, "sat": np.abs(y) > 6}

# ---------------------------------------------------------------- bytes
def pack_nibbles(nib):
    f = nib.reshape(-1).astype(np.uint8)
    assert f.size % 2 == 0
    return (f[0::2] | (f[1::2] << 4)).astype(np.uint8)

def unpack_nibbles(by):
    out = np.empty(by.size * 2, np.uint8); out[0::2] = by & 15; out[1::2] = by >> 4
    return out

def aligned(nbytes, a=16):
    return (nbytes + a - 1) // a * a

def stored_bytes(n, b, extra):
    """Element bytes + scale bytes (+ tensor scale), each region padded to 16."""
    return aligned(n // 2) + aligned(n // b) + extra

# ---------------------------------------------------------------- self test
def scalar_e2m1(v, tie):
    """Independent scalar reference: nearest magnitude by explicit comparison."""
    s = 8 if math.copysign(1, v) < 0 else 0; a = abs(v)
    best = min(range(8), key=lambda k: (abs(a - MAG[k]), (k % 2) if tie == "even" else k))   # tie: even code / smaller
    return s | best

def selftest():
    rng = np.random.default_rng(1); ok = True
    def check(c, msg):
        nonlocal ok
        if not c: ok = False
        print(("ok   " if c else "FAIL ") + msg)
    # hand-computed element codes (E2M1: 0.5->1, 1->2, 1.5->3, 2->4, 3->5, 4->6, 6->7; sign = bit 3)
    hand = {0.5: 1, 1.0: 2, 1.5: 3, 2.0: 4, 3.0: 5, 4.0: 6, 6.0: 7, -0.5: 9, -6.0: 15, 0.0: 0, 7.0: 7, 0.74: 1, 0.76: 2}
    check(all(int(e2m1_code(np.array([k]))[0]) == v for k, v in hand.items()), "E2M1 codes of hand-computed values (incl. saturation 7 -> 6)")
    # ties: 0.25 between 0 (code 0) and .5 (code 1): even -> 0; 0.75 between code 1 and 2: even -> 2; 5 between 3 (code 5) and 4 (code 6): even -> 4
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    check(list(e2m1_code(ties, "even")) == [0, 2, 2, 4, 4, 6, 6], "round-to-nearest-even ties: " + str([int(v) for v in e2m1_code(ties, 'even')]))
    check(list(e2m1_code(ties, "zero")) == [0, 1, 2, 3, 4, 5, 6], "RN-TZ ties go to the smaller magnitude: " + str([int(v) for v in e2m1_code(ties, 'zero')]))
    # vector path against the scalar reference
    x = np.concatenate([rng.standard_normal(100000) * 3, rng.integers(-24, 25, 50000) / 8.0])
    for tie in ("even", "zero"):
        check(all(int(a) == scalar_e2m1(float(v), tie) for a, v in zip(e2m1_code(x, tie), x)), f"vector E2M1 rounding == scalar reference ({tie}), 150000 values")
    # E4M3 nodes
    check(E4M3[0] == 0 and E4M3[1] == 2.0 ** -9 and E4M3[126] == 448 and E4M3[8] == 2.0 ** -6, "E4M3 nodes: min subnormal 2^-9, min normal 2^-6, max 448")
    # nibble packing
    nib = rng.integers(0, 16, 4096).astype(np.uint8); by = pack_nibbles(nib)
    check(by.size == 2048 and np.array_equal(unpack_nibbles(by), nib) and by[0] == (nib[0] | nib[1] << 4), "nibble pack/unpack round trip, low nibble first")
    # block byte counts
    n = 1 << 20
    check(stored_bytes(n, 32, 0) == n // 2 + n // 32, f"MXFP4 bytes {stored_bytes(n,32,0)} = n/2 + n/32 (4.25 bit/element)")
    check(stored_bytes(n, 16, 4) == n // 2 + n // 16 + 4, f"NVFP4 bytes {stored_bytes(n,16,4)} = n/2 + n/16 + 4 (4.5 bit/element)")
    check(32 * 4 // 8 == 16, "a block of 32 four-bit elements is exactly one 128-bit load")
    # full-scheme round trip through bytes
    w = (rng.laplace(size=(64, 256)) * rng.lognormal(0, .5, (64, 1))).astype(np.float32).reshape(-1)
    for name, f in (("MXFP4", lambda: mxfp4(w)), ("NVFP4", lambda: nvfp4(w))):
        nib, code, deq, _ = f()
        check(np.array_equal(unpack_nibbles(pack_nibbles(nib)), nib.reshape(-1)), f"{name}: element bytes round trip")
    # MXFP4 scale byte: E8M0 of amax in [4, 8) is 2^0 (code 127)
    blk = np.zeros(32, np.float32); blk[0] = 5.0
    check(int(mxfp4(blk)[1][0]) == 127, "E8M0 byte of a block with amax 5 is 127 (2^0)")
    check(float(mxfp4(blk)[2][0, 0]) == 4.0, "amax 5 -> scale 1 -> E2M1 tie 5 -> 4 (even); element 4.0 (documents the MXFP4 clipping region)")
    blk[0] = 7.0
    check(float(mxfp4(blk)[2][0, 0]) == 6.0, "amax 7 saturates to 6 (clipping of the top of [6, 8))")
    print("ALL OK" if ok else "FAILURES"); return ok

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] != "selftest":
        print(__doc__); sys.exit(2)
    sys.exit(0 if selftest() else 1)
