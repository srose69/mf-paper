# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""BSMF byte format: encoder, decoder, exact integer value of every element, layout checks.

Per tensor (rows x cols, blocks of b along cols), element width n in {4, 6, 8}:
  value(element) = (+/-) K[idx] * T[k_block] * Q[c_row] * t / 256
    K[idx]   integer node of the element table (idx = n-1 magnitude bits, sign in the top bit of the code)
    T[k]     16-entry integer table of the relative block code (4 bit):  T[k] = round(256 * 2^(-q k / 60)), a range of q / 4 octaves (q: header, chosen per tensor)
    Q[c]     256-entry integer lattice of the row scale (8 bit)
    t        float32 tensor scale (header)
  The element table is K[g*R + j] = A[g] + j*D[g] with D[g] = 1 for g <= H/2 and 2 above (H = 2^(n-1)/R groups of R codes).
  All three factors are integers, so a dot product of two BSMF rows is an exact integer sum.

Memory layout (little endian, every region starts on a 16-byte boundary):
  header   : 'BSMF', n, b, q (u8 each), 0, rows u32, cols u32, t f32                 (padded to 16)
  rowcode  : rows bytes                                                               (padded to 16)
  relcode  : per row ceil(cols/b) nibbles, low nibble first, row stride padded to 16 bytes
  elements : per row cols*n bits, dense little-endian stream (n=4: low nibble first), row stride padded to 16 bytes
Usage: python3 bsmf_bytes.py selftest
"""
import struct, sys
import numpy as np
from mxref import mf_scale_nodes, aligned
from bsmf import rel_table, rel_codes, bsmf, finite_weights, row_floor
from schemes import block_ideal

SCALE = mf_scale_nodes().astype(np.int64)                      # Q[c], 256 positive-or-zero integers
LAYOUT = {4: (4, 2), 6: (8, 4), 8: (16, 8)}                    # H groups, R codes per group

def element_table(n):
    """Integer node K of every magnitude code of the profile-U element table; n = 16 (MF16-U, H = 32, R = 1024) is not a BSMF width."""
    H, R = (32, 1024) if n == 16 else LAYOUT[n]; A = [0]; D = [1 if g <= H // 2 else 2 for g in range(H)]
    for g in range(H - 1): A.append(A[g] + R * D[g])
    return np.array([A[g] + j * D[g] for g in range(H) for j in range(R)], dtype=np.int64)

def pack_bits(vals, n):
    """Dense little-endian stream of n-bit values (vals: 1-D uint)."""
    bits = np.zeros(len(vals) * n, np.uint8)
    for j in range(n): bits[j::n] = (vals >> j) & 1
    pad = (-len(bits)) % 8
    bits = np.r_[bits, np.zeros(pad, np.uint8)]
    return np.packbits(bits, bitorder="little")

def unpack_bits(by, n, count):
    bits = np.unpackbits(by, bitorder="little")[:count * n].reshape(count, n)
    return (bits.astype(np.int64) << np.arange(n)).sum(axis=1)

def encode(W, b, n):
    rows, cols = W.shape; assert cols % b == 0
    Kt = element_table(n); top = Kt[-1]
    ideal = block_ideal(finite_weights(W), b) * 6.0 / top        # amax / K_top
    Rrow = row_floor(ideal.max(axis=1))
    t = np.float32(Rrow.max() / SCALE[-1]); t64 = float(t)
    c_row = np.searchsorted(SCALE, Rrow / t64, side="left").clip(0, 255)
    Rhat = SCALE[c_row] * t64
    q, k = rel_codes(W, Kt.astype(float), b, Rhat, ideal)      # the range of the tensor and the relative code that minimizes the squared error of each block
    T = rel_table(q).astype(np.int64)
    S = (np.repeat(Rhat[:, None] * T[k] / 256.0, b, axis=1)).reshape(rows, cols)
    y = np.abs(W) / np.where(S > 0, S, 1.0)
    mid = (Kt[1:] + Kt[:-1]) / 2.0
    idx = np.searchsorted(mid, y, side="left")
    code = (idx | (np.where(np.signbit(W) & (W != 0), 1, 0) << (n - 1))).astype(np.int64)
    hdr = b"BSMF" + struct.pack("<BBBxIIf", n, b, q, rows, cols, float(t))
    parts = [hdr.ljust(aligned(len(hdr)), b"\0"), c_row.astype(np.uint8).tobytes().ljust(aligned(rows), b"\0")]
    nb = cols // b; rs = aligned((nb + 1) // 2)
    rel = bytearray(rows * rs)
    for r in range(rows):
        kk = k[r].astype(np.uint8); kk = np.r_[kk, np.zeros(nb % 2, np.uint8)]
        rel[r * rs:r * rs + len(kk) // 2] = (kk[0::2] | (kk[1::2] << 4)).tobytes()
    parts.append(bytes(rel))
    es = aligned((cols * n + 7) // 8); el = bytearray(rows * es)
    for r in range(rows):
        by = pack_bits(code[r].astype(np.uint64), n); el[r * es:r * es + len(by)] = by.tobytes()
    parts.append(bytes(el))
    return b"".join(parts)

def decode_int(data):
    """Returns (integer lattice values L, t) with element = L * t / 256, plus the header fields."""
    assert data[:4] == b"BSMF" and 1 <= data[6] <= 32
    n, b, T = data[4], data[5], rel_table(data[6]).astype(np.int64); rows, cols = struct.unpack_from("<II", data, 8); t, = struct.unpack_from("<f", data, 16)
    off = aligned(20); c_row = np.frombuffer(data, np.uint8, rows, off).astype(np.int64); off += aligned(rows)
    nb = cols // b; rs = aligned((nb + 1) // 2); relb = np.frombuffer(data, np.uint8, rows * rs, off).reshape(rows, rs); off += rows * rs
    full = np.zeros((rows, 2 * rs), np.int64)
    full[:, 0::2] = relb & 15; full[:, 1::2] = relb >> 4; k = full[:, :nb]
    es = aligned((cols * n + 7) // 8); elb = np.frombuffer(data, np.uint8, rows * es, off).reshape(rows, es)
    Kt = element_table(n); L = np.empty((rows, cols), np.int64)
    for r in range(rows):
        code = unpack_bits(elb[r], n, cols); mag = code & ((1 << (n - 1)) - 1); neg = code >> (n - 1)
        val = Kt[mag] * np.repeat(T[k[r]], b) * SCALE[c_row[r]]
        L[r] = np.where(neg == 1, -val, val)
    return L, float(t), n, b, rows, cols, len(data)

def decode(data):
    L, t, *_ = decode_int(data)
    return L * (t / 256.0)

def selftest():
    rng = np.random.default_rng(2); ok = True
    def check(c, msg):
        nonlocal ok
        if not c: ok = False
        print(("ok   " if c else "FAIL ") + msg)
    check(list(element_table(4)) == [0, 1, 2, 3, 4, 5, 6, 8], "MF4 element table 0,1,2,3,4,5,6,8")
    check(list(element_table(6)) == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42], "MF6 element table: 21 steps of 1 then 2 (Kmax 42)")
    check(int(element_table(8)[-1]) == 182 and int(element_table(8)[127] - element_table(8)[126]) == 2, "MF8 element table: Kmax 182, last step 2")
    check(len(SCALE) == 256 and SCALE[0] == 0 and np.all(np.diff(SCALE) > 0), "row-scale lattice: 256 strictly increasing integers")
    check(list(rel_table(12)) == [256, 223, 194, 169, 147, 128, 111, 97, 84, 74, 64, 56, 49, 42, 37, 32] and all(rel_table(q)[0] == 256 and rel_table(q)[15] >= 1 for q in range(1, 33)),
          "relative code table: q = 12 (3 octaves) 256, 223, ..., 32; T[0] = 256 and T[15] >= 1 for q = 1..32")
    # hand-computed block: [8, 1, 2, 3, 4, 5, 6, 6.9] -> K top 8, scale 1 -> elements [8, 1, 2, 3, 4, 5, 6, 6] (6.9 lies below the midpoint 7 of 6 and 8)
    W = np.zeros((1, 16)); W[0, :8] = [8, 1, 2, 3, 4, 5, 6, 6.9]; W[0, 8:] = [-8, 0, 0, 0, 0, 0, 0, 0]
    d = decode(encode(W, 8, 4))
    check(np.allclose(d[0, :8], [8, 1, 2, 3, 4, 5, 6, 6]) and abs(d[0, 8] + 8) < 1e-6, "hand-computed block of 8: [8,1,2,3,4,5,6,6.9] -> [8,1,2,3,4,5,6,6], -8 -> -8")
    for n, b in ((4, 8), (4, 16), (6, 16), (8, 16), (8, 32)):
        W = rng.laplace(size=(48, 256)) * np.exp(rng.normal(0, .5, (48, 1)))
        by = encode(W, b, n); sim = bsmf(W, element_table(n).astype(float), b, n)[0]
        dec = decode(by)
        check(np.allclose(dec, sim, rtol=1e-6, atol=0), f"n={n} b={b}: bytes -> value equals the float model (max rel diff {np.max(np.abs(dec - sim) / np.maximum(np.abs(sim), 1e-30)):.1e})")
        L, t, nn, bb, rows, cols, size = decode_int(by)
        rs = aligned(((cols // b) + 1) // 2); es = aligned((cols * n + 7) // 8)
        expect = aligned(20) + aligned(rows) + rows * rs + rows * es
        check(size == expect and all(x % 16 == 0 for x in (aligned(20), aligned(rows), rs, es)), f"n={n} b={b}: size {size} = header + rowcodes + relcodes + elements, regions and row strides multiples of 16")
        bits = 8 * size / W.size
        nominal = n + 4 / b + 8 / cols
        print(f"     n={n} b={b}: {bits:.3f} stored bit/element, nominal {nominal:.3f} (the rest is 16-byte padding of the small regions of this {rows}x{cols} test matrix)")
    # zero rows and an all-zero tensor encode as zero codes; NaN and infinities are rejected
    Z = np.zeros((3, 64)); Z[1] = rng.laplace(size=64)
    check(np.array_equal(decode(encode(Z, 16, 6))[[0, 2]], np.zeros((2, 64))) and np.array_equal(decode(encode(np.zeros((2, 32)), 8, 4)), np.zeros((2, 32))),
          "zero rows and an all-zero tensor decode to zero")
    def rejects(x):
        try: encode(x, 8, 4)
        except ValueError: return True
        return False
    bad = np.ones((2, 32)); bad_nan, bad_inf = bad.copy(), bad.copy(); bad_nan[1, 3] = np.nan; bad_inf[0, 7] = -np.inf
    check(rejects(bad_nan) and rejects(bad_inf), "NaN and infinite weights are rejected")
    # row-by-row exact integer dot product equals the float dot of the decoded values
    W1 = rng.laplace(size=(4, 256)); W2 = rng.laplace(size=(4, 256))
    L1, t1, *_ = decode_int(encode(W1, 8, 4)); L2, t2, *_ = decode_int(encode(W2, 8, 4))
    exact = (L1.astype(object) * L2.astype(object)).sum(axis=1)   # Python ints, no rounding
    check(np.allclose(exact.astype(np.float64) * (t1 / 256) * (t2 / 256), (decode(encode(W1, 8, 4)) * decode(encode(W2, 8, 4))).sum(axis=1), rtol=1e-12) and max(abs(int(v)) for v in exact) < 2 ** 63,
          "integer dot product of two BSMF4 rows equals the float dot of the decoded rows; the row sums fit 64 bits")
    print("ALL OK" if ok else "FAILURES"); return ok

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] != "selftest":
        print(__doc__); sys.exit(2)
    sys.exit(0 if selftest() else 1)
