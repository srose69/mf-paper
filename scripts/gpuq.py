# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""GPU (torch, float64, run on one device) versions of the heavy computations: batched squared error of node sets on a data set or on a density, and the BSMF quantizer
for the step-table search. Needs a CUDA device (any, e.g. CUDA_VISIBLE_DEVICES=0). python3 gpuq.py selftest checks them against the CPU code."""
import numpy as np, torch
from scipy.special import gamma
from bsmf import REL_DENOM, REL_QS, rel_table
if not torch.cuda.is_available(): raise SystemExit("gpuq: no CUDA device found (select one with CUDA_VISIBLE_DEVICES)")
dev = torch.device("cuda")
def T(x): return torch.as_tensor(np.asarray(x, np.float64), device=dev)

class GEmp:
    """Sorted magnitudes of a data set on the GPU; error of many node sets at once from prefix sums (see qtools.Emp)."""
    def __init__(self, x=None, sorted_abs=None):
        a = T(sorted_abs) if sorted_abs is not None else torch.sort(T(np.abs(np.asarray(x, np.float64)).reshape(-1)))[0]
        self.a, self.n = a, a.numel(); z = a.new_zeros(1)
        self.c1 = torch.cat([z, torch.cumsum(a, 0)]); self.c2 = torch.cat([z, torch.cumsum(a * a, 0)]); self.power, self.amax = float(self.c2[-1]), float(a[-1])

    def err(self, nodes):
        """nodes: (B, L) ascending, node 0 = 0 -> (B,) squared errors (a value on a midpoint goes to the smaller node)."""
        B = nodes.shape[0]; mid = ((nodes[:, 1:] + nodes[:, :-1]) / 2).contiguous()
        b = torch.cat([torch.zeros(B, 1, dtype=torch.int64, device=dev), torch.searchsorted(self.a, mid, right=True), torch.full((B, 1), self.n, dtype=torch.int64, device=dev)], 1)
        lo, hi = b[:, :-1], b[:, 1:]
        return ((self.c2[hi] - self.c2[lo]) - 2 * nodes * (self.c1[hi] - self.c1[lo]) + nodes * nodes * (hi - lo).double()).sum(1)

    def best_pow2_many(self, node_list):
        """SQNR (dB) at the best power-of-two scale of every node set of the list (same length)."""
        N = T(np.stack(node_list)); lo = int(np.ceil(np.log2(self.amax / N[:, -1].max().item()))) - 14; hi = int(np.floor(np.log2(self.amax / N[:, 1].min().item())))
        ks = 2.0 ** torch.arange(lo, hi + 1, device=dev, dtype=torch.float64); out = torch.full((N.shape[0],), float("inf"), device=dev, dtype=torch.float64)
        for k in ks:                                              # one scale at a time keeps the (B, L) batches small
            out = torch.minimum(out, self.err(N * k))
        return (10 * torch.log10(self.power / out.clamp_min(1e-300))).cpu().numpy()

class GDist:
    """Density of unit variance (distributions.Normal, LaplaceMix or GenGauss) on the GPU; MSE of many node sets at the best power-of-two scale."""
    def __init__(self, d):
        self.d = d; self.laplace = hasattr(d, "w"); self.gg = hasattr(d, "beta")
        if self.laplace: self.w, self.b = T(d.w), T(d.b)
    def _gg(self, x):
        """Pieces of the generalized Gaussian: int_0^x t^k p(t) dt for k = 0, 1, 2 (half line)."""
        d = self.d; u = (x / d.a) ** d.beta; out = []
        for k in (0, 1, 2):
            s = (k + 1) / d.beta; out.append(d.a ** k / (2 * d.g1) * float(gamma(s)) * torch.special.gammainc(torch.full_like(u, s), u))
        return out
    def _m(self, x):
        if not self.laplace:
            s2 = float(np.sqrt(2)); pdf = torch.exp(-x * x / 2) / float(np.sqrt(2 * np.pi)); S = 0.5 * torch.special.erfc(x / s2)
            return S, pdf                                          # tail and density
        e = torch.exp(-x[..., None] / self.b); S = (self.w * 0.5 * e).sum(-1)
        H = (self.w * 0.5 * (self.b - (x[..., None] + self.b) * e)).sum(-1)
        G = (self.w * (self.b ** 2 - 0.5 * e * (x[..., None] ** 2 + 2 * self.b * x[..., None] + 2 * self.b ** 2))).sum(-1)
        return S, H, G
    def mse(self, nodes):
        B, L = nodes.shape; big = torch.full((B, 1), 1e3, dtype=torch.float64, device=dev)
        mid = (nodes[:, 1:] + nodes[:, :-1]) / 2; a = torch.cat([torch.zeros(B, 1, dtype=torch.float64, device=dev), mid], 1); bb = torch.cat([mid, big], 1)
        if self.gg:
            Pa, Pb = self._gg(a), self._gg(bb); m0, m1, m2 = Pb[0] - Pa[0], Pb[1] - Pa[1], Pb[2] - Pa[2]
        elif not self.laplace:
            Sa, pa = self._m(a); Sb, pb = self._m(bb)
            m0 = Sa - Sb; m1 = pa - pb; m2 = m0 + a * pa - bb * pb
        else:
            Sa, Ha, Ga = self._m(a); Sb, Hb, Gb = self._m(bb); m0 = Sa - Sb; m1 = Hb - Ha; m2 = Gb - Ga
        return 2 * (m2 - 2 * nodes * m1 + nodes * nodes * m0).sum(1)
    def best_pow2_many(self, node_list):
        N = T(np.stack(node_list)); out = torch.full((N.shape[0],), float("inf"), device=dev, dtype=torch.float64)
        for k in range(-16, 17): out = torch.minimum(out, self.mse(N * 2.0 ** k))
        return (-10 * torch.log10(out.clamp_min(1e-300))).cpu().numpy()

# ---------------------------------------------------------------- BSMF quantizer (policy "opt") for the step-table search
def bsmf_opt(W, nodes, b, scale_nodes, Ttab=None):
    """Dequantized W (torch float64, rows x cols) of BSMF with element nodes `nodes` (ascending, 0 first), blocks of b, the row-scale lattice `scale_nodes` and the best
    relative code per block (as bsmf.bsmf with policy "opt"): with the table Ttab, or with the range q of REL_QS that gives the smallest squared error of the tensor."""
    if not torch.isfinite(W).all(): raise ValueError("BSMF: the weights must be finite")
    r, c = W.shape; nb = c // b; A = W.abs(); nodes = T(nodes); mid = (nodes[1:] + nodes[:-1]) / 2
    ideal = A.reshape(r, nb, b).amax(2) / nodes[-1]; Rrow = ideal.amax(1); pos = Rrow[Rrow > 0]    # zero rows as in bsmf.row_floor
    Rrow = torch.where(Rrow > 0, Rrow, pos.min() if pos.numel() else torch.ones((), dtype=Rrow.dtype, device=Rrow.device))
    sc = T(scale_nodes); t = Rrow.max() / sc[-1]; idx = torch.searchsorted(sc, Rrow / t, right=False).clamp(0, len(sc) - 1); Rhat = sc[idx] * t
    best_W, best_e = None, None
    for Tt in ([T(Ttab)] if Ttab is not None else [T(rel_table(q)) for q in REL_QS]):
        best = torch.full((r, nb), float("inf"), dtype=torch.float64, device=dev); Sbest = torch.zeros(r, nb, dtype=torch.float64, device=dev)
        for k in range(len(Tt)):
            sb = (Rhat * Tt[k] / REL_DENOM)[:, None].expand(r, nb); Sx = sb.repeat_interleave(b, 1)
            q = nodes[torch.searchsorted(mid, A / Sx, right=False)] * Sx
            err = ((A - q) ** 2).reshape(r, nb, b).sum(2); m = err < best; best = torch.where(m, err, best); Sbest = torch.where(m, sb, Sbest)
        e = best.sum().item()
        if best_e is None or e < best_e:
            Sx = Sbest.repeat_interleave(b, 1); best_W, best_e = torch.sign(W) * nodes[torch.searchsorted(mid, A / Sx, right=False)] * Sx, e
    return best_W

def selftest():
    """The GPU code against the CPU code (qtools.Emp, distributions, bsmf.bsmf): SQNR of node sets on data and on the densities, and the BSMF quantizer with the best
    relative code and range."""
    import qtools, distributions as D, bsmf
    from bsmf_bytes import element_table, SCALE
    rng = np.random.default_rng(3); ok = True
    def check(c, msg):
        nonlocal ok
        ok &= bool(c); print(("ok   " if c else "FAIL ") + msg)
    nodes = [element_table(n).astype(float) for n in (4, 6, 8)] + [qtools.step_nodes([1, 2, 5, 12], 2).astype(float), np.arange(32.0)]
    for name, x in (("Laplace", rng.laplace(size=200000)), ("Gaussian with zeros", np.where(rng.random(200000) < .1, 0, rng.standard_normal(200000)))):
        e = qtools.Emp(x); g = GEmp(sorted_abs=e.a)
        for nd in nodes:
            gpu, cpu = g.best_pow2_many([nd])[0], e.best_pow2(nd)[0]
            check(abs(gpu - cpu) < 1e-8, f"{name}, {len(nd)} nodes: SQNR at the best power-of-two scale, GPU {gpu:.12f} CPU {cpu:.12f}")      # prefix sums in another order
    for d in D.DISTS:
        for nd in nodes[:3]:
            gpu = GDist(d).best_pow2_many([nd])[0]
            with np.errstate(invalid="ignore"): cpu = max(D.sqnr_db(d, nd, 2.0 ** k) for k in range(-16, 17))
            check(abs(gpu - cpu) < 1e-8, f"{d.name}, {len(nd)} nodes: SQNR at the best power-of-two scale, GPU {gpu:.12f} CPU {cpu:.12f}")
    for n, b in ((4, 8), (4, 16), (6, 8), (8, 32)):
        W = rng.laplace(size=(64, 512)) * np.exp(rng.normal(0, .7, (64, 1))); K = element_table(n).astype(float)
        cpu = bsmf.bsmf(W, K, b, n)[0]; gpu = bsmf_opt(T(W), K, b, SCALE.astype(float)).cpu().numpy()
        d = np.max(np.abs(gpu - cpu) / np.maximum(np.abs(cpu), 1e-300)); same = np.mean(gpu == cpu)
        check(d < 1e-12, f"BSMF{n} b{b}: quantizer, GPU against CPU: max relative difference {d:.1e}, {100 * same:.2f} % of the values identical")
    print("ALL OK" if ok else "FAILURES"); return ok

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2 or sys.argv[1] != "selftest":
        print(__doc__); sys.exit(2)
    sys.exit(0 if selftest() else 1)
