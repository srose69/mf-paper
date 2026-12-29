# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Quantizer tools. Emp: exact squared error of any node set on a data set from prefix sums of the sorted magnitudes; Lloyd-Max nodes of the data;
search of integer step tables (profile Q); the float scale of every block that minimizes its squared error."""
import numpy as np

class Emp:
    """Magnitudes of a data set, sorted; error of a node set (ascending, node 0 = 0) in O(levels log n). A value on a midpoint goes to the smaller node."""
    def __init__(self, x):
        a = np.sort(np.abs(np.asarray(x, np.float64)).reshape(-1)); self.a, self.n = a, a.size
        self.c1 = np.concatenate([[0.0], np.cumsum(a)]); self.c2 = np.concatenate([[0.0], np.cumsum(a * a)])
        self.power, self.amax = float(self.c2[-1]), float(a[-1])

    def _bounds(self, nodes):
        return np.concatenate([[0], np.searchsorted(self.a, (nodes[1:] + nodes[:-1]) / 2, side="right"), [self.n]])

    def err(self, nodes):
        b = self._bounds(nodes); cnt = np.diff(b); s1 = np.diff(self.c1[b]); s2 = np.diff(self.c2[b])
        return float(np.sum(s2 - 2 * nodes * s1 + nodes ** 2 * cnt))

    def sqnr(self, nodes): return 10 * np.log10(self.power / max(self.err(nodes), 1e-300))

    def best_pow2(self, nodes):
        """(SQNR in dB, exponent k) of the best power-of-two scale 2^k of the node set."""
        k0 = int(np.ceil(np.log2(self.amax / nodes[-1]))); best = (-1e9, 0)
        for k in range(k0 - 14, int(np.floor(np.log2(self.amax / nodes[1]))) + 1):
            v = self.sqnr(nodes * 2.0 ** k)
            if v > best[0]: best = (v, k)
        return best

    def lloyd(self, nodes, iters=2000):
        """Lloyd iteration on the data: every node but the zero moves to the centroid of its cell."""
        nodes = np.array(nodes, np.float64)
        for _ in range(iters):
            b = self._bounds(nodes); cnt = np.diff(b); s1 = np.diff(self.c1[b]); new = nodes.copy(); m = cnt > 0
            new[m] = s1[m] / cnt[m]; new[0] = 0.0; new = np.sort(new)
            if np.array_equal(new, nodes) or np.max(np.abs(new - nodes)) <= 1e-12 * self.amax: nodes = new; break
            nodes = new
        return nodes

    def optimum(self, levels, starts=()):
        """Best SQNR over Lloyd runs with `levels` non-negative nodes from several starts (the given node sets of that length, already at their scale; sets of another
        length are skipped) and power-law grids. Lloyd never lowers the SQNR, so the result is at least that of every start used."""
        inits = [np.asarray(s, float) for s in starts if len(s) == levels]
        top = self.amax
        for p in (1.0, 1.5, 2.0, 3.0): inits.append(top * (np.arange(levels) / (levels - 1)) ** p)
        inits.append(self.a[np.linspace(0, self.n - 1, levels).astype(int)] * (np.arange(levels) > 0))
        best = (-1e9, None)
        for s in inits:
            nd = self.lloyd(np.sort(s)); v = self.sqnr(nd)
            if v > best[0]: best = (v, nd)
        return best

def step_nodes(D, R):
    """Magnitude lattice integers K = A[g] + j D[g] of a step table D (H ranges of R codes)."""
    D = np.asarray(D, np.float64); A = np.concatenate([[0.0], np.cumsum(R * D)[:-1]])
    return (A[:, None] + np.arange(R)[None, :] * D[:, None]).reshape(-1)

def fit_steps(score_many, H, R, dmax=64, passes=12, starts=(1, 2, 4)):
    """Coordinate search of the integer step table D (profile Q): maximizes the SQNR at the best power-of-two scale. score_many(list of node arrays) -> list of SQNR.
    Starts from profile U scaled by each factor in `starts`; moves are D[g] + {-8, -4, -2, -1, 1, 2, 4, 8} and, for steps above 16, D[g] x {1/2, 3/4, 4/3, 2};
    all moves of one range are scored together (one batch)."""
    best_all = (-1e9, None)
    for m in starts:
        D = [m if g <= H // 2 else 2 * m for g in range(H)]; best = float(score_many([step_nodes(D, R)])[0])
        for _ in range(passes):
            improved = False
            for g in range(H):
                cands = sorted({max(1, D[g] + d) for d in (-8, -4, -2, -1, 1, 2, 4, 8)} | ({max(1, round(D[g] * f)) for f in (0.5, 0.75, 4 / 3, 2)} if D[g] > 16 else set()))
                cands = [c for c in cands if c != D[g] and c <= dmax]
                if not cands: continue
                Es = [D[:g] + [c] + D[g + 1:] for c in cands]; sc = score_many([step_nodes(E, R) for E in Es]); i = int(np.argmax(sc))
                if sc[i] > best + 1e-9: best, D, improved = float(sc[i]), Es[i], True
            if not improved: break
        if best > best_all[0]: best_all = (best, D)
    return best_all[1], best_all[0]

def opt_scales(W, nodes, b, steps=np.arange(-12, 13) / 16.0, extra=None):
    """For every block of b consecutive values of every row of W, the float scale that minimizes the squared error of the block when its elements are rounded
    to `nodes`: the best of 2^(j/16) times the scale that puts the block maximum on the top node, j = -12..12 (steps of 4.4 %), and of `extra` (a scale per block) if given."""
    r, c = W.shape; nb = c // b; A = np.abs(W); mid = (nodes[1:] + nodes[:-1]) / 2
    s0 = A.reshape(r, nb, b).max(axis=2) / nodes[-1]; s0 = np.where(s0 > 0, s0, 1.0)
    best = np.full((r, nb), np.inf); sb = s0.copy()
    for S in [s0 * 2.0 ** j for j in steps] + ([] if extra is None else [extra]):
        Sx = np.repeat(S, b, axis=1)
        q = nodes[np.searchsorted(mid, A / Sx, side="left")] * Sx
        err = ((A - q) ** 2).reshape(r, nb, b).sum(axis=2); m = err < best
        best = np.where(m, err, best); sb = np.where(m, S, sb)
    return sb
