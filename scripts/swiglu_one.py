# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""The SwiGLU chain of one layer, with the input derived from the tensors of the layer.
n = RMSNorm(u) (1 + g): the RMSNorm removes the scale of every token (a per-token scale, such as the factor 20 of a burst, does not reach gate and up), so only the structure inside a token remains; the gain 1 + g is the real one.
The tensors say what the layer is used to: the gain is flat (a few tens of per cent) and so are the column norms of gate and up, hence the layer is balanced for channels of comparable scale; the product silu(gate) up is
heavy-tailed even for a Gaussian input (excess kurtosis about 30), and that is the input of down. u (--tokens tokens of the width of the layer, 2048 by default) is drawn in four ways (hard_acts): white (iid), chan (channel scales 1..50,
t noise), massive (chan + three channels of 200 x the median scale on the first token and on 1.5 % of the tokens), worst (massive + a rank-6 factor + 2 % of the tokens x 20). Chain: gate, up -> silu(gate) up -> down, with the
full matrices of the layer; every input and output of the three matrices is quantized in the format of the scheme (static scales calibrated on a second draw of the input through the exact chain: the same generator with
its channel scales, means and outlier channels drawn anew), the quantized chain feeds on its own outputs. Metrics (tail): SQNR, shares of (token, row) pairs with an error >= 0.5 and >= 1 times the rms of the row of the
reference output, 99.9 % quantile and maximum of that relative error.
The layer is read with the tensor names and the RMSNorm convention of the Qwen family: model.language_model.layers.<l>.{post_attention_layernorm.weight, mlp.gate_proj, mlp.up_proj, mlp.down_proj}.weight, gain 1 + g, eps 1e-6.
Usage: CUDA_VISIBLE_DEVICES=0 python3 swiglu_one.py <tag> <model.safetensors> [--layer N] [--tokens T] -> ../data/swiglu_<tag>.json (any CUDA device); then mk_swiglu.py, fig_swiglu.py"""
import os, json, argparse, numpy as np, warnings
warnings.filterwarnings("ignore")
from safetensors import safe_open
import wa_eval as W
from ggml_quants import sqnr
from swiglu_defs import KINDS, SCHEMES, WBITS, OUT, OUTPUTS
HERE = os.path.dirname(os.path.abspath(__file__))
P = "model.language_model.layers.%d."
MF16U = W.NODES["MF16-U"]

def hard_acts(cols, kind, rng, n):
    """n tokens x cols channels of the input u of the norm; token 0 is the sink."""
    if kind == "white": return rng.standard_normal((n, cols))
    scale = np.exp(rng.uniform(0, np.log(50), cols)); tok = np.exp(rng.normal(0, 0.8, (n, 1)))        # tok, like the x20 burst of worst, is a per-token scale: the RMSNorm of the chain removes it
    mean = np.where(rng.random(cols) < 0.4, rng.choice([-1, 1], cols) * rng.uniform(0.3, 1.0, cols), 0.0) * scale
    noise = rng.standard_t(4, (n, cols)) / np.sqrt(2.0)
    X = mean + noise * scale
    if kind == "worst":
        load = np.where(rng.random(cols) < 0.15, 1.0, 0.0)[:, None] * rng.standard_t(3, (cols, 6)) * scale[:, None] * 2.0
        X = X + rng.standard_t(3, (n, 6)) @ load.T
    X = X * tok
    if kind in ("massive", "worst"):
        ch = rng.choice(cols, 3, replace=False); sign = rng.choice([-1, 1], 3); base = 200 * np.median(scale)
        rows = np.concatenate([[0], np.where(rng.random(n) < 0.015)[0]])
        X[np.ix_(rows, ch)] = base * sign * rng.uniform(0.7, 1.3, (len(rows), 3))
    if kind == "worst":
        burst = np.where(rng.random(n) < 0.02)[0]; X[burst] *= 20
    return X

def tail(Y, Yq):
    """Relative error of every (token, row) pair against the rms of the row of the reference over the tokens; floor 2^-24 of the largest row rms as in a row of zeros."""
    t = np.sqrt(np.mean(Y ** 2, axis=0)); t = np.maximum(t, 2.0 ** -24 * t.max()); d = np.abs(Y - Yq) / t
    return dict(sqnr=float(sqnr(Y, Yq)), s05=float(100 * np.mean(d >= 0.5)), s1=float(100 * np.mean(d >= 1.0)), p999=float(np.quantile(d, 0.999)), mx=float(d.max()))

def rms_norm(h, g): return h / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + 1e-6) * (1.0 + g)
def silu(x): return x / (1.0 + np.exp(-x))

def load_layer(path, l):
    """Gain g of the norm before the MLP and the gate, up and down matrices of layer l, float64."""
    with safe_open(path, "pt") as f:
        t = lambda n: f.get_tensor(P % l + n).float().numpy().astype(np.float64)
        return dict(g=t("post_attention_layernorm.weight"), Wg=t("mlp.gate_proj.weight"), Wu=t("mlp.up_proj.weight"), Wd=t("mlp.down_proj.weight"))

def exact(ly, n):
    """The exact chain on n: the values of the stages."""
    yg, yu = n @ ly["Wg"].T, n @ ly["Wu"].T; a = silu(yg) * yu; return dict(n=n, yg=yg, yu=yu, a=a, yd=a @ ly["Wd"].T)

_CACHE = {}
def cached(key, make):
    if key not in _CACHE: _CACHE[key] = make()
    return _CACHE[key]

def out_quantizer(o, calib):
    if o == "exact": return lambda y: y                                          # the exact accumulator, no output rounding
    if o == "BF16": return W.bf16
    if o == "MF16-A": return W.AD.dyn_a(MF16U, 32)
    return W.calibrated(lambda e: MF16U, calib)                                  # MF16 with a static scale

def chain(wq, scheme, n, cal, kind):
    """Quantized SwiGLU chain on n (input of the given kind; cal: the exact stages of the calibration input); returns the stage values."""
    w, a, o = scheme; Aq = lambda t: cached((kind, "a", a, t), lambda: W.act_quantizer(a, cal[t])); Oq = lambda t: cached((kind, "o", o, t), lambda: out_quantizer(o, cal[t]))
    nq = Aq("n")(n); yg = Oq("yg")(nq @ wq["Wg"].T); yu = Oq("yu")(nq @ wq["Wu"].T); a_ = silu(yg) * yu; yd = Oq("yd")(Aq("a")(a_) @ wq["Wd"].T)
    return dict(yg=yg, yu=yu, a=a_, yd=yd)

def kurt(x): z = (x - x.mean()) / x.std(); return float(np.mean(z ** 4) - 3)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("model"); ap.add_argument("--layer", type=int, default=11); ap.add_argument("--tokens", type=int, default=2048); a = ap.parse_args()
    assert all(W.BITS[w] == b for w, b in WBITS.items())
    ly = load_layer(a.model, a.layer); gain = 1.0 + ly["g"]; cols = ly["Wg"].shape[1]; colnorm = lambda M: float(np.linalg.norm(M, axis=0).max() / np.median(np.linalg.norm(M, axis=0)))
    res = {"stats": {}, "gain": dict(min=float(gain.min()), p5=float(np.quantile(gain, .05)), med=float(np.median(gain)), p95=float(np.quantile(gain, .95)), max=float(gain.max()), colnorm_gate=colnorm(ly["Wg"]), colnorm_up=colnorm(ly["Wu"]))}
    data = {}
    for kind in KINDS:
        rng = np.random.default_rng(21); u = hard_acts(cols, kind, rng, a.tokens); uc = hard_acts(cols, kind, rng, a.tokens)         # uc: the second draw, for the calibration
        n, nc = rms_norm(u, ly["g"]), rms_norm(uc, ly["g"])
        data[kind] = (n, exact(ly, n), exact(ly, nc))
        r = data[kind][1]; res["stats"][kind] = {k: dict(kurt=kurt(r[k]), amax=float(np.abs(r[k]).max() / r[k].std())) for k in ("n", "yg", "a", "yd")}
        # most spiky token after the norm: share of the energy of the token in its largest channel
        res["stats"][kind]["n_peak"] = float(np.max(np.max(n ** 2, axis=1) / np.sum(n ** 2, axis=1)))
    for w in sorted({s[0] for s in SCHEMES}):
        wq = {k: W.WQ[w](ly[k]) for k in ("Wg", "Wu", "Wd")}
        for sch in [s for s in SCHEMES if s[0] == w]:
            for kind in KINDS:
                n, rf, cal = data[kind]; q = chain(wq, sch, n, cal, kind)
                res[f"{kind}|{'|'.join(sch)}"] = {k: tail(rf[k], q[k]) for k in ("yg", "yu", "a", "yd")}
            if sch[:2] == OUT:
                n, rf, cal = data["worst"]
                for o in OUTPUTS: res[f"worst|out|{sch[0]}|{sch[1]}|{o}"] = tail(rf["yd"], chain(wq, (sch[0], sch[1], o), n, cal, "worst")["yd"])
            print(sch, {k: round(res[f"{k}|{'|'.join(sch)}"]["yd"]["sqnr"], 2) for k in KINDS}, flush=True)
    json.dump(res, open(os.path.join(HERE, "..", "data", f"swiglu_{a.tag}.json"), "w"), indent=1)
