#!/usr/bin/env python3
"""Differential test of the Rust port against a straight-from-the-source reference.

Builds a *tiny random* Hayai checkpoint (same tensor names/layout as the real one, smaller widths),
runs a reference implementation written directly from modeling_hayai.py's math (full-sequence
recompute at every step with an explicit block-causal mask, i.e. NO kv-cache, so it also checks the
Rust cache logic), then runs the Rust model on the same weights/patches and compares greedy ids.

    python3 scripts/diff_test.py            # builds the example in release mode and compares
"""
import json, math, os, subprocess, sys, tempfile
import numpy as np
from safetensors.numpy import save_file

try:
    import torch, torch.nn.functional as F
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- tiny config (decoder head layout 8q/2kv x 64 is fixed by the architecture) ----------------
VD, VI, VL, VH, NP, PD = 64, 128, 2, 4, 256, 768     # vision: hidden, mlp, layers, heads, pos table, patch dim
DM, DF, NL, V = 128, 192, 3, 300                      # decoder: d_model, d_ffn, layers, vocab
HQ, HKV, DH = 8, 2, 64
BOS, EOS, PAD = 1, 298, 299

erf = np.vectorize(math.erf)
def gelu_erf(x): return 0.5 * x * (1 + erf(x / math.sqrt(2)))
def gelu_tanh(x): return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
def silu(x): return x / (1 + np.exp(-x))
def ln(x, w, b, eps): m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True); return (x - m) / np.sqrt(v + eps) * w + b
def rms(x, w, eps=1e-6): return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w
def softmax(x): e = np.exp(x - x.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def make_weights(rng):
    mk = lambda shape, std=0.05: (rng.standard_normal(shape) * std).astype(np.float32)
    one = lambda shape: (1 + 0.1 * rng.standard_normal(shape)).astype(np.float32)
    W = {}
    p = "vision_encoder.vision_model."
    W[p + "embeddings.patch_embedding.weight"] = mk((VD, PD), 0.04)
    W[p + "embeddings.patch_embedding.bias"] = mk((VD,), 0.02)
    W[p + "embeddings.position_embedding.weight"] = mk((NP, VD), 0.5)
    for i in range(VL):
        q = f"{p}encoder.layers.{i}."
        for n in ("layer_norm1", "layer_norm2"):
            W[q + n + ".weight"] = one((VD,)); W[q + n + ".bias"] = mk((VD,), 0.02)
        for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
            W[q + f"self_attn.{n}.weight"] = mk((VD, VD), 0.15); W[q + f"self_attn.{n}.bias"] = mk((VD,), 0.02)
        W[q + "mlp.fc1.weight"] = mk((VI, VD), 0.15); W[q + "mlp.fc1.bias"] = mk((VI,), 0.02)
        W[q + "mlp.fc2.weight"] = mk((VD, VI), 0.15); W[q + "mlp.fc2.bias"] = mk((VD,), 0.02)
    W[p + "post_layernorm.weight"] = one((VD,)); W[p + "post_layernorm.bias"] = mk((VD,), 0.02)

    d = "decoder."
    W[d + "projector.norm.weight"] = one((VD * 4,)); W[d + "projector.norm.bias"] = mk((VD * 4,), 0.02)
    W[d + "projector.mlp.0.weight"] = mk((DM, VD * 4), 0.1)
    W[d + "projector.mlp.2.weight"] = mk((DM, DM), 0.1)
    W[d + "projector.out_norm.weight"] = one((DM,))
    W[d + "token_embeddings.weight"] = mk((V, DM), 1.0)
    for i in range(NL):
        q = f"{d}layers.{i}."
        W[q + "attn_norm.weight"] = one((DM,)); W[q + "ffn_norm.weight"] = one((DM,))
        W[q + "attn.w_q.weight"] = mk((HQ * DH, DM), 0.12)
        W[q + "attn.w_k.weight"] = mk((HKV * DH, DM), 0.12)
        W[q + "attn.w_v.weight"] = mk((HKV * DH, DM), 0.12)
        W[q + "attn.w_o.weight"] = mk((DM, HQ * DH), 0.06)
        W[q + "attn.q_norm.weight"] = one((DH,)); W[q + "attn.k_norm.weight"] = one((DH,))
        W[q + "ffn.w_gate.weight"] = mk((DF, DM), 0.12)
        W[q + "ffn.w_up.weight"] = mk((DF, DM), 0.12)
        W[q + "ffn.w_down.weight"] = mk((DM, DF), 0.12)
        W[q + "attn_res_scale"] = one((DM,)); W[q + "ffn_res_scale"] = one((DM,))
    W[d + "final_norm.weight"] = one((DM,))
    W[d + "output_head.weight"] = mk((V, DM), 0.4)
    return W


# ---- reference ----------------------------------------------------------------------------------
def pos_interp(pos, h, w):
    """F.interpolate(bilinear, align_corners=False, antialias=True) as in Siglip2 NaFlex."""
    if not HAVE_TORCH:      # numpy port of the same algorithm (NOT independent of the Rust one)
        return np_aa_resize(pos, h, w)
    t = torch.from_numpy(pos).view(16, 16, -1).permute(2, 0, 1)[None]
    t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
    return t.reshape(pos.shape[1], h * w).t().contiguous().numpy()


def np_aa_resize(pos, oh, ow, side=16):
    def mat(n_in, n_out):                     # (n_out, n_in) interpolation matrix, triangle filter
        M = np.zeros((n_out, n_in))
        sc = n_in / n_out
        sup = max(sc, 1.0)
        for o in range(n_out):
            c = sc * (o + 0.5)
            lo, hi = max(int(c - sup + 0.5), 0), min(int(c + sup + 0.5), n_in)
            for i in range(lo, hi):
                M[o, i] = max(0.0, 1 - abs((i - c + 0.5) / sup))
            M[o] /= M[o].sum()
        return M
    g = pos.reshape(side, side, -1).astype(np.float64)
    g = np.einsum("oy,yxc->oxc", mat(side, oh), g)
    g = np.einsum("px,oxc->opc", mat(side, ow), g)
    return g.reshape(oh * ow, -1).astype(np.float32)


def ref_vision(W, patches, gh, gw):
    p = "vision_encoder.vision_model."
    x = patches @ W[p + "embeddings.patch_embedding.weight"].T + W[p + "embeddings.patch_embedding.bias"]
    x = x + pos_interp(W[p + "embeddings.position_embedding.weight"], gh, gw)
    n = x.shape[0]; hd = VD // VH
    for i in range(VL):
        q = f"{p}encoder.layers.{i}."
        h = ln(x, W[q + "layer_norm1.weight"], W[q + "layer_norm1.bias"], 1e-6)
        lin = lambda nm: h @ W[q + f"self_attn.{nm}.weight"].T + W[q + f"self_attn.{nm}.bias"]
        Q, K, Vv = (lin(nm).reshape(n, VH, hd).transpose(1, 0, 2) for nm in ("q_proj", "k_proj", "v_proj"))
        a = softmax(Q @ K.transpose(0, 2, 1) / math.sqrt(hd)) @ Vv
        a = a.transpose(1, 0, 2).reshape(n, VD)
        x = x + a @ W[q + "self_attn.out_proj.weight"].T + W[q + "self_attn.out_proj.bias"]
        h = ln(x, W[q + "layer_norm2.weight"], W[q + "layer_norm2.bias"], 1e-6)
        h = gelu_tanh(h @ W[q + "mlp.fc1.weight"].T + W[q + "mlp.fc1.bias"])
        x = x + h @ W[q + "mlp.fc2.weight"].T + W[q + "mlp.fc2.bias"]
    return ln(x, W[p + "post_layernorm.weight"], W[p + "post_layernorm.bias"], 1e-6)


def ref_projector(W, feats, gh, gw):
    d = "decoder.projector."
    g = feats.reshape(gh, gw, -1)
    ho, wo = (gh + 1) // 2, (gw + 1) // 2
    g = np.pad(g, ((0, ho * 2 - gh), (0, wo * 2 - gw), (0, 0)), mode="edge")        # replicate pad
    if HAVE_TORCH:   # real F.pixel_unshuffle ordering
        t = torch.from_numpy(g).permute(2, 0, 1)[None]
        t = F.pixel_unshuffle(t, 2)[0].permute(1, 2, 0).reshape(ho * wo, -1).numpy()
    else:
        t = np.stack([g[2 * oy:2 * oy + 2, 2 * ox:2 * ox + 2].transpose(2, 0, 1).reshape(-1)
                      for oy in range(ho) for ox in range(wo)])
    t = ln(t, W[d + "norm.weight"], W[d + "norm.bias"], 1e-5)
    t = gelu_erf(t @ W[d + "mlp.0.weight"].T) @ W[d + "mlp.2.weight"].T
    return rms(t, W[d + "out_norm.weight"]), ho, wo


def rope_angles(ho, wo, n_text):
    f = 1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32)).astype(np.float32)
    p = np.arange(ho * wo)
    y, x = (p // wo).astype(np.float32), (p % wo).astype(np.float32)
    vis = np.concatenate([y[:, None] * f, x[:, None] * f], -1)
    t = np.arange(n_text, dtype=np.float32)[:, None] * f
    return np.concatenate([vis, np.concatenate([t, t], -1)], 0).astype(np.float32)


def rope(x, ang):      # x: (S, H, 64) interleaved pairs
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


def ref_forward(W, vis, ho, wo, text):
    """Full block-causal forward over [vision | text]; returns logits of the last text row."""
    m, nt = vis.shape[0], len(text)
    d = "decoder."
    x = np.concatenate([vis, W[d + "token_embeddings.weight"][text]], 0)
    S = m + nt
    ang = rope_angles(ho, wo, nt)
    allowed = np.zeros((S, S), bool)
    allowed[:m, :m] = True; allowed[m:, :m] = True
    allowed[m:, m:] = np.tril(np.ones((nt, nt), bool))
    bias = np.where(allowed, 0.0, -1e30).astype(np.float32)
    for i in range(NL):
        q = f"{d}layers.{i}."
        h = rms(x, W[q + "attn_norm.weight"])
        Q = (h @ W[q + "attn.w_q.weight"].T).reshape(S, HQ, DH)
        K = (h @ W[q + "attn.w_k.weight"].T).reshape(S, HKV, DH)
        Vv = (h @ W[q + "attn.w_v.weight"].T).reshape(S, HKV, DH)
        Q = rope(rms(Q, W[q + "attn.q_norm.weight"]), ang)
        K = rope(rms(K, W[q + "attn.k_norm.weight"]), ang)
        kv_of = np.arange(HQ) // (HQ // HKV)                        # repeat_interleave
        sc = np.einsum("shd,thd->hst", Q, K[:, kv_of]) / math.sqrt(DH) + bias[None]
        o = np.einsum("hst,thd->shd", softmax(sc), Vv[:, kv_of]).reshape(S, HQ * DH)
        x = x + W[q + "attn_res_scale"] * (o @ W[q + "attn.w_o.weight"].T)
        h = rms(x, W[q + "ffn_norm.weight"])
        h = silu(h @ W[q + "ffn.w_gate.weight"].T) * (h @ W[q + "ffn.w_up.weight"].T)
        x = x + W[q + "ffn_res_scale"] * (h @ W[q + "ffn.w_down.weight"].T)
    return rms(x[-1], W[d + "final_norm.weight"]) @ W[d + "output_head.weight"].T


def ref_generate(W, patches, gh, gw, max_new):
    feats = ref_vision(W, patches, gh, gw)
    vis, ho, wo = ref_projector(W, feats, gh, gw)
    text, out = [BOS], []
    for _ in range(max_new):
        nxt = int(np.argmax(ref_forward(W, vis, ho, wo, text)))
        out.append(nxt); text.append(nxt)
        if nxt in (EOS, PAD):
            break
    return out


def main():
    rng = np.random.default_rng(1234)
    W = make_weights(rng)
    cases = [(6, 10), (5, 7), (1, 1), (3, 4), (8, 3)]   # includes odd sizes -> replicate padding
    with tempfile.TemporaryDirectory() as td:
        save_file(W, os.path.join(td, "model.safetensors"))
        cfg = dict(d_model=DM, d_vision=VD, d_ffn=DF, n_layers=NL, vocab_size=V,
                   vision_config=dict(hidden_size=VD, intermediate_size=VI, num_hidden_layers=VL,
                                      num_attention_heads=VH, patch_size=16, num_patches=NP))
        json.dump(cfg, open(os.path.join(td, "config.json"), "w"))
        subprocess.run(["cargo", "build", "--release", "--example", "ids", "-q"], cwd=ROOT, check=True)
        exe = os.path.join(ROOT, "target", "release", "examples", "ids")
        ok = True
        for gh, gw in cases:
            patches = rng.uniform(-1, 1, (gh * gw, PD)).astype(np.float32)
            save_file({"patches": patches}, os.path.join(td, "in.safetensors"))
            want = ref_generate(W, patches, gh, gw, 16)
            r = subprocess.run([exe, td, os.path.join(td, "in.safetensors"), str(gh), str(gw), "16",
                                str(BOS), str(EOS), str(PAD)], capture_output=True, text=True)
            if r.returncode:
                print(r.stderr); sys.exit(1)
            got = json.loads(r.stdout)
            same = got == want
            ok &= same
            print(f"grid {gh}x{gw}: {'OK ' if same else 'MISMATCH'} ref={want[:12]}... rust={got[:12]}... (len {len(want)}/{len(got)})")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
