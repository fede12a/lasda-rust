//! Hayai decoder side: DSC projector + 12-layer GQA transformer with 2D mRoPE and greedy generation
//! with a KV cache. Single sequence (batch = 1), f32.
//!
//! Sequence layout, exactly as in `modeling_hayai.py`:
//!
//! ```text
//!   [ vision tokens (ho*wo) | BOS | generated tokens ... ]
//!   vision <-> vision : bidirectional      text -> vision / earlier text : causal
//! ```
//! Position encoding: vision token `p` gets `(y, x) = (p / wo, p % wo)` on the *compressed* grid,
//! text token `t` (BOS = 0) gets angle `t` on both halves of the rotary dims.

use anyhow::Result;
use candle_core::{Device, Tensor, D};
use candle_nn::{
    layer_norm,
    ops::{silu, softmax_last_dim},
    rotary_emb::rope_i,
    linear_no_bias, LayerNorm, Linear, Module, VarBuilder,
};

use crate::config::{
    HayaiConfig, D_HEAD, N_KV_HEADS, N_Q_HEADS, NORM_EPS, PROJECTOR_DOWNSCALE, ROPE_THETA,
};
use crate::preprocess::PreparedImage;
use crate::vision::VisionEncoder;

// ---------------------------------------------------------------------------------------------
// building blocks
// ---------------------------------------------------------------------------------------------

struct Rms {
    w: Tensor,
    eps: f64,
}

impl Rms {
    fn load(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self { w: vb.get(dim, "weight")?, eps: NORM_EPS })
    }

    /// `x * rsqrt(mean(x^2) + eps) * w` over the last dim (== `F.rms_norm`).
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let var = x.sqr()?.mean_keepdim(D::Minus1)?;
        let denom = var.affine(1.0, self.eps)?.sqrt()?;
        Ok(x.broadcast_div(&denom)?.broadcast_mul(&self.w)?)
    }
}

/// `repeat_interleave(rep, dim=1)` for `(b, h_kv, t, d)` -> `(b, h_kv*rep, t, d)`.
fn repeat_kv(x: &Tensor, rep: usize) -> Result<Tensor> {
    if rep == 1 {
        return Ok(x.clone());
    }
    let (b, h, t, d) = x.dims4()?;
    Ok(x.unsqueeze(2)?.expand((b, h, rep, t, d))?.reshape((b, h * rep, t, d))?)
}

/// Un-masked scaled dot-product attention with GQA. `q: (b,hq,tq,d)`, `k,v: (b,hkv,tk,d)`.
/// Returns `(b, tq, hq*d)`.
fn attend(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (b, hq, tq, d) = q.dims4()?;
    let rep = hq / k.dim(1)?;
    let k = repeat_kv(k, rep)?;
    let v = repeat_kv(v, rep)?;
    let att = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * (1.0 / (d as f64).sqrt()))?;
    let att = softmax_last_dim(&att)?;
    let o = att.matmul(&v.contiguous()?)?;
    Ok(o.transpose(1, 2)?.contiguous()?.reshape((b, tq, hq * d))?)
}

// ---------------------------------------------------------------------------------------------
// DSC projector: 2x2 pixel-unshuffle (replicate padded) -> LN -> MLP -> RMSNorm
// ---------------------------------------------------------------------------------------------

struct Projector {
    norm: LayerNorm,
    w1: Linear,
    w2: Linear,
    out_norm: Rms,
    r: usize,
}

impl Projector {
    fn load(d_vision: usize, d_model: usize, vb: VarBuilder) -> Result<Self> {
        let r = PROJECTOR_DOWNSCALE;
        let ud = d_vision * r * r;
        Ok(Self {
            // nn.LayerNorm default eps
            norm: layer_norm(ud, 1e-5, vb.pp("norm"))?,
            w1: linear_no_bias(ud, d_model, vb.pp("mlp").pp("0"))?,
            w2: linear_no_bias(d_model, d_model, vb.pp("mlp").pp("2"))?,
            out_norm: Rms::load(d_model, vb.pp("out_norm"))?,
            r,
        })
    }

    /// `feats: (1, gh*gw, d_vision)` -> `((1, ho*wo, d_model), ho, wo)`.
    fn forward(&self, feats: &Tensor, gh: usize, gw: usize) -> Result<(Tensor, usize, usize)> {
        let r = self.r;
        let dev = feats.device();
        let dv = feats.dim(2)?;
        let (ho, wo) = ((gh + r - 1) / r, (gw + r - 1) / r);
        let l = ho * wo;

        // For merged token (oy, ox) gather its r*r neighbours (row-major k = dy*r + dx), clamping
        // indices at the bottom/right border (== replicate padding).
        let mut idx = Vec::with_capacity(l * r * r);
        for oy in 0..ho {
            for ox in 0..wo {
                for dy in 0..r {
                    for dx in 0..r {
                        let sy = (oy * r + dy).min(gh - 1);
                        let sx = (ox * r + dx).min(gw - 1);
                        idx.push((sy * gw + sx) as u32);
                    }
                }
            }
        }
        let idx = Tensor::from_vec(idx, l * r * r, dev)?;
        let flat = feats.squeeze(0)?;
        // (l, r*r, dv) -> (l, dv, r*r) -> (1, l, dv*r*r): channel index c*r*r + k == F.pixel_unshuffle
        let g = flat
            .index_select(&idx, 0)?
            .reshape((l, r * r, dv))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((1, l, dv * r * r))?;

        let x = self.norm.forward(&g)?;
        let x = self.w1.forward(&x)?.gelu_erf()?; // nn.GELU() (exact)
        let x = self.w2.forward(&x)?;
        Ok((self.out_norm.forward(&x)?, ho, wo))
    }
}

// ---------------------------------------------------------------------------------------------
// decoder layer
// ---------------------------------------------------------------------------------------------

struct Layer {
    attn_norm: Rms,
    w_q: Linear,
    w_k: Linear,
    w_v: Linear,
    w_o: Linear,
    q_norm: Rms,
    k_norm: Rms,
    ffn_norm: Rms,
    w_gate: Linear,
    w_up: Linear,
    w_down: Linear,
    attn_res: Tensor,
    ffn_res: Tensor,
}

impl Layer {
    fn load(d_model: usize, d_ffn: usize, vb: VarBuilder) -> Result<Self> {
        let at = vb.pp("attn");
        let ff = vb.pp("ffn");
        Ok(Self {
            attn_norm: Rms::load(d_model, vb.pp("attn_norm"))?,
            w_q: linear_no_bias(d_model, N_Q_HEADS * D_HEAD, at.pp("w_q"))?,
            w_k: linear_no_bias(d_model, N_KV_HEADS * D_HEAD, at.pp("w_k"))?,
            w_v: linear_no_bias(d_model, N_KV_HEADS * D_HEAD, at.pp("w_v"))?,
            w_o: linear_no_bias(N_Q_HEADS * D_HEAD, d_model, at.pp("w_o"))?,
            q_norm: Rms::load(D_HEAD, at.pp("q_norm"))?,
            k_norm: Rms::load(D_HEAD, at.pp("k_norm"))?,
            ffn_norm: Rms::load(d_model, vb.pp("ffn_norm"))?,
            w_gate: linear_no_bias(d_model, d_ffn, ff.pp("w_gate"))?,
            w_up: linear_no_bias(d_model, d_ffn, ff.pp("w_up"))?,
            w_down: linear_no_bias(d_ffn, d_model, ff.pp("w_down"))?,
            attn_res: vb.get(d_model, "attn_res_scale")?,
            ffn_res: vb.get(d_model, "ffn_res_scale")?,
        })
    }

    /// Per-head RMSNorm followed by interleaved RoPE. `t: (1, s, h*d)` -> `(1, h, s, d)`.
    fn heads_norm_rope(
        &self,
        t: &Tensor,
        h: usize,
        norm: &Rms,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let (b, s, _) = t.dims3()?;
        let t = norm.forward(&t.reshape((b, s, h, D_HEAD))?)?;
        let t = t.transpose(1, 2)?.contiguous()?;
        Ok(rope_i(&t, cos, sin)?)
    }

    fn project_q(&self, xn: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        self.heads_norm_rope(&self.w_q.forward(xn)?, N_Q_HEADS, &self.q_norm, cos, sin)
    }

    /// Returns `(k, v)` as `(1, h_kv, s, d)`.
    fn project_kv(&self, xn: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, s, _) = xn.dims3()?;
        let k = self.heads_norm_rope(&self.w_k.forward(xn)?, N_KV_HEADS, &self.k_norm, cos, sin)?;
        let v = self
            .w_v
            .forward(xn)?
            .reshape((b, s, N_KV_HEADS, D_HEAD))?
            .transpose(1, 2)?
            .contiguous()?;
        Ok((k, v))
    }

    /// Output projection + residual, then the SwiGLU FFN + residual. `o: (1, s, hq*d)`.
    fn finish(&self, x: &Tensor, o: &Tensor) -> Result<Tensor> {
        let x = x.broadcast_add(&self.w_o.forward(o)?.broadcast_mul(&self.attn_res)?)?;
        let xn = self.ffn_norm.forward(&x)?;
        let h = (silu(&self.w_gate.forward(&xn)?)? * self.w_up.forward(&xn)?)?;
        let h = self.w_down.forward(&h)?;
        Ok(x.broadcast_add(&h.broadcast_mul(&self.ffn_res)?)?)
    }
}

// ---------------------------------------------------------------------------------------------
// RoPE tables
// ---------------------------------------------------------------------------------------------

const D_AXIS: usize = D_HEAD / 2; // 32 rotary dims per axis
const N_FREQ: usize = D_AXIS / 2; // 16 frequencies

fn inv_freq() -> [f32; N_FREQ] {
    let mut f = [0f32; N_FREQ];
    for (i, v) in f.iter_mut().enumerate() {
        *v = 1.0 / ROPE_THETA.powf((2 * i) as f32 / D_AXIS as f32);
    }
    f
}

fn to_cos_sin(ang: &[f32], rows: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
    let cos: Vec<f32> = ang.iter().map(|a| a.cos()).collect();
    let sin: Vec<f32> = ang.iter().map(|a| a.sin()).collect();
    Ok((
        Tensor::from_vec(cos, (rows, D_AXIS), dev)?,
        Tensor::from_vec(sin, (rows, D_AXIS), dev)?,
    ))
}

/// Rows `0..ho*wo` = vision grid angles `[y*f | x*f]`, last row = BOS (text position 0 -> angle 0).
fn prefill_tables(ho: usize, wo: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
    let f = inv_freq();
    let m = ho * wo;
    let mut ang = vec![0f32; (m + 1) * D_AXIS];
    for p in 0..m {
        let (y, x) = ((p / wo) as f32, (p % wo) as f32);
        for i in 0..N_FREQ {
            ang[p * D_AXIS + i] = y * f[i];
            ang[p * D_AXIS + N_FREQ + i] = x * f[i];
        }
    }
    to_cos_sin(&ang, m + 1, dev)
}

/// Text positions `0..n`: both halves carry `t * f`.
fn text_tables(n: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
    let f = inv_freq();
    let mut ang = vec![0f32; n * D_AXIS];
    for t in 0..n {
        for i in 0..N_FREQ {
            let a = t as f32 * f[i];
            ang[t * D_AXIS + i] = a;
            ang[t * D_AXIS + N_FREQ + i] = a;
        }
    }
    to_cos_sin(&ang, n, dev)
}

// ---------------------------------------------------------------------------------------------
// full model
// ---------------------------------------------------------------------------------------------

type KvCache = Vec<(Tensor, Tensor)>;

pub struct HayaiModel {
    vision: VisionEncoder,
    projector: Projector,
    emb: Tensor,
    layers: Vec<Layer>,
    final_norm: Rms,
    head: Linear,
    pub cfg: HayaiConfig,
    pub device: Device,
}

impl HayaiModel {
    pub fn load(cfg: &HayaiConfig, vb: VarBuilder, device: &Device) -> Result<Self> {
        let vision = VisionEncoder::load(&cfg.vision(), vb.pp("vision_encoder").pp("vision_model"))?;
        let dec = vb.pp("decoder");
        let projector = Projector::load(cfg.d_vision, cfg.d_model, dec.pp("projector"))?;
        let emb = dec.pp("token_embeddings").get((cfg.vocab_size, cfg.d_model), "weight")?;
        let layers = (0..cfg.n_layers)
            .map(|i| Layer::load(cfg.d_model, cfg.d_ffn, dec.pp("layers").pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let final_norm = Rms::load(cfg.d_model, dec.pp("final_norm"))?;
        let head = if dec.pp("output_head").contains_tensor("weight") {
            linear_no_bias(cfg.d_model, cfg.vocab_size, dec.pp("output_head"))?
        } else {
            Linear::new(emb.clone(), None) // tied embeddings
        };
        Ok(Self {
            vision,
            projector,
            emb,
            layers,
            final_norm,
            head,
            cfg: cfg.clone(),
            device: device.clone(),
        })
    }

    fn embed(&self, id: u32) -> Result<Tensor> {
        let idx = Tensor::from_vec(vec![id], 1, &self.device)?;
        Ok(self.emb.index_select(&idx, 0)?.unsqueeze(0)?) // (1,1,d)
    }

    fn logits(&self, x: &Tensor) -> Result<Tensor> {
        // x: (1, 1, d) -> (V,)
        Ok(self.head.forward(&self.final_norm.forward(x)?)?.flatten_all()?)
    }

    fn argmax(logits: &Tensor) -> Result<u32> {
        Ok(logits.argmax(D::Minus1)?.to_scalar::<u32>()?)
    }

    /// Vision tower + projector: `(1, ho*wo, d_model)`, `ho`, `wo`.
    pub fn encode(&self, img: &PreparedImage) -> Result<(Tensor, usize, usize)> {
        let n = img.num_patches();
        let px = Tensor::from_vec(img.patches.clone(), (1, n, img.patch_dim), &self.device)?;
        let feats = self.vision.forward(&px, img.grid_h, img.grid_w)?;
        self.projector.forward(&feats, img.grid_h, img.grid_w)
    }

    /// Run `[vision | BOS]` through the decoder, fill the KV cache and return the logits of BOS.
    fn prefill(&self, vis: &Tensor, ho: usize, wo: usize, bos: u32) -> Result<(Tensor, KvCache)> {
        let m = ho * wo;
        let (cos, sin) = prefill_tables(ho, wo, &self.device)?;
        let mut x = Tensor::cat(&[vis, &self.embed(bos)?], 1)?;
        let mut cache: KvCache = Vec::with_capacity(self.layers.len());
        let last = self.layers.len() - 1;

        for (li, l) in self.layers.iter().enumerate() {
            let xn = l.attn_norm.forward(&x)?;
            let (k, v) = l.project_kv(&xn, &cos, &sin)?;
            let o = if li != last {
                let q = l.project_q(&xn, &cos, &sin)?;
                // vision rows never see text; the BOS row sees everything
                let o_v = attend(
                    &q.narrow(2, 0, m)?.contiguous()?,
                    &k.narrow(2, 0, m)?.contiguous()?,
                    &v.narrow(2, 0, m)?.contiguous()?,
                )?;
                let o_b = attend(&q.narrow(2, m, 1)?.contiguous()?, &k, &v)?;
                Tensor::cat(&[&o_v, &o_b], 1)?
            } else {
                // last layer: only the BOS row is needed downstream
                let xb = xn.narrow(1, m, 1)?.contiguous()?;
                let q = l.project_q(&xb, &cos.narrow(0, m, 1)?, &sin.narrow(0, m, 1)?)?;
                x = x.narrow(1, m, 1)?.contiguous()?;
                attend(&q, &k, &v)?
            };
            x = l.finish(&x, &o)?;
            cache.push((k, v));
        }
        let x = x.narrow(1, x.dim(1)? - 1, 1)?;
        Ok((self.logits(&x)?, cache))
    }

    /// One incremental step: feed `tok` at text position `pos`, return next-token logits.
    fn decode_step(
        &self,
        tok: u32,
        pos: usize,
        cache: &mut KvCache,
        txt_cos: &Tensor,
        txt_sin: &Tensor,
    ) -> Result<Tensor> {
        let cos = txt_cos.narrow(0, pos, 1)?;
        let sin = txt_sin.narrow(0, pos, 1)?;
        let mut x = self.embed(tok)?;
        for (li, l) in self.layers.iter().enumerate() {
            let xn = l.attn_norm.forward(&x)?;
            let q = l.project_q(&xn, &cos, &sin)?;
            let (k, v) = l.project_kv(&xn, &cos, &sin)?;
            let k = Tensor::cat(&[&cache[li].0, &k], 2)?;
            let v = Tensor::cat(&[&cache[li].1, &v], 2)?;
            let o = attend(&q, &k, &v)?;
            cache[li] = (k, v);
            x = l.finish(&x, &o)?;
        }
        self.logits(&x)
    }

    /// Greedy decoding. Returns the generated ids *after* BOS, including a trailing EOS/PAD if the
    /// model emitted one (the caller strips special ids, as `HayaiModel.generate` does).
    pub fn generate_ids(
        &self,
        img: &PreparedImage,
        bos: u32,
        eos: u32,
        pad: u32,
        max_new_tokens: usize,
    ) -> Result<Vec<u32>> {
        self.generate_ids_with(img, bos, eos, pad, max_new_tokens, &|| false)
    }

    /// Same as [`generate_ids`](Self::generate_ids) but polls `cancelled` between the heavy stages
    /// (vision tower, prefill) and before every decoding step; returns an error whose message starts
    /// with `Cancelled` when it fires.
    pub fn generate_ids_with(
        &self,
        img: &PreparedImage,
        bos: u32,
        eos: u32,
        pad: u32,
        max_new_tokens: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<u32>> {
        let max_new = max_new_tokens.max(1);
        anyhow::ensure!(!cancelled(), "Cancelled");
        let (vis, ho, wo) = self.encode(img)?;
        anyhow::ensure!(!cancelled(), "Cancelled");
        let (logits, mut cache) = self.prefill(&vis, ho, wo, bos)?;
        let (txt_cos, txt_sin) = text_tables(max_new + 1, &self.device)?;

        let mut out = Vec::with_capacity(max_new);
        let mut nxt = Self::argmax(&logits)?;
        out.push(nxt);
        let mut step = 1;
        while step < max_new && nxt != eos && nxt != pad {
            anyhow::ensure!(!cancelled(), "Cancelled");
            let logits = self.decode_step(nxt, step, &mut cache, &txt_cos, &txt_sin)?;
            nxt = Self::argmax(&logits)?;
            out.push(nxt);
            step += 1;
        }
        Ok(out)
    }
}
