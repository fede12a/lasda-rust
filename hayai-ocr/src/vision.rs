//! SigLIP2 NaFlex vision tower (inference only, one image at a time, no padding).
//!
//! Matches `Siglip2VisionModel(...).last_hidden_state` for a single image whose valid patches are
//! the whole sequence: linear patch embedding + antialiased-bilinear resized learned position
//! embeddings -> N pre-LN transformer blocks (MHA, gelu-tanh MLP) -> post LayerNorm.

use anyhow::Result;
use candle_core::{Device, Tensor};
use candle_nn::{layer_norm, linear, ops::softmax_last_dim, LayerNorm, Linear, Module, VarBuilder};

use crate::config::VisionConfig;

// ---------------------------------------------------------------------------------------------
// F.interpolate(mode="bilinear", align_corners=False, antialias=True) on a (side x side) grid
// ---------------------------------------------------------------------------------------------

fn tri(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        1.0 - x
    } else {
        0.0
    }
}

/// For each output index: `(xmin, weights)`; mirrors PyTorch's `_compute_indices_min_size_weights_aa`.
fn aa_weights(in_size: usize, out_size: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = in_size as f64 / out_size as f64;
    let support = if scale >= 1.0 { scale } else { 1.0 };
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    (0..out_size)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            let xmin = ((center - support + 0.5) as i64).max(0);
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64);
            let xsize = (xmax - xmin).max(0);
            // the filter argument is scaled by `invscale` (support widens when downscaling)
            let w: Vec<f64> = (0..xsize)
                .map(|j| tri(((j + xmin) as f64 - center + 0.5) * invscale))
                .collect();
            let total: f64 = w.iter().sum();
            let w: Vec<f32> = if total != 0.0 {
                w.iter().map(|v| (*v / total) as f32).collect()
            } else {
                w.iter().map(|v| *v as f32).collect()
            };
            (xmin as usize, w)
        })
        .collect()
}

/// Resize a `(side, side, dim)` row-major table to `(out_h, out_w, dim)`.
pub fn resize_pos_embed(pos: &[f32], side: usize, dim: usize, out_h: usize, out_w: usize) -> Vec<f32> {
    debug_assert_eq!(pos.len(), side * side * dim);
    let wx = aa_weights(side, out_w);
    let wy = aa_weights(side, out_h);

    // horizontal pass: (side, out_w, dim)
    let mut tmp = vec![0f32; side * out_w * dim];
    for y in 0..side {
        for (ox, (xmin, ws)) in wx.iter().enumerate() {
            let dst = &mut tmp[(y * out_w + ox) * dim..(y * out_w + ox + 1) * dim];
            for (j, w) in ws.iter().enumerate() {
                let src = &pos[(y * side + xmin + j) * dim..(y * side + xmin + j + 1) * dim];
                for c in 0..dim {
                    dst[c] += w * src[c];
                }
            }
        }
    }
    // vertical pass: (out_h, out_w, dim)
    let mut out = vec![0f32; out_h * out_w * dim];
    for (oy, (ymin, ws)) in wy.iter().enumerate() {
        for ox in 0..out_w {
            let dst = &mut out[(oy * out_w + ox) * dim..(oy * out_w + ox + 1) * dim];
            for (j, w) in ws.iter().enumerate() {
                let src = &tmp[((ymin + j) * out_w + ox) * dim..((ymin + j) * out_w + ox + 1) * dim];
                for c in 0..dim {
                    dst[c] += w * src[c];
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------

struct Block {
    ln1: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ln2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

pub struct VisionEncoder {
    cfg: VisionConfig,
    patch: Linear,
    pos: Vec<f32>, // (side*side, hidden), kept on host: it is resized per image
    side: usize,
    blocks: Vec<Block>,
    post_ln: LayerNorm,
}

impl VisionEncoder {
    /// `vb` must point at `vision_encoder.vision_model`.
    pub fn load(cfg: &VisionConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.hidden_size;
        let emb = vb.pp("embeddings");
        let patch = linear(cfg.patch_dim(), d, emb.pp("patch_embedding"))?;
        let pos_t = emb
            .pp("position_embedding")
            .get((cfg.num_patches, d), "weight")?;
        let pos = pos_t.flatten_all()?.to_vec1::<f32>()?;
        let side = (cfg.num_patches as f64).sqrt().round() as usize;
        anyhow::ensure!(side * side == cfg.num_patches, "num_patches must be a perfect square");

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        let enc = vb.pp("encoder").pp("layers");
        for i in 0..cfg.num_hidden_layers {
            let l = enc.pp(i);
            let at = l.pp("self_attn");
            blocks.push(Block {
                ln1: layer_norm(d, cfg.layer_norm_eps, l.pp("layer_norm1"))?,
                q: linear(d, d, at.pp("q_proj"))?,
                k: linear(d, d, at.pp("k_proj"))?,
                v: linear(d, d, at.pp("v_proj"))?,
                o: linear(d, d, at.pp("out_proj"))?,
                ln2: layer_norm(d, cfg.layer_norm_eps, l.pp("layer_norm2"))?,
                fc1: linear(d, cfg.intermediate_size, l.pp("mlp").pp("fc1"))?,
                fc2: linear(cfg.intermediate_size, d, l.pp("mlp").pp("fc2"))?,
            });
        }
        let post_ln = layer_norm(d, cfg.layer_norm_eps, vb.pp("post_layernorm"))?;
        Ok(Self { cfg: cfg.clone(), patch, pos, side, blocks, post_ln })
    }

    /// `patches`: `(1, grid_h*grid_w, patch_dim)`. Returns `(1, grid_h*grid_w, hidden)`.
    pub fn forward(&self, patches: &Tensor, grid_h: usize, grid_w: usize) -> Result<Tensor> {
        let dev: &Device = patches.device();
        let d = self.cfg.hidden_size;
        let n = grid_h * grid_w;
        let heads = self.cfg.num_attention_heads;
        let hd = d / heads;
        let scale = 1.0 / (hd as f64).sqrt();

        let pos = resize_pos_embed(&self.pos, self.side, d, grid_h, grid_w);
        let pos = Tensor::from_vec(pos, (1, n, d), dev)?;
        let mut x = self.patch.forward(patches)?.broadcast_add(&pos)?;

        for b in &self.blocks {
            let h = b.ln1.forward(&x)?;
            let split = |t: Tensor| -> Result<Tensor> {
                Ok(t.reshape((1, n, heads, hd))?.transpose(1, 2)?.contiguous()?)
            };
            let q = split(b.q.forward(&h)?)?;
            let k = split(b.k.forward(&h)?)?;
            let v = split(b.v.forward(&h)?)?;
            let att = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
            let att = softmax_last_dim(&att)?;
            let ctx = att.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((1, n, d))?;
            x = (x + b.o.forward(&ctx)?)?;

            let h = b.ln2.forward(&x)?;
            let h = b.fc2.forward(&b.fc1.forward(&h)?.gelu()?)?; // gelu_pytorch_tanh
            x = (x + h)?;
        }
        Ok(self.post_ln.forward(&x)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_when_same_size() {
        let (side, dim) = (4usize, 3usize);
        let pos: Vec<f32> = (0..side * side * dim).map(|i| i as f32 * 0.37).collect();
        let out = resize_pos_embed(&pos, side, dim, side, side);
        for (a, b) in pos.iter().zip(out.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn constant_stays_constant() {
        for &(h, w) in &[(1usize, 1usize), (3, 7), (16, 5), (23, 31), (8, 8)] {
            let pos = vec![2.5f32; 16 * 16 * 2];
            let out = resize_pos_embed(&pos, 16, 2, h, w);
            assert_eq!(out.len(), h * w * 2);
            assert!(out.iter().all(|v| (v - 2.5).abs() < 1e-5), "{h}x{w}");
        }
    }

    #[test]
    fn weights_are_normalized() {
        for &(i, o) in &[(16usize, 5usize), (16, 40), (16, 16), (16, 1)] {
            for (_, w) in aa_weights(i, o) {
                let s: f32 = w.iter().sum();
                assert!((s - 1.0).abs() < 1e-5);
            }
        }
    }
}
