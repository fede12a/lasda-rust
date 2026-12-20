//! Checkpoint inspection / loading helpers.
//!
//! * [`expected_tensors`] lists every tensor (name + shape) this port reads.
//! * [`inspect`] compares that list with the header of a `model.safetensors` and reports what is
//!   missing, what has a different shape and what is simply ignored (e.g. the SigLIP2 pooling head
//!   or the training-only IDS head).
//! * [`load_model`] runs the check first, so a mismatch is reported as one readable list instead of
//!   a failure on the first missing tensor, and it transparently handles a common name prefix
//!   (e.g. `model.` or `_orig_mod.`).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Result};
use candle_core::{DType, Device};
use safetensors::SafeTensors;
use candle_nn::VarBuilder;

use crate::config::{HayaiConfig, D_HEAD, N_KV_HEADS, N_Q_HEADS};
use crate::model::HayaiModel;

#[derive(Debug, Clone)]
pub struct Expected {
    pub name: String,
    pub shape: Vec<usize>,
    /// Not required: the loader has a fallback (tied output head).
    pub optional: bool,
}

pub fn expected_tensors(cfg: &HayaiConfig) -> Vec<Expected> {
    let mut v = Vec::new();
    let mut add = |name: String, shape: &[usize]| {
        v.push(Expected { name, shape: shape.to_vec(), optional: false });
    };

    // ---- vision tower
    let vc = cfg.vision();
    let (d, i) = (vc.hidden_size, vc.intermediate_size);
    let p = "vision_encoder.vision_model.";
    add(format!("{p}embeddings.patch_embedding.weight"), &[d, vc.patch_dim()]);
    add(format!("{p}embeddings.patch_embedding.bias"), &[d]);
    add(format!("{p}embeddings.position_embedding.weight"), &[vc.num_patches, d]);
    for l in 0..vc.num_hidden_layers {
        let q = format!("{p}encoder.layers.{l}.");
        for ln in ["layer_norm1", "layer_norm2"] {
            add(format!("{q}{ln}.weight"), &[d]);
            add(format!("{q}{ln}.bias"), &[d]);
        }
        for pr in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            add(format!("{q}self_attn.{pr}.weight"), &[d, d]);
            add(format!("{q}self_attn.{pr}.bias"), &[d]);
        }
        add(format!("{q}mlp.fc1.weight"), &[i, d]);
        add(format!("{q}mlp.fc1.bias"), &[i]);
        add(format!("{q}mlp.fc2.weight"), &[d, i]);
        add(format!("{q}mlp.fc2.bias"), &[d]);
    }
    add(format!("{p}post_layernorm.weight"), &[d]);
    add(format!("{p}post_layernorm.bias"), &[d]);

    // ---- projector
    let (dm, dv, df, vsz) = (cfg.d_model, cfg.d_vision, cfg.d_ffn, cfg.vocab_size);
    let ud = dv * 4;
    add("decoder.projector.norm.weight".into(), &[ud]);
    add("decoder.projector.norm.bias".into(), &[ud]);
    add("decoder.projector.mlp.0.weight".into(), &[dm, ud]);
    add("decoder.projector.mlp.2.weight".into(), &[dm, dm]);
    add("decoder.projector.out_norm.weight".into(), &[dm]);

    // ---- decoder
    add("decoder.token_embeddings.weight".into(), &[vsz, dm]);
    for l in 0..cfg.n_layers {
        let q = format!("decoder.layers.{l}.");
        add(format!("{q}attn_norm.weight"), &[dm]);
        add(format!("{q}ffn_norm.weight"), &[dm]);
        add(format!("{q}attn.w_q.weight"), &[N_Q_HEADS * D_HEAD, dm]);
        add(format!("{q}attn.w_k.weight"), &[N_KV_HEADS * D_HEAD, dm]);
        add(format!("{q}attn.w_v.weight"), &[N_KV_HEADS * D_HEAD, dm]);
        add(format!("{q}attn.w_o.weight"), &[dm, N_Q_HEADS * D_HEAD]);
        add(format!("{q}attn.q_norm.weight"), &[D_HEAD]);
        add(format!("{q}attn.k_norm.weight"), &[D_HEAD]);
        add(format!("{q}ffn.w_gate.weight"), &[df, dm]);
        add(format!("{q}ffn.w_up.weight"), &[df, dm]);
        add(format!("{q}ffn.w_down.weight"), &[dm, df]);
        add(format!("{q}attn_res_scale"), &[dm]);
        add(format!("{q}ffn_res_scale"), &[dm]);
    }
    add("decoder.final_norm.weight".into(), &[dm]);
    v.push(Expected {
        name: "decoder.output_head.weight".into(),
        shape: vec![vsz, dm],
        optional: true,
    });
    v
}

#[derive(Debug, Default)]
pub struct Report {
    /// Prefix shared by all names in the file (`""`, `"model."`, ...).
    pub prefix: String,
    pub missing: Vec<String>,
    pub optional_missing: Vec<String>,
    pub wrong_shape: Vec<(String, Vec<usize>, Vec<usize>)>, // name, expected, found
    /// In the file but not read by this port (name, shape).
    pub ignored: Vec<(String, Vec<usize>)>,
    pub total_params: usize,
    pub used_params: usize,
}

impl Report {
    pub fn is_ok(&self) -> bool {
        self.missing.is_empty() && self.wrong_shape.is_empty()
    }

    pub fn render(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let m = |n: usize| n as f64 / 1e6;
        let _ = writeln!(
            s,
            "checkpoint: {:.2}M params in file, {:.2}M used by this port, {:.2}M ignored{}",
            m(self.total_params),
            m(self.used_params),
            m(self.total_params - self.used_params),
            if self.prefix.is_empty() { String::new() } else { format!(" (name prefix `{}`)", self.prefix) }
        );
        let _ = writeln!(s, "  missing required tensors: {}", self.missing.len());
        for n in self.missing.iter().take(40) {
            let _ = writeln!(s, "    - {n}");
        }
        let _ = writeln!(s, "  shape mismatches: {}", self.wrong_shape.len());
        for (n, e, f) in self.wrong_shape.iter().take(40) {
            let _ = writeln!(s, "    - {n}: expected {e:?}, found {f:?}");
        }
        if !self.optional_missing.is_empty() {
            let _ = writeln!(s, "  optional, absent (fallback used): {:?}", self.optional_missing);
        }
        let _ = writeln!(s, "  ignored tensors in file: {}", self.ignored.len());
        // group by the first three path components to keep this short
        let mut groups: Vec<(String, usize, usize)> = Vec::new();
        for (n, sh) in &self.ignored {
            let key = n.split('.').take(3).collect::<Vec<_>>().join(".");
            let numel: usize = sh.iter().product();
            match groups.iter_mut().find(|g| g.0 == key) {
                Some(g) => {
                    g.1 += 1;
                    g.2 += numel;
                }
                None => groups.push((key, 1, numel)),
            }
        }
        for (k, c, n) in groups.iter().take(20) {
            let _ = writeln!(s, "    ~ {k}.* ({c} tensors, {:.2}M params)", m(*n));
        }
        s
    }
}

/// Name prefix of the file: whatever precedes `decoder.token_embeddings.weight`.
pub fn detect_prefix(names: &[String]) -> String {
    const ANCHOR: &str = "decoder.token_embeddings.weight";
    names.iter().find_map(|n| n.strip_suffix(ANCHOR)).unwrap_or("").to_string()
}

pub fn inspect(weights: impl AsRef<Path>, cfg: &HayaiConfig) -> Result<Report> {
    inspect_bytes(&std::fs::read(weights.as_ref())?, cfg)
}

fn inspect_bytes(bytes: &[u8], cfg: &HayaiConfig) -> Result<Report> {
    let st = SafeTensors::deserialize(bytes)?;
    let found: HashMap<String, Vec<usize>> =
        st.tensors().into_iter().map(|(n, t)| (n, t.shape().to_vec())).collect();
    let names: Vec<String> = found.keys().cloned().collect();
    let prefix = detect_prefix(&names);

    let mut r = Report { prefix: prefix.clone(), ..Default::default() };
    let mut used: std::collections::HashSet<String> = std::collections::HashSet::new();
    for e in expected_tensors(cfg) {
        let full = format!("{prefix}{}", e.name);
        match found.get(&full) {
            None if e.optional => r.optional_missing.push(e.name),
            None => r.missing.push(e.name),
            Some(sh) => {
                used.insert(full.clone());
                r.used_params += sh.iter().product::<usize>();
                if *sh != e.shape {
                    r.wrong_shape.push((e.name, e.shape, sh.clone()));
                }
            }
        }
    }
    for (n, sh) in &found {
        r.total_params += sh.iter().product::<usize>();
        if !used.contains(n) {
            r.ignored.push((n.clone(), sh.clone()));
        }
    }
    r.ignored.sort();
    Ok(r)
}

/// Check the checkpoint, then build the model from it (f32). Fails with the full report on mismatch.
pub fn load_model(weights: impl AsRef<Path>, cfg: &HayaiConfig, device: &Device) -> Result<HayaiModel> {
    let weights = weights.as_ref();
    let bytes = std::fs::read(weights)?;
    let report = inspect_bytes(&bytes, cfg)?;
    if !report.is_ok() {
        bail!("checkpoint does not match the expected layout:\n{}", report.render());
    }
    // Validate and load the same owned bytes, even if the model file changes on disk.
    let vb = VarBuilder::from_buffered_safetensors(bytes, DType::F32, device)?;
    let prefix = report.prefix.trim_end_matches('.');
    let vb = if prefix.is_empty() { vb } else { vb.pp(prefix) };
    HayaiModel::load(cfg, vb, device)
}
