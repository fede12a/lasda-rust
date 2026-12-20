//! Model configuration.
//!
//! `config.json` of the Hayai checkpoint only carries the decoder sizes. The SigLIP2 vision tower is
//! not described there: the Python code pulls `google/siglip2-base-patch16-naflex` at init time. Its
//! (fixed) hyper-parameters are baked in here as defaults; a `vision_config` object in `config.json`
//! (same keys as HF `Siglip2VisionConfig`) overrides them, mirroring `HayaiModel.__init__`.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    #[serde(default = "d_768")]
    pub hidden_size: usize,
    #[serde(default = "d_3072")]
    pub intermediate_size: usize,
    #[serde(default = "d_12")]
    pub num_hidden_layers: usize,
    #[serde(default = "d_12")]
    pub num_attention_heads: usize,
    #[serde(default = "d_16")]
    pub patch_size: usize,
    #[serde(default = "d_3")]
    pub num_channels: usize,
    /// Number of learned position embeddings (a square grid, 16x16 = 256 for the base model).
    #[serde(default = "d_256")]
    pub num_patches: usize,
    #[serde(default = "d_eps")]
    pub layer_norm_eps: f64,
}

fn d_768() -> usize { 768 }
fn d_3072() -> usize { 3072 }
fn d_12() -> usize { 12 }
fn d_16() -> usize { 16 }
fn d_3() -> usize { 3 }
fn d_256() -> usize { 256 }
fn d_eps() -> f64 { 1e-6 }

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            patch_size: 16,
            num_channels: 3,
            num_patches: 256,
            layer_norm_eps: 1e-6,
        }
    }
}

impl VisionConfig {
    /// Flattened size of one patch (`patch_size * patch_size * num_channels`).
    pub fn patch_dim(&self) -> usize {
        self.patch_size * self.patch_size * self.num_channels
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct HayaiConfig {
    #[serde(default = "d_512")]
    pub d_model: usize,
    #[serde(default = "d_768")]
    pub d_vision: usize,
    #[serde(default = "d_2048")]
    pub d_ffn: usize,
    #[serde(default = "d_12")]
    pub n_layers: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub vision_config: Option<VisionConfig>,
}

fn d_512() -> usize { 512 }
fn d_2048() -> usize { 2048 }

/// Decoder constants that are hard-coded in `modeling_hayai.py`.
pub const N_Q_HEADS: usize = 8;
pub const N_KV_HEADS: usize = 2;
pub const D_HEAD: usize = 64;
pub const ROPE_THETA: f32 = 10000.0;
pub const PROJECTOR_DOWNSCALE: usize = 2;
pub const NORM_EPS: f64 = 1e-6;

impl HayaiConfig {
    pub fn from_file(path: impl AsRef<std::path::Path>) -> anyhow::Result<Self> {
        let s = std::fs::read_to_string(path.as_ref())?;
        Ok(serde_json::from_str(&s)?)
    }

    pub fn vision(&self) -> VisionConfig {
        self.vision_config.clone().unwrap_or_default()
    }
}
