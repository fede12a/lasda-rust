//! Rust port of **Hayai OCR v2.5 Nova** (`JustANormalTinkerer/hayai-ocr-v2.5-nova`).
//!
//! ```no_run
//! use hayai_ocr::{HayaiOcr, GenerateOptions};
//! let dev = candle_core::Device::Cpu;
//! let ocr = HayaiOcr::from_dir("./hayai-ocr-v2.5-nova", &dev)?;
//! let img = image::open("crop.png")?;
//! let text = ocr.recognize(&img, &GenerateOptions::default())?;
//! # anyhow::Ok(())
//! ```

pub mod checkpoint;
pub mod config;
pub mod model;
pub mod preprocess;
pub mod vision;

use std::path::Path;

use anyhow::{Context, Result};
use candle_core::Device;
use image::DynamicImage;
use tokenizers::Tokenizer;

pub use config::HayaiConfig;
pub use model::HayaiModel;
pub use preprocess::{preprocess, preprocess_rgb, PreparedImage};

#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// SigLIP2 NaFlex patch budget: 256 (throughput), 384 (balanced, default), 512 (quality).
    pub max_num_patches: usize,
    pub max_new_tokens: usize,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self { max_num_patches: 384, max_new_tokens: 128 }
    }
}

/// Result of one recognition.
#[derive(Debug, Clone)]
pub struct Recognition {
    pub text: String,
    /// `false` when decoding stopped because the token limit was reached (text may be truncated
    /// or a repetition loop).
    pub finished: bool,
}

pub struct HayaiOcr {
    pub model: HayaiModel,
    pub tokenizer: Tokenizer,
    pub bos: u32,
    pub eos: u32,
    pub pad: u32,
    pub patch_size: usize,
}

impl HayaiOcr {
    /// Load from a directory holding `config.json`, `model.safetensors` and `tokenizer.json`
    /// (e.g. `huggingface-cli download JustANormalTinkerer/hayai-ocr-v2.5-nova --local-dir DIR`).
    pub fn from_dir(dir: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg = HayaiConfig::from_file(dir.join("config.json")).context("reading config.json")?;
        let model = checkpoint::load_model(dir.join("model.safetensors"), &cfg, device)?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;

        // Same fallbacks as `generate()`: `bos or 1`, `eos or 2`, `pad or eos` (0 counts as unset).
        let id = |tok: &str| tokenizer.token_to_id(tok).filter(|&i| i != 0);
        let bos = id("<bos>").unwrap_or(1);
        let eos = id("<eos>").unwrap_or(2);
        let pad = id("<pad>").unwrap_or(eos);

        let patch_size = cfg.vision().patch_size;
        Ok(Self { model, tokenizer, bos, eos, pad, patch_size })
    }

    /// [`from_dir`](Self::from_dir) on the CPU.
    pub fn from_dir_cpu(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_dir(dir, &Device::Cpu)
    }

    /// OCR one crop (a bubble, a text line, a sound effect). Not meant for full pages.
    pub fn recognize(&self, img: &DynamicImage, opts: &GenerateOptions) -> Result<String> {
        let prepared = preprocess(img, self.patch_size, opts.max_num_patches)?;
        self.recognize_prepared(&prepared, opts.max_new_tokens)
    }

    pub fn recognize_prepared(&self, prepared: &PreparedImage, max_new_tokens: usize) -> Result<String> {
        self.recognize_prepared_with(prepared, max_new_tokens, &|| false)
    }

    /// Like [`recognize`](Self::recognize) but stops early (error starting with `Cancelled`) once
    /// `cancelled()` returns true.
    pub fn recognize_with(
        &self,
        img: &DynamicImage,
        opts: &GenerateOptions,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<String> {
        let prepared = preprocess(img, self.patch_size, opts.max_num_patches)?;
        self.recognize_prepared_with(&prepared, opts.max_new_tokens, cancelled)
    }

    pub fn recognize_prepared_with(
        &self,
        prepared: &PreparedImage,
        max_new_tokens: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<String> {
        Ok(self.recognize_detailed_with(prepared, max_new_tokens, cancelled)?.text)
    }

    /// Like [`recognize_prepared_with`](Self::recognize_prepared_with) but also reports whether the
    /// model ended the sequence itself (EOS/PAD) or was cut off by `max_new_tokens`.
    pub fn recognize_detailed_with(
        &self,
        prepared: &PreparedImage,
        max_new_tokens: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Recognition> {
        let ids = self.model.generate_ids_with(prepared, self.bos, self.eos, self.pad, max_new_tokens, cancelled)?;
        let finished = ids.last().is_some_and(|&t| t == self.eos || t == self.pad);
        // `clean = [t for t in seq[1:] if t not in (eos, pad)]` then `decode(skip_special_tokens=True)`
        let clean: Vec<u32> = ids.into_iter().filter(|&t| t != self.eos && t != self.pad).collect();
        let text = self.tokenizer.decode(&clean, true).map_err(anyhow::Error::msg)?;
        Ok(Recognition { text, finished })
    }

    /// Raw greedy token ids (after BOS).
    pub fn generate_ids(&self, prepared: &PreparedImage, max_new_tokens: usize) -> Result<Vec<u32>> {
        self.model.generate_ids(prepared, self.bos, self.eos, self.pad, max_new_tokens)
    }
}
