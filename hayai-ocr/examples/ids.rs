//! Differential-test helper: runs the model on pre-computed patches and prints the greedy ids as JSON.
//!
//!   cargo run --release --example ids -- <model_dir> <inputs.safetensors> <grid_h> <grid_w> <max_new> <bos> <eos> <pad>
//!
//! `<inputs.safetensors>` must hold an f32 tensor `patches` of shape (grid_h*grid_w, patch_dim).

use anyhow::Result;
use candle_core::Device;
use hayai_ocr::{HayaiConfig, PreparedImage};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() == 9, "usage: ids <model_dir> <inputs.safetensors> <gh> <gw> <max_new> <bos> <eos> <pad>");
    let dir = std::path::Path::new(&a[1]);
    let (gh, gw): (usize, usize) = (a[3].parse()?, a[4].parse()?);
    let max_new: usize = a[5].parse()?;
    let (bos, eos, pad): (u32, u32, u32) = (a[6].parse()?, a[7].parse()?, a[8].parse()?);

    let dev = Device::Cpu;
    let cfg = HayaiConfig::from_file(dir.join("config.json"))?;
    let model = hayai_ocr::checkpoint::load_model(dir.join("model.safetensors"), &cfg, &dev)?;

    let inputs = candle_core::safetensors::load(&a[2], &dev)?;
    let patches = inputs.get("patches").expect("missing `patches`");
    let patch_dim = patches.dim(1)?;
    let img = PreparedImage {
        patches: patches.flatten_all()?.to_vec1::<f32>()?,
        grid_h: gh,
        grid_w: gw,
        patch_dim,
    };
    let ids = model.generate_ids(&img, bos, eos, pad, max_new)?;
    println!("{}", serde_json::to_string(&ids)?);
    Ok(())
}
