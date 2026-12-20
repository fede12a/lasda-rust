//! The expected-tensor list and the loader must agree, with and without a name prefix, and the
//! verifier must pinpoint a missing tensor / wrong shape.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use hayai_ocr::checkpoint::{expected_tensors, inspect, load_model};
use hayai_ocr::{config::VisionConfig, HayaiConfig};

fn tiny_cfg() -> HayaiConfig {
    HayaiConfig {
        d_model: 32,
        d_vision: 16,
        d_ffn: 48,
        n_layers: 2,
        vocab_size: 50,
        vision_config: Some(VisionConfig {
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            patch_size: 16,
            num_channels: 3,
            num_patches: 256,
            layer_norm_eps: 1e-6,
        }),
    }
}

fn write(cfg: &HayaiConfig, prefix: &str, drop: Option<&str>, extra: bool, path: &std::path::Path) {
    let dev = Device::Cpu;
    let mut m: HashMap<String, Tensor> = HashMap::new();
    for e in expected_tensors(cfg) {
        if Some(e.name.as_str()) == drop {
            continue;
        }
        m.insert(format!("{prefix}{}", e.name), Tensor::ones(e.shape.clone(), DType::F32, &dev).unwrap());
    }
    if extra {
        // like the real file: pooling head + training-only head that the port ignores
        m.insert(format!("{prefix}vision_encoder.vision_model.head.probe"), Tensor::zeros((1, 1, 16), DType::F32, &dev).unwrap());
        m.insert(format!("{prefix}ids_head.weight"), Tensor::zeros((226, 32), DType::F32, &dev).unwrap());
    }
    candle_core::safetensors::save(&m, path).unwrap();
}

#[test]
fn loader_reads_exactly_the_expected_names() {
    let cfg = tiny_cfg();
    let dir = std::env::temp_dir().join("hayai_ckpt_test_ok");
    std::fs::create_dir_all(&dir).unwrap();
    for prefix in ["", "model."] {
        let f = dir.join(format!("w{}.safetensors", prefix.len()));
        write(&cfg, prefix, None, true, &f);
        let r = inspect(&f, &cfg).unwrap();
        assert!(r.is_ok(), "{}", r.render());
        assert_eq!(r.prefix, prefix);
        assert_eq!(r.ignored.len(), 2);
        assert!(r.optional_missing.is_empty());
        let model = load_model(&f, &cfg, &Device::Cpu).expect("load with prefix");
        // Exercise the image encoder, projector and cached decoder with an odd patch grid.
        let image = image::DynamicImage::new_rgb8(16, 48);
        let prepared = hayai_ocr::preprocess(&image, 16, 3).unwrap();
        let ids = model.generate_ids(&prepared, 1, 48, 49, 3).unwrap();
        assert!(!ids.is_empty() && ids.iter().all(|&id| id < 50));
    }
}

#[test]
fn tied_head_is_accepted_and_missing_tensor_is_reported() {
    let cfg = tiny_cfg();
    let dir = std::env::temp_dir().join("hayai_ckpt_test_bad");
    std::fs::create_dir_all(&dir).unwrap();

    let f = dir.join("tied.safetensors");
    write(&cfg, "", Some("decoder.output_head.weight"), false, &f);
    let r = inspect(&f, &cfg).unwrap();
    assert!(r.is_ok());
    assert_eq!(r.optional_missing, vec!["decoder.output_head.weight".to_string()]);
    load_model(&f, &cfg, &Device::Cpu).expect("tied output head fallback");

    let f = dir.join("missing.safetensors");
    write(&cfg, "", Some("decoder.layers.1.attn.q_norm.weight"), false, &f);
    let err = load_model(&f, &cfg, &Device::Cpu).err().expect("must fail").to_string();
    assert!(err.contains("decoder.layers.1.attn.q_norm.weight"), "{err}");

    // wrong d_model in config -> shape mismatches are listed
    let mut other = cfg.clone();
    other.d_model = 64;
    let r = inspect(&f, &other).unwrap();
    assert!(!r.wrong_shape.is_empty());
}
