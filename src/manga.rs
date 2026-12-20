//! Local Japanese OCR. Both ONNX graphs execute through the Rust tract runtime.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    collections::HashSet,
    path::Path,
    sync::{Arc, Mutex, OnceLock, atomic::{AtomicBool, Ordering}},
};
use tract_onnx::prelude::*;

type Network = SimplePlan<TypedFact, Box<dyn TypedOp>, TypedModel>;

fn build_crop_pool(workers: usize) -> Option<rayon::ThreadPool> {
    let workers = workers.clamp(1, crate::profile::manga_worker_limit());
    if workers == 1 {
        return None;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .thread_name(|index| format!("manga-ocr-{index}"))
        .build()
        .map_err(|error| crate::log::warn(format!("MangaOCR could not start its thread pool: {error}")))
        .ok()
}
#[derive(Debug)]
pub enum RecognitionMiss {
    NoText,
    TokenLimit,
}
impl std::fmt::Display for RecognitionMiss {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NoText => "OCR returned no text",
            Self::TokenLimit => "OCR reached the token limit without EOS; try a smaller text crop",
        })
    }
}
impl std::error::Error for RecognitionMiss {}

pub fn text_or_empty(result: Result<String>) -> Result<String> {
    match result {
        Err(error) if error.downcast_ref::<RecognitionMiss>().is_some() => Ok(String::new()),
        other => other,
    }
}
struct CpuNetworks {
    encoder: Network,
    decoder: Network,
    long_decoder: Mutex<Option<Arc<Network>>>,
}

pub struct MangaOcr {
    crop_pool: Option<rayon::ThreadPool>,
    cpu: OnceLock<Result<CpuNetworks, String>>,
    model_dir: std::path::PathBuf,
    #[cfg(windows)]
    gpu: Mutex<Option<crate::cuda::MangaSessions>>,
    short_length: usize,
    vocab: Vec<String>,
    special: HashSet<usize>,
    start: i64,
    eos: i64,
    max_length: usize,
    ngram: usize,
}
fn json(path: &Path) -> Result<Value> {
    serde_json::from_slice(&std::fs::read(path).with_context(|| path.display().to_string())?)
        .with_context(|| format!("Invalid JSON: {}", path.display()))
}
impl MangaOcr {
    pub fn load(dir: &Path) -> Result<Self> {
        crate::log::result("load MangaOCR model", Self::load_inner(dir))
    }
    pub fn load_with_workers(dir: &Path, workers: usize) -> Result<Self> {
        let mut model = Self::load(dir)?;
        model.crop_pool = build_crop_pool(workers);
        let active = model.crop_pool().map_or(1, rayon::ThreadPool::current_num_threads);
        let limit = crate::profile::manga_worker_limit();
        crate::log::info(format!(
            "MangaOCR workers for this run: {active} (requested {workers}, limit {limit} with {} available CPU threads)",
            crate::profile::cpu_threads(),
        ));
        Ok(model)
    }
    pub fn crop_pool(&self) -> Option<&rayon::ThreadPool> {
        self.crop_pool.as_ref()
    }
    fn load_inner(dir: &Path) -> Result<Self> {
        let config = json(&dir.join("generation_config.json"))?;
        let tokenizer = json(&dir.join("tokenizer.json"))?;
        ensure!(
            tokenizer["decoder"]["type"] == "WordPiece" && tokenizer["decoder"]["prefix"] == "##",
            "Expected MangaOCR WordPiece tokenizer"
        );
        let words = tokenizer["model"]["vocab"]
            .as_object()
            .context("Missing vocabulary")?;
        let mut vocab = vec![String::new(); words.len()];
        for (word, id) in words {
            let id = id.as_u64().context("Invalid vocabulary ID")? as usize;
            ensure!(
                id < vocab.len() && vocab[id].is_empty(),
                "Invalid vocabulary indices"
            );
            vocab[id] = word.clone();
        }
        ensure!(vocab.iter().all(|v| !v.is_empty()), "Incomplete vocabulary");
        let special = tokenizer["added_tokens"]
            .as_array()
            .context("Missing special tokens")?
            .iter()
            .filter(|v| v["special"] == true)
            .filter_map(|v| v["id"].as_u64().map(|x| x as usize))
            .collect();
        let start = config["decoder_start_token_id"]
            .as_i64()
            .context("Missing start token")?;
        let eos = config["eos_token_id"]
            .as_i64()
            .context("Missing EOS token")?;
        ensure!(
            start >= 0
                && eos >= 0
                && (start as usize) < vocab.len()
                && (eos as usize) < vocab.len(),
            "Invalid start/EOS token"
        );
        let max_length = config["max_length"]
            .as_u64()
            .context("Missing max_length")? as usize;
        ensure!(
            (2..=512).contains(&max_length),
            "Unsupported maximum sequence length"
        );
        let short_length = max_length.min(32);
        #[cfg(windows)]
        let gpu = {
            use crate::gpu_support::Backend;
            let backend = match crate::gpu_support::active() {
                Some(Backend::DirectMl(key)) => Some(("DirectML", crate::cuda::MangaSessions::load_with(dir, |model| {
                    crate::directml::load(model, key).map(|(session, _)| session)
                }))),
                _ if crate::cuda::requested() => Some(("CUDA", crate::cuda::MangaSessions::load(dir))),
                _ => None,
            };
            backend.and_then(|(name, result)| match result {
                Ok(sessions) => {
                    crate::log::info(format!("MangaOCR recognition backend: {name}"));
                    Some(sessions)
                }
                Err(error) => {
                    crate::log::warn(format!("MangaOCR {name} unavailable; using CPU recognition: {error:#}"));
                    None
                }
            })
        };
        let model = Self {
            crop_pool: None,
            cpu: OnceLock::new(),
            model_dir: dir.into(),
            #[cfg(windows)]
            gpu: Mutex::new(gpu),
            short_length,
            vocab,
            special,
            start,
            eos,
            max_length,
            ngram: config["no_repeat_ngram_size"].as_u64().unwrap_or(0) as usize,
        };
        #[cfg(windows)]
        if model.gpu.lock().is_ok_and(|state| state.is_some()) {
            return Ok(model);
        }
        model.cpu_networks()?;
        Ok(model)
    }

    fn cpu_networks(&self) -> Result<&CpuNetworks> {
        self.cpu.get_or_init(|| {
            let load = || -> Result<CpuNetworks> {
                let encoder = tract_onnx::onnx()
                    .model_for_path(self.model_dir.join("encoder_model.onnx"))?
                    .with_input_fact(0, f32::fact([1, 3, 224, 224]).into())?
                    .into_optimized()?
                    .into_runnable()?;
                let decoder = load_decoder(&self.model_dir.join("decoder_model.onnx"), self.short_length)?;
                Ok(CpuNetworks { encoder, decoder, long_decoder: Mutex::new(None) })
            };
            load().map_err(|err| format!("{err:#}"))
        }).as_ref().map_err(|err| anyhow::anyhow!("{err}"))
    }
    pub fn extract(&self, path: &Path, cancel: &AtomicBool) -> Result<String> {
        check_cancel(cancel)?;
        self.extract_with_furigana(&crate::input_image::open(path)?.into_rgb8(), cancel)
    }
    pub fn extract_with_furigana(&self, image: &image::RgbImage, cancel: &AtomicBool) -> Result<String> {
        let original = self.extract_rgb(image, cancel)?;
        crate::furigana::extract(image, original, |crop| text_or_empty(self.extract_rgb(crop, cancel)))
    }
    pub fn extract_rgb(&self, image: &image::RgbImage, cancel: &AtomicBool) -> Result<String> {
        check_cancel(cancel)?;
        let pixels = encoder_pixels(image);
        let result = self.extract_tensor(pixels, cancel);
        match &result {
            Err(error) if error.downcast_ref::<RecognitionMiss>().is_some() => crate::log::warn(format!("OCR box: engine=MangaOCR; size={}x{}; empty=true; {error}", image.width(), image.height())),
            other => crate::log::ocr_box("MangaOCR", image.width(), image.height(), other.as_ref().ok().map(|text| text.trim().is_empty())),
        }
        result
    }
    #[cfg(test)]
    fn extract_resized(&self, input: image::RgbImage, cancel: &AtomicBool) -> Result<String> {
        let pixels = tract_ndarray::Array4::from_shape_fn((1, 3, 224, 224), |(_, c, y, x)| {
            input.get_pixel(x as u32, y as u32)[c] as f32 / 127.5 - 1.0
        });
        self.extract_tensor(pixels, cancel)
    }

    fn extract_tensor(&self, pixels: tract_ndarray::Array4<f32>, cancel: &AtomicBool) -> Result<String> {
        #[cfg(windows)]
        {
            let mut backend = self.gpu.lock().map_err(|_| anyhow::anyhow!("MangaOCR GPU lock is poisoned"))?;
            check_cancel(cancel)?;
            if let Some(gpu) = backend.as_mut() {
                let result = gpu.recognize(
                    pixels.as_slice().context("Non-contiguous MangaOCR input")?,
                    |next| self.decode(cancel, next),
                    |ids, row| self.next_token(ids, row.iter().copied()),
                );
                match result {
                    Ok(_) => return result,
                    Err(ref err) if err.is::<RecognitionMiss>() || cancel.load(Ordering::Relaxed) => return result,
                    Err(err) => {
                        *backend = None;
                        crate::log::warn(format!("MangaOCR GPU failed; retrying on CPU: {err:#}"));
                    }
                }
            }
        }
        let cpu = self.cpu_networks()?;
        let hidden = cpu
            .encoder
            .run(tvec!(pixels.into_tensor().into()))?
            .remove(0);
        ensure!(
            hidden.shape() == [1, 197, 192],
            "Unexpected encoder output shape"
        );
        let mut long_decoder = None;
        self.decode(cancel, |ids| {
            let long = ids.len() > self.short_length;
            if long && long_decoder.is_none() {
                let mut shared = cpu.long_decoder.lock()
                    .map_err(|_| anyhow::anyhow!("MangaOCR long decoder lock is poisoned"))?;
                check_cancel(cancel)?;
                if shared.is_none() {
                    *shared = Some(Arc::new(load_decoder(&self.model_dir.join("decoder_model.onnx"), self.max_length)?));
                }
                long_decoder = shared.clone();
                check_cancel(cancel)?;
            }
            let length = if long {
                self.max_length
            } else {
                self.short_length
            };
            let decoder = if long {
                long_decoder.as_deref().context("Missing long decoder")?
            } else {
                &cpu.decoder
            };
            let mut padded = ids.to_vec();
            padded.resize(length, 0);
            let tokens = tract_ndarray::Array2::from_shape_vec((1, length), padded)?;
            let output = decoder.run(tvec!(tokens.into_tensor().into(), hidden.clone()))?;
            let logits = output[0].to_array_view::<f32>()?;
            ensure!(
                logits.shape() == [1, length, self.vocab.len()],
                "Unexpected decoder logits shape"
            );
            let row = logits.slice(tract_ndarray::s![0, ids.len() - 1, ..]);
            self.next_token(ids, row.iter().copied())
        })
    }

    fn next_token(&self, ids: &[i64], scores: impl ExactSizeIterator<Item = f32>) -> Result<usize> {
        ensure!(scores.len() == self.vocab.len(), "Unexpected decoder vocabulary size");
        let blocked = banned_tokens(ids, self.ngram);
        Ok(scores
                .enumerate()
                .filter(|(id, score)| score.is_finite() && !blocked.contains(&(*id as i64)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .context("No valid decoder token")?
                .0)
    }

    fn decode(&self, cancel: &AtomicBool, mut next: impl FnMut(&[i64]) -> Result<usize>) -> Result<String> {
        let mut ids = vec![self.start];
        while ids.len() < self.max_length {
            check_cancel(cancel)?;
            let token = next(&ids)?;
            check_cancel(cancel)?;
            if token as i64 == self.eos {
                let text = ids
                    .iter()
                    .filter(|id| !self.special.contains(&(**id as usize)))
                    .map(|id| self.vocab[*id as usize].trim_start_matches("##"))
                    .collect::<String>()
                    .replace(' ', "");
                if text.is_empty() {
                    return Err(RecognitionMiss::NoText.into());
                }
                return Ok(text);
            }
            ids.push(token as i64);
        }
        Err(RecognitionMiss::TokenLimit.into())
    }
}
fn grayscale(image: &image::RgbImage) -> image::GrayImage {
    image::GrayImage::from_fn(image.width(), image.height(), |x, y| {
        let [r, g, b] = image.get_pixel(x, y).0.map(u32::from);
        let gray = ((299 * r + 587 * g + 114 * b + 500) / 1000) as u8;
        image::Luma([gray])
    })
}

fn encoder_pixels(image: &image::RgbImage) -> tract_ndarray::Array4<f32> {
    let resized = image::imageops::resize(&grayscale(image), 224, 224, image::imageops::FilterType::Triangle);
    let plane: Vec<_> = resized.as_raw().iter().map(|&value| value as f32 / 127.5 - 1.0).collect();
    tract_ndarray::Array4::from_shape_fn((1, 3, 224, 224), |(_, _, y, x)| plane[y * 224 + x])
}

#[cfg(test)]
fn grayscale_rgb(image: &image::RgbImage) -> image::RgbImage {
    image::DynamicImage::ImageLuma8(grayscale(image)).into_rgb8()
}

fn load_decoder(path: &Path, length: usize) -> Result<Network> {
    let onnx = tract_onnx::onnx();
    let mut proto = onnx.proto_model_for_path(path)?;
    let graph = proto.graph.as_mut().context("Missing decoder graph")?;
    let range = graph
        .node
        .iter()
        .position(|n| n.name == "/decoder/bert/Range" && n.op_type == "Range")
        .context("Unsupported MangaOCR decoder: expected BERT position range")?;
    let node = graph.node.remove(range);
    ensure!(node.output.len() == 1, "Invalid position range");
    // For this export Range(0, input_ids.shape[1], 1) supplies positions.
    // Specialize it with the fixed input length before tract inference,
    // avoiding its I64/TDim conflict. The model file is never modified.
    graph.initializer.push(tract_onnx::pb::TensorProto {
        name: node.output[0].clone(),
        dims: vec![length as i64],
        data_type: 7,
        int64_data: (0..length as i64).collect(),
        ..Default::default()
    });
    let mut decoder = onnx.model_for_proto_model(&proto)?;
    // Fixed padding avoids tract's symbolic Range translation limitation.
    // The decoder's causal attention mask prevents later padding from
    // affecting logits at the current token position.
    decoder.set_input_fact(0, i64::fact([1, length]).into())?;
    decoder.set_input_fact(1, f32::fact([1, 197, 192]).into())?;
    let decoder = decoder.into_optimized()?.into_runnable()?;
    Ok(decoder)
}
fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    ensure!(
        !cancel.load(Ordering::Relaxed),
        "Cancelled. No batch output saved."
    );
    Ok(())
}
fn banned_tokens(ids: &[i64], n: usize) -> HashSet<i64> {
    if n == 0 || ids.len() < n {
        return HashSet::new();
    }
    let suffix = &ids[ids.len() - (n - 1)..];
    ids.windows(n)
        .filter(|w| &w[..n - 1] == suffix)
        .map(|w| w[n - 1])
        .collect()
}
#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    #[ignore = "requires the portable ONNX Runtime, local models and sample crop"]
    fn onnx_runtime_mangaocr_graphs_decode_the_original_crop() {
        let models = std::path::PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let crop = image::open(std::env::var_os("LASDA_HAYAI_CROP").unwrap()).unwrap().into_rgb8();
        let dir = models.join("manga-ocr");
        let model = MangaOcr::load(&dir).unwrap();
        crate::cuda::initialize().unwrap();
        let mut ort = crate::cuda::MangaSessions::load_with(&dir, |path| {
            if std::env::var_os("LASDA_TEST_DIRECTML").is_some() {
                crate::directml::load(path, "Auto").map(|(session, _)| session)
            } else {
                Ok(ort::session::Session::builder()?.commit_from_file(path)?)
            }
        }).unwrap();
        let cancel = AtomicBool::new(false);
        let pixels = encoder_pixels(&crop);
        let result = ort.recognize(
            pixels.as_slice().unwrap(),
            |next| model.decode(&cancel, next),
            |ids, row| model.next_token(ids, row.iter().copied()),
        ).unwrap();
        assert_eq!(result, "学校で教わるんだ");
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an NVIDIA GPU, matching CUDA runtime, local models and sample crop"]
    fn cuda_recognizes_printed_furigana_without_cpu_fallback() {
        let models = std::path::PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let crop = image::open(std::env::var_os("LASDA_HAYAI_CROP").unwrap()).unwrap().into_rgb8();
        let model = MangaOcr::load(&models.join("manga-ocr")).unwrap();
        assert!(crate::cuda::requested());
        assert!(model.gpu.lock().unwrap().is_some());
        assert_eq!(
            model.extract_with_furigana(&crop, &AtomicBool::new(false)).unwrap(),
            "学(がっ)校(こう)で教(おそ)わるんだ"
        );
        assert!(model.gpu.lock().unwrap().is_some());
        assert!(model.cpu.get().is_none());
    }

    #[test]
    fn each_worker_pool_uses_its_profiles_limit() {
        let mut profile = crate::profile::OcrProfile::default();
        let auto = profile.manga_workers();
        let original = build_crop_pool(auto);
        profile.settings.insert(crate::profile::MANGAOCR_WORKERS.into(), "1".into());
        assert!(build_crop_pool(profile.manga_workers()).is_none());
        assert_eq!(
            original.as_ref().map_or(1, rayon::ThreadPool::current_num_threads),
            auto,
        );
    }

    #[test]
    #[ignore = "requires actual page 008 and local models"]
    fn page008_printed_furigana() {
        use crate::reader::CropReader;
        let path = std::path::PathBuf::from(std::env::var_os("LASDA_FURIGANA_SAMPLE").unwrap());
        let models = std::path::PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let page = image::open(path).unwrap().into_rgb8();
        let reader = MangaOcr::load(&models.join("manga-ocr")).unwrap();
        let cancel = AtomicBool::new(false);
        for (area, expected, without_furigana) in [
            ([90,1190,185,215], "危(き)険(けん)なのはこっちの方(ほう)だ", "危険なのはこっちの方だ"),
            ([1186,1605,164,253], "学(がっ)校(こう)で教(おそ)わるんだ", "学校で教わるんだ"),
        ] {
            let crop = image::imageops::crop_imm(&page,area[0],area[1],area[2],area[3]).to_image();
            assert_eq!(reader.read(&crop, true, &cancel).unwrap(), expected);
            assert_eq!(reader.read(&crop, false, &cancel).unwrap(), without_furigana);
        }
        let detector = crate::detector::Detector::load(&models.join("comictextdetector.pt.onnx")).unwrap();
        let blocks = crate::review::local_blocks(&std::path::PathBuf::from(std::env::var_os("LASDA_FURIGANA_SAMPLE").unwrap()), &detector, &reader, &crate::profile::OcrProfile::default(), &cancel).unwrap();
        let texts: Vec<_> = blocks.iter().map(|b| b.text.as_str()).collect();
        assert_eq!(texts.len(), 2);
        assert!(texts.contains(&"危(き)険(けん)なのはこっちの方(ほう)だ"));
        assert!(texts.contains(&"学(がっ)校(こう)で教(おそ)わるんだ"));
    }

    #[test]
    #[ignore = "requires the original 0140.jpg and local models"]
    fn page0140_preserves_both_dialogue_groups_and_removes_the_duplicate() {
        let path = std::path::PathBuf::from(std::env::var_os("LASDA_PAGE_0140").unwrap());
        let models = std::path::PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let reader = MangaOcr::load_with_workers(&models.join("manga-ocr"), 4).unwrap();
        let detector = crate::detector::Detector::load(&models.join("comictextdetector.pt.onnx")).unwrap();
        let blocks = crate::review::local_blocks(&path, &detector, &reader, &crate::profile::OcrProfile::default(), &AtomicBool::new(false)).unwrap();
        let top: Vec<_> = blocks.iter().filter(|b| b.area.is_some_and(|a| a[1] < 0.2)).map(|b| b.text.as_str()).collect();
        assert_eq!(top.len(), 2, "{top:?}");
        assert!(top.iter().any(|text| text.contains("成(なる)海(み)")), "{top:?}");
        assert!(top.iter().any(|text| text.contains("落(お)ち着") && !text.contains("着(ワ)")), "{top:?}");
        let dialogue: Vec<_> = blocks.iter().map(|b| b.text.as_str()).collect();
        assert!(dialogue.iter().any(|text| text.contains("もしかして久方") || text.contains("もしかして久(")), "{dialogue:?}");
    }

    #[test]
    fn single_channel_resize_matches_previous_encoder_input() {
        let image = image::RgbImage::from_fn(97, 351, |x, y| {
            image::Rgb([(x * 7) as u8, (y * 3) as u8, (x + y) as u8])
        });
        let old = image::imageops::resize(&grayscale_rgb(&image), 224, 224, image::imageops::FilterType::Triangle);
        let actual = encoder_pixels(&image);
        for ((_, c, y, x), &value) in actual.indexed_iter() {
            assert_eq!(value, old.get_pixel(x as u32, y as u32)[c] as f32 / 127.5 - 1.0);
        }
    }

    #[test]
    #[ignore = "requires the original 0137.jpg and local models"]
    fn page0137_reads_each_lobe_of_the_connected_balloons() {
        let path = std::path::PathBuf::from(std::env::var_os("LASDA_PAGE_0137").unwrap());
        let models = std::path::PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let model = models.join("comictextdetector.pt.onnx");
        let profile = crate::profile::OcrProfile::default();
        let detector = if std::env::var_os("LASDA_TEST_DIRECTML").is_some() {
            let detector = crate::detector::Detector::load_for_profile(&model, &profile, 1).unwrap();
            assert!(detector.device_name().starts_with("DirectML GPU"), "{}", detector.device_name());
            detector
        } else {
            crate::detector::Detector::load(&model).unwrap()
        };
        println!("Detector: {}", detector.device_name());
        let readers: [(&str, Box<dyn crate::reader::CropReader>); 2] = [
            ("MangaOCR", Box::new(MangaOcr::load_with_workers(&models.join("manga-ocr"), 4).unwrap())),
            ("Hayai", Box::new(crate::hayai::HayaiOcr::load(&models.join("hayai-ocr")).unwrap())),
        ];
        for (engine, reader) in readers {
            let blocks = crate::review::local_blocks(&path, &detector, reader.as_ref(), &profile, &AtomicBool::new(false)).unwrap();
            let middle: Vec<_> = blocks.iter()
                .filter(|b| b.area.is_some_and(|a| (0.56..0.70).contains(&a[1])))
                .map(|b| b.text.as_str()).collect();
            println!("{engine} middle of 0137: {middle:?}");
            assert_eq!(blocks.len(), 10, "{engine}");
            assert_eq!(middle.len(), 5, "{engine}");
            assert!(middle[1].starts_with('何') && middle[1].contains("ですか"), "{middle:?}");
            assert!(middle[2].contains("働"), "{middle:?}");
            assert!(middle[3].contains("いつも"), "{middle:?}");
            assert!(middle[4].contains("できたのか"), "{middle:?}");
            assert!(blocks[0].text.contains("人(じん)様(さま)"), "{engine}: {}", blocks[0].text);
        }
    }

    #[test]
    #[ignore = "requires actual page 008 and local models; explicit furigana diagnosis"]
    fn diagnose_page008_grayscale_empty_handling_and_detector_filters() {
        let path = std::path::PathBuf::from(std::env::var_os("LASDA_FURIGANA_SAMPLE").unwrap());
        let models = std::path::PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let page = image::open(&path).unwrap().into_rgb8();
        let bubble = image::imageops::crop_imm(&page, 1186, 1605, 164, 253).to_image();
        let cancel = AtomicBool::new(false);
        let reader = MangaOcr::load(&models.join("manga-ocr")).unwrap();
        let current = reader.extract_rgb(&bubble, &cancel).unwrap();
        let legacy_input = image::imageops::resize(&bubble, 224, 224, image::imageops::FilterType::Triangle);
        let gray_input = image::imageops::resize(&grayscale_rgb(&bubble), 224, 224, image::imageops::FilterType::Triangle);
        let inputs_equal = legacy_input == gray_input;
        let legacy = reader.extract_resized(legacy_input, &cancel).unwrap();
        println!("MangaOCR grayscale bisect: inputs_equal={inputs_equal}, outputs_equal={}, raw_empty={}, full_bubble_has_school_ruby={}", current == legacy, current.is_empty(), current.contains("がっこう"));
        assert!(inputs_equal);
        assert_eq!(current, legacy);
        assert!(!current.is_empty());
        assert_eq!(text_or_empty(Ok(current.clone())).unwrap(), current);
        for (name, area, expected) in [("school", [1306, 1618, 29, 100], "がっこう"), ("teach", [1240, 1618, 25, 62], "おそ")] {
            let crop = image::imageops::crop_imm(&page, area[0], area[1], area[2], area[3]).to_image();
            let text = reader.extract_rgb(&crop, &cancel).unwrap();
            println!("MangaOCR isolated {name}: reading_matched={}", text == expected);
            assert_eq!(text, expected);
        }
        let detector = crate::detector::Detector::load(&models.join("comictextdetector.pt.onnx")).unwrap();
        let profile = crate::profile::OcrProfile::default();
        let (normal, scale) = detector.profile_boxes(&page, &profile).unwrap();
        let mut unfiltered = profile.clone();
        unfiltered.settings.insert("Box Min Size".into(), "0".into());
        let (all, _) = detector.profile_boxes(&page, &unfiltered).unwrap();
        let coordinates = |boxes: Vec<crate::detector::BoxDetection>| boxes.into_iter().map(|b| b.xyxy).collect::<Vec<_>>();
        println!("CTD min-size bisect: configured={}, normal_boxes={}, zero_min_boxes={}; padding={}, right_padding={}", profile.number("Box Min Size"), normal.len(), all.len(), profile.number("Box Padding Initial"), profile.number("Box Right Padding Initial"));
        assert_eq!(coordinates(normal.clone()), coordinates(all));
        let b = normal.iter().find(|b| b.xyxy[0] > 1000.0).unwrap().xyxy;
        let pad = profile.number("Box Padding Initial") as f32;
        let right_pad = profile.number("Box Right Padding Initial") as f32;
        let x = (b[0] - pad * scale[0]).floor().max(0.0) as u32;
        let y = (b[1] - pad * scale[1]).floor().max(0.0) as u32;
        let right = ((b[2] + (pad + right_pad) * scale[0]).ceil() as u32).min(page.width());
        let bottom = ((b[3] + pad * scale[1]).ceil() as u32).min(page.height());
        let normal_crop = image::imageops::crop_imm(&page, x, y, right - x, bottom - y).to_image();
        let normal_text = reader.extract_rgb(&normal_crop, &cancel).unwrap();
        println!("MangaOCR padding bisect: normal_crop={}x{}, padded_bubble_has_school_ruby={}, generous_bubble_has_school_ruby={}", normal_crop.width(), normal_crop.height(), normal_text.contains("がっこう"), current.contains("がっこう"));
    }


    #[test]
    fn token_limit_retains_crop_hint() {
        assert_eq!(RecognitionMiss::TokenLimit.to_string(), "OCR reached the token limit without EOS; try a smaller text crop");
    }

    #[test]
    fn grayscale_preprocessing_keeps_size_and_gray_pixels() {
        let source = image::RgbImage::from_fn(2, 1, |x, _| if x == 0 { image::Rgb([255, 0, 0]) } else { image::Rgb([80, 80, 80]) });
        let gray = grayscale_rgb(&source);
        assert_eq!(gray.dimensions(), source.dimensions());
        for pixel in gray.pixels() { assert_eq!(pixel[0], pixel[1]); assert_eq!(pixel[1], pixel[2]); }
        assert_eq!(gray.get_pixel(1, 0), &image::Rgb([80, 80, 80]));
        assert_eq!(gray.get_pixel(0, 0), &image::Rgb([76, 76, 76]));
        assert_eq!(source.get_pixel(0, 0), &image::Rgb([255, 0, 0]));
    }

    #[test]
    fn recognition_misses_keep_other_boxes_and_fatal_errors_propagate() {
        let results: Vec<Result<String>> = vec![
            Ok("First".into()),
            Err(RecognitionMiss::NoText.into()),
            Err(RecognitionMiss::TokenLimit.into()),
            Ok("Last".into()),
        ];
        let text = results
            .into_iter()
            .map(text_or_empty)
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(text, ["First", "", "", "Last"]);
        assert!(text_or_empty(Err(anyhow::anyhow!("Cancelled"))).is_err());
        assert!(text_or_empty(Err(anyhow::anyhow!("Invalid encoder output"))).is_err());
        assert_eq!(
            text_or_empty(Err(RecognitionMiss::NoText.into())).unwrap(),
            ""
        );
    }

    #[test]
    fn blocks_only_repeated_ngrams() {
        assert_eq!(
            banned_tokens(&[2, 10, 20, 30, 10, 20], 3),
            HashSet::from([30])
        );
        assert!(banned_tokens(&[2, 10, 20], 3).is_empty());
        assert!(banned_tokens(&[2, 3], 0).is_empty());
        assert_eq!(banned_tokens(&[2, 10, 20], 1), HashSet::from([2, 10, 20]));
    }
    #[test]
    fn cancelled_before_loading_image() {
        assert!(check_cancel(&AtomicBool::new(true)).is_err());
    }
}
