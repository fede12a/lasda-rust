//! Hayai OCR v2.5 Nova (local). A crop-level recognizer: SigLIP2 NaFlex encoder + DSC projector +
//! 12-layer decoder, run on the CPU with candle (pure Rust, no Python, no native runtime).
//!
//! Like MangaOCR it reads one detected text box at a time, so it plugs into the CTD pipeline
//! (`review::local_blocks`) through [`crate::reader::CropReader`]. The model does not read full pages.
//! Model files (config.json, model.safetensors, tokenizer.json) come from
//! JustANormalTinkerer/hayai-ocr-v2.5-nova (Apache-2.0).

use crate::manga::RecognitionMiss;
use anyhow::{Context, Result, ensure};
use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

pub const FILES: [&str; 3] = ["config.json", "model.safetensors", "tokenizer.json"];

/// Model-card recommendation for small glyphs (and furigana); 384 is the faster default.
const PATCH_BUDGET: usize = 512;
const MAX_NEW_TOKENS: usize = 128;

fn auxiliary_patch_budget(image: &image::RgbImage) -> usize {
    let (width, height) = image.dimensions();
    match (width.min(height), width.max(height)) {
        (_, 0..=32) => 128,
        (0..=32, 33..=256) => 256,
        _ => PATCH_BUDGET,
    }
}

pub fn folder(configured: &str) -> PathBuf {
    if !configured.trim().is_empty() {
        return PathBuf::from(configured.trim());
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.join("models/hayai-ocr")))
        .unwrap_or_else(|| PathBuf::from("models/hayai-ocr"))
}

pub fn ready(folder: &Path) -> bool {
    FILES.iter().all(|name| folder.join(name).metadata().is_ok_and(|m| m.is_file() && m.len() > 0))
}

pub struct HayaiOcr {
    inner: hayai_ocr::HayaiOcr,
    /// Same thread budget as PaddleOCR (70% of logical cores, at least one); candle's matmul and
    /// the rayon-parallel kernels run inside this pool instead of the global one.
    pool: rayon::ThreadPool,
}

impl HayaiOcr {
    pub(crate) fn crop_pool(&self) -> &rayon::ThreadPool {
        &self.pool
    }

    pub fn load(folder: &Path) -> Result<Self> {
        crate::log::result("load Hayai OCR model", Self::load_inner(folder))
    }

    fn load_inner(folder: &Path) -> Result<Self> {
        for name in FILES {
            ensure!(
                folder.join(name).is_file(),
                "Missing Hayai OCR file: {}",
                folder.join(name).display()
            );
        }
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads((cpus * 7 / 10).max(1))
            .thread_name(|i| format!("hayai-ocr-{i}"))
            .build()
            .context("Could not create the Hayai OCR thread pool")?;
        let inner = pool
            .install(|| hayai_ocr::HayaiOcr::from_dir_cpu(folder))
            .context("Could not load Hayai OCR")?;
        Ok(Self { inner, pool })
    }

    /// Use full detail for the initial reading and fewer vision patches for small ruby strips.
    pub fn extract_with_furigana(&self, image: &image::RgbImage, cancel: &AtomicBool) -> Result<String> {
        let original = self.extract_rgb(image, cancel)?;
        crate::furigana::extract(image, original, |part| {
            self.read_auxiliary(part, cancel)
        })
    }

    fn read_auxiliary(&self, crop: &image::RgbImage, cancel: &AtomicBool) -> Result<String> {
        let budget = auxiliary_patch_budget(crop);
        let result = self.extract_with_budget(crop, budget, cancel);
        if budget < PATCH_BUDGET
            && result.as_ref().is_err_and(|error| error.is::<RecognitionMiss>())
        {
            return crate::manga::text_or_empty(self.extract_rgb(crop, cancel));
        }
        crate::manga::text_or_empty(result)
    }

    /// Transcribe one crop. A sequence cut off by the token limit is reported as
    /// [`RecognitionMiss::TokenLimit`] (like MangaOCR) so the box stays empty and editable instead of
    /// keeping a possible repetition loop; an empty transcription is [`RecognitionMiss::NoText`].
    pub fn extract_rgb(&self, image: &image::RgbImage, cancel: &AtomicBool) -> Result<String> {
        self.extract_with_budget(image, PATCH_BUDGET, cancel)
    }

    fn extract_with_budget(&self, image: &image::RgbImage, budget: usize, cancel: &AtomicBool) -> Result<String> {
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let result = self.run(image, budget, cancel);
        match &result {
            Err(error) if error.downcast_ref::<RecognitionMiss>().is_some() => crate::log::warn(format!(
                "OCR box: engine=Hayai OCR; size={}x{}; empty=true; {error}",
                image.width(),
                image.height()
            )),
            Err(error) if format!("{error:#}").starts_with("Cancelled") => {}
            other => crate::log::ocr_box(
                "Hayai OCR",
                image.width(),
                image.height(),
                other.as_ref().ok().map(|text| text.trim().is_empty()),
            ),
        }
        result
    }

    fn run(&self, image: &image::RgbImage, budget: usize, cancel: &AtomicBool) -> Result<String> {
        let prepared = hayai_ocr::preprocess_rgb(image, self.inner.patch_size, budget)?;
        let stop = || cancel.load(Ordering::Relaxed);
        let found = self
            .pool
            .install(|| self.inner.recognize_detailed_with(&prepared, MAX_NEW_TOKENS, &stop))?;
        if !found.finished {
            return Err(RecognitionMiss::TokenLimit.into());
        }
        let text = found.text.trim().to_string();
        if text.is_empty() {
            return Err(RecognitionMiss::NoText.into());
        }
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an original manga crop and the Hayai model"]
    fn benchmark_hayai_concurrent_crops() {
        use crate::reader::CropReader;
        let models = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let image = image::open(std::env::var_os("LASDA_HAYAI_CROP").unwrap()).unwrap().into_rgb8();
        let model = HayaiOcr::load(&models.join("hayai-ocr")).unwrap();
        let cancel = AtomicBool::new(false);
        let expected = model.read(&image, true, &cancel).unwrap();
        let run = |window| {
            let start = std::time::Instant::now();
            let texts = crate::reader::map_crops(
                Some(model.crop_pool()), window, vec![&image; 4], |crop| model.read(crop, true, &cancel),
            ).unwrap();
            assert_eq!(texts, vec![expected.clone(); 4]);
            start.elapsed()
        };
        let serial = run(1);
        let paired = run(2);
        println!("Hayai four crops: one at a time {serial:?}; two at a time {paired:?}");
    }

    #[test]
    #[ignore = "requires an original manga crop and the Hayai model"]
    fn benchmark_hayai_furigana_budget() {
        let models = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let image = image::open(std::env::var_os("LASDA_HAYAI_CROP").unwrap()).unwrap().into_rgb8();
        let model = HayaiOcr::load(&models.join("hayai-ocr")).unwrap();
        let cancel = AtomicBool::new(false);
        let original = model.extract_rgb(&image, &cancel).unwrap();
        let start = std::time::Instant::now();
        let full = crate::furigana::extract(&image, original, |part| {
            crate::manga::text_or_empty(model.extract_rgb(part, &cancel))
        }).unwrap();
        let full_time = start.elapsed();
        let start = std::time::Instant::now();
        let original = model.extract_rgb(&image, &cancel).unwrap();
        let primary_time = start.elapsed();
        let start = std::time::Instant::now();
        let reduced = crate::furigana::extract(&image, original, |part| model.read_auxiliary(part, &cancel)).unwrap();
        println!("Hayai primary: {primary_time:?}; furigana full: {full_time:?}; reduced: {:?}", start.elapsed());
        assert_eq!(reduced, full);
    }

    #[test]
    fn auxiliary_budget_only_reduces_short_strips_and_small_glyphs() {
        for (size, budget) in [((15, 20), 128), ((18, 130), 256), ((130, 18), 256), ((40, 130), 512), ((25, 257), 512)] {
            assert_eq!(auxiliary_patch_budget(&image::RgbImage::new(size.0, size.1)), budget);
        }
    }

    #[test]
    fn folder_prefers_the_configured_path() {
        assert_eq!(folder(" D:/models/hayai "), PathBuf::from("D:/models/hayai"));
        assert!(folder("").ends_with("models/hayai-ocr"));
    }

    #[test]
    fn ready_needs_all_three_files_and_load_names_the_missing_one() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!ready(dir.path()));
        for name in &FILES[..2] {
            std::fs::write(dir.path().join(name), [0]).unwrap();
        }
        assert!(!ready(dir.path()));
        let error = HayaiOcr::load(dir.path()).err().unwrap().to_string();
        assert!(error.contains("tokenizer.json"), "{error}");
        std::fs::write(dir.path().join("tokenizer.json"), [0]).unwrap();
        assert!(ready(dir.path()));
    }

    #[test]
    #[ignore = "requires the Hayai OCR weights; set LASDA_HAYAI_MODEL and LASDA_HAYAI_CROP"]
    fn recognizes_a_real_crop() {
        let model = HayaiOcr::load(Path::new(&std::env::var_os("LASDA_HAYAI_MODEL").unwrap())).unwrap();
        let crop = image::open(std::env::var_os("LASDA_HAYAI_CROP").unwrap()).unwrap().into_rgb8();
        let text = model.extract_rgb(&crop, &AtomicBool::new(false)).unwrap();
        println!("Hayai OCR: {text}");
        assert!(!text.is_empty());
    }
}
