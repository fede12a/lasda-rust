//! Local engines that transcribe one detected text crop. `review::local_blocks` is generic over this
//! trait, so MangaOCR and Hayai OCR share the CTD detection, crop padding, reading order and the
//! small-image fallback.

use anyhow::Result;
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

pub trait CropReader: Sync {
    /// Transcribe one crop. The caller decides how to handle recognition misses.
    fn read(&self, crop: &image::RgbImage, read_furigana: bool, cancel: &AtomicBool) -> Result<String>;

    fn refine_layout(
        &self,
        _image: &image::RgbImage,
        boxes: Vec<[f32; 4]>,
        _order: crate::profile::ReadingOrder,
        _cancel: &AtomicBool,
    ) -> Result<Vec<[f32; 4]>> {
        Ok(boxes)
    }

    fn crop_pool(&self) -> Option<&rayon::ThreadPool> {
        None
    }

    fn crop_window(&self) -> usize {
        usize::MAX
    }
}

impl CropReader for crate::manga::MangaOcr {
    fn crop_pool(&self) -> Option<&rayon::ThreadPool> {
        self.crop_pool()
    }
    fn read(&self, crop: &image::RgbImage, read_furigana: bool, cancel: &AtomicBool) -> Result<String> {
        if read_furigana {
            self.extract_with_furigana(crop, cancel)
        } else {
            self.extract_rgb(crop, cancel)
        }
    }
}

pub fn map_crops<T: Send, U: Send>(
    pool: Option<&rayon::ThreadPool>,
    window: usize,
    items: Vec<T>,
    recognize: impl Fn(T) -> Result<U> + Send + Sync,
) -> Result<Vec<U>> {
    if let Some(pool) = pool.filter(|_| items.len() > 1 && window > 1) {
        pool.install(|| {
            let mut output = Vec::with_capacity(items.len());
            let mut pending = items.into_iter();
            while pending.len() > 0 {
                let batch: Vec<_> = pending.by_ref().take(window).collect();
                // The indexed results preserve reading order.
                for result in batch.into_par_iter().map(&recognize).collect::<Vec<_>>() {
                    output.push(result?);
                }
            }
            Ok(output)
        })
    } else {
        items.into_iter().map(recognize).collect()
    }
}

impl CropReader for crate::hayai::HayaiOcr {
    fn crop_pool(&self) -> Option<&rayon::ThreadPool> {
        Some(self.crop_pool())
    }

    fn crop_window(&self) -> usize {
        // Keep at most two encoder states live. Both use the same CPU thread pool.
        if self.crop_pool().current_num_threads() >= 4 { 2 } else { 1 }
    }

    fn read(&self, crop: &image::RgbImage, read_furigana: bool, cancel: &AtomicBool) -> Result<String> {
        if read_furigana {
            self.extract_with_furigana(crop, cancel)
        } else {
            self.extract_rgb(crop, cancel)
        }
    }
}

/// Paddle supplies optional layout evidence for a separate text recognizer.
pub fn layout_reader<T: CropReader + 'static>(
    recognizer: T,
    profile: &crate::profile::OcrProfile,
) -> Box<dyn CropReader> {
    let folder = crate::paddle::folder(&profile.paddle_folder);
    let engine = profile.engine.label();
    if crate::paddle::ready(&folder) {
        match crate::paddle::PaddleOcr::load(&folder) {
            Ok(layout) => {
                crate::log::info(format!("{engine} layout: CTD + PaddleOCR"));
                return Box::new(WithPaddleLayout { recognizer, layout });
            }
            Err(error) => crate::log::warn(format!("{engine} layout using CTD only: {error:#}")),
        }
    } else {
        crate::log::warn(format!("{engine} layout using CTD only: PaddleOCR models missing"));
    }
    Box::new(recognizer)
}

struct WithPaddleLayout<T> {
    recognizer: T,
    layout: crate::paddle::PaddleOcr,
}

impl<T: CropReader> CropReader for WithPaddleLayout<T> {
    fn read(&self, crop: &image::RgbImage, furigana: bool, cancel: &AtomicBool) -> Result<String> {
        self.recognizer.read(crop, furigana, cancel)
    }

    fn crop_pool(&self) -> Option<&rayon::ThreadPool> {
        self.recognizer.crop_pool()
    }

    fn crop_window(&self) -> usize {
        self.recognizer.crop_window()
    }

    fn refine_layout(
        &self,
        image: &image::RgbImage,
        boxes: Vec<[f32; 4]>,
        order: crate::profile::ReadingOrder,
        cancel: &AtomicBool,
    ) -> Result<Vec<[f32; 4]>> {
        self.layout.refine_layout(image, boxes, order, cancel)
    }
}
