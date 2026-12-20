//! Image preprocessing equivalent to HF `Siglip2ImageProcessor` (NaFlex):
//!
//! 1. choose the largest (aspect-ratio preserving) size, multiple of `patch_size`, whose patch count
//!    is `<= max_num_patches` (binary search on a scale factor),
//! 2. resize (antialiased bilinear), rescale to [0,1], normalize with mean = std = 0.5,
//! 3. cut into `patch_size x patch_size` patches flattened as (py, px, channel).
//!
//! Unlike the Python processor nothing is padded to `max_num_patches`: the model only ever looks at
//! the valid patches (padding is masked out there), so we keep exactly `grid_h * grid_w` rows.

use anyhow::{Result, ensure};
use image::{imageops::FilterType, DynamicImage, RgbImage};
use std::borrow::Cow;

/// `get_image_size_for_max_num_patches` from `transformers.models.siglip2`.
/// Returns `(height, width)` in pixels.
pub fn target_size(
    image_height: usize,
    image_width: usize,
    patch_size: usize,
    max_num_patches: usize,
) -> (usize, usize) {
    const EPS: f64 = 1e-5;
    let scaled = |scale: f64, size: usize| -> usize {
        let s = size as f64 * scale;
        let s = (s / patch_size as f64).ceil() * patch_size as f64;
        let s = s.max(patch_size as f64);
        s as usize
    };

    let (mut scale_min, mut scale_max) = (EPS / 10.0, 100.0_f64);
    while (scale_max - scale_min) >= EPS {
        let scale = (scale_min + scale_max) / 2.0;
        let th = scaled(scale, image_height);
        let tw = scaled(scale, image_width);
        let num_patches = (th / patch_size) * (tw / patch_size);
        if num_patches <= max_num_patches {
            scale_min = scale;
        } else {
            scale_max = scale;
        }
    }
    (scaled(scale_min, image_height), scaled(scale_min, image_width))
}

/// Patches ready for the vision tower.
#[derive(Debug, Clone)]
pub struct PreparedImage {
    /// `grid_h * grid_w` rows of `patch_dim` floats, row-major over the patch grid.
    pub patches: Vec<f32>,
    pub grid_h: usize,
    pub grid_w: usize,
    pub patch_dim: usize,
}

impl PreparedImage {
    pub fn num_patches(&self) -> usize {
        self.grid_h * self.grid_w
    }
}

pub fn preprocess(img: &DynamicImage, patch_size: usize, max_num_patches: usize) -> Result<PreparedImage> {
    if let Some(rgb) = img.as_rgb8() {
        preprocess_rgb(rgb, patch_size, max_num_patches)
    } else {
        preprocess_rgb(&img.to_rgb8(), patch_size, max_num_patches)
    }
}

pub fn preprocess_rgb(rgb: &RgbImage, patch_size: usize, max_num_patches: usize) -> Result<PreparedImage> {
    let (w0, h0) = (rgb.width() as usize, rgb.height() as usize);
    ensure!(w0 > 0 && h0 > 0, "Cannot preprocess an empty OCR image");
    ensure!(patch_size > 0 && max_num_patches > 0, "Patch size and budget must be positive");
    let (th, tw) = target_size(h0, w0, patch_size, max_num_patches);

    let rgb = if (th, tw) != (h0, w0) {
        // `Triangle` = PIL BILINEAR (support grows when downscaling, i.e. antialiased).
        Cow::Owned(image::imageops::resize(rgb, tw as u32, th as u32, FilterType::Triangle))
    } else {
        Cow::Borrowed(rgb)
    };

    let (gh, gw) = (th / patch_size, tw / patch_size);
    let patch_dim = patch_size * patch_size * 3;
    let raw = rgb.as_raw(); // H x W x 3, u8
    let mut patches = vec![0f32; gh * gw * patch_dim];

    for gy in 0..gh {
        for gx in 0..gw {
            let base = (gy * gw + gx) * patch_dim;
            for py in 0..patch_size {
                for px in 0..patch_size {
                    let src = ((gy * patch_size + py) * tw + gx * patch_size + px) * 3;
                    let dst = base + (py * patch_size + px) * 3;
                    for c in 0..3 {
                        // rescale 1/255 then (x - 0.5) / 0.5
                        patches[dst + c] = (raw[src + c] as f32 / 255.0 - 0.5) / 0.5;
                    }
                }
            }
        }
    }

    Ok(PreparedImage { patches, grid_h: gh, grid_w: gw, patch_dim })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_rgb_is_rejected() {
        for (w, h) in [(0, 0), (0, 20), (20, 0)] {
            assert!(preprocess_rgb(&RgbImage::new(w, h), 16, 256).is_err());
        }
    }

    #[test]
    fn square_image_fills_budget() {
        // 256 patches = 16x16 grid -> 256x256 px for a square image.
        assert_eq!(target_size(500, 500, 16, 256), (256, 256));
        assert_eq!(target_size(500, 500, 16, 384), (304, 304)); // 19x19=361 <= 384 < 20x20
        assert_eq!(target_size(500, 500, 16, 512), (352, 352)); // 22x22=484 <= 512 < 23x23
    }

    #[test]
    fn respects_budget_and_aspect() {
        for &(h, w) in &[(100usize, 300usize), (1200, 80), (17, 17), (3, 900)] {
            for &m in &[256usize, 384, 512] {
                let (th, tw) = target_size(h, w, 16, m);
                assert_eq!(th % 16, 0);
                assert_eq!(tw % 16, 0);
                assert!((th / 16) * (tw / 16) <= m, "{h}x{w} m={m} -> {th}x{tw}");
                assert!(th >= 16 && tw >= 16);
            }
        }
    }

    #[test]
    fn patch_layout_is_py_px_c() {
        // 16x32 image -> 1x2 grid. Make pixel (y,x) have R=x, G=y, B=0 (as u8).
        let mut im = image::RgbImage::new(32, 16);
        for (x, y, p) in im.enumerate_pixels_mut() {
            *p = image::Rgb([x as u8 * 4, y as u8 * 8, 0]);
        }
        let prep = preprocess_rgb(&im, 16, 2).unwrap();
        assert_eq!((prep.grid_h, prep.grid_w), (1, 2));
        let n = |v: u8| (v as f32 / 255.0 - 0.5) / 0.5;
        // second patch, pixel (py=3, px=5): x = 16+5 = 21, y = 3
        let off = 1 * prep.patch_dim + (3 * 16 + 5) * 3;
        assert!((prep.patches[off] - n(21 * 4)).abs() < 1e-6);
        assert!((prep.patches[off + 1] - n(3 * 8)).abs() < 1e-6);
    }
}
