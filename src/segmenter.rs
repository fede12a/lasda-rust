//! Pre/post-processing for the alternative text detector: ogkalu's comic-text-segmenter
//! (YOLOv8m-seg exported to ONNX at 1024x1024).
//!
//! This module is pure: it never touches an inference runtime. `detector.rs` runs the model
//! (tract on CPU, DirectML/CUDA through ort) and hands the raw tensors to [`decode`], so the
//! segmenter shares the backend selection, tiling and box filtering of the original detector.

use crate::detector::BoxDetection;
use anyhow::{Result, ensure};
use image::{GrayImage, Luma, RgbImage, imageops::interpolate_bilinear};

/// Training/export size. Must match the `imgsz` used when exporting the ONNX.
pub const SIZE: usize = 1024;
/// Mask coefficients per detection in YOLOv8-seg.
const NM: usize = 32;
const CONF: f32 = 0.25;
const IOU: f32 = 0.45;
const MAX_CANDIDATES: usize = (SIZE / 8).pow(2) + (SIZE / 16).pow(2) + (SIZE / 32).pow(2);
const MAX_NMS_INPUT: usize = 4096;
const MAX_DETECTIONS: usize = 1024;
/// Every segmenter region is reported as class 1 (the CTD "ja" class). The rest of the
/// pipeline only uses the class to special-case CTD's English class, which does not apply here.
pub const CLASS: usize = 1;
/// Probabilities below this are dropped from the returned soft mask.
const MASK_FLOOR: f32 = 0.05;

/// Geometry of the centred letterbox, needed to map model coordinates back to the image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Letterbox {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

/// Raw model outputs, borrowed. `detections` is `[channels, candidates]` row-major
/// (`channels = 4 + classes + 32`); `protos` is `[32, proto_h, proto_w]`.
pub struct RawOutput<'a> {
    pub detections: &'a [f32],
    pub channels: usize,
    pub candidates: usize,
    pub protos: &'a [f32],
    pub proto_h: usize,
    pub proto_w: usize,
}

struct Candidate {
    /// Letterbox (model input) coordinates.
    xyxy: [f32; 4],
    score: f32,
    coef: [f32; NM],
}

/// Centred letterbox to `SIZE`x`SIZE` with Ultralytics' grey (114) padding.
/// Returns the CHW RGB tensor data in 0..1 and the geometry.
pub fn letterbox(img: &RgbImage) -> (Vec<f32>, Letterbox) {
    letterbox_at(img, SIZE)
}

fn letterbox_at(img: &RgbImage, size: usize) -> (Vec<f32>, Letterbox) {
    let (w, h) = img.dimensions();
    let scale = (size as f32 / w as f32).min(size as f32 / h as f32);
    let nw = ((w as f32 * scale).round() as u32).clamp(1, size as u32);
    let nh = ((h as f32 * scale).round() as u32).clamp(1, size as u32);
    let resized = resize_linear(img, nw, nh);
    let pad_x = (size as u32 - nw) / 2;
    let pad_y = (size as u32 - nh) / 2;
    let plane = size * size;
    let mut data = vec![114.0 / 255.0; 3 * plane];
    for y in 0..nh {
        for x in 0..nw {
            let pixel = resized.get_pixel(x, y);
            let at = (y + pad_y) as usize * size + (x + pad_x) as usize;
            for c in 0..3 {
                data[c * plane + at] = pixel[c] as f32 / 255.0;
            }
        }
    }
    (
        data,
        Letterbox { scale, pad_x: pad_x as f32, pad_y: pad_y as f32 },
    )
}

/// Match the half-pixel bilinear sampling in Ultralytics' OpenCV letterbox.
/// The image crate's Triangle resize widens the filter when downsampling.
fn resize_linear(img: &RgbImage, width: u32, height: u32) -> RgbImage {
    let (sw, sh) = img.dimensions();
    if (sw, sh) == (width, height) {
        return img.clone();
    }
    let sample_x = sw as f32 / width as f32;
    let sample_y = sh as f32 / height as f32;
    RgbImage::from_fn(width, height, |x, y| {
        let x = ((x as f32 + 0.5) * sample_x - 0.5).clamp(0.0, (sw - 1) as f32);
        let y = ((y as f32 + 0.5) * sample_y - 0.5).clamp(0.0, (sh - 1) as f32);
        interpolate_bilinear(img, x, y).expect("coordinates clamped to the nonempty image")
    })
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = ix * iy;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

fn candidates(raw: &RawOutput, size: usize) -> Vec<Candidate> {
    let (n, classes) = (raw.candidates, raw.channels - 4 - NM);
    let at = |channel: usize, i: usize| raw.detections[channel * n + i];
    let mut found = Vec::new();
    for i in 0..n {
        let score = (0..classes).map(|k| at(4 + k, i)).fold(0.0f32, f32::max);
        if !(CONF..=1.0).contains(&score) {
            continue;
        }
        let (cx, cy, w, h) = (at(0, i), at(1, i), at(2, i), at(3, i));
        if ![cx, cy, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
            continue;
        }
        let mut coef = [0.0f32; NM];
        for (j, value) in coef.iter_mut().enumerate() {
            *value = at(4 + classes + j, i);
        }
        if !coef.iter().all(|value| value.is_finite()) {
            continue;
        }
        let xyxy = [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0];
        if !xyxy.iter().all(|v| v.is_finite()) {
            continue;
        }
        let xyxy = xyxy.map(|v| v.clamp(0.0, size as f32));
        if xyxy[0] >= xyxy[2] || xyxy[1] >= xyxy[3] {
            continue;
        }
        found.push(Candidate {
            xyxy,
            score,
            coef,
        });
    }
    found
}

/// Class-agnostic NMS, strongest first.
fn nms(mut found: Vec<Candidate>) -> Vec<Candidate> {
    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Candidate> = Vec::new();
    for candidate in found.into_iter().take(MAX_NMS_INPUT) {
        if kept.iter().all(|k| iou(&k.xyxy, &candidate.xyxy) < IOU) {
            kept.push(candidate);
            if kept.len() == MAX_DETECTIONS {
                break;
            }
        }
    }
    kept
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Combine the 32 prototype masks with one detection's coefficients, only inside the
/// part of the prototype grid that the box covers (plus a one-cell border for bilinear taps).
/// Returns (x0, y0, width, height, logits) in prototype coordinates.
fn region_logits(raw: &RawOutput, candidate: &Candidate, size: usize) -> (usize, usize, usize, usize, Vec<f32>) {
    let (pw, ph) = (raw.proto_w, raw.proto_h);
    let (sx, sy) = (pw as f32 / size as f32, ph as f32 / size as f32);
    let lo = |v: f32, limit: usize| ((v.floor() as isize) - 1).clamp(0, limit as isize - 1) as usize;
    let hi = |v: f32, limit: usize| ((v.ceil() as isize) + 2).clamp(1, limit as isize) as usize;
    let x0 = lo(candidate.xyxy[0] * sx, pw);
    let y0 = lo(candidate.xyxy[1] * sy, ph);
    let x1 = hi(candidate.xyxy[2] * sx, pw).max(x0 + 1);
    let y1 = hi(candidate.xyxy[3] * sy, ph).max(y0 + 1);
    let (rw, rh) = (x1 - x0, y1 - y0);
    let mut logits = vec![0.0f32; rw * rh];
    for (k, coef) in candidate.coef.iter().enumerate() {
        if *coef == 0.0 {
            continue;
        }
        let plane = &raw.protos[k * ph * pw..(k + 1) * ph * pw];
        for y in 0..rh {
            let row = &plane[(y0 + y) * pw + x0..(y0 + y) * pw + x1];
            for (out, value) in logits[y * rw..(y + 1) * rw].iter_mut().zip(row) {
                *out += coef * value;
            }
        }
    }
    (x0, y0, rw, rh, logits)
}

fn paint(
    mask: &mut GrayImage,
    raw: &RawOutput,
    candidate: &Candidate,
    bbox: [f32; 4],
    letterbox: Letterbox,
    size: usize,
) {
    let (x0, y0, rw, rh, logits) = region_logits(raw, candidate, size);
    let (sx, sy) = (
        raw.proto_w as f32 / size as f32,
        raw.proto_h as f32 / size as f32,
    );
    let (width, height) = mask.dimensions();
    let left = bbox[0].floor().max(0.0) as u32;
    let top = bbox[1].floor().max(0.0) as u32;
    let right = (bbox[2].ceil() as u32).min(width);
    let bottom = (bbox[3].ceil() as u32).min(height);
    let at = |px: isize, py: isize| -> f32 {
        let cx = (px - x0 as isize).clamp(0, rw as isize - 1) as usize;
        let cy = (py - y0 as isize).clamp(0, rh as isize - 1) as usize;
        logits[cy * rw + cx]
    };
    for y in top..bottom {
        let fy = ((y as f32 + 0.5) * letterbox.scale + letterbox.pad_y) * sy - 0.5;
        let iy = fy.floor();
        let ty = fy - iy;
        for x in left..right {
            let fx = ((x as f32 + 0.5) * letterbox.scale + letterbox.pad_x) * sx - 0.5;
            let ix = fx.floor();
            let tx = fx - ix;
            let (px, py) = (ix as isize, iy as isize);
            let value = at(px, py) * (1.0 - tx) * (1.0 - ty)
                + at(px + 1, py) * tx * (1.0 - ty)
                + at(px, py + 1) * (1.0 - tx) * ty
                + at(px + 1, py + 1) * tx * ty;
            let probability = sigmoid(value);
            if !probability.is_finite() || probability < MASK_FLOOR {
                continue;
            }
            let byte = (probability * 255.0).round() as u8;
            let pixel = mask.get_pixel_mut(x, y);
            if byte > pixel[0] {
                *pixel = Luma([byte]);
            }
        }
    }
}

/// Turn the raw YOLOv8-seg outputs into boxes (in image coordinates) and, when requested,
/// a soft text mask at image resolution (255 = text; the cleaner thresholds it at 128).
pub fn decode(
    raw: &RawOutput,
    letterbox: Letterbox,
    (width, height): (u32, u32),
    include_mask: bool,
) -> Result<(Vec<BoxDetection>, Option<GrayImage>)> {
    ensure!(
        (5 + NM..=4 + NM + 256).contains(&raw.channels),
        "Expected a YOLOv8-seg output [1, 4 + classes + {NM}, N]; got {} channels. Incompatible model",
        raw.channels
    );
    ensure!(
        raw.candidates <= MAX_CANDIDATES && raw.detections.len() == raw.channels * raw.candidates,
        "Detection output does not match its shape"
    );
    ensure!(
        (1..=SIZE / 4).contains(&raw.proto_h)
            && (1..=SIZE / 4).contains(&raw.proto_w)
            && raw.protos.len() == NM * raw.proto_h * raw.proto_w,
        "Prototype output does not match [1, {NM}, H, W]"
    );
    let kept = nms(candidates(raw, SIZE));
    let mut boxes = Vec::with_capacity(kept.len());
    let mut mask = include_mask.then(|| GrayImage::new(width, height));
    for candidate in &kept {
        let [x1, y1, x2, y2] = candidate.xyxy;
        let bbox = [
            ((x1 - letterbox.pad_x) / letterbox.scale).clamp(0.0, width as f32),
            ((y1 - letterbox.pad_y) / letterbox.scale).clamp(0.0, height as f32),
            ((x2 - letterbox.pad_x) / letterbox.scale).clamp(0.0, width as f32),
            ((y2 - letterbox.pad_y) / letterbox.scale).clamp(0.0, height as f32),
        ];
        if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
            continue;
        }
        if let Some(mask) = mask.as_mut() {
            paint(mask, raw, candidate, bbox, letterbox, SIZE);
        }
        boxes.push(BoxDetection { xyxy: bbox, score: candidate.score, class: CLASS });
    }
    Ok((boxes, mask))
}

#[path = "balloons.rs"]
pub mod balloons;

#[cfg(test)]
mod tests {
    use super::*;

    const CHANNELS: usize = 4 + 1 + NM; // one class

    #[test]
    fn downsampling_uses_a_bilinear_sample_without_a_wider_filter() {
        let source = RgbImage::from_fn(5, 1, |x, _| {
            image::Rgb([if x == 2 { 255 } else { 0 }, x as u8 * 40, 0])
        });
        let resized = resize_linear(&source, 2, 1);
        assert_eq!(resized.get_pixel(0, 0).0, [0, 30, 0]);
        assert_eq!(resized.get_pixel(1, 0).0, [0, 130, 0]);
    }

    /// Build a [CHANNELS, n] tensor from (cx, cy, w, h, score, coef0) rows.
    fn tensor(rows: &[(f32, f32, f32, f32, f32, f32)]) -> Vec<f32> {
        let n = rows.len();
        let mut data = vec![0.0; CHANNELS * n];
        for (i, &(cx, cy, w, h, score, coef0)) in rows.iter().enumerate() {
            for (channel, value) in [cx, cy, w, h, score].into_iter().enumerate() {
                data[channel * n + i] = value;
            }
            data[5 * n + i] = coef0;
        }
        data
    }

    /// Prototype 0 is +1 inside the grid rectangle and -1 outside; the rest are zero.
    fn protos(rect: (usize, usize, usize, usize)) -> Vec<f32> {
        let (ph, pw) = (256, 256);
        let mut data = vec![0.0; NM * ph * pw];
        for y in 0..ph {
            for x in 0..pw {
                let inside = x >= rect.0 && x < rect.2 && y >= rect.1 && y < rect.3;
                data[y * pw + x] = if inside { 1.0 } else { -1.0 };
            }
        }
        data
    }

    #[test]
    fn letterbox_centres_wide_images_and_pads_with_grey() {
        let image = RgbImage::from_pixel(2000, 1000, image::Rgb([255, 0, 0]));
        let (data, lb) = letterbox(&image);
        assert_eq!(data.len(), 3 * SIZE * SIZE);
        assert!((lb.scale - 0.512).abs() < 1e-6);
        assert_eq!((lb.pad_x, lb.pad_y), (0.0, 256.0));
        let plane = SIZE * SIZE;
        // padding row (y = 10) is grey on every channel
        for c in 0..3 {
            assert!((data[c * plane + 10 * SIZE + 500] - 114.0 / 255.0).abs() < 1e-6);
        }
        // image row (y = 512) is red
        let at = 512 * SIZE + 500;
        assert!((data[at] - 1.0).abs() < 1e-6);
        assert!(data[plane + at].abs() < 1e-6);
    }

    #[test]
    fn decode_maps_boxes_back_and_paints_only_inside_the_box() {
        // 1024x1024 image: identity letterbox, prototype grid is 1/4 of the input.
        let lb = Letterbox { scale: 1.0, pad_x: 0.0, pad_y: 0.0 };
        let detections = tensor(&[
            (512.0, 512.0, 200.0, 100.0, 0.90, 8.0), // kept
            (514.0, 512.0, 200.0, 100.0, 0.80, 8.0), // duplicate, removed by NMS
            (100.0, 100.0, 50.0, 50.0, 0.10, 8.0),   // below the confidence threshold
        ]);
        let grid = protos((103, 116, 153, 140));
        let raw = RawOutput {
            detections: &detections,
            channels: CHANNELS,
            candidates: 3,
            protos: &grid,
            proto_h: 256,
            proto_w: 256,
        };
        let (boxes, mask) = decode(&raw, lb, (1024, 1024), true).unwrap();
        assert_eq!(boxes.len(), 1);
        let b = &boxes[0];
        assert_eq!(b.class, CLASS);
        for (got, want) in b.xyxy.iter().zip([412.0, 462.0, 612.0, 562.0]) {
            assert!((got - want).abs() < 1e-3, "{:?}", b.xyxy);
        }
        let mask = mask.unwrap();
        assert!(mask.get_pixel(512, 512)[0] >= 250);
        assert_eq!(mask.get_pixel(100, 100)[0], 0); // outside every box
        assert_eq!(mask.get_pixel(405, 512)[0], 0); // just left of the box
        assert!(mask.get_pixel(512, 470)[0] >= 128); // inside the box, inside the grid rectangle
    }

    #[test]
    fn decode_undoes_the_letterbox_offset_and_clamps() {
        // 2000x1000 image: scale .512, 256 px of padding above and below.
        let image = RgbImage::new(2000, 1000);
        let (_, lb) = letterbox(&image);
        let detections = tensor(&[(512.0, 512.0, 1024.0, 512.0, 0.9, 0.0)]);
        let grid = protos((0, 0, 0, 0));
        let raw = RawOutput {
            detections: &detections,
            channels: CHANNELS,
            candidates: 1,
            protos: &grid,
            proto_h: 256,
            proto_w: 256,
        };
        let (boxes, mask) = decode(&raw, lb, (2000, 1000), false).unwrap();
        assert!(mask.is_none());
        let [x1, y1, x2, y2] = boxes[0].xyxy;
        assert!((x1 - 0.0).abs() < 1e-3 && (x2 - 2000.0).abs() < 1e-3);
        assert!((y1 - 0.0).abs() < 1e-3 && (y2 - 1000.0).abs() < 1e-3);
    }

    #[test]
    fn decode_rejects_models_that_are_not_yolov8_seg() {
        let detections = vec![0.0; 10 * 5];
        let raw = RawOutput {
            detections: &detections,
            channels: 10,
            candidates: 5,
            protos: &[],
            proto_h: 0,
            proto_w: 0,
        };
        let lb = Letterbox { scale: 1.0, pad_x: 0.0, pad_y: 0.0 };
        assert!(decode(&raw, lb, (100, 100), false).is_err());
    }

    #[test]
    fn decode_rejects_excessive_shapes_before_size_arithmetic() {
        let mut raw = RawOutput {
            detections: &[],
            channels: CHANNELS,
            candidates: usize::MAX,
            protos: &[],
            proto_h: 256,
            proto_w: 256,
        };
        let lb = Letterbox { scale: 1.0, pad_x: 0.0, pad_y: 0.0 };
        assert!(decode(&raw, lb, (100, 100), false).is_err());
        raw.candidates = 0;
        raw.proto_h = usize::MAX;
        assert!(decode(&raw, lb, (100, 100), false).is_err());
    }

    #[test]
    fn decode_skips_invalid_candidates_and_preserves_the_valid_one() {
        let detections = tensor(&[
            (20.0, 20.0, 10.0, 10.0, 0.9, 0.0),
            (20.0, 20.0, -5.0, 10.0, 0.9, 0.0),
            (20.0, 20.0, 10.0, 10.0, 0.9, f32::NAN),
            (20.0, 20.0, 10.0, 10.0, 1.2, 0.0),
        ]);
        let raw = RawOutput {
            detections: &detections,
            channels: CHANNELS,
            candidates: 4,
            protos: &[0.0; NM],
            proto_h: 1,
            proto_w: 1,
        };
        let lb = Letterbox { scale: 1.0, pad_x: 0.0, pad_y: 0.0 };
        let (boxes, _) = decode(&raw, lb, (100, 100), true).unwrap();
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].xyxy, [15.0, 15.0, 25.0, 25.0]);
    }
}
