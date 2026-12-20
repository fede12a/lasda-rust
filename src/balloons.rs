//! Optional speech-balloon boundaries. Text boxes remain the source of OCR geometry.
use super::{Letterbox, RawOutput, candidates, letterbox_at, nms, paint};
use anyhow::{Result, ensure};
use image::{GrayImage, RgbImage, RgbaImage};
use std::path::Path;

const SIDE: usize = 1600;
const FILE: &str = "yolo11n-bubbles.onnx";
type Rect = [f32; 4];
pub struct Model(ort::session::Session);

impl Model {
    pub fn load(segmenter: &Path) -> Result<Self> {
        use std::io::Read;
        let bundled = std::env::current_exe()?.with_file_name("models").join(FILE);
        let path = if bundled.is_file() {
            bundled
        } else {
            segmenter.with_file_name(FILE)
        };
        let mut bytes = Vec::new();
        std::fs::File::open(path)?
            .take(12_509_315)
            .read_to_end(&mut bytes)?;
        ensure!(bytes.len()==12_509_314 && ring::digest::digest(&ring::digest::SHA256,&bytes).as_ref()
            == b"\x76\x01\x46\xa0\x1c\x3e\x9f\x54\x7b\xc2\x71\x75\x1b\xed\xac\xd3\x0a\xe9\x73\xbf\xa0\x43\xdd\x77\x61\x06\x9b\xe7\xae\x0b\x13\x36", "Invalid {FILE}");
        crate::cuda::initialize()?;
        let session = ort::session::Session::builder()?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_memory(&bytes)?;
        crate::log::info("YOLO11n balloon segmentation loaded (ONNX Runtime CPU)");
        Ok(Self(session))
    }

    pub fn run(&mut self, image: &RgbImage, boxes: &[Rect]) -> Result<Layout> {
        let (data, transform) = letterbox_at(image, SIDE);
        let input = ort::value::TensorRef::from_array_view(([1, 3, SIDE, SIDE], &data[..]))?;
        let outputs = self.0.run(ort::inputs![input])?;
        let (shape, detections) = outputs["output0"].try_extract_tensor::<f32>()?;
        let (proto, protos) = outputs["output1"].try_extract_tensor::<f32>()?;
        ensure!(
            shape.as_ref() == [1, 37, 52500] && proto.as_ref() == [1, 32, 400, 400],
            "Unexpected YOLO11n output"
        );
        let raw = RawOutput {
            detections,
            protos,
            channels: 37,
            candidates: 52500,
            proto_w: 400,
            proto_h: 400,
        };
        let mut layout = Layout {
            transform: Some(transform),
            labels: vec![0; SIDE * SIDE],
            ..Default::default()
        };
        let mapped: Vec<_> = boxes.iter().map(|&b| map(b, transform)).collect();
        let mut mask = GrayImage::new(SIDE as u32, SIDE as u32);
        let mut label = 1;
        for c in nms(candidates(&raw, SIDE)) {
            let [l, t, r, b] = c.xyxy.map(|v| v.round() as u32);
            if r <= l || b <= t {
                continue;
            }
            let bounds = [l as f32, t as f32, r as f32, b as f32];
            if !mapped.iter().any(|a| contains(bounds, center(*a))) {
                continue;
            }
            mask.fill(0);
            paint(
                &mut mask,
                &raw,
                &c,
                bounds,
                Letterbox {
                    scale: 1.,
                    pad_x: 0.,
                    pad_y: 0.,
                },
                SIDE,
            );
            let members: Vec<_> = mapped
                .iter()
                .enumerate()
                .filter_map(|(i, &a)| {
                    let [x, y] = center(a).map(|p| p as u32);
                    (x < SIDE as u32 && y < SIDE as u32 && mask.get_pixel(x, y)[0] >= 128)
                        .then_some(i)
                })
                .collect();
            if members.is_empty() {
                continue;
            }
            let region = image::imageops::crop_imm(&mask, l, t, r - l, b - t);
            let mut sub = region.to_image();
            let seeds: Vec<_> = members
                .iter()
                .map(|&i| {
                    let [x, y, u, v] = mapped[i];
                    [x - l as f32, y - t as f32, u - l as f32, v - t as f32]
                })
                .collect();
            let split = partition(&mut sub, &seeds);
            if split {
                layout
                    .groups
                    .push(members.iter().map(|&i| boxes[i]).collect());
            }
            for (x, y, p) in sub.enumerate_pixels() {
                let v = p[0];
                if v >= if split { 1 } else { 128 } {
                    let dest = &mut layout.labels[(t + y) as usize * SIDE + (l + x) as usize];
                    if *dest == 0 {
                        *dest = label + if split { v as u16 - 1 } else { 0 };
                    }
                }
            }
            label += if split { members.len() as u16 } else { 1 };
        }
        crate::log::info(format!(
            "YOLO11n: {} regions, {} double/triple balloons separated",
            label - 1,
            layout.groups.len()
        ));
        Ok(layout)
    }
}
fn center([l, t, r, b]: Rect) -> [f32; 2] {
    [(l + r) * 0.5, (t + b) * 0.5]
}
fn contains([l, t, r, b]: Rect, [x, y]: [f32; 2]) -> bool {
    x >= l && x < r && y >= t && y < b
}
fn map([l, t, r, b]: Rect, m: Letterbox) -> Rect {
    [
        l * m.scale + m.pad_x,
        t * m.scale + m.pad_y,
        r * m.scale + m.pad_x,
        b * m.scale + m.pad_y,
    ]
}

// Scanline endpoints suffice to construct the convex hull. Compare area and
// the deepest indentation along a hull edge to distinguish joined lobes.
fn indented(mask: &GrayImage) -> bool {
    type Point = (i64, i64);
    fn cross(a: Point, b: Point, c: Point) -> i64 {
        (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
    }
    let mut points = Vec::new();
    let mut count = 0;
    for (y, row) in mask.as_raw().chunks(mask.width() as usize).enumerate() {
        if let Some(l) = row.iter().position(|v| *v >= 128) {
            let r = row.iter().rposition(|v| *v >= 128).unwrap_or(l);
            points.push((l as i64, y as i64));
            points.push((r as i64, y as i64));
            count += row.iter().filter(|v| **v >= 128).count();
        }
    }
    if points.len() < 6 {
        return false;
    }
    let mut hull = Vec::new();
    for iter in [points.clone(), points.iter().rev().copied().collect()] {
        let start = hull.len();
        for p in iter {
            while hull.len() >= start + 2
                && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) >= 0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull.push(hull[0]);
    let area = hull
        .windows(2)
        .map(|e| cross((0, 0), e[0], e[1]))
        .sum::<i64>()
        .abs() as f32
        * 0.5;
    if (count as f32) < 0.965 * area {
        return true;
    }
    let threshold = 0.05 * mask.width().min(mask.height()) as f32;
    hull.windows(2).any(|e| {
        let (a, b) = (e[0], e[1]);
        let length = ((a.0 - b.0) as f32).hypot((a.1 - b.1) as f32);
        let side = usize::from(a.1 > b.1);
        points.as_chunks::<2>().0.iter().any(|row| {
            let p = row[side];
            p.1 > a.1.min(b.1)
                && p.1 < a.1.max(b.1)
                && cross(a, b, p).abs() as f32 > threshold * length
        })
    })
}

// Assign pixels to the nearest text rectangle. Only commit after every
// region keeps its seed and at least 8% of the original mask.
fn partition(mask: &mut GrayImage, boxes: &[Rect]) -> bool {
    if !(2..=3).contains(&boxes.len()) {
        return false;
    }
    for (i, &[l, t, r, b]) in boxes.iter().enumerate() {
        for &[x, y, u, v] in &boxes[..i] {
            let overlap = (r.min(u) - l.max(x)).max(0.) * (b.min(v) - t.max(y)).max(0.);
            if overlap > 0.15 * ((r - l) * (b - t)).min((u - x) * (v - y)) {
                return false;
            }
        }
    }
    if !indented(mask) {
        return false;
    }
    let mut parts = GrayImage::new(mask.width(), mask.height());
    let mut counts = [0usize; 3];
    for (x, y, v) in mask.enumerate_pixels() {
        if v[0] < 128 {
            continue;
        }
        let (px, py) = (x as f32, y as f32);
        let mut best = (f32::INFINITY, 0);
        for (i, &[l, t, r, b]) in boxes.iter().enumerate() {
            let dx = (l - px).max(px - r).max(0.);
            let dy = (t - py).max(py - b).max(0.);
            let score = dx * dx
                + dy * dy
                + 0.01 * ((px - (l + r) * 0.5).powi(2) + (py - (t + b) * 0.5).powi(2));
            if score < best.0 {
                best = (score, i)
            }
        }
        counts[best.1] += 1;
        parts.put_pixel(x, y, image::Luma([best.1 as u8 + 1]));
    }
    let total = counts.iter().sum::<usize>();
    for (i, &a) in boxes.iter().enumerate() {
        let [x, y] = center(a).map(|p| p as u32);
        if counts[i] * 100 < total * 8
            || parts
                .get_pixel_checked(x, y)
                .is_none_or(|p| p[0] != i as u8 + 1)
        {
            return false;
        }
    }
    *mask = parts;
    true
}

#[derive(Default)]
pub struct Layout {
    transform: Option<Letterbox>,
    labels: Vec<u16>,
    groups: Vec<Vec<Rect>>,
}
impl Layout {
    fn label(&self, x: f32, y: f32) -> u16 {
        let Some(m) = self.transform else { return 0 };
        let x = (x * m.scale + m.pad_x) as usize;
        let y = (y * m.scale + m.pad_y) as usize;
        if x >= SIDE || y >= SIDE {
            0
        } else {
            self.labels[y * SIDE + x]
        }
    }
    // Keep the detector's separate regions if a secondary line detector merged them.
    pub fn protect(&self, boxes: &mut Vec<Rect>) {
        for group in &self.groups {
            if boxes
                .iter()
                .any(|&b| group.iter().filter(|a| contains(b, center(**a))).count() > 1)
            {
                boxes.retain(|&b| {
                    !group
                        .iter()
                        .any(|&a| contains(b, center(a)) || contains(a, center(b)))
                });
                boxes.extend_from_slice(group);
            }
        }
    }
    pub fn isolate(&self, area: Rect, left: u32, top: u32, crop: &mut RgbImage) {
        let [x, y] = center(area);
        let id = self.label(x, y);
        if id == 0 {
            return;
        }
        for (x, y, p) in crop.enumerate_pixels_mut() {
            let x = (x + left) as f32;
            let y = (y + top) as f32;
            if contains(area, [x, y]) {
                continue;
            }
            let other = self.label(x, y);
            if other != 0 && other != id {
                *p = image::Rgb([255; 3]);
            }
        }
    }
    pub fn outline(&self, img: &mut RgbaImage) {
        if self.transform.is_none() {
            return;
        }
        for (x, y, p) in img.enumerate_pixels_mut() {
            let (x, y) = (x as f32, y as f32);
            let id = self.label(x, y);
            if id != 0
                && (self.label(x + 2., y) != id
                    || self.label(x, y + 2.) != id
                    || self.label(x - 2., y) != id
                    || self.label(x, y - 2.) != id)
            {
                *p = image::Rgba([0, 175, 245, 255]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lobes(n: i32) -> GrayImage {
        GrayImage::from_fn(360, 240, |x, y| {
            let inside = (0..n)
                .any(|i| (x as i32 - 65 - 110 * i).pow(2) + (y as i32 - 120).pow(2) <= 64 * 64);
            image::Luma([if inside { 255 } else { 0 }])
        })
    }

    #[test]
    fn double_and_triple_keep_distinct_text_centers() {
        let boxes = [
            [40., 90., 90., 150.],
            [150., 90., 200., 150.],
            [260., 90., 310., 150.],
        ];
        for n in [2, 3] {
            let mut mask = lobes(n);
            assert!(partition(&mut mask, &boxes[..n as usize]));
            for i in 0..n {
                assert_eq!(mask.get_pixel((65 + 110 * i) as u32, 120)[0], i as u8 + 1);
            }
        }
    }

    #[test]
    fn single_balloon_or_ambiguous_text_keeps_original_mask() {
        for (n, boxes) in [
            (1, vec![[30., 90., 60., 150.], [70., 90., 100., 150.]]),
            (2, vec![[30., 90., 170., 150.], [100., 90., 180., 150.]]),
            (2, vec![[30., 90., 180., 150.]]),
        ] {
            let mut mask = lobes(n);
            let before = mask.clone();
            assert!(!partition(&mut mask, &boxes));
            assert_eq!(mask, before);
        }
    }

    #[test]
    fn restores_joined_regions_and_masks_only_neighbor_padding() {
        let a = [0., 0., 3., 2.];
        let b = [3., 0., 5., 2.];
        let outside = [20., 20., 30., 30.];
        let mut layout = Layout {
            transform: Some(Letterbox {
                scale: 1.,
                pad_x: 0.,
                pad_y: 0.,
            }),
            labels: vec![0; SIDE * 2],
            groups: vec![vec![a, b]],
        };
        layout.labels[SIDE..SIDE + 5].copy_from_slice(&[1, 1, 2, 2, 2]);
        let mut boxes = vec![[0., 0., 5., 2.], outside];
        layout.protect(&mut boxes);
        assert_eq!(boxes, [outside, a, b]);
        let mut crop = RgbImage::new(6, 1);
        layout.isolate(a, 0, 1, &mut crop);
        for x in 0..6 {
            assert_eq!(
                crop.get_pixel(x, 0)[0],
                if (3..5).contains(&x) { 255 } else { 0 }
            );
        }
    }
}
