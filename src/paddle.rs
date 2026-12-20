use crate::{profile::ReadingOrder, review::Block};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

const FILES: [&str; 3] = [
    "PP-OCRv5_mobile_det_fp16.mnn",
    "PP-OCRv5_mobile_rec_fp16.mnn",
    "ppocr_keys_v5.txt",
];

pub fn folder(configured: &str) -> PathBuf {
    if !configured.trim().is_empty() {
        return PathBuf::from(configured.trim());
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.join("models/paddle-ocr")))
        .unwrap_or_else(|| PathBuf::from("models/paddle-ocr"))
}

pub fn ready(folder: &Path) -> bool {
    FILES.iter().all(|name| folder.join(name).is_file())
}

pub struct PaddleOcr(ocr_rs::OcrEngine);

struct Line {
    area: [f32; 4],
    text: String,
    confidence: f32,
}

impl PaddleOcr {
    pub fn load(folder: &Path) -> Result<Self> {
        crate::log::result("load PaddleOCR/MNN models", Self::load_inner(folder))
    }
    fn load_inner(folder: &Path) -> Result<Self> {
        for name in FILES {
            ensure!(
                folder.join(name).is_file(),
                "Missing PaddleOCR file: {}",
                folder.join(name).display()
            );
        }
        // One page at a time; avoid a second Rayon recognition pool multiplying MNN threads.
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        let threads = ((cpus * 7 / 10).max(1).min(i32::MAX as usize)) as i32;
        let config = ocr_rs::OcrEngineConfig::new()
            .with_threads(threads)
            .with_det_options(ocr_rs::DetOptions::new().with_max_side_len(2048))
            .with_parallel(false);
        Ok(Self(
            ocr_rs::OcrEngine::new(
                folder.join(FILES[0]),
                folder.join(FILES[1]),
                folder.join(FILES[2]),
                Some(config),
            )
            .context("Could not load PaddleOCR/MNN")?,
        ))
    }

    fn lines(
        &self,
        image: &image::DynamicImage,
        cancel: &AtomicBool,
    ) -> Result<Vec<Line>> {
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        ensure!(image.width() > 0 && image.height() > 0, "Empty image");
        let options =
            ocr_rs::RecognizeOptions::new().with_rotated_text_mode(ocr_rs::RotatedTextMode::Robust);
        let results = self
            .0
            .recognize_with_options(image, &options)
            .context("PaddleOCR recognition failed")?;
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let (w, h) = (image.width() as f32, image.height() as f32);
        Ok(results
            .into_iter()
            .filter(|r| {
                let empty = r.text.trim().is_empty();
                crate::log::ocr_box("PaddleOCR", r.bbox.rect.width(), r.bbox.rect.height(), Some(empty));
                !empty
            })
            .map(|r| {
                let rect = r.bbox.rect;
                let area = [
                    rect.left() as f32 / w,
                    rect.top() as f32 / h,
                    (rect.left() as f32 + rect.width() as f32) / w,
                    (rect.top() as f32 + rect.height() as f32) / h,
                ]
                .map(|v| v.clamp(0.0, 1.0));
                Line { area, text: restore_pronoun_spacing(&r.text), confidence: r.confidence }
            })
            .collect())
    }

    #[cfg(test)]
    fn blocks(
        &self,
        image: &image::DynamicImage,
        order: ReadingOrder,
        cancel: &AtomicBool,
    ) -> Result<Vec<Block>> {
        Ok(ordered_blocks(self.lines(image, cancel)?, order))
    }

    pub fn page_blocks(
        &self,
        image: &image::DynamicImage,
        order: ReadingOrder,
        cancel: &AtomicBool,
    ) -> Result<Vec<Block>> {
        let order = crate::detector::strip_order(order, image.width(), image.height());
        let mut lines = deduplicate(self.lines(image, cancel)?);
        if matches!(order, ReadingOrder::Manga | ReadingOrder::Auto)
            && lines.iter().any(|line| line.text.chars().any(|c| matches!(c, 'ぁ'..='ヺ')))
        {
            lines = group_balloons(lines, &image.to_luma8(), cancel)?;
        }
        Ok(ordered_blocks(lines, order))
    }

    pub fn extract_rgb(&self, image: &image::RgbImage) -> Result<String> {
        let text = crate::reader::CropReader::read(self, image, false, &AtomicBool::new(false))?;
        ensure!(
            !text.is_empty(),
            "PaddleOCR did not recognize text in this region."
        );
        Ok(text)
    }
}

impl crate::reader::CropReader for PaddleOcr {
    fn read(&self, crop: &image::RgbImage, _read_furigana: bool, cancel: &AtomicBool) -> Result<String> {
        let image = image::DynamicImage::ImageRgb8(crop.clone());
        Ok(balloon_text(self.lines(&image, cancel)?, crop.dimensions()))
    }

    fn refine_layout(
        &self,
        image: &image::RgbImage,
        boxes: Vec<[f32; 4]>,
        order: ReadingOrder,
        cancel: &AtomicBool,
    ) -> Result<Vec<[f32; 4]>> {
        let page = image::DynamicImage::ImageRgb8(image.clone());
        let lines = match self.lines(&page, cancel) {
            Ok(lines) => deduplicate(lines),
            Err(error) if !cancel.load(Ordering::Relaxed) => {
                crate::log::warn(format!("PaddleOCR layout cross-check failed: {error}"));
                return Ok(boxes);
            }
            Err(error) => return Err(error),
        };
        let boxes = remove_dark_split_fragments(image, boxes, &lines);
        Ok(refine_horizontal_layout_with_recovery(
            boxes, &lines, image.dimensions(), order, Some(image),
        ))
    }
}

// CTD can split a dark patch of artwork from the end of a tall box. Require
// a matching sibling with supported text before dropping the dark fragment.
fn remove_dark_split_fragments(
    image: &image::RgbImage,
    mut boxes: Vec<[f32; 4]>,
    lines: &[Line],
) -> Vec<[f32; 4]> {
    let (w, h) = image.dimensions();
    let lines: Vec<_> = lines.iter().filter(|line| line.confidence >= 0.70)
        .map(|line| {
            let [l, t, r, b] = line.area;
            [l * w as f32, t * h as f32, r * w as f32, b * h as f32]
        }).collect();
    let intersects = |a: [f32; 4], b: [f32; 4]| {
        a[0].max(b[0]) < a[2].min(b[2]) && a[1].max(b[1]) < a[3].min(b[3])
    };
    let mut removed = vec![false; boxes.len()];
    let mut fixes = Vec::new();
    for (index, &area) in boxes.iter().enumerate() {
        let [l, t, r, b] = area;
        if lines.iter().any(|&row| intersects(row, area)) {
            continue;
        }
        let sibling = boxes.iter().enumerate().find(|&(_, &[sl, st, sr, sb])| {
            sl == l && sr == r && sb < t && t - sb <= 2.0 * (b - t)
                && lines.iter().any(|&row| intersects(row, [sl, st, sr, sb]))
        });
        let Some((sibling_index, &sibling_area)) = sibling else { continue; };
        let mut paper = 0;
        let mut samples = 0;
        for y in (t.max(0.) as u32..(b.ceil() as u32).min(h)).step_by(2) {
            for x in (l.max(0.) as u32..(r.ceil() as u32).min(w)).step_by(2) {
                let pixel = image.get_pixel(x, y).0;
                paper += usize::from(pixel.into_iter().all(|value| value >= 230));
                samples += 1;
            }
        }
        if samples > 0 && paper * 5 < samples {
            removed[index] = true;
            if let Some(&row) = lines.iter().find(|&&row| {
                intersects(row, sibling_area)
                    && row[1] < sibling_area[3] && row[3] <= t
                    && row[2] - row[0] <= 2.0 * (r - l)
            }) {
                fixes.push((sibling_index, row));
            }
        }
    }
    for (index, row) in fixes {
        let area = &mut boxes[index];
        *area = [area[0].min(row[0]), area[1].min(row[1]), area[2].max(row[2]), area[3].max(row[3])];
    }
    boxes.into_iter().zip(removed).filter_map(|(area, removed)| (!removed).then_some(area)).collect()
}

fn white_line_margin(image: &image::RgbImage, [l, t, r, b]: [f32; 4]) -> bool {
    let height = b - t;
    let gap = (height * 0.35).ceil() as u32;
    let left = l.floor() as u32;
    let right = r.ceil() as u32;
    let top = t.floor() as u32;
    let bottom = b.ceil() as u32;
    if height < 8.0 || (r - l) < 2.0 * height || (r - l) > image.width() as f32 * 0.3
        || left < gap || top < gap || right + gap > image.width() || bottom + gap > image.height()
    {
        return false;
    }
    [top - gap..top, bottom..bottom + gap].into_iter().all(|strip| {
        let mut white = 0;
        let mut total = 0;
        for y in strip.step_by(2) {
            for x in (left..right).step_by(2) {
                white += usize::from(image.get_pixel(x, y).0.into_iter().all(|v| v >= 235));
                total += 1;
            }
        }
        white * 10 >= total * 9
    })
}

// Use Paddle's independent line detections to recover dialogue missed by CTD
// and to separate distant groups of lines inside a CTD box.
#[cfg(test)]
fn refine_horizontal_layout(
    boxes: Vec<[f32; 4]>,
    lines: &[Line],
    dimensions: (u32, u32),
    order: ReadingOrder,
) -> Vec<[f32; 4]> {
    refine_horizontal_layout_with_recovery(boxes, lines, dimensions, order, None)
}

fn refine_horizontal_layout_with_recovery(
    boxes: Vec<[f32; 4]>,
    lines: &[Line],
    (width, height): (u32, u32),
    order: ReadingOrder,
    image: Option<&image::RgbImage>,
) -> Vec<[f32; 4]> {
    let w = width as f32;
    let h = height as f32;
    let mut rows = Vec::new();
    for line in lines {
        let mut letters = line.text.chars().filter(|c| c.is_alphabetic());
        if letters.clone().count() < 2 || !letters.all(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        let [l, t, r, b] = line.area;
        if (r - l) * w >= (b - t) * h {
            rows.push(([l * w, t * h, r * w, b * h], line.confidence, line.text.bytes().filter(u8::is_ascii_alphabetic).count() >= 3));
        }
    }
    rows.sort_by(|(a, _, _), (b, _, _)| a[1].total_cmp(&b[1]));
    let mut groups: Vec<Vec<LayoutLine>> = Vec::new();
    for &row in &rows {
        let [l, t, r, b] = row.0;
        let closest = groups.iter_mut().filter_map(|group| {
            let [pl, pt, pr, pb] = group.last()?.0;
            let line_height = (b - t).max(pb - pt);
            let overlap = r.min(pr) - l.max(pl);
            let center_distance = ((l + r) - (pl + pr)).abs() / 2.0;
            (t - pt >= 0.48 * line_height
                && t - pb <= 0.75 * line_height
                && overlap >= 0.55 * (r - l).min(pr - pl)
                && center_distance <= 0.45 * (r - l).max(pr - pl))
                .then_some((center_distance, group))
        }).min_by(|(a, _), (b, _)| a.total_cmp(b));
        if let Some((_, group)) = closest {
            group.push(row);
        } else {
            groups.push(vec![row]);
        }
    }

    let coverage = |area: [f32; 4], bbox: [f32; 4]| {
        let x = (area[2].min(bbox[2]) - area[0].max(bbox[0])).max(0.0);
        let y = (area[3].min(bbox[3]) - area[1].max(bbox[1])).max(0.0);
        x * y / ((area[2] - area[0]) * (area[3] - area[1])).max(f32::EPSILON)
    };
    let covered = |area, bbox| coverage(area, bbox) >= 0.65;
    let near = |row: [f32; 4], [l, t, r, b]: [f32; 4]| {
        let margin = (row[3] - row[1]) * 0.6;
        covered(row, [l - margin, t - margin, r + margin, b + margin])
    };
    let mut inside = vec![Vec::new(); boxes.len()];
    let mut extra = Vec::new();
    for group in groups {
        let minimum = if group.len() == 1 { 0.80 } else { 0.75 };
        if group.iter().map(|(_, score, _)| score).sum::<f32>() < minimum * group.len() as f32 {
            continue;
        }
        let area = group.iter().skip(1).fold(group[0].0, |a, &(b, _, _)| {
            [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
        });
        let exact = boxes.iter().position(|&bbox| group.iter().all(|&(row, _, _)| covered(row, bbox)));
        let owner = boxes.iter().enumerate().position(|(index, &bbox)| {
            if exact == Some(index) {
                return false;
            }
            if let Some(child) = exact {
                let child = boxes[child];
                let area = |[l, t, r, b]: [f32; 4]| (r - l) * (b - t);
                if coverage(child, bbox) < 0.85 || area(bbox) < 1.3 * area(child) {
                    return false;
                }
            }
            group.len() >= 2
                && group.iter().filter(|&&(row, _, _)| covered(row, bbox)).count() >= group.len().div_ceil(2)
                && group.iter().all(|&(row, _, _)| near(row, bbox))
        }).or(exact);
        if let Some(owner) = owner {
            inside[owner].push((area, group));
        } else if (group.len() >= 2 || (group[0].1 >= 0.90
            && group[0].2
            && image.is_some_and(|image| white_line_margin(image, area))))
            && group.iter().all(|&(row, _, _)| !boxes.iter().any(|&bbox| coverage(row, bbox) >= 0.20))
        {
            extra.push(area);
        }
    }
    let mut output = Vec::new();
    let mut replaced = vec![false; boxes.len()];
    for (i, &tight) in boxes.iter().enumerate() {
        for (j, &loose) in boxes.iter().enumerate() {
            let tight_height = tight[3] - tight[1];
            if i == j || coverage(tight, loose) < 0.85
                || coverage(loose, tight) > 0.60
                || tight[2] - tight[0] < 0.8 * (loose[2] - loose[0])
            {
                continue;
            }
            let supports: Vec<_> = lines.iter().map(|line| {
                let [l, t, r, b] = line.area;
                [l * w, t * h, r * w, b * h]
            }).filter(|&row| covered(row, loose)).collect();
            if supports.len() >= 2 && supports.iter().all(|&row| {
                coverage(row, tight) >= 0.80
                    && row[3] - row[1] <= tight_height * 0.6
            }) {
                replaced[j] = true;
            }
        }
    }
    let mut splits = vec![Vec::new(); boxes.len()];
    for (index, (&bbox, parts)) in boxes.iter().zip(inside).enumerate() {
        if replaced[index] {
            continue;
        }
        // A large break between text groups is stronger evidence than a small
        // indentation. Keep the entire CTD box if some of its text falls outside
        // the proposed parts, including short standalone lines.
        let clean_split = parts.len() > 1
            && parts.iter().enumerate().all(|(i, (a, rows_a))| {
                parts[i + 1..].iter().all(|(b, rows_b)| {
                    let row_a = rows_a[0].0;
                    let row_b = rows_b[0].0;
                    let height = (row_a[3] - row_a[1]).max(row_b[3] - row_b[1]);
                    let singleton = rows_a.len() == 1 || rows_b.len() == 1;
                    let vertical_gap = b[1].max(a[1]) - a[3].min(b[3]);
                    if vertical_gap >= if singleton { 0.75 * height } else { 0.25 * height } {
                        return true;
                    }
                    // A staggered pair can overlap at its widest lines. Preserve
                    // each text stack if no same-height lines substantially collide.
                    let horizontal_overlap = a[2].min(b[2]) - a[0].max(b[0]);
                    let allowed_overlap = if !singleton && vertical_gap >= -0.35 * height { 0.40 } else { 0.25 };
                    horizontal_overlap <= allowed_overlap * (a[2] - a[0]).min(b[2] - b[0])
                        && rows_a.iter().all(|&(a, _, _)| rows_b.iter().all(|&(b, _, _)| {
                            let x = a[2].min(b[2]) - a[0].max(b[0]);
                            let y = a[3].min(b[3]) - a[1].max(b[1]);
                            y <= 0.5 * (a[3] - a[1]).min(b[3] - b[1])
                                || x <= 0.5 * (a[3] - a[1]).min(b[3] - b[1])
                        }))
                })
            })
            && lines.iter().map(|line| {
                let [l, t, r, b] = line.area;
                [l * w, t * h, r * w, b * h]
            }).filter(|&row| covered(row, bbox))
                .all(|row| parts.iter().any(|(part, _)| covered(row, *part)));
        let mut areas = if clean_split {
            parts.iter().map(|(area, _)| *area).collect()
        } else if let Some(image) = image
            && let Some(crops) = split_joined_line(image, bbox, &rows)
        {
            crops.to_vec()
        } else {
            Vec::new()
        };
        if !areas.is_empty() {
            crate::review::sort_by_area(&mut areas, order, |area| *area);
            // A smaller CTD box may already cover one of the split text groups.
            // Keep the refined group once so it cannot be transcribed twice.
            for (other, &candidate) in boxes.iter().enumerate() {
                if other != index && coverage(candidate, bbox) >= 0.85
                    && areas.iter().any(|&area| {
                        coverage(area, candidate) >= 0.65 && coverage(candidate, area) >= 0.65
                    })
                {
                    replaced[other] = true;
                }
            }
            splits[index] = areas;
        }
    }
    let mut anchors: Vec<_> = boxes.into_iter().zip(splits).zip(replaced)
        .filter_map(|(entry, duplicate)| (!duplicate).then_some(entry)).collect();
    if !extra.is_empty() {
        anchors.extend(extra.into_iter().map(|area| (area, Vec::new())));
        crate::review::sort_by_area(&mut anchors, order, |(area, _)| *area);
    }
    for (area, parts) in anchors {
        if parts.is_empty() {
            output.push(area);
        } else {
            output.extend(parts);
        }
    }
    output
}

type LayoutLine = ([f32; 4], f32, bool);

// An OCR line can span two nearby balloons even though the pixels have
// a clear gutter. Require independently detected lines on both sides.
fn split_joined_line(
    image: &image::RgbImage,
    [left, top, right, bottom]: [f32; 4],
    rows: &[LayoutLine],
) -> Option<[[f32; 4]; 2]> {
    let width = right - left;
    let height = bottom - top;
    if width < 90.0 || height < 60.0 {
        return None;
    }
    let rows: Vec<_> = rows.iter().filter_map(|&(row, confidence, _)| {
        let [l, t, r, b] = row;
        let line_height = b - t;
        (confidence >= 0.80
            && t >= top - 0.65 * line_height && b <= bottom + 0.5 * line_height
            && l >= left - 0.5 * line_height && r <= right + 0.5 * line_height)
            .then_some(row)
    }).collect();
    if rows.len() < 5 {
        return None;
    }
    let y1 = rows.iter().fold(top, |top, row| top.min(row[1]));
    let y2 = rows.iter().fold(bottom, |bottom, row| bottom.max(row[3]));
    let middle = (left + width * 0.25) as u32..(right - width * 0.25).min(image.width().saturating_sub(1) as f32) as u32;
    let quiet = |x| (y1.floor() as u32..(y2.ceil() as u32).min(image.height())).all(|y| {
        image.get_pixel(x, y).0.into_iter().map(u16::from).sum::<u16>() >= 450
    });
    for x in middle {
        if !quiet(x - 1) || !quiet(x) || !quiet(x + 1) {
            continue;
        }
        let cut = x as f32;
        let mut left_bounds = [f32::INFINITY, f32::NEG_INFINITY];
        let mut right_bounds = left_bounds;
        let mut crossing = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        let (mut left_count, mut right_count, mut crossed) = (0, 0, 0);
        for &[l, t, r, b] in &rows {
            let bounds = if r <= cut + 0.3 * (b - t) && l < cut {
                left_count += 1;
                &mut left_bounds
            } else if l >= cut - 0.3 * (b - t) && r > cut {
                right_count += 1;
                &mut right_bounds
            } else {
                crossed += 1;
                crossing = [l, t, r, b];
                continue;
            };
            bounds[0] = bounds[0].min(t);
            bounds[1] = bounds[1].max(b);
        }
        if left_count >= 2 && right_count >= 2 && crossed == 1
            && left_bounds[1].min(right_bounds[1]) > left_bounds[0].max(right_bounds[0])
        {
            return Some([
                [left.min(crossing[0]), left_bounds[0].min(crossing[1]), cut, left_bounds[1].max(crossing[3])],
                [cut, right_bounds[0].min(crossing[1]), right.max(crossing[2]), right_bounds[1].max(crossing[3])],
            ]);
        }
    }
    None
}

// Paddle sometimes drops the space around the English pronoun I. Limit
// corrections to common phrases so ordinary words like "inside" stay intact.
fn restore_pronoun_spacing(text: &str) -> String {
    let separator = |c: char| !c.is_alphanumeric() && !matches!(c, '_' | '\'' | '’');
    let mut restored = String::with_capacity(text.len());
    for chunk in text.split_inclusive(separator) {
        let word = chunk.trim_end_matches(separator);
        if let Some(index) = pronoun_split(word) {
            restored.push_str(&chunk[..index]);
            restored.push(' ');
            restored.push_str(&chunk[index..]);
        } else {
            restored.push_str(chunk);
        }
    }
    restored
}

fn pronoun_split(word: &str) -> Option<usize> {
    if word.len() < 3 || !word.contains(['i', 'I']) {
        return None;
    }
    let normalized = word.to_ascii_lowercase().replace('’', "'");
    if let Some(verb) = normalized.strip_prefix("i")
        && matches!(verb, "am" | "can" | "can't" | "cant" | "do" | "don't" | "dont"
            | "did" | "didn't" | "didnt" | "will" | "won't" | "wont" | "would" | "could"
            | "should" | "think" | "know" | "want" | "need" | "have" | "hope" | "feel"
            | "mean" | "believe" | "remember" | "thought" | "wish" | "was")
    {
        return Some(1);
    }
    if let Some(tail) = normalized.strip_prefix("i'm")
        && matches!(tail, "going" | "doing" | "trying" | "sorry" | "sure" | "here" | "back" | "ready" | "fine" | "okay")
    {
        // Use the original byte offset so curly apostrophes stay intact.
        return word.char_indices().nth(3).map(|(index, _)| index);
    }
    ["what", "where", "when", "why", "how"].into_iter().find_map(|prefix| {
        let tail = normalized.strip_prefix(prefix)?;
        matches!(tail, "i'm" | "i've" | "i'll" | "i'd").then_some(prefix.len())
    })
}

fn balloon_text(lines: Vec<Line>, (width, height): (u32, u32)) -> String {
    let mut lines = deduplicate(lines);
    let vertical = lines.iter().any(|line| line.text.chars().any(|c| matches!(c, 'ぁ'..='ヺ')))
        && lines.iter().filter(|line| {
            let [l, t, r, b] = line.area;
            (b - t) * height as f32 > 1.35 * (r - l) * width as f32
        }).count() > lines.len() / 2;
    let order = if vertical { ReadingOrder::Manga } else { ReadingOrder::Comic };
    crate::review::sort_by_area(&mut lines, order, |line| line.area);
    if vertical {
        lines.iter().map(|line| line.text.trim()).collect()
    } else {
        lines.iter()
            .flat_map(|line| line.text.split_whitespace())
            .collect::<Vec<_>>()
            .join(" ")
            .replace(", 『", ",『")
    }
}

fn ordered_blocks(mut lines: Vec<Line>, order: ReadingOrder) -> Vec<Block> {
    crate::review::sort_by_area(&mut lines, order, |line| line.area);
    lines.into_iter().map(|line| Block::new(Some(line.area), line.text)).collect()
}

fn deduplicate(mut lines: Vec<Line>) -> Vec<Line> {
    lines.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Line> = Vec::with_capacity(lines.len());
    for line in lines {
        let [l, t, r, b] = line.area;
        let duplicate = kept.iter().any(|other| {
            let [ol, ot, or, ob] = other.area;
            let x = r.min(or) - l.max(ol);
            let y = b.min(ob) - t.max(ot);
            x > 0.0 && y > 0.0
                && x >= 0.8 * (r - l).max(or - ol)
                && y >= 0.8 * (b - t).max(ob - ot)
        });
        if !duplicate {
            kept.push(line);
        }
    }
    kept
}

/// Join vertical columns only when they share a bounded, light balloon interior.
/// Inline dialogue and lines on artwork keep the original line-level fallback.
fn group_balloons(lines: Vec<Line>, image: &image::GrayImage, cancel: &AtomicBool) -> Result<Vec<Line>> {
    let w = image.width() as usize;
    let h = image.height() as usize;
    let pixels = image.as_raw();
    let mut labels = vec![0u32; pixels.len()];
    let mut bounds = Vec::new();
    let mut groups: BTreeMap<usize, Vec<Line>> = BTreeMap::new();
    let mut separate = Vec::new();
    for line in lines {
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let [l, t, r, b] = line.area;
        let mut hits = [0u32; 9];
        if (b - t) * h as f32 > 1.35 * (r - l) * w as f32 {
            for (hit, (fx, fy)) in hits.iter_mut().zip(
                [0.12, 0.5, 0.88].into_iter().flat_map(|x| [0.1, 0.5, 0.9].map(|y| (x, y)))
            ) {
                let x = (((l + (r - l) * fx) * w as f32) as usize).min(w - 1);
                let y = (((t + (b - t) * fy) * h as f32) as usize).min(h - 1);
                let at = y * w + x;
                if pixels[at] < 205 {
                    continue;
                }
                if labels[at] == 0 {
                    let id = bounds.len() as u32 + 1;
                    bounds.push(label_interior(at, id, [w, h], pixels, &mut labels));
                }
                *hit = labels[at];
            }
        }
        let mut ids = hits.into_iter().filter(|&id| id != 0).collect::<Vec<_>>();
        ids.sort_unstable();
        let best = ids.chunk_by(|a, b| a == b).max_by_key(|run| run.len());
        if let Some(run) = best.filter(|run| run.len() >= 2) {
            groups.entry(run[0] as usize - 1).or_default().push(line);
        } else {
            separate.push(line);
        }
    }
    for (id, mut lines) in groups {
        let area = lines.iter().map(|line| line.area)
            .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])
            .unwrap_or_default();
        let [l, t, r, b] = bounds[id];
        if lines.len() < 2 || l == 0 || t == 0 || r == w - 1 || b == h - 1
            || (r - l + 1) as f32 > (area[2] - area[0]) * w as f32 * 2.8
            || (b - t + 1) as f32 > (area[3] - area[1]) * h as f32 * 2.8
        {
            separate.extend(lines);
            continue;
        }
        lines.sort_by(|a, b| b.area[2].total_cmp(&a.area[2]));
        let text = lines.into_iter().map(|line| line.text).collect::<String>();
        separate.push(Line { area, text, confidence: 0.0 });
    }
    Ok(separate)
}
fn label_interior(
    start: usize,
    id: u32,
    [w, h]: [usize; 2],
    pixels: &[u8],
    labels: &mut [u32],
) -> [usize; 4] {
    let mut stack = vec![start];
    labels[start] = id;
    let (mut l, mut t, mut r, mut b) = (w, h, 0, 0);
    while let Some(at) = stack.pop() {
        let (x, y) = (at % w, at / w);
        (l, t, r, b) = (l.min(x), t.min(y), r.max(x), b.max(y));
        let neighbors = [
            (x > 0).then(|| at - 1),
            (x + 1 < w).then(|| at + 1),
            (y > 0).then(|| at - w),
            (y + 1 < h).then(|| at + w),
        ];
        for next in neighbors.into_iter().flatten() {
            if labels[next] == 0 && pixels[next] >= 205 {
                labels[next] = id;
                stack.push(next);
            }
        }
    }
    [l, t, r, b]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(area: [f32; 4], text: &str, confidence: f32) -> Line {
        Line { area, text: text.into(), confidence }
    }

    #[test]
    fn horizontal_layout_recovers_a_missed_group_without_duplicating_existing_text() {
        let lines = vec![
            line([0.60, 0.10, 0.80, 0.18], "NO", 0.9),
            line([0.58, 0.21, 0.82, 0.29], "WAY.", 0.9),
            line([0.13, 0.17, 0.39, 0.23], "ENOUGH", 0.9),
            line([0.12, 0.26, 0.40, 0.32], "STOP IT!", 0.9),
            line([0.50, 0.80, 0.95, 0.87], "WATERMARK", 0.9),
        ];
        let known = [10., 12., 42., 34.];
        let boxes = refine_horizontal_layout(vec![known], &lines, (100, 100), ReadingOrder::Comic);
        assert_eq!(boxes.len(), 2);
        assert!(boxes.contains(&known));
        assert!(boxes.iter().any(|bbox| bbox[0] > 55.0 && bbox[3] < 31.0));
    }

    #[test]
    fn horizontal_layout_splits_groups_but_preserves_a_normal_multiline_box() {
        let lines = vec![
            line([0.22, 0.08, 0.61, 0.15], "THERE'S", 0.9),
            line([0.23, 0.18, 0.60, 0.25], "NO ONE", 0.9),
            line([0.26, 0.54, 0.58, 0.61], "THIS IS", 0.9),
            line([0.20, 0.64, 0.65, 0.71], "YOUR ROOM", 0.9),
        ];
        let parent = [17., 5., 68., 74.];
        let boxes = refine_horizontal_layout(vec![parent], &lines, (100, 100), ReadingOrder::Comic);
        assert_eq!(boxes.len(), 2);
        assert!(boxes[0][3] < boxes[1][1]);
        let boxes = refine_horizontal_layout(vec![parent], &lines[..2], (100, 100), ReadingOrder::Comic);
        assert_eq!(boxes, [parent]);
    }

    #[test]
    fn horizontal_layout_separates_side_by_side_dialogue_in_reading_order() {
        let lines = vec![
            line([0.12, 0.10, 0.40, 0.17], "HELLO THERE", 0.95),
            line([0.14, 0.20, 0.38, 0.27], "HOW ARE YOU?", 0.95),
            line([0.60, 0.10, 0.88, 0.17], "GOOD MORNING", 0.95),
            line([0.62, 0.20, 0.86, 0.27], "GOOD TO SEE YOU", 0.95),
        ];
        let boxes = refine_horizontal_layout(
            vec![[10., 8., 91., 30.]], &lines, (100, 100), ReadingOrder::Manga,
        );
        assert_eq!(boxes.len(), 2);
        assert!(boxes[0][0] > boxes[1][2]);
    }

    #[test]
    fn recovery_does_not_repeat_lines_that_partly_overlap_a_detected_balloon() {
        let lines = vec![
            line([0.10, 0.10, 0.70, 0.17], "A CAPTION", 0.95),
            line([0.10, 0.20, 0.70, 0.27], "ALREADY DETECTED", 0.95),
        ];
        let known = [40., 8., 72., 30.];
        assert_eq!(
            refine_horizontal_layout(vec![known], &lines, (100, 100), ReadingOrder::Manga),
            [known],
        );
    }

    #[test]
    #[ignore = "requires the original English chapter pages and local models"]
    fn chapter49_layout_recovers_the_missed_caption_and_keeps_only_one_copy() {
        let directory = PathBuf::from(std::env::var_os("LASDA_LAYOUT_CHAPTER").unwrap());
        let models = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let profile = crate::profile::OcrProfile::default();
        let detector = crate::detector::Detector::load_for_profile(
            &models.join("comictextdetector.pt.onnx"), &profile, 1,
        ).unwrap();
        let model = PaddleOcr::load(&models.join("paddle-ocr")).unwrap();
        let mut paths: Vec<_> = std::fs::read_dir(directory).unwrap()
            .map(|entry| entry.unwrap().path()).filter(|path| path.extension().is_some_and(|ext| ext == "png")).collect();
        paths.sort();
        assert!(!paths.is_empty());
        for path in paths {
            let image = image::open(&path).unwrap().into_rgb8();
            let (boxes, _) = detector.profile_boxes(&image, &profile).unwrap();
            let refined = crate::reader::CropReader::refine_layout(
                &model, &image, boxes.into_iter().map(|b| b.xyxy).collect(),
                profile.order, &AtomicBool::new(false),
            ).unwrap();
            println!("{}: {} boxes", crate::log::name(&path), refined.len());
            if path.file_stem().is_some_and(|name| name == "pag_005") {
                assert_eq!(refined.iter().filter(|b| b[0] < 240. && b[2] > 340.
                    && (650.0..750.0).contains(&b[1]) && (845.0..915.0).contains(&b[3])).count(), 1);
                assert_eq!(refined.iter().filter(|b| b[0] < 820. && b[2] > 940.
                    && (1200.0..1250.0).contains(&b[1])).count(), 1);
            }
        }
    }

    #[test]
    fn staggered_dialogue_splits_without_moving_other_balloons_between_its_parts() {
        let parent = [0., 0., 90., 74.];
        let other = [91., 20., 98., 44.];
        let rows = vec![
            line([0.37, 0.01, 0.90, 0.12], "THE FIRST LINE", 0.98),
            line([0.43, 0.14, 0.82, 0.25], "CONTINUES HERE", 0.98),
            line([0.02, 0.24, 0.40, 0.35], "THE SECOND BOX", 0.98),
            line([0.01, 0.37, 0.41, 0.48], "HAS MORE LINES", 0.98),
        ];
        let boxes = refine_horizontal_layout(vec![parent, other], &rows, (100, 100), ReadingOrder::Manga);
        assert_eq!(boxes.len(), 3);
        assert!(boxes[0][0] > boxes[1][0]);
        assert_eq!(boxes[2], other);
    }

    #[test]
    fn a_dark_split_fragment_requires_an_identically_aligned_sibling() {
        let image = image::RgbImage::from_pixel(100, 100, image::Rgb([30; 3]));
        let upper = [20., 5., 50., 25.];
        let dark = [20., 46., 50., 68.];
        let unrelated = [60., 46., 80., 68.];
        let rows = [line([0.15, 0.05, 0.50, 0.25], "HMM...", 0.95)];
        let boxes = remove_dark_split_fragments(&image, vec![upper, dark, unrelated], &rows);
        assert_eq!(boxes.len(), 2);
        assert!(boxes[0][0] < upper[0]);
        assert_eq!(boxes[1], unrelated);
    }

    #[test]
    #[ignore = "requires chapter 43 and local models"]
    fn chapter43_layout() {
        let directory = PathBuf::from(std::env::var_os("LASDA_LAYOUT_CHAPTER").unwrap());
        let models = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let profile = crate::profile::OcrProfile::default();
        let detector = crate::detector::Detector::load_for_profile(
            &models.join("comictextdetector.pt.onnx"), &profile, 1,
        ).unwrap();
        let model = PaddleOcr::load(&models.join("paddle-ocr")).unwrap();
        let cancel = AtomicBool::new(false);
        let cases: [(u32, &[[f32; 2]]); 4] = [
            (1, &[[340., 180.], [220., 330.], [965., 520.], [835., 690.]]),
            (2, &[[970., 1192.], [810., 1270.], [620., 1405.]]),
            (3, &[[650., 731.], [520., 813.], [230., 1270.], [156., 1410.]]),
            (5, &[[750., 150.], [690., 248.], [520., 560.]]),
        ];
        for (number, points) in cases {
            let path = directory.join(format!("pag_{number:03}.png"));
            let image = image::open(&path).unwrap().to_rgb8();
            let blocks = crate::review::local_blocks(&path, &detector, &model, &profile, &cancel).unwrap();
            let (w, h) = (image.width() as f32, image.height() as f32);
            let indices: Vec<_> = points.iter().map(|&[x, y]| {
                let mut matching = blocks.iter().enumerate().filter(|(_, block)| {
                    block.area.is_some_and(|[l, t, r, b]| l*w <= x && x <= r*w && t*h <= y && y <= b*h)
                });
                let (i, block) = matching.next().unwrap_or_else(|| panic!("Page {number}: missing {x},{y}"));
                assert!(matching.next().is_none(), "Page {number}: duplicate {x},{y}");
                assert!(!block.text.trim().is_empty(), "Page {number}: empty text at {x},{y}");
                i
            }).collect();
            assert!(indices.windows(2).all(|pair| pair[0] < pair[1]), "Page {number}: {indices:?}");
            if number == 5 {
                assert_eq!(blocks.len(), 3);
            }
        }
    }

    #[test]
    fn a_nested_detection_is_replaced_by_the_split_text_once() {
        let lines = [
            line([0.51, 0.10, 0.79, 0.17], "THE RIGHT BOX", 0.98),
            line([0.51, 0.20, 0.79, 0.27], "STAYS HERE", 0.98),
            line([0.16, 0.17, 0.38, 0.24], "THE LEFT BOX", 0.98),
            line([0.16, 0.27, 0.38, 0.34], "SECOND LINE", 0.98),
            line([0.16, 0.37, 0.38, 0.44], "THIRD LINE", 0.98),
        ];
        let outer = [15., 9., 81., 41.];
        let inner = [16., 17., 38., 44.];
        let boxes = refine_horizontal_layout(vec![outer, inner], &lines, (100, 100), ReadingOrder::Manga);
        assert_eq!(boxes.len(), 2);
        assert!(boxes[0][0] > boxes[1][2]);
        assert!(boxes[1][3] > outer[3]);
    }

    #[test]
    fn a_missed_single_line_needs_confidence_and_white_space() {
        let short = [line([0.32, 0.45, 0.61, 0.55], "HMPH.", 0.97)];
        let white = image::RgbImage::from_pixel(100, 100, image::Rgb([255; 3]));
        let dark = image::RgbImage::from_pixel(100, 100, image::Rgb([65; 3]));
        let recover = |image: &image::RgbImage| refine_horizontal_layout_with_recovery(
            Vec::new(), &short, image.dimensions(), ReadingOrder::Manga,
            Some(image),
        );
        assert_eq!(recover(&white).len(), 1);
        assert!(recover(&dark).is_empty());
    }

    #[test]
    #[ignore = "requires chapter 43 and local PaddleOCR models"]
    fn chapter43_pages16_and21() {
        let dir = PathBuf::from(std::env::var_os("LASDA_LAYOUT_CHAPTER").unwrap());
        let models = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let paddle = PaddleOcr::load(&models.join("paddle-ocr")).unwrap();
        let cancel = AtomicBool::new(false);
        let profile = crate::profile::OcrProfile::default();
        let detector = crate::detector::Detector::load_for_profile(
            &models.join("comictextdetector.pt.onnx"), &profile, 2,
        ).unwrap();
        for (page, total, expected) in [
            (16, 11, ["LUCAS", "LABYRINTH", "FOR MAGIC", "SIX MONTHS"]),
            (21, 9, ["SHE WIELDS", "FOOLISH", "DANGER", "HMPH"]),
        ] {
            let path = dir.join(format!("pag_{page:03}.png"));
            let blocks = crate::review::local_blocks(&path, &detector, &paddle, &profile, &cancel).unwrap();
            assert_eq!(blocks.len(), total, "page {page}");
            let indices: Vec<_> = expected.into_iter().map(|text| {
                let matches: Vec<_> = blocks.iter().enumerate()
                    .filter(|(_, block)| block.text.to_ascii_uppercase().contains(text)).collect();
                assert_eq!(matches.len(), 1, "page {page}: {text}");
                matches[0].0
            }).collect();
            assert!(indices.windows(2).all(|pair| pair[0] < pair[1]), "page {page}: {indices:?}");
        }
    }

    #[test]
    fn a_joined_line_does_not_hide_a_clear_gutter() {
        let mut page = image::RgbImage::from_pixel(120, 110, image::Rgb([255; 3]));
        for y in 8..100 {
            for x in (15..53).chain(60..105) {
                page.put_pixel(x, y, image::Rgb([0; 3]));
            }
        }
        let rows = [
            ([15., 20., 53., 44.], 0.95, true),
            ([17., 50., 53., 72.], 0.95, true),
            ([60., 8., 105., 30.], 0.95, true),
            ([63., 35., 105., 58.], 0.95, true),
            ([15., 75., 105., 96.], 0.95, true),
        ];
        let bounds = split_joined_line(&page, [10., 8., 110., 100.], &rows).unwrap();
        assert!((53.0..60.0).contains(&bounds[0][2]));
        assert_eq!(bounds[0][2], bounds[1][0]);
    }

    #[test]
    #[ignore = "requires the original chapter 32 pages and local OCR models"]
    fn chapter32_layout_preserves_dialogue_regions() {
        let dir = PathBuf::from(std::env::var_os("LASDA_LAYOUT_CHAPTER").unwrap());
        let models = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let mut profile = crate::profile::OcrProfile {
            paddle_folder: models.join("paddle-ocr").to_string_lossy().into_owned(),
            ..Default::default()
        };
        let reader: Box<dyn crate::reader::CropReader> = if std::env::var_os("LASDA_TEST_ONEOCR").is_some() {
            profile.engine = crate::profile::Engine::OneOcr;
            crate::reader::layout_reader(crate::oneocr::OneOcr::load().unwrap(), &profile)
        } else {
            Box::new(PaddleOcr::load(&models.join("paddle-ocr")).unwrap())
        };
        let detector = crate::detector::Detector::load_for_profile(
            &models.join("comictextdetector.pt.onnx"), &profile, 3,
        ).unwrap();
        let cancel = AtomicBool::new(false);
        for (page, groups) in [
            (8, &[[0.84, 0.28], [0.50, 0.76], [0.35, 0.83], [0.16, 0.85]][..]),
            (10, &[[0.89, 0.14], [0.86, 0.24]][..]),
            (13, &[[0.83, 0.15], [0.28, 0.34], [0.28, 0.50]][..]),
        ] {
            let suffix = format!("_{page:03}.png");
            let path = std::fs::read_dir(&dir).unwrap().map(|entry| entry.unwrap().path())
                .find(|path| path.file_name().unwrap_or_default().to_string_lossy().ends_with(&suffix)).unwrap();
            let blocks = crate::review::local_blocks(&path, &detector, reader.as_ref(), &profile, &cancel).unwrap();
            let matched: Vec<_> = groups.iter().map(|&[x, y]| {
                let indices: Vec<_> = blocks.iter().enumerate().filter(|(_, block)| {
                    block.area.is_some_and(|[l, t, r, b]| l <= x && x <= r && t <= y && y <= b)
                }).collect();
                assert_eq!(indices.len(), 1, "chapter 32 page {page}, point {x},{y}");
                assert!(!indices[0].1.text.is_empty(), "chapter 32 page {page}, point {x},{y}");
                indices[0].0
            }).collect();
            if page == 13 {
                assert_eq!(matched[1], matched[2], "the list belongs in one entry");
                assert_ne!(matched[0], matched[1]);
            } else {
                assert!(matched.iter().enumerate().all(|(i, index)| !matched[..i].contains(index)), "chapter 32 page {page}: {matched:?}");
            }
        }
    }

    #[test]
    fn restores_missing_spaces_around_english_i() {
        assert_eq!(
            restore_pronoun_spacing("idont. IDON'T! iDon’t? I’MGOING. WHATI'M TALKING ABOUT."),
            "i dont. I DON'T! i Don’t? I’M GOING. WHAT I'M TALKING ABOUT."
        );
        assert_eq!(
            restore_pronoun_spacing("I DON'T / I'M GOING / inside, issue, Ivan, iPhone, I_DONT, 日本語, 한국어"),
            "I DON'T / I'M GOING / inside, issue, Ivan, iPhone, I_DONT, 日本語, 한국어"
        );
    }

    #[test]
    fn horizontal_balloon_joins_wrapped_lines_with_spaces() {
        let text = [
            "BUT SINCE", "THE 【LUCK】 HERO", "NORMAN TOLD ME,", "『YOU MIGHT",
            "BE ABLE TO", "LEARN RETINOA'S", "SECRET』",
        ];
        let lines = text.into_iter().enumerate().rev().map(|(i, text)| {
            let top = i as f32 * 0.1;
            line([0.1, top, 0.9, top + 0.06], text, 0.9)
        }).collect();
        assert_eq!(
            balloon_text(lines, (200, 200)),
            "BUT SINCE THE 【LUCK】 HERO NORMAN TOLD ME,『YOU MIGHT BE ABLE TO LEARN RETINOA'S SECRET』"
        );
    }

    #[test]
    fn vertical_balloon_joins_right_to_left_without_spaces() {
        let lines = vec![
            line([0.2, 0.1, 0.3, 0.8], "ですか？", 0.9),
            line([0.5, 0.1, 0.6, 0.8], "いくら", 0.9),
        ];
        assert_eq!(balloon_text(lines, (200, 200)), "いくらですか？");
    }

    #[test]
    fn vertical_columns_group_only_inside_the_same_balloon() {
        let image = image::GrayImage::from_fn(100, 100, |x, y| {
            let own_balloon = (8..44).contains(&x) || (55..93).contains(&x);
            image::Luma([if own_balloon && (10..80).contains(&y) { 255 } else { 0 }])
        });
        let lines = vec![
            line([0.58, 0.22, 0.67, 0.58], "ですか？", 0.9),
            line([0.71, 0.22, 0.81, 0.60], "いくら", 0.9),
            line([0.20, 0.23, 0.30, 0.66], "別のせりふ", 0.9),
        ];
        let rows = group_balloons(lines, &image, &AtomicBool::new(false)).unwrap();
        let blocks = ordered_blocks(rows, ReadingOrder::Manga);
        assert_eq!(blocks.iter().map(|b| b.text.as_str()).collect::<Vec<_>>(), ["いくらですか？", "別のせりふ"]);
        assert_eq!(blocks[0].area, Some([0.58, 0.22, 0.81, 0.60]));
    }

    #[test]
    fn duplicate_lines_keep_the_stronger_reading_without_dropping_neighbors() {
        let lines = vec![
            line([0.2, 0.2, 0.3, 0.5], "誤", 0.6),
            line([0.21, 0.21, 0.30, 0.50], "正", 0.91),
            line([0.31, 0.2, 0.4, 0.5], "隣", 0.81),
        ];
        let result = deduplicate(lines);
        assert_eq!(result.iter().map(|line| line.text.as_str()).collect::<Vec<_>>(), ["正", "隣"]);
    }

    #[test]
    #[ignore = "requires the original English WebP, shared detector, and PaddleOCR models"]
    fn english_webp_uses_one_entry_per_bubble_or_caption() {
        let page = PathBuf::from(std::env::var_os("LASDA_ENGLISH_WEBP").unwrap());
        let models = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let profile = crate::profile::OcrProfile {
            order: ReadingOrder::Comic,
            ..Default::default()
        };
        let detector = crate::detector::Detector::load_for_profile(
            &models.join("comictextdetector.pt.onnx"), &profile, 1,
        ).unwrap();
        let paddle = PaddleOcr::load(&models.join("paddle-ocr")).unwrap();
        let cancel = AtomicBool::new(false);
        let raw = paddle.page_blocks(&image::open(&page).unwrap(), profile.order, &cancel).unwrap();
        let actual = crate::review::local_blocks(&page, &detector, &paddle, &profile, &cancel).unwrap();
        println!("Paddle boxes: {} -> {}; backend: {}", raw.len(), actual.len(), detector.device_name());
        for block in &actual {
            println!("{:?} {}", block.area, block.text);
        }
        assert_eq!(actual.len(), 9);
        assert!(raw.len() > actual.len());
        assert_eq!(actual[0].text, "IT DOESN'T REALLY MATTER WHO YOU ARE.");
        assert!(actual[1].text.contains("SHUT YOU DOWN"));
        assert!(actual.iter().all(|block| !block.text.trim().is_empty()));
        assert!(actual.iter().all(|block| block.text.trim() != "1"));
    }

    #[test]
    #[ignore = "requires the original 0135.jpg and local PaddleOCR models"]
    fn page0135_groups_paddle_dialogue() {
        let path = std::env::var_os("LASDA_PADDLE_SAMPLE").unwrap();
        let models = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let image = image::open(path).unwrap();
        let model = PaddleOcr::load(&models.join("paddle-ocr")).unwrap();
        let cancel = AtomicBool::new(false);
        let raw = model.blocks(&image, ReadingOrder::Manga, &cancel).unwrap();
        let blocks = model.page_blocks(&image, ReadingOrder::Manga, &cancel).unwrap();
        let top: Vec<_> = blocks.iter().filter(|b| b.area.is_some_and(|a| a[1] < 0.2))
            .map(|b| b.text.as_str()).collect();
        assert!(blocks.len() < raw.len());
        assert_eq!(top.len(), 2, "{top:?}");
        assert!(top[0].contains("いくら") && top[0].contains("メイド") && top[0].contains("できますか"), "{top:?}");
        println!("Paddle boxes: {} -> {}; top: {top:?}", raw.len(), blocks.len());
    }

    #[test]
    #[ignore = "requires actual page 008 and local models; explicit furigana diagnosis"]
    fn diagnose_page008_sorting_does_not_drop_small_boxes() {
        let page = image::open(std::env::var_os("LASDA_FURIGANA_SAMPLE").unwrap()).unwrap();
        let models = std::path::PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let model = PaddleOcr::load(&models.join("paddle-ocr")).unwrap();
        let bubble = page.crop_imm(1186, 1605, 164, 253);
        let options = ocr_rs::RecognizeOptions::new().with_rotated_text_mode(ocr_rs::RotatedTextMode::Robust);
        let raw = model.0.recognize_with_options(&bubble, &options).unwrap();
        let mut before: Vec<_> = raw.into_iter().filter(|r| !r.text.trim().is_empty()).map(|r| r.text).collect();
        let blocks = model.blocks(&bubble, ReadingOrder::Manga, &AtomicBool::new(false)).unwrap();
        let has_ruby = blocks.iter().any(|b| b.text.contains("がっこう"));
        let mut after: Vec<_> = blocks.into_iter().map(|b| b.text).collect();
        before.sort(); after.sort();
        println!("PaddleOCR sorting bisect: before_boxes={}, after_boxes={}, text_multisets_equal={}, school_reading_present={has_ruby}", before.len(), after.len(), before == after);
        assert_eq!(before, after);
    }


    #[test]
    fn pair_sort_preserves_duplicate_text_and_handles_nan() {
        let area = [0.2, 0.1, 0.4, 0.3];
        for order in ReadingOrder::OPTIONS {
            let mut rows = vec![(area, "first"), (area, "second"), (area, "third")];
            crate::review::sort_by_area(&mut rows, order, |(area, _)| *area);
            assert_eq!(rows.iter().map(|(_, text)| *text).collect::<Vec<_>>(), ["first", "second", "third"]);
            rows.push(([f32::NAN, f32::NAN, 0.4, 0.3], "nan"));
            crate::review::sort_by_area(&mut rows, order, |(area, _)| *area);
            assert_eq!(rows.len(), 4);
            assert_eq!(rows.iter().filter(|(area, text)| area[0].is_nan() && *text == "nan").count(), 1);
        }
    }

    #[test]
    fn pair_sort_matches_review_reading_order_and_keeps_text_attached() {
        let areas = [[0.1, 0.1, 0.3, 0.3], [0.6, 0.1, 0.8, 0.3], [0.2, 0.5, 0.4, 0.7]];
        for order in ReadingOrder::OPTIONS {
            let mut expected = areas;
            crate::review::sort_boxes(&mut expected, order);
            let mut rows: Vec<_> = areas.into_iter().enumerate().map(|(i, area)| (area, i)).collect();
            crate::review::sort_by_area(&mut rows, order, |(area, _)| *area);
            assert_eq!(rows.iter().map(|(area, _)| *area).collect::<Vec<_>>(), expected);
            for (area, i) in rows { assert_eq!(area, areas[i]); }
        }
    }

    #[test]
    fn missing_models_are_reported_without_native_inference() {
        let folder = tempfile::tempdir().unwrap();
        assert!(!ready(folder.path()));
        assert!(
            PaddleOcr::load(folder.path())
                .err()
                .unwrap()
                .to_string()
                .contains(FILES[0])
        );
    }
    #[test]
    #[ignore = "requires PaddleOCR weights and the user's sample page"]
    fn recognizes_real_page_and_crop() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = PaddleOcr::load(&root.join("models/paddle-ocr")).unwrap();
        let image = image::open("H:/Mi unidad/sakamoto/278/raw/jp/pag_002.jpg").unwrap();
        let blocks = model
            .blocks(&image, ReadingOrder::Manga, &AtomicBool::new(false))
            .unwrap();
        assert!(!blocks.is_empty());
        for block in blocks {
            println!("{:?}: {}", block.area, block.text);
        }
        let crop = image.crop_imm(870, 650, 180, 210).into_rgb8();
        println!(
            "Crop: {}",
            model.extract_rgb(&crop).unwrap()
        );
    }
}
