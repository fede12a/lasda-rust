use crate::locale::tr;
use crate::{detector::Detector, cloudflare_inpaint::{self, CloudflareInpainter}, profile::OcrProfile};
use anyhow::{Context, Result, ensure};
use image::{GrayImage, RgbImage, RgbaImage};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

pub struct Cleaned {
    pub image: RgbaImage,
    pub mask: RgbaImage,
    pub isolated: RgbaImage,
    pub cleaned_boxes: usize,
    pub skipped_boxes: usize,
    pub inpainted_boxes: usize,
}

pub struct PageOutput {
    pub original: PathBuf,
    pub cleaned: PathBuf,
    pub mask: PathBuf,
    pub isolated: PathBuf,
    pub report: String,
}

pub struct Batch {
    staging: tempfile::TempDir,
    pub target: PathBuf,
    pub pages: Vec<PageOutput>,
}

impl Batch {
    pub fn commit(self) -> Result<PathBuf> {
        crate::log::result(&format!("save cleaning output {}; {} pages", crate::log::name(&self.target), self.pages.len()), self.commit_inner())
    }
    fn commit_inner(self) -> Result<PathBuf> {
        ensure!(
            !self.target.exists(),
            "Output directory already exists: {}",
            self.target.display()
        );
        discard_previews(&self)?;
        std::fs::rename(self.staging.path(), &self.target)
            .with_context(|| format!("Could not publish {}", self.target.display()))?;
        Ok(self.target)
    }
}

pub struct Review {
    pub batch: Batch,
    page: usize,
    view: usize,
    texture: Option<(usize, usize, crate::preview::ImagePreview)>,
}

impl Review {
    pub fn new(batch: Batch) -> Self {
        Self {
            batch,
            page: 0,
            view: 1,
            texture: None,
        }
    }

    pub fn show(&mut self, ui: &mut eframe::egui::Ui) {
        use eframe::egui;
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(self.page > 0, egui::Button::new("‹"))
                .clicked()
            {
                self.page -= 1;
            }
            ui.label(format!("{} / {}", self.page + 1, self.batch.pages.len()));
            if ui
                .add_enabled(
                    self.page + 1 < self.batch.pages.len(),
                    egui::Button::new("›"),
                )
                .clicked()
            {
                self.page += 1;
            }
            for (i, label) in ["Original", "Cleaned Image", "Mask", "Isolated Text"]
                .iter()
                .enumerate()
            {
                ui.selectable_value(&mut self.view, i, tr(label));
            }
        });
        let page = &self.batch.pages[self.page];
        ui.label(&page.report);
        let path = match self.view {
            0 => &page.original,
            1 => &page.cleaned,
            2 => &page.mask,
            _ => &page.isolated,
        };
        if self
            .texture
            .as_ref()
            .is_none_or(|(page, view, _)| *page != self.page || *view != self.view)
        {
            match crate::input_image::open(path) {
                Ok(image) => {
                    let texture = crate::preview::ImagePreview::new(ui.ctx(), image, 1800);
                    self.texture = Some((self.page, self.view, texture));
                }
                Err(error) => {
                    ui.label(format!("Could not open preview: {error}"));
                    return;
                }
            }
        }
        if let Some((_, _, preview)) = &mut self.texture {
            preview.show(ui, ("cleaning_review_preview", self.page));
        }
    }
}

pub fn run(
    paths: &[PathBuf],
    target: &Path,
    model: &Path,
    profile: &OcrProfile,
    cancel: &AtomicBool,
    mut progress: impl FnMut(usize, usize),
) -> Result<Batch> {
    ensure!(!paths.is_empty(), "Add images first");
    ensure!(
        !target.exists(),
        "Choose a new output directory. {} already exists.",
        target.display()
    );
    let outputs = &profile.cleaning_output;
    ensure!(
        outputs.cleaned_image || outputs.mask || outputs.isolated_text,
        "Select at least one output"
    );
    let mut inpainter = boolean(profile, cloudflare_inpaint::ENABLED)
        .then(|| CloudflareInpainter::new(profile.setting(cloudflare_inpaint::ACCOUNT)))
        .transpose()?;
    let mask_extension = profile
        .setting("Preferred Mask File Type")
        .trim_start_matches('.')
        .to_lowercase();
    ensure!(
        ["png", "webp", "tif", "tiff"].contains(&mask_extension.as_str()),
        "Choose PNG, WebP or TIFF for the mask to preserve transparency"
    );
    for path in paths {
        cleaned_extension(path, profile)?;
    }
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".lasda-cleaning-")
        .tempdir_in(parent)?;
    check_cancel(cancel)?;
    create_output_folders(staging.path(), outputs)?;
    let detector = Detector::load_cpu_for_profile(model, profile)?;
    let mut pages = Vec::new();
    let mut names = HashSet::new();
    for (index, path) in paths.iter().enumerate() {
        check_cancel(cancel)?;
        let original = crate::input_image::open(path)
            .with_context(|| format!("Could not read {}", path.display()))?
            .into_rgba8();
        let (pw, ph) = profile.processing_size(original.width(), original.height());
        let processing = image::imageops::resize(
            &image::DynamicImage::ImageRgba8(original.clone()).into_rgb8(),
            pw,
            ph,
            image::imageops::FilterType::Triangle,
        );
        let (boxes, seed) = detector.segment(&processing)?;
        check_cancel(cancel)?;
        let minimum = profile.number("Box Min Size") as f32;
        let padding = profile
            .number("Box Padding Initial")
            .saturating_add(profile.number("Box Padding Extended"));
        let right_padding = profile
            .number("Box Right Padding Initial")
            .saturating_add(profile.number("Box Right Padding Extended"));
        let mut regions: Vec<_> = boxes
            .into_iter()
            .filter(|b| (b.xyxy[2] - b.xyxy[0]) * (b.xyxy[3] - b.xyxy[1]) >= minimum)
            .map(|b| {
                let [x1, y1, x2, y2] = b.xyxy;
                [
                    (x1.floor() as u32).saturating_sub(padding),
                    (y1.floor() as u32).saturating_sub(padding),
                    (x2.ceil() as u32)
                        .saturating_add(padding)
                        .saturating_add(right_padding)
                        .min(pw),
                    (y2.ceil() as u32).saturating_add(padding).min(ph),
                ]
            })
            .collect();
        merge_regions(&mut regions);
        let result = clean_regions(&original, &processing, &seed, &regions, profile, cancel, inpainter.as_mut())?;
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let mut name = stem.to_string();
        let mut suffix = 2;
        while !names.insert(name.to_lowercase()) {
            name = format!("{stem}-{suffix}");
            suffix += 1;
        }
        let cleaned = PathBuf::from(format!(
            "{name}-cleaned{}",
            cleaned_extension(path, profile)?
        ));
        let mask = PathBuf::from(format!("{name}-mask.{mask_extension}"));
        let isolated = PathBuf::from(format!("{name}-text.png"));
        // Keep all three previews in staging; publish only the selected outputs.
        if outputs.cleaned_image {
            save_cleaned(&result.image, &staging.path().join("clean").join(&cleaned))?;
        }
        if outputs.mask {
            result.mask.save(staging.path().join("mask").join(&mask))?;
        }
        if outputs.isolated_text {
            result.isolated.save(staging.path().join("isolated").join(&isolated))?;
        }
        let preview = staging.path().join(format!(".preview-{index}"));
        std::fs::create_dir(&preview)?;
        result.image.save(preview.join("cleaned.png"))?;
        result.mask.save(preview.join("mask.png"))?;
        result.isolated.save(preview.join("text.png"))?;
        pages.push(PageOutput {
            original: path.clone(),
            cleaned: preview.join("cleaned.png"),
            mask: preview.join("mask.png"),
            isolated: preview.join("text.png"),
            report: format!(
                "{}: {} regions cleaned ({} with Cloudflare), {} skipped (nonuniform or empty).",
                path.display(),
                result.cleaned_boxes,
                result.inpainted_boxes,
                result.skipped_boxes
            ),
        });
        crate::log::info(format!("Cleaning page completed: {}; {} regions cleaned, {} skipped", crate::log::name(path), result.cleaned_boxes, result.skipped_boxes));
        progress(index + 1, paths.len());
    }
    check_cancel(cancel)?;
    let report = pages
        .iter()
        .map(|page| page.report.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(staging.path().join("cleaning-report.txt"), report)?;
    let target = if target.is_absolute() {
        target.to_path_buf()
    } else {
        std::env::current_dir()?.join(target)
    };
    Ok(Batch {
        staging,
        target,
        pages,
    })
}

fn create_output_folders(root: &Path, outputs: &crate::profile::CleaningOutput) -> std::io::Result<()> {
    for (selected, name) in [
        (outputs.cleaned_image, "clean"),
        (outputs.isolated_text, "isolated"),
        (outputs.mask, "mask"),
    ] {
        if selected {
            std::fs::create_dir(root.join(name))?;
        }
    }
    Ok(())
}

fn discard_previews(batch: &Batch) -> Result<()> {
    for page in &batch.pages {
        if let Some(dir) = page.cleaned.parent() {
            std::fs::remove_dir_all(dir)?;
        }
    }
    Ok(())
}

fn cleaned_extension(path: &Path, profile: &OcrProfile) -> Result<String> {
    let value = profile.setting("Preferred File Type");
    let extension = if value.is_empty() {
        path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or("png")
            .to_lowercase()
    } else {
        value.trim_start_matches('.').to_lowercase()
    };
    ensure!(
        ["png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp"].contains(&extension.as_str()),
        "Unsupported cleaned image format {extension}"
    );
    Ok(format!(".{extension}"))
}

fn save_cleaned(image: &RgbaImage, path: &Path) -> Result<()> {
    let image = image::DynamicImage::ImageRgba8(image.clone());
    match path.extension().and_then(|e| e.to_str()) {
        Some("jpg" | "jpeg" | "bmp") => image.into_rgb8().save(path)?,
        _ => image.save(path)?,
    }
    Ok(())
}

fn boolean(profile: &OcrProfile, key: &str) -> bool {
    profile.setting(key).eq_ignore_ascii_case("true")
}
fn number(profile: &OcrProfile, key: &str, fallback: f64) -> f64 {
    profile
        .setting(key)
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(fallback)
}
fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    ensure!(
        !cancel.load(Ordering::Relaxed),
        "Cancelled. No cleaning output published."
    );
    Ok(())
}

fn merge_regions(regions: &mut Vec<[u32; 4]>) {
    let mut index = 0;
    while index < regions.len() {
        let mut next = index + 1;
        while next < regions.len() {
            let a = regions[index];
            let b = regions[next];
            if a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3] {
                regions[index] = [
                    a[0].min(b[0]),
                    a[1].min(b[1]),
                    a[2].max(b[2]),
                    a[3].max(b[3]),
                ];
                regions.swap_remove(next);
                index = 0;
                next = index + 1;
            } else {
                next += 1;
            }
        }
        index += 1;
    }
}

fn clean_regions(
    original: &RgbaImage,
    processing: &RgbImage,
    seed: &GrayImage,
    regions: &[[u32; 4]],
    profile: &OcrProfile,
    cancel: &AtomicBool,
    mut inpainter: Option<&mut CloudflareInpainter>,
) -> Result<Cleaned> {
    ensure!(
        processing.dimensions() == seed.dimensions(),
        "Mask size mismatch"
    );
    let (w, h) = processing.dimensions();
    let mut overlay = RgbaImage::new(w, h);
    let restore_screentones = boolean(profile, "Restore Screentones");
    let mut textures = Vec::new();
    let mut accepted = 0;
    let mut inpainted = 0;
    let max_margin = profile.number("Max Inpainting Radius").min(64);
    for &[x1, y1, x2, y2] in regions {
        check_cancel(cancel)?;
        let mut pad = profile.number("Box Reference Padding").max(2);
        if inpainter.is_some() {
            pad = pad.max(max_margin + profile.number("Min Mask Thickness").div_ceil(2).min(64));
        }
        let left = x1.saturating_sub(pad);
        let top = y1.saturating_sub(pad);
        let right = x2.saturating_add(pad).min(w);
        let bottom = y2.saturating_add(pad).min(h);
        ensure!(right > left && bottom > top, "Invalid cleaning region");
        let base =
            image::imageops::crop_imm(processing, left, top, right - left, bottom - top).to_image();
        let precise = GrayImage::from_fn(base.width(), base.height(), |x, y| {
            image::Luma([
                if x + left >= x1
                    && x + left < x2
                    && y + top >= y1
                    && y + top < y2
                    && seed.get_pixel(x + left, y + top)[0] >= 128
                {
                    255
                } else {
                    0
                },
            ])
        });
        if precise.pixels().all(|p| p[0] == 0) {
            continue;
        }
        let distance = distances(&precise);
        let max_radius = base.width().max(base.height());
        let start = profile
            .number("Min Mask Thickness")
            .div_ceil(2)
            .min(max_radius);
        if restore_screentones {
            let mask = GrayImage::from_fn(base.width(), base.height(), |x, y| {
                image::Luma([if distance[(y * base.width() + x) as usize] <= start {
                    255
                } else {
                    0
                }])
            });
            if let Some(patch) = restore_screentone(original, seed, [left, top], &mask, cancel)? {
                textures.push(patch);
                accepted += 1;
                continue;
            }
        }
        let step = profile.number("Mask Growth Step Pixels").div_ceil(2).max(1);
        let count = profile
            .number("Mask Growth Steps")
            .max(1)
            .min(max_radius / step + 2);
        let fast = boolean(profile, "Mask Selection Fast");
        let maximum = number(profile, "Mask Max Standard Deviation", 15.0);
        let improvement = number(profile, "Mask Improvement Threshold", 0.1).min(1.0);
        let threshold = profile.number("Off White Max Threshold").min(255) as u8;
        let box_mask = || {
            GrayImage::from_fn(base.width(), base.height(), |x, y| {
                image::Luma([
                    if x + left >= x1 && x + left < x2 && y + top >= y1 && y + top < y2 {
                        255
                    } else {
                        0
                    },
                ])
            })
        };
        let mut best: Option<(f64, [u8; 3], GrayImage)> = None;
        for i in 0..=count {
            check_cancel(cancel)?;
            let is_box = if fast { i == 0 } else { i == count };
            let mask = if is_box {
                box_mask()
            } else {
                let index = if fast { i - 1 } else { i };
                let radius = start
                    .saturating_add(index.saturating_mul(step))
                    .min(max_radius);
                GrayImage::from_fn(base.width(), base.height(), |x, y| {
                    image::Luma([if distance[(y * base.width() + x) as usize] <= radius {
                        255
                    } else {
                        0
                    }])
                })
            };
            if let Some((deviation, color)) = border_color(&base, &mask, threshold) {
                if best
                    .as_ref()
                    .is_none_or(|(old, _, _)| deviation <= *old * (1.0 - improvement))
                {
                    best = Some((deviation, color, mask));
                }
                if fast && deviation == 0.0 {
                    break;
                }
            }
        }
        if let Some(model) = inpainter.as_deref_mut()
            && !model.is_limited()
            && start <= profile.number("Inpainting Max Mask Radius")
            && best.as_ref().is_none_or(|(deviation, _, _)| {
                *deviation >= number(profile, "Inpainting Min Std Dev", 15.0)
            })
        {
            let deviation = best.as_ref().map_or(maximum.max(15.0), |(value, _, _)| *value);
            let margin = (number(profile, "Min Inpainting Radius", 5.0)
                + deviation * number(profile, "Inpainting Radius Multiplier", 0.1))
                .round().min(f64::from(max_margin)) as u32;
            let mask = GrayImage::from_fn(base.width(), base.height(), |x, y| {
                image::Luma([if distance[(y * base.width() + x) as usize] <= start.saturating_add(margin) {
                    255
                } else {
                    0
                }])
            });
            let context = 24 + profile.number("Inpainting Isolation Radius").min(64);
            let ([x0, y0], mask) = native_mask(original.dimensions(), (w, h), [left, top], &mask, context);
            let source = RgbImage::from_fn(mask.width(), mask.height(), |x, y| {
                let [r, g, b, _] = original.get_pixel(x + x0, y + y0).0;
                image::Rgb([r, g, b])
            });
            let restored = model.fill(&source, &mask).context("Cloudflare reconstruction failed")?;
            check_cancel(cancel)?;
            if let Some(restored) = restored {
                let mut patch = Vec::new();
                for (x, y, pixel) in mask.enumerate_pixels() {
                    if pixel[0] > 0 {
                        let [r, g, b] = restored.get_pixel(x, y).0;
                        patch.push((x + x0, y + y0, image::Rgba([r, g, b, 255])));
                    }
                }
                textures.push(patch);
                accepted += 1;
                inpainted += 1;
                continue;
            }
        }
        let Some((deviation, color, mask)) = best.filter(|(deviation, _, _)| *deviation <= maximum) else {
            continue;
        };
        accepted += 1;
        for (x, y, pixel) in mask.enumerate_pixels() {
            if pixel[0] > 0 {
                overlay.put_pixel(
                    x + left,
                    y + top,
                    image::Rgba([color[0], color[1], color[2], 255]),
                );
            }
        }
        if boolean(profile, "Denoising Enabled")
            && deviation >= number(profile, "Noise Min Standard Deviation", 0.25)
        {
            let distances = distances(&mask);
            let radius = profile.number("Noise Outline Size").min(100);
            let tolerance = number(
                profile,
                if boolean(profile, "Colored Images") {
                    "Color Filter Strength"
                } else {
                    "Filter Strength"
                },
                10.0,
            )
            .min(255.0);
            let fade = profile.number("Noise Fade Radius").max(1);
            for (x, y, pixel) in base.enumerate_pixels() {
                let d = distances[(y * base.width() + x) as usize];
                if d > 0
                    && d <= radius
                    && pixel
                        .0
                        .iter()
                        .zip(color)
                        .all(|(a, b)| (*a as f64 - b as f64).abs() <= tolerance)
                {
                    let alpha = (255 * (radius - d + 1).min(fade) / fade) as u8;
                    overlay.put_pixel(
                        x + left,
                        y + top,
                        image::Rgba([color[0], color[1], color[2], alpha]),
                    );
                }
            }
        }
    }
    let mut overlay = image::imageops::resize(
        &overlay,
        original.width(),
        original.height(),
        image::imageops::FilterType::Nearest,
    );
    for patch in textures {
        for (x, y, pixel) in patch {
            overlay.put_pixel(x, y, pixel);
        }
    }
    let mut cleaned = original.clone();
    let mut isolated = RgbaImage::new(original.width(), original.height());
    for (x, y, mask) in overlay.enumerate_pixels() {
        if mask[3] == 0 {
            continue;
        }
        let source = original.get_pixel(x, y);
        let out = cleaned.get_pixel_mut(x, y);
        for c in 0..3 {
            out[c] = ((source[c] as u32 * (255 - mask[3] as u32)
                + mask[c] as u32 * mask[3] as u32
                + 127)
                / 255) as u8;
        }
        isolated.put_pixel(
            x,
            y,
            image::Rgba([
                source[0],
                source[1],
                source[2],
                ((source[3] as u32 * mask[3] as u32) / 255) as u8,
            ]),
        );
    }
    Ok(Cleaned {
        image: cleaned,
        mask: overlay,
        isolated,
        cleaned_boxes: accepted,
        skipped_boxes: regions.len() - accepted,
        inpainted_boxes: inpainted,
    })
}

type TexturePatch = Vec<(u32, u32, image::Rgba<u8>)>;

fn scale(n: u32, from: u32, to: u32) -> u32 {
    (u64::from(n) * u64::from(to) / u64::from(from)) as u32
}

fn native_mask(
    (width, height): (u32, u32),
    (sw, sh): (u32, u32),
    [left, top]: [u32; 2],
    mask: &GrayImage,
    context: u32,
) -> ([u32; 2], GrayImage) {
    let x0 = scale(left, sw, width).saturating_sub(context);
    let y0 = scale(top, sh, height).saturating_sub(context);
    let x1 = scale(left + mask.width(), sw, width).saturating_add(context).min(width);
    let y1 = scale(top + mask.height(), sh, height).saturating_add(context).min(height);
    let native = GrayImage::from_fn(x1 - x0, y1 - y0, |x, y| {
        let sx = scale(x + x0, width, sw);
        let sy = scale(y + y0, height, sh);
        image::Luma([mask.get_pixel_checked(sx.wrapping_sub(left), sy.wrapping_sub(top)).map_or(0, |p| p[0])])
    });
    ([x0, y0], native)
}

fn restore_screentone(
    original: &RgbaImage,
    seed: &GrayImage,
    [left, top]: [u32; 2],
    mask: &GrayImage,
    cancel: &AtomicBool,
) -> Result<Option<TexturePatch>> {
    const SEARCH: i32 = 32;
    const CONTEXT: u32 = SEARCH as u32 + 7;

    let (width, height) = original.dimensions();
    let (sw, sh) = seed.dimensions();
    if width == 0 || height == 0 {
        return Ok(None);
    }
    let ([x0, y0], native_mask) = native_mask((width, height), (sw, sh), [left, top], mask, CONTEXT);
    let map = |x: u32, y: u32| (scale(x + x0, width, sw), scale(y + y0, height, sh));
    let distances = distances(&native_mask);
    let safe = |x: u32, y: u32| {
        let (sx, sy) = map(x, y);
        distances[(y * native_mask.width() + x) as usize] > 1
            && seed.get_pixel(sx, sy)[0] < 128
            && original.get_pixel(x + x0, y + y0)[3] == 255
    };
    let ring: Vec<_> = native_mask.enumerate_pixels().filter_map(|(x, y, _)| {
        (distances[(y * native_mask.width() + x) as usize] <= 7 && safe(x, y))
            .then_some((x, y))
    }).collect();
    if ring.len() < 48 {
        return Ok(None);
    }
    // A fixed stride can sample only one phase of a regular dot pattern.
    let sample_count = ring.len().min(512);
    let samples: Vec<_> = (0..sample_count).map(|i| {
        let start = i * ring.len() / sample_count;
        let end = (i + 1) * ring.len() / sample_count;
        let offset = (i as u32).wrapping_mul(0x9e37_79b9).rotate_left(13) as usize;
        let (x, y) = ring[start + offset % (end - start)];
        (x, y, *original.get_pixel(x + x0, y + y0))
    }).collect();
    let brightness = |p: &image::Rgba<u8>| (u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])) / 3;
    let midpoint = samples.iter().map(|(_, _, p)| brightness(p)).sum::<u32>() / samples.len() as u32;
    let variation = samples.iter().map(|(_, _, p)| brightness(p).abs_diff(midpoint).pow(2)).sum::<u32>();
    if variation < 25 * samples.len() as u32 {
        return Ok(None);
    }

    let donor = |x: u32, y: u32, dx: i32, dy: i32| {
        let x = x.checked_add_signed(dx)?;
        let y = y.checked_add_signed(dy)?;
        (x < native_mask.width() && y < native_mask.height() && safe(x, y))
            .then(|| *original.get_pixel(x + x0, y + y0))
    };
    let difference = |a: image::Rgba<u8>, b: image::Rgba<u8>| -> u32 {
        (0..3).map(|c| u32::from(a[c].abs_diff(b[c]))).sum()
    };
    let mut shifts = Vec::new();
    for dy in -SEARCH..=SEARCH {
        check_cancel(cancel)?;
        for dx in -SEARCH..=SEARCH {
            if dx.abs().max(dy.abs()) < 4 {
                continue;
            }
            let (mut count, mut error, mut squared_error, mut energy) = (0, 0, 0, 0);
            for &(x, y, source) in &samples {
                if let Some(pixel) = donor(x, y, dx, dy) {
                    count += 1;
                    error += difference(source, pixel);
                    let level = brightness(&source);
                    squared_error += level.abs_diff(brightness(&pixel)).pow(2);
                    energy += level.abs_diff(midpoint).pow(2);
                }
            }
            if count * 3 >= samples.len() * 2 && error <= 24 * count as u32
                && energy * 2 >= variation && squared_error * 2 <= energy
            {
                shifts.push((squared_error as f32 / energy as f32, dx.abs() + dy.abs(), dx, dy));
            }
        }
    }
    shifts.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    if let Some(best) = shifts.first().map(|shift| shift.0) {
        shifts.retain(|shift| shift.0 <= best + 0.03);
    }
    shifts.truncate(24);
    if shifts.len() < 2 {
        return Ok(None);
    }

    let mut patch = Vec::new();
    for (x, y, mask_pixel) in native_mask.enumerate_pixels() {
        if x == 0 {
            check_cancel(cancel)?;
        }
        if mask_pixel[0] == 0 {
            continue;
        }
        let agreed = shifts.iter().enumerate().find_map(|(i, &(_, _, dx, dy))| {
            let pixel = donor(x, y, dx, dy)?;
            shifts[i + 1..].iter().any(|&(_, _, other_x, other_y)| {
                (dx - other_x).abs().max((dy - other_y).abs()) >= 4
                    && donor(x, y, other_x, other_y).is_some_and(|other| difference(pixel, other) <= 24)
            }).then_some(pixel)
        });
        let Some(pixel) = agreed else { return Ok(None) };
        patch.push((x + x0, y + y0, pixel));
    }
    Ok((!patch.is_empty()).then_some(patch))
}

// Two-pass Chebyshev distance transform: linear time, no repeated full-image dilation.
fn distances(mask: &GrayImage) -> Vec<u32> {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let inf = mask.width().saturating_add(mask.height()).saturating_add(1);
    let mut out: Vec<u32> = mask
        .pixels()
        .map(|p| if p[0] > 0 { 0 } else { inf })
        .collect();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if x > 0 {
                out[i] = out[i].min(out[i - 1] + 1);
            }
            if y > 0 {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    out[i] = out[i].min(out[(y - 1) * w + nx] + 1);
                }
            }
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            if x + 1 < w {
                out[i] = out[i].min(out[i + 1] + 1);
            }
            if y + 1 < h {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    out[i] = out[i].min(out[(y + 1) * w + nx] + 1);
                }
            }
        }
    }
    out
}

fn border_color(base: &RgbImage, mask: &GrayImage, white: u8) -> Option<(f64, [u8; 3])> {
    let (w, h) = mask.dimensions();
    let mut channels = [Vec::new(), Vec::new(), Vec::new()];
    for y in 0..h {
        for x in 0..w {
            if mask.get_pixel(x, y)[0] > 0 {
                continue;
            }
            let touches = (x > 0 && mask.get_pixel(x - 1, y)[0] > 0)
                || (x + 1 < w && mask.get_pixel(x + 1, y)[0] > 0)
                || (y > 0 && mask.get_pixel(x, y - 1)[0] > 0)
                || (y + 1 < h && mask.get_pixel(x, y + 1)[0] > 0);
            if touches {
                for (c, channel) in channels.iter_mut().enumerate() {
                    let value = base.get_pixel(x, y)[c];
                    channel.push(if value >= white { 255 } else { value });
                }
            }
        }
    }
    if channels[0].is_empty() {
        return None;
    }
    let mut median = [0; 3];
    let mut deviation = 0.0;
    for c in 0..3 {
        let values = &mut channels[c];
        values.sort_unstable();
        median[c] = values[values.len() / 2];
        let mean = values.iter().map(|v| *v as f64).sum::<f64>() / values.len() as f64;
        deviation += values
            .iter()
            .map(|v| (*v as f64 - mean).powi(2))
            .sum::<f64>()
            / values.len() as f64;
    }
    Some(((deviation / 3.0).sqrt(), median))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_ink_and_preserves_every_pixel_outside_the_mask() {
        let mut base = RgbImage::from_pixel(100, 80, image::Rgb([255; 3]));
        let mut seed = GrayImage::new(100, 80);
        for y in 30..40 {
            for x in 40..50 {
                base.put_pixel(x, y, image::Rgb([0; 3]));
                seed.put_pixel(x, y, image::Luma([255]));
            }
        }
        let original = image::DynamicImage::ImageRgb8(base.clone()).into_rgba8();
        let result = clean_regions(
            &original,
            &base,
            &seed,
            &[[30, 20, 60, 50]],
            &OcrProfile::default(),
            &AtomicBool::new(false),
            None,
        )
        .unwrap();
        assert_eq!(result.cleaned_boxes, 1);
        assert_eq!(result.image.get_pixel(45, 35).0, [255; 4]);
        assert_eq!(result.isolated.get_pixel(45, 35).0, [0, 0, 0, 255]);
        for (x, y, pixel) in original.enumerate_pixels() {
            if result.mask.get_pixel(x, y)[3] == 0 {
                assert_eq!(result.image.get_pixel(x, y), pixel);
                assert_eq!(result.isolated.get_pixel(x, y)[3], 0);
            }
        }
        let cancel = AtomicBool::new(true);
        assert!(
            clean_regions(
                &original,
                &base,
                &seed,
                &[[30, 20, 60, 50]],
                &OcrProfile::default(),
                &cancel,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn leaves_textured_backgrounds_and_empty_masks_untouched() {
        let base = RgbImage::from_fn(80, 80, |x, y| {
            image::Rgb([if (x + y) % 2 == 0 { 0 } else { 255 }; 3])
        });
        let original = image::DynamicImage::ImageRgb8(base.clone()).into_rgba8();
        let seed = GrayImage::from_fn(80, 80, |x, y| {
            image::Luma([if (30..40).contains(&x) && (30..40).contains(&y) {
                255
            } else {
                0
            }])
        });
        let mut profile = OcrProfile::default();
        profile
            .settings
            .insert("Mask Max Standard Deviation".into(), "1".into());
        let result = clean_regions(
            &original,
            &base,
            &seed,
            &[[20, 20, 50, 50]],
            &profile,
            &AtomicBool::new(false),
            None,
        )
        .unwrap();
        assert_eq!(result.cleaned_boxes, 0);
        assert_eq!(result.image, original);
        let empty = GrayImage::new(80, 80);
        assert_eq!(
            clean_regions(
                &original,
                &base,
                &empty,
                &[[20, 20, 50, 50]],
                &profile,
                &AtomicBool::new(false),
                None,
            )
            .unwrap()
            .cleaned_boxes,
            0
        );
    }

    #[test]
    fn restores_screentone_phase_at_original_resolution() {
        let pattern = RgbaImage::from_fn(120, 100, |x, y| {
            let value = if x % 6 < 3 && y % 8 < 3 { 105 } else { 245 };
            image::Rgba([value, value, value, 255])
        });
        let mut original = pattern.clone();
        for y in 44..56 {
            for x in 54..64 {
                original.put_pixel(x, y, image::Rgba([0, 0, 0, 255]));
            }
        }
        let mut profile = OcrProfile::default();
        profile.settings.insert("Restore Screentones".into(), "True".into());
        profile.settings.insert("Mask Max Standard Deviation".into(), "1".into());
        for factor in [1, 2] {
            let mut seed = GrayImage::new(120 / factor, 100 / factor);
            for y in 44 / factor..56 / factor {
                for x in 54 / factor..64 / factor {
                    seed.put_pixel(x, y, image::Luma([255]));
                }
            }
            let rgb = image::DynamicImage::ImageRgba8(original.clone()).into_rgb8();
            let processing = image::imageops::resize(&rgb, seed.width(), seed.height(), image::imageops::FilterType::Triangle);
            let result = clean_regions(
                &original, &processing, &seed, &[[40 / factor, 30 / factor, 80 / factor, 70 / factor]],
                &profile, &AtomicBool::new(false), None,
            ).unwrap();
            assert_eq!(result.cleaned_boxes, 1, "scale {factor}");
            assert_eq!(
                result.image.pixels().zip(pattern.pixels()).filter(|(a, b)| a != b).count(),
                0, "screentone pixels out of phase at scale {factor}",
            );
            for (x, y, pixel) in original.enumerate_pixels() {
                if result.mask.get_pixel(x, y)[3] == 0 {
                    assert_eq!(result.image.get_pixel(x, y), pixel);
                }
            }
        }
    }

    #[test]
    fn skips_irregular_artwork_when_screentone_restoration_is_enabled() {
        let mut state: u32 = 137;
        let original = RgbaImage::from_fn(100, 80, |_, _| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let value = state as u8;
            image::Rgba([value, value, value, 255])
        });
        let rgb = image::DynamicImage::ImageRgba8(original.clone()).into_rgb8();
        let seed = GrayImage::from_fn(100, 80, |x, y| {
            image::Luma([if (44..56).contains(&x) && (34..46).contains(&y) { 255 } else { 0 }])
        });
        let mut profile = OcrProfile::default();
        profile.settings.insert("Restore Screentones".into(), "True".into());
        let result = clean_regions(
            &original, &rgb, &seed, &[[28, 20, 72, 60]], &profile, &AtomicBool::new(false), None,
        ).unwrap();
        assert_eq!(result.skipped_boxes, 1);
        assert_eq!(result.image, original);
    }

    #[test]
    fn invalid_mask_format_is_rejected_before_models_or_pages_are_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("new-output");
        let mut profile = OcrProfile::default();
        profile
            .settings
            .insert("Preferred Mask File Type".into(), ".bmp".into());
        let result = run(
            &[dir.path().join("missing-page.png")],
            &target,
            &dir.path().join("missing-model.onnx"),
            &profile,
            &AtomicBool::new(false),
            |_, _| {},
        );
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .contains("preserve transparency")
        );
        assert!(!target.exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
    #[test]
    fn existing_output_directory_is_never_replaced() {
        let parent = tempfile::tempdir().unwrap();
        let target = parent.path().join("output");
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("keep.txt"), "original").unwrap();
        let staging = tempfile::tempdir_in(parent.path()).unwrap();
        let batch = Batch {
            staging,
            target: target.clone(),
            pages: vec![],
        };
        assert!(batch.commit().is_err());
        assert_eq!(
            std::fs::read_to_string(target.join("keep.txt")).unwrap(),
            "original"
        );
    }

    #[test]
    fn cancelled_or_failed_batches_leave_no_published_directory() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("output");
        let paths = [root.path().join("input.png")];
        let model = root.path().join("missing.onnx");
        for cancelled in [true, false] {
            assert!(
                run(
                    &paths,
                    &target,
                    &model,
                    &OcrProfile::default(),
                    &AtomicBool::new(cancelled),
                    |_, _| {}
                )
                .is_err()
            );
            assert!(!target.exists());
            assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
        }
        let mut profile = OcrProfile::default();
        profile.cleaning_output.cleaned_image = false;
        profile.cleaning_output.mask = false;
        profile.cleaning_output.isolated_text = false;
        let error = run(
            &paths,
            &target,
            &model,
            &profile,
            &AtomicBool::new(false),
            |_, _| {},
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("Select at least one output"));
    }

    #[test]
    fn output_folders_match_the_starting_selection() {
        for bits in 1..8 {
            let root = tempfile::tempdir().unwrap();
            let outputs = crate::profile::CleaningOutput {
                cleaned_image: bits & 1 != 0,
                isolated_text: bits & 2 != 0,
                mask: bits & 4 != 0,
            };
            create_output_folders(root.path(), &outputs).unwrap();
            for (name, selected) in [
                ("clean", outputs.cleaned_image),
                ("isolated", outputs.isolated_text),
                ("mask", outputs.mask),
            ] {
                assert_eq!(root.path().join(name).is_dir(), selected, "{name}, flags {bits}");
            }
        }
    }

    #[test]
    #[ignore = "requires LASDA_SEGMENTER_MODEL and LASDA_UI_SAMPLE"]
    fn comic_text_segmenter_cleans_a_real_page() {
        let input = PathBuf::from(std::env::var_os("LASDA_UI_SAMPLE").unwrap());
        let model = std::env::var("LASDA_SEGMENTER_MODEL").unwrap();
        let output = tempfile::tempdir().unwrap();
        let mut profile = OcrProfile::default();
        profile.settings.insert(crate::detector::DETECTOR_ENGINE.into(), crate::detector::ENGINE_SEGMENTER.into());
        profile.settings.insert(crate::detector::SEGMENTER_PATH.into(), model);
        profile.cleaning_output.cleaned_image = false;
        profile.cleaning_output.mask = true;
        let batch = run(
            &[input],
            &output.path().join("cleaned"),
            &output.path().join("missing-ctd.onnx"),
            &profile,
            &AtomicBool::new(false),
            |_, _| {},
        ).unwrap();
        let page = &batch.pages[0];
        println!("{}", page.report);
        let mask = image::open(&page.mask).unwrap().into_rgba8();
        assert!(mask.pixels().any(|pixel| pixel[3] > 0));
    }

    #[test]
    #[ignore = "requires CTD weights and a real sample"]
    fn real_page_creates_selected_outputs_after_review() {
        let input = PathBuf::from(std::env::var_os("LASDA_UI_SAMPLE").unwrap());
        let models = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let target = PathBuf::from(std::env::var_os("LASDA_CLEAN_OUTPUT").unwrap());
        let original_bytes = std::fs::read(&input).unwrap();
        let mut profile = OcrProfile::default();
        profile
            .settings
            .insert("Preferred File Type".into(), ".png".into());
        profile.cleaning_output.isolated_text = true;
        let batch = run(
            std::slice::from_ref(&input),
            &target,
            &models.join("comictextdetector.pt.onnx"),
            &profile,
            &AtomicBool::new(false),
            |_, _| {},
        )
        .unwrap();
        assert!(!target.exists());
        let page = &batch.pages[0];
        println!("{}", page.report);
        let cleaned = image::open(&page.cleaned).unwrap().into_rgba8();
        let original = image::load_from_memory(&original_bytes)
            .unwrap()
            .into_rgba8();
        let mask = image::open(&page.mask).unwrap().into_rgba8();
        assert_eq!(cleaned.dimensions(), original.dimensions());
        let mut changed = 0;
        for (x, y, pixel) in original.enumerate_pixels() {
            if mask.get_pixel(x, y)[3] == 0 {
                assert_eq!(cleaned.get_pixel(x, y), pixel);
            } else if cleaned.get_pixel(x, y) != pixel {
                changed += 1;
            }
        }
        assert!(changed > 0, "No pixels cleaned");
        let mut app = crate::App {
            cleaning_review: Some(Review::new(batch)),
            ..Default::default()
        };
        let ctx = eframe::egui::Context::default();
        let _ = ctx.run(
            eframe::egui::RawInput {
                screen_rect: Some(eframe::egui::Rect::from_min_size(
                    eframe::egui::Pos2::ZERO,
                    eframe::egui::vec2(1280.0, 800.0),
                )),
                ..Default::default()
            },
            |ctx| app.render_cleaning_review(ctx),
        );
        let batch = app.cleaning_review.take().unwrap().batch;
        batch.commit().unwrap();
        assert!(target.join("clean/pag_002-cleaned.png").exists());
        assert!(target.join("mask/pag_002-mask.png").exists());
        assert!(target.join("isolated/pag_002-text.png").exists());
        assert!(!std::fs::read_dir(&target).unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".preview")
        }));
        assert_eq!(std::fs::read(input).unwrap(), original_bytes);
        println!("Saved test output to {}", target.display());
    }
}
