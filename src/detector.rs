use crate::profile::ReadingOrder;
use anyhow::ensure;
use std::{fs::File, io::Read, path::{Path, PathBuf}, sync::{Mutex, OnceLock}};
use tract_onnx::prelude::*;
const SIZE: usize = 1024;
/// Pages with a longer side than this also get the tiled pass.
const TILE_FROM: u32 = 1536;
const TILE_OVERLAP: u32 = 256;
const SEAM_TOLERANCE: f32 = 2.0;
pub const DETECTOR_DEVICE: &str = "Detector device";
/// Preprocessor setting that chooses the text detector model family.
pub const DETECTOR_ENGINE: &str = "Text Detector Engine";
pub const SEGMENTER_PATH: &str = "Segmenter Model Path";
pub const ENGINE_HYBRID: &str = "Comic Text Segmenter + YOLO11n";
pub const ENGINE_CTD: &str = "CTD";
pub const ENGINE_SEGMENTER: &str = "Comic Text Segmenter";
/// Default file name, looked up next to the CTD model (the `models` folder).
pub const SEGMENTER_FILE: &str = "comic-text-segmenter.onnx";
const SEGMENTER_BYTES: usize = 109_431_200;
const SEGMENTER_SHA256: [u8; 32] = [
    0xf8, 0xc6, 0xbf, 0x7b, 0xb2, 0x47, 0xca, 0x4c, 0xbb, 0x65, 0x37, 0xdf, 0x33, 0xad, 0xd2, 0xcf,
    0xa8, 0x86, 0x39, 0x5d, 0x02, 0xc6, 0xf1, 0x92, 0x39, 0x18, 0x73, 0x3c, 0x2e, 0xa9, 0x65, 0x73,
];
const SEGMENTER_INTEGRITY_ERROR: &str =
    "Comic Text Segmenter model verification failed. Use the 1024 px ONNX export included with Lasda Cleaner.";

fn verified_segmenter(path: &Path, kind: DetectorKind) -> TractResult<Option<Vec<u8>>> {
    if kind != DetectorKind::ComicTextSeg {
        return Ok(None);
    }
    let mut file = File::open(path).map_err(|error| anyhow::anyhow!(
        "Could not open the Comic Text Segmenter model {}: {error}", crate::log::name(path)
    ))?;
    ensure!(file.metadata()?.len() == SEGMENTER_BYTES as u64, SEGMENTER_INTEGRITY_ERROR);
    let mut model = vec![0; SEGMENTER_BYTES];
    file.read_exact(&mut model)?;
    let mut extra = [0];
    ensure!(
        file.read(&mut extra)? == 0
            && ring::digest::digest(&ring::digest::SHA256, &model).as_ref() == SEGMENTER_SHA256,
        SEGMENTER_INTEGRITY_ERROR
    );
    Ok(Some(model))
}

const _: () = assert!(SIZE == crate::segmenter::SIZE);

/// Which model family produces the text boxes. CTD is the original detector and the default.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DetectorKind {
    Ctd,
    ComicTextSeg,
}

impl DetectorKind {
    pub fn from_profile(profile: &crate::profile::OcrProfile) -> Self {
        if [ENGINE_SEGMENTER, ENGINE_HYBRID].iter().any(|s| profile.setting(DETECTOR_ENGINE).trim().eq_ignore_ascii_case(s)) {
            Self::ComicTextSeg
        } else {
            Self::Ctd
        }
    }

    fn model_name(self) -> &'static str {
        match self {
            Self::Ctd => "Comic Text Detector",
            Self::ComicTextSeg => "Comic Text Segmenter",
        }
    }
}

pub fn uses_segmenter(profile: &crate::profile::OcrProfile) -> bool {
    DetectorKind::from_profile(profile) == DetectorKind::ComicTextSeg
}

/// The model file the profile's detector engine needs. `ctd` is the CTD path the caller already
/// resolved (setting or bundled default); with the segmenter selected, the configured segmenter
/// path wins, otherwise `comic-text-segmenter.onnx` next to the CTD model.
pub fn effective_model(profile: &crate::profile::OcrProfile, ctd: &Path) -> PathBuf {
    if !uses_segmenter(profile) {
        return ctd.to_path_buf();
    }
    let configured = profile.setting(SEGMENTER_PATH).trim();
    if !configured.is_empty() {
        return PathBuf::from(configured);
    }
    ctd.parent().unwrap_or_else(|| Path::new(".")).join(SEGMENTER_FILE)
}

pub(crate) fn strip_order(order: ReadingOrder, width: u32, height: u32) -> ReadingOrder {
    if order == ReadingOrder::Auto && height >= width.saturating_mul(3) {
        ReadingOrder::Manhwa
    } else {
        order
    }
}

fn use_native_tiles(setting: &str, width: u32, height: u32, order: ReadingOrder) -> bool {
    if width.max(height) <= TILE_FROM {
        return false;
    }
    match setting.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" => true,
        "off" | "false" | "0" | "no" => false,
        // Compressing a scroll strip into CTD's square input makes glyphs tiny.
        _ => order == ReadingOrder::Manhwa && height >= width.saturating_mul(3),
    }
}

fn prefer_gpu(device: &str, pages: usize) -> bool {
    match device {
        "CPU" => false,
        "GPU" => true,
        saved if saved.starts_with("GPU:") => true,
        _ => pages > 0,
    }
}
#[derive(Clone, Debug)]
pub struct BoxDetection {
    pub xyxy: [f32; 4],
    pub score: f32,
    pub class: usize,
}
pub struct Detection {
    pub boxes: Vec<BoxDetection>,
    pub preview: image::RgbaImage,
}
type Network = SimplePlan<TypedFact, Box<dyn TypedOp>, TypedModel>;
pub struct Detector {
    path: PathBuf,
    kind: DetectorKind,
    backend: Mutex<DetectorBackend>,
    cpu: OnceLock<Result<Network, String>>,
    balloons: OnceLock<Option<Mutex<crate::segmenter::balloons::Model>>>,
    readernet: OnceLock<Option<Mutex<crate::readernet::Model>>>,
    report_device: Option<Box<dyn Fn(String) + Send + Sync>>,
}
enum DetectorBackend {
    Cpu(Option<&'static str>),
    #[cfg(windows)]
    OrtCpu { session: Box<ort::session::Session>, reason: Option<&'static str> },
    #[cfg(windows)]
    Gpu { session: Box<ort::session::Session>, label: String },
}
impl Detector {
    pub fn load(path: &Path) -> TractResult<Self> {
        Self::load_on(path, None, DetectorKind::Ctd)
    }
    /// `path` is the CTD model; with the segmenter selected in the profile it is only used to
    /// find the `models` folder (see [`effective_model`]).
    pub fn load_for_profile(path: &Path, profile: &crate::profile::OcrProfile, pages: usize) -> TractResult<Self> {
        let device = profile.setting(DETECTOR_DEVICE);
        Self::load_on(
            &effective_model(profile, path),
            prefer_gpu(device, pages).then_some(device),
            DetectorKind::from_profile(profile),
        )
    }
    /// CPU-only variant for the cleaner, which never used the GPU backends.
    pub fn load_cpu_for_profile(path: &Path, profile: &crate::profile::OcrProfile) -> TractResult<Self> {
        if uses_segmenter(profile) {
            Self::load_on(&effective_model(profile, path), None, DetectorKind::ComicTextSeg)
        } else {
            Self::load(path)
        }
    }
    pub(crate) fn readernet(&self) -> Option<&Mutex<crate::readernet::Model>> {
        // Each batch owns its detector. Retry a failed download on the next run, not every page.
        self.readernet.get_or_init(|| match crate::readernet::Model::load() {
            Ok(model) => {
                crate::log::info("ReaderNet bubble sorter loaded on CPU");
                Some(Mutex::new(model))
            }
            Err(error) => {
                crate::log::warn(format!("ReaderNet unavailable, using Legacy for this batch: {error:#}"));
                None
            }
        }).as_ref()
    }

    pub fn device_name(&self) -> String {
        match self.backend.lock().ok().as_deref() {
            Some(DetectorBackend::Cpu(None)) => "CPU".into(),
            Some(DetectorBackend::Cpu(Some(reason))) => format!("CPU ({reason})"),
            #[cfg(windows)]
            Some(DetectorBackend::OrtCpu { reason: None, .. }) => "ONNX Runtime CPU".into(),
            #[cfg(windows)]
            Some(DetectorBackend::OrtCpu { reason: Some(reason), .. }) => format!("ONNX Runtime CPU ({reason})"),
            #[cfg(windows)]
            Some(DetectorBackend::Gpu { label, .. }) if label.starts_with("CUDA ·") => label.clone(),
            #[cfg(windows)]
            Some(DetectorBackend::Gpu { label, .. }) => format!("DirectML GPU ({label})"),
            None => "unavailable".into(),
        }
    }
    pub fn report_devices_with(&mut self, report: impl Fn(String) + Send + Sync + 'static) {
        report(self.device_name());
        self.report_device = Some(Box::new(report));
    }
    pub fn model_name(&self) -> &'static str {
        self.kind.model_name()
    }
    fn load_on(path: &Path, device: Option<&str>, kind: DetectorKind) -> TractResult<Self> {
        let verified = verified_segmenter(path, kind)?;
        #[cfg(windows)]
        let mut fallback = None;
        #[cfg(not(windows))]
        let fallback = None;
        #[cfg(windows)]
        if let Some(device) = device {
            match crate::directml::load_model(path, device, verified.as_deref(), 1) {
                Ok((session, label)) => {
                    crate::log::info(format!("{} is using GPU: {label}", kind.model_name()));
                    return Ok(Self {
                        path: path.into(),
                        kind,
                        backend: Mutex::new(DetectorBackend::Gpu { session: Box::new(session), label }),
                        cpu: OnceLock::new(),
                        balloons: OnceLock::new(), readernet: OnceLock::new(),
                        report_device: None,
                    });
                }
                Err(error) => {
                    fallback = Some(if error.is::<crate::directml::AdapterUnavailable>() {
                        "selected GPU unavailable"
                    } else if crate::cuda::requested() {
                        "GPU runtime could not start"
                    } else {
                        "DirectML could not start"
                    });
                    crate::log::warn(format!("GPU detector unavailable; using CPU detection: {error:#}"));
                }
            }
        }
        #[cfg(not(windows))]
        let _ = device;
        #[cfg(windows)]
        if let Some(verified) = verified.as_deref() {
            let backend = Self::segmenter_cpu_backend(verified, fallback);
            if matches!(backend, DetectorBackend::OrtCpu { .. }) {
                return Ok(Self {
                    path: path.into(),
                    kind,
                    backend: Mutex::new(backend),
                    cpu: OnceLock::new(),
                    balloons: OnceLock::new(), readernet: OnceLock::new(),
                    report_device: None,
                });
            }
            if let DetectorBackend::Cpu(reason) = backend {
                fallback = reason;
            }
        }
        let network = crate::log::result(
            &format!("load {} model (CPU)", kind.model_name()),
            Self::load_cpu(path, verified.as_deref()),
        )?;
        Ok(Self {
            path: path.into(),
            kind,
            backend: Mutex::new(DetectorBackend::Cpu(fallback)),
            cpu: OnceLock::from(Ok(network)),
            balloons: OnceLock::new(), readernet: OnceLock::new(),
            report_device: None,
        })
    }
    #[cfg(windows)]
    fn segmenter_cpu_backend(verified: &[u8], reason: Option<&'static str>) -> DetectorBackend {
        match crate::directml::load_cpu_model(verified) {
            Ok(session) => {
                crate::log::info("Comic Text Segmenter is using ONNX Runtime CPU");
                DetectorBackend::OrtCpu { session: Box::new(session), reason }
            }
            Err(error) => {
                crate::log::warn(format!("ONNX Runtime CPU unavailable; using Tract: {error:#}"));
                DetectorBackend::Cpu(reason.or(Some("ONNX Runtime unavailable")))
            }
        }
    }
    fn load_cpu(path: &Path, verified: Option<&[u8]>) -> TractResult<Network> {
        let framework = tract_onnx::onnx();
        let model = match verified {
            Some(mut bytes) => framework.model_for_read(&mut bytes)?,
            None => framework.model_for_path(path)?,
        };
        model
            .with_input_fact(0, f32::fact([1, 3, SIZE, SIZE]).into())?
            .into_optimized()?
            .into_runnable()
    }
    fn run_model(&self, input: Tensor) -> TractResult<TVec<TValue>> {
        #[cfg(windows)]
        loop {
            let mut backend = self.backend.lock()
                .map_err(|_| anyhow::anyhow!("Detector backend lock is poisoned"))?;
            let (session, on_gpu) = match &mut *backend {
                DetectorBackend::Gpu { session, .. } => (session, true),
                DetectorBackend::OrtCpu { session, .. } => (session, false),
                DetectorBackend::Cpu(_) => break,
            };
            match crate::directml::run(session, &input) {
                Ok(outputs) => return Ok(outputs.into_iter().map(Into::into).collect()),
                Err(error) if on_gpu => {
                    crate::log::warn(format!("GPU detection failed; retrying on CPU: {error:#}"));
                    let reason = Some("GPU detection failed");
                    *backend = match verified_segmenter(&self.path, self.kind)? {
                        Some(verified) => Self::segmenter_cpu_backend(&verified, reason),
                        None => DetectorBackend::Cpu(reason),
                    };
                }
                Err(error) => {
                    crate::log::warn(format!("ONNX Runtime CPU detection failed; retrying with Tract: {error:#}"));
                    *backend = DetectorBackend::Cpu(Some("ONNX Runtime detection failed"));
                }
            }
            drop(backend);
            if let Some(report) = &self.report_device {
                report(self.device_name());
            }
        }
        // CPU initialization runs outside the backend lock and only once per job.
        let network = self.cpu.get_or_init(|| {
            verified_segmenter(&self.path, self.kind)
                .and_then(|verified| Self::load_cpu(&self.path, verified.as_deref()))
                .map_err(|error| format!("{error:#}"))
        })
            .as_ref().map_err(|error| anyhow::anyhow!("{error}"))?;
        network.run(tvec!(input.into()))
    }
    pub fn balloon_layout(&self, image: &image::RgbImage, boxes: &[[f32; 4]], profile: &crate::profile::OcrProfile) -> crate::segmenter::balloons::Layout {
        if self.kind != DetectorKind::ComicTextSeg || boxes.is_empty()
            || !profile.setting(DETECTOR_ENGINE).trim().eq_ignore_ascii_case(ENGINE_HYBRID) {
            return Default::default();
        }
        let model = self.balloons.get_or_init(|| match crate::segmenter::balloons::Model::load(&self.path) {
            Ok(model) => Some(Mutex::new(model)),
            Err(error) => {
                crate::log::warn(format!("YOLO11n unavailable (yolo11n-bubbles.onnx), keeping text boxes: {error}"));
                None
            }
        });
        let Some(model) = model else { return Default::default() };
        model.lock().unwrap_or_else(|e| e.into_inner()).run(image, boxes).unwrap_or_else(|error| {
            crate::log::warn(format!("YOLO11n inference failed, keeping text boxes: {error}"));
            Default::default()
        })
    }

    pub fn detect(
        &self,
        path: &Path,
        profile: &crate::profile::OcrProfile,
    ) -> TractResult<Detection> {
        let original = crate::input_image::open(path)?.into_rgb8();
        let (boxes, _) = self.profile_boxes(&original, profile)?;
        let boxes = crate::readernet::order(self, &original, boxes, profile, |b| b.xyxy);
        let (w, h) = original.dimensions();
        let layout = self.balloon_layout(&original, &boxes.iter().map(|b| b.xyxy).collect::<Vec<_>>(), profile);
        let mut annotated = image::DynamicImage::ImageRgb8(original).into_rgba8();
        layout.outline(&mut annotated);
        for bbox in &boxes {
            let [x1, y1, x2, y2] = bbox.xyxy.map(|x| x as u32);
            for thickness in 0..3 {
                for x in x1..x2.min(w) {
                    for y in [
                        y1.saturating_add(thickness),
                        y2.saturating_sub(thickness + 1),
                    ] {
                        if y < h {
                            annotated.put_pixel(x, y, image::Rgba([255, 50, 40, 255]));
                        }
                    }
                }
                for y in y1..y2.min(h) {
                    for x in [
                        x1.saturating_add(thickness),
                        x2.saturating_sub(thickness + 1),
                    ] {
                        if x < w {
                            annotated.put_pixel(x, y, image::Rgba([255, 50, 40, 255]));
                        }
                    }
                }
            }
        }
        Ok(Detection {
            boxes,
            preview: annotated,
        })
    }

    /// Return boxes in original image coordinates and the inverse resize scales.
    pub fn profile_boxes(
        &self,
        original: &image::RgbImage,
        profile: &crate::profile::OcrProfile,
    ) -> TractResult<(Vec<BoxDetection>, [f32; 2])> {
        let (w, h) = original.dimensions();
        let order = strip_order(profile.order, w, h);
        let tiles = use_native_tiles(profile.setting("Detector Tiles"), w, h, order);
        let manhwa = order == ReadingOrder::Manhwa;
        let manga_layout = order == ReadingOrder::Manga
            || (order == ReadingOrder::Auto && profile.engine == crate::profile::Engine::MangaOcr);
        let ctd_manga_mask = manga_layout && self.kind == DetectorKind::Ctd;
        let (pw, ph) = if tiles && manhwa { (w, h) } else { profile.processing_size(w, h) };
        let detect = |image: &image::RgbImage| -> TractResult<_> {
            let (global, mask) = self.infer(image, ctd_manga_mask)?;
            let boxes = if tiles { self.add_tile_boxes(image, manhwa, global)? } else { global };
            Ok((boxes, mask))
        };
        let (mut boxes, mask) = if (pw, ph) == (w, h) {
            detect(original)?
        } else {
            detect(&image::imageops::resize(
                original,
                pw,
                ph,
                image::imageops::FilterType::Triangle,
            ))?
        };
        let minimum = profile.number("Box Min Size") as f32;
        boxes.retain(|b| (b.xyxy[2] - b.xyxy[0]) * (b.xyxy[3] - b.xyxy[1]) >= minimum);
        let scale = [w as f32 / pw as f32, h as f32 / ph as f32];
        for b in &mut boxes {
            for (i, coordinate) in b.xyxy.iter_mut().enumerate() {
                *coordinate *= scale[i % 2];
            }
        }
        if manga_layout && self.kind == DetectorKind::ComicTextSeg {
            // YOLO already predicts individual text regions. CTD's image-based
            // splitters can mistake Japanese columns inside one region for two.
            crate::review::sort_by_area(&mut boxes, order, |b| b.xyxy);
            return Ok((boxes, scale));
        }
        let mask = mask.map(|mask| {
            if (pw, ph) == (w, h) { mask } else {
                image::imageops::resize(&mask, w, h, image::imageops::FilterType::Triangle)
            }
        });
        Ok((split_in_reading_order(suppress_composite_detections(boxes), original, order, mask.as_ref()), scale))
    }

    #[cfg(test)]
    pub fn boxes(&self, original: &image::RgbImage) -> TractResult<Vec<BoxDetection>> {
        Ok(self.infer(original, false)?.0)
    }

    #[cfg(test)]
    pub fn boxes_tiled(&self, original: &image::RgbImage, check_mask: bool) -> TractResult<Vec<BoxDetection>> {
        self.add_tile_boxes(original, check_mask, self.boxes(original)?)
    }

    /// Whole-page pass plus, for pages whose long side exceeds [`TILE_FROM`], overlapping native-scale
    /// tiles. The 1024 px letterbox shrinks long pages and webtoon strips so much that small balloons
    /// and furigana vanish; tiles see them at full resolution. Tile boxes replace the coarser
    /// whole-page boxes they overlap; boxes cut by an interior tile seam are discarded because the
    /// neighbouring tile (overlap [`TILE_OVERLAP`]) sees them whole.
    fn add_tile_boxes(
        &self,
        original: &image::RgbImage,
        check_mask: bool,
        global: Vec<BoxDetection>,
    ) -> TractResult<Vec<BoxDetection>> {
        let (w, h) = original.dimensions();
        if w.max(h) <= TILE_FROM {
            return Ok(global);
        }
        let mut tiles = Vec::new();
        for (x, tw) in tile_spans(w) {
            for (y, th) in tile_spans(h) {
                let crop = image::imageops::crop_imm(original, x, y, tw, th).to_image();
                let (boxes, mask) = self.infer(&crop, check_mask)?;
                for mut b in boxes {
                    if let Some(mask) = &mask
                        && b.class == 0 && b.xyxy[3] - b.xyxy[1] >= 64.0
                        && !has_text_mask_support(mask, &b.xyxy)
                    {
                        continue;
                    }
                    b.xyxy = [
                        b.xyxy[0] + x as f32,
                        b.xyxy[1] + y as f32,
                        b.xyxy[2] + x as f32,
                        b.xyxy[3] + y as f32,
                    ];
                    if !cut_by_seam(&b.xyxy, (x, y, tw, th), (w, h)) {
                        tiles.push(b);
                    }
                }
            }
        }
        Ok(merge_tiles(global, tiles))
    }

    pub fn segment(
        &self,
        original: &image::RgbImage,
    ) -> TractResult<(Vec<BoxDetection>, image::GrayImage)> {
        let (boxes, mask) = self.infer(original, true)?;
        Ok((
            boxes,
            mask.ok_or_else(|| anyhow::anyhow!("{} segmentation output missing", self.kind.model_name()))?,
        ))
    }

    fn infer(
        &self,
        original: &image::RgbImage,
        include_mask: bool,
    ) -> TractResult<(Vec<BoxDetection>, Option<image::GrayImage>)> {
        if self.kind == DetectorKind::ComicTextSeg {
            return self.infer_seg(original, include_mask);
        }
        let (w, h) = original.dimensions();
        ensure!(w > 0 && h > 0, "Empty image");
        let (rw, rh) = scaled_size(w, h);
        // Original CTD uses RGB channels and black padding at bottom/right only.
        let resized =
            image::imageops::resize(original, rw, rh, image::imageops::FilterType::Triangle);
        let input =
            tract_ndarray::Array4::<f32>::from_shape_fn((1, 3, SIZE, SIZE), |(_, c, y, x)| {
                if x < rw as usize && y < rh as usize {
                    resized.get_pixel(x as u32, y as u32)[c] as f32 / 255.0
                } else {
                    0.0
                }
            });
        let outputs = self.run_model(input.into_tensor())?;
        let mut candidates = Vec::new();
        let mut found = false;
        for out in &outputs {
            let shape = out.shape();
            if shape.len() != 3 || shape[0] != 1 || !(7..=8).contains(&shape[2]) {
                continue;
            }
            found = true;
            let view = out.to_array_view::<f32>()?;
            for row in view.outer_iter().next().unwrap().outer_iter() {
                let values: Vec<f32> = row.iter().copied().collect();
                if values.iter().any(|x| !x.is_finite()) {
                    continue;
                }
                let class = (0..values.len() - 5)
                    .max_by(|a, b| values[5 + *a].total_cmp(&values[5 + *b]))
                    .unwrap();
                let score = values[4] * values[5 + class];
                if score < 0.4 {
                    continue;
                }
                let sx = w as f32 / rw as f32;
                let sy = h as f32 / rh as f32;
                let xyxy = [
                    ((values[0] - values[2] / 2.0) * sx).clamp(0.0, w as f32),
                    ((values[1] - values[3] / 2.0) * sy).clamp(0.0, h as f32),
                    ((values[0] + values[2] / 2.0) * sx).clamp(0.0, w as f32),
                    ((values[1] + values[3] / 2.0) * sy).clamp(0.0, h as f32),
                ];
                if xyxy[2] > xyxy[0] && xyxy[3] > xyxy[1] {
                    candidates.push(BoxDetection { xyxy, score, class });
                }
            }
        }
        ensure!(
            found,
            "Expected CTD box output [1,N,7 or 8] not found; incompatible model"
        );
        let mask_output = include_mask.then(|| outputs.iter().find(|out| out.shape() == [1, 1, SIZE, SIZE])).flatten();
        let mask = if let Some(output) = mask_output {
            let view = output.to_array_view::<f32>()?;
            let cropped = image::GrayImage::from_fn(rw, rh, |x, y| {
                let value = view[[0, 0, y as usize, x as usize]];
                image::Luma([if value.is_finite() {
                    (value.clamp(0.0, 1.0) * 255.0).round() as u8
                } else {
                    0
                }])
            });
            Some(image::imageops::resize(
                &cropped,
                w,
                h,
                image::imageops::FilterType::Triangle,
            ))
        } else {
            None
        };
        Ok((suppress_contained(nms(candidates, 0.35)), mask))
    }

    /// Comic Text Segmenter (YOLOv8m-seg): same backends as CTD, different pre/post-processing.
    /// Returns boxes plus, on request, the soft instance mask merged into one page mask.
    fn infer_seg(
        &self,
        original: &image::RgbImage,
        include_mask: bool,
    ) -> TractResult<(Vec<BoxDetection>, Option<image::GrayImage>)> {
        let (w, h) = original.dimensions();
        ensure!(w > 0 && h > 0, "Empty image");
        let (data, letterbox) = crate::segmenter::letterbox(original);
        let outputs = self.run_model(Tensor::from_shape(&[1, 3, SIZE, SIZE], &data)?)?;
        let (mut detections, mut protos) = (None, None);
        for out in &outputs {
            let shape = out.shape();
            if shape.len() == 3 && shape[0] == 1 {
                detections = Some(out);
            } else if shape.len() == 4 && shape[0] == 1 && shape[1] == 32 {
                protos = Some(out);
            }
        }
        let (Some(detections), Some(protos)) = (detections, protos) else {
            anyhow::bail!(
                "Expected YOLOv8-seg outputs [1,4+classes+32,N] and [1,32,H,W] not found; \
                 the model must be the comic-text-segmenter ONNX exported at imgsz=1024"
            );
        };
        let raw = crate::segmenter::RawOutput {
            detections: detections.as_slice::<f32>()?,
            channels: detections.shape()[1],
            candidates: detections.shape()[2],
            protos: protos.as_slice::<f32>()?,
            proto_h: protos.shape()[2],
            proto_w: protos.shape()[3],
        };
        crate::segmenter::decode(&raw, letterbox, (w, h), include_mask)
    }
}
fn scaled_size(w: u32, h: u32) -> (u32, u32) {
    let scale = (SIZE as f64 / w as f64).min(SIZE as f64 / h as f64);
    (
        (w as f64 * scale).round_ties_even().max(1.0) as u32,
        (h as f64 * scale).round_ties_even().max(1.0) as u32,
    )
}

// On high-resolution manhwa tiles the box head can mistake large patterns
// for a paragraph. Require support from the pixel mask before keeping one.
fn has_text_mask_support(mask: &image::GrayImage, &[x1, y1, x2, y2]: &[f32; 4]) -> bool {
    let left = (x1.floor() as u32).min(mask.width());
    let top = (y1.floor() as u32).min(mask.height());
    let right = (x2.ceil() as u32).min(mask.width());
    let bottom = (y2.ceil() as u32).min(mask.height());
    let pixels = u64::from(right.saturating_sub(left)) * u64::from(bottom.saturating_sub(top));
    if pixels == 0 {
        return false;
    }
    let required = (pixels * 9).div_ceil(100);
    let mut supported = 0;
    for y in top..bottom {
        supported += (left..right).filter(|&x| mask.get_pixel(x, y)[0] >= 192).count() as u64;
        if supported >= required {
            return true;
        }
    }
    false
}
fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let intersect =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersect;
    if union > 0.0 { intersect / union } else { 0.0 }
}
/// Split a tall detection when two dense text bands are separated by a gap as wide as the box.
/// A thin balloon outline entering from the side can cross the gap without joining the text.
fn split_stacked_box(
    image: &image::RgbImage,
    detection: &BoxDetection,
) -> Option<[BoxDetection; 2]> {
    let [left, top, right, bottom] = detection.xyxy;
    let left = (left.floor() as u32).min(image.width());
    let top = (top.floor() as u32).min(image.height());
    let right = (right.ceil() as u32).min(image.width());
    let bottom = (bottom.ceil() as u32).min(image.height());
    let width = right.saturating_sub(left);
    let height = bottom.saturating_sub(top);
    if width < 40 || height / width < 2 {
        return None;
    }

    let inset = width / 4;
    let rows: Vec<_> = (top..bottom)
        .map(|y| {
            let mut center = 0u32;
            let mut total = 0u32;
            for x in left..right {
                let [r, g, b] = image.get_pixel(x, y).0.map(u16::from);
                if r + g + b < 450 {
                    total += 1;
                    if x >= left + inset && x < right - inset {
                        center += 1;
                    }
                }
            }
            (center, total)
        })
        .collect();
    let dense = |rows: &[(u32, u32)]| {
        rows.iter().filter(|(_, total)| *total >= width / 5).count() >= (width / 5) as usize
    };
    let mut offset = 0;
    let mut gap = 0..0;
    for quiet in rows.chunk_by(|a, b| (a.0 <= 1) == (b.0 <= 1)) {
        let start = offset;
        offset += quiet.len();
        if quiet[0].0 > 1 || quiet.len() < width as usize || quiet.len() <= gap.len() {
            continue;
        }
        let ink: u64 = quiet.iter().map(|&(_, total)| u64::from(total)).sum();
        if ink * 25 <= quiet.len() as u64 * u64::from(width)
            && dense(&rows[..start])
            && dense(&rows[offset..])
        {
            gap = start..offset;
        }
    }
    if gap.is_empty() {
        return None;
    }
    // Leave room for glyphs or ruby at the ends without including the middle of the gap.
    let margin = width / 16;
    let mut upper = detection.clone();
    upper.xyxy[3] = (top + gap.start as u32 + margin) as f32;
    let mut lower = detection.clone();
    lower.xyxy[1] = (top + gap.end as u32 - margin) as f32;
    Some([upper, lower])
}

fn dark_pixel(image: &image::RgbImage, x: u32, y: u32) -> bool {
    let [r, g, b] = image.get_pixel(x, y).0.map(u16::from);
    r + g + b < 450
}

fn split_in_reading_order(
    mut boxes: Vec<BoxDetection>,
    image: &image::RgbImage,
    order: crate::profile::ReadingOrder,
    manga_mask: Option<&image::GrayImage>,
) -> Vec<BoxDetection> {
    crate::review::sort_by_area(&mut boxes, order, |b| b.xyxy);
    let mut result = Vec::with_capacity(boxes.len());
    for detection in boxes {
        split_balloon(image, detection, order, manga_mask, 2, &mut result);
    }
    if manga_mask.is_none() {
        return result;
    }
    // A split can recover a region that CTD also detected independently.
    // Keep the stronger box without disturbing the reading order.
    let keep: Vec<_> = result.iter().enumerate().map(|(i, b)| {
        !result.iter().enumerate().any(|(j, other)| {
            (other.score > b.score || (other.score == b.score && j < i))
                && iou(&other.xyxy, &b.xyxy) >= 0.75
        })
    }).collect();
    result.into_iter().zip(keep).filter_map(|(b, keep)| keep.then_some(b)).collect()
}

fn split_balloon(
    image: &image::RgbImage,
    detection: BoxDetection,
    order: crate::profile::ReadingOrder,
    manga_mask: Option<&image::GrayImage>,
    remaining_splits: u8,
    result: &mut Vec<BoxDetection>,
) {
    use crate::profile::ReadingOrder;
    if remaining_splits > 0 {
        let parts = if let Some(mask) = manga_mask.filter(|_| detection.class == 1) {
            crate::ctd_layout::split(mask, &detection)
        } else {
            split_stacked_box(image, &detection).or_else(|| {
                if matches!(order, ReadingOrder::Manga | ReadingOrder::Auto)
                    && let Some(split) = split_offset_vertical_text(image, &detection)
                {
                    return Some(split);
                }
                let mut split = split_side_by_side(image, &detection, order == ReadingOrder::Manhwa)?;
                match order {
                    ReadingOrder::Auto | ReadingOrder::Manga => split.reverse(),
                    ReadingOrder::Manhwa => crate::review::sort_by_area(&mut split, order, |b| b.xyxy),
                    ReadingOrder::Comic => {}
                }
                Some(split)
            })
        };
        if let Some(parts) = parts {
            for part in parts {
                split_balloon(image, part, order, manga_mask, remaining_splits - 1, result);
            }
            return;
        }
    }
    result.push(detection);
}


// Two staggered groups of vertical text can share a detector box. Require a
// quiet separator and a substantial offset at both ends of the groups.
pub(crate) fn split_offset_vertical_text(image: &image::RgbImage, detection: &BoxDetection) -> Option<[BoxDetection; 2]> {
    let [l, t, r, b] = detection.xyxy.map(|v| v as u32);
    let (r, b) = (r.min(image.width()), b.min(image.height()));
    let (w, h) = (r.saturating_sub(l), b.saturating_sub(t));
    if w < 72 || h < 72 { return None; }
    let quiet_band = |left: u32, right: u32| {
        let max_ink = ((right - left) / 18).max(2) as usize;
        let rows: Vec<_> = (t..b).map(|y| {
            (left..right).filter(|&x| dark_pixel(image, x, y)).take(max_ink + 1).count() <= max_ink
        }).collect();
        let mut offset = t;
        rows.chunk_by(|a, b| a == b).filter_map(|band| {
            let start = offset;
            offset += band.len() as u32;
            (band[0] && start > t + h / 5 && offset < b - h / 5
                && offset - start >= h / 12).then_some(start..offset)
        }).max_by_key(|band| band.end - band.start)
    };
    let mut best = None;
    for cut in l + w / 3..r - w / 3 {
        let margin = (w / 44).max(2);
        let quiet = (cut - margin..=cut + margin).all(|x| {
            (t..b).filter(|&y| dark_pixel(image, x, y)).take(1 + h as usize / 35).count()
                <= h as usize / 35
        });
        if !quiet { continue; }
        let Some(left_gap) = quiet_band(l, cut - margin) else { continue; };
        let Some(right_gap) = quiet_band(cut + margin, r) else { continue; };
        if left_gap.end + h / 25 > right_gap.start { continue; }
        let mut leading = detection.clone();
        // The upper group can extend left of the gutter above the lower text.
        leading.xyxy[0] = (cut - w / 6) as f32;
        leading.xyxy[3] = right_gap.start as f32 + 2.0;
        let mut trailing = detection.clone();
        trailing.xyxy[1] = left_gap.end.saturating_sub(2) as f32;
        trailing.xyxy[2] = cut as f32;
        best = Some([leading, trailing]);
    }
    best
}

/// A connected balloon can have two columns of dialogue separated by a wide gutter.
fn split_side_by_side(image: &image::RgbImage, detection: &BoxDetection, manhwa: bool) -> Option<[BoxDetection; 2]> {
    let [x1, y1, x2, y2] = detection.xyxy;
    let left = (x1.floor() as u32).min(image.width());
    let top = (y1.floor() as u32).min(image.height());
    let right = (x2.ceil() as u32).min(image.width());
    let bottom = (y2.ceil() as u32).min(image.height());
    let width = right.saturating_sub(left);
    let height = bottom.saturating_sub(top);
    if height < 64 || width < height - height / 5 {
        return None;
    }
    let inset = height / 5;
    let columns: Vec<_> = (left..right).map(|x| {
        let center = (top + inset..bottom - inset).filter(|&y| dark_pixel(image, x, y)).count();
        let total = (top..bottom).filter(|&y| dark_pixel(image, x, y)).count();
        (center, total)
    }).collect();
    let mut offset = 0;
    let mut gap = 0..0;
    let mut staggered = None;
    for quiet in columns.chunk_by(|a, b| (a.0 <= 2) == (b.0 <= 2)) {
        let start = offset;
        offset += quiet.len();
        if quiet[0].0 > 2 || quiet.len() < (height / 9) as usize {
            continue;
        }
        let dense = |band: &[(usize, usize)]| {
            band.iter().filter(|(center, _)| *center >= height as usize / 12).count()
                >= height as usize / 12
        };
        let ink: usize = quiet.iter().map(|&(_, total)| total).sum();
        if ink > quiet.len() * height as usize / 22
            || !dense(&columns[..start]) || !dense(&columns[offset..]) {
            continue;
        }
        let right_band = columns.len() - offset;
        let margin = height / 40;
        let minimum = if manhwa && width / height >= 2 {
            // A wide horizontal line can contain several ordinary word spaces.
            height / 2
        } else if u64::from(width) * 4 >= u64::from(height) * 5 {
            inset
        } else {
            height / 4
        };
        if width >= height && quiet.len() >= minimum as usize
            && start >= (height / 3) as usize && right_band >= (height / 3) as usize
            && quiet.len() > gap.len()
        {
            gap = start..offset;
        } else if detection.class == 1 && start >= (height / 2) as usize
            && ((height / 6) as usize..=(height / 3) as usize).contains(&right_band)
            && let Some((left_top, right_bottom)) = staggered_bounds(
                image, [left, top, left + start as u32 + margin, bottom],
                [left + offset as u32 - margin, top, right, bottom],
            )
        {
            let mut first = detection.clone();
            first.xyxy[1] = left_top as f32;
            first.xyxy[2] = (left + start as u32 + margin) as f32;
            let mut second = detection.clone();
            second.xyxy[0] = (left + offset as u32 - margin) as f32;
            second.xyxy[3] = right_bottom as f32;
            staggered = Some([first, second]);
        }
    }
    if gap.is_empty() {
        return staggered.or_else(|| {
            if manhwa || width < height || height < 96 {
                None
            } else {
                split_distinct_line_groups(image, detection, [left, top, right, bottom], &columns)
            }
        });
    }
    let margin = height / 40;
    let left_end = left + gap.start as u32 + margin;
    let right_start = left + gap.end as u32 - margin;
    let mut first = detection.clone();
    first.xyxy[2] = left_end as f32;
    let mut second = detection.clone();
    second.xyxy[0] = right_start as f32;
    trim_outline(image, &mut first, left, top, left_end, bottom);
    trim_outline(image, &mut second, right_start, top, right, bottom);
    Some([first, second])
}

/// A narrow gutter is enough when both sides have independent horizontal
/// baselines and clearly different lettering sizes.
fn split_distinct_line_groups(
    image: &image::RgbImage,
    detection: &BoxDetection,
    [left, top, right, bottom]: [u32; 4],
    columns: &[(usize, usize)],
) -> Option<[BoxDetection; 2]> {
    let height = (bottom - top) as usize;
    let min_side = height / 3;
    let mut offset = 0;
    let mut best = 0..0;
    for run in columns.chunk_by(|a, b| (a.0 <= 2) == (b.0 <= 2)) {
        let start = offset;
        offset += run.len();
        if run[0].0 > 2 || run.len() < (height / 32).max(4) || run.len() <= best.len()
            || start < min_side || columns.len() - offset < min_side
            || run.iter().map(|(_, total)| total).sum::<usize>() > run.len() * height / 22
        {
            continue;
        }
        let left_end = left + start as u32;
        let right_start = left + offset as u32;
        let (left_count, left_size) = horizontal_band_sizes(image, [left, top, left_end, bottom]);
        let (right_count, right_size) = horizontal_band_sizes(image, [right_start, top, right, bottom]);
        if left_count.min(right_count) >= 3 && left_count.abs_diff(right_count) >= 2
            && left_size.max(right_size) * 2 >= left_size.min(right_size) * 3
        {
            best = start..offset;
        }
    }
    if best.is_empty() {
        return None;
    }
    let boundary = left + best.end as u32;
    let mut first = detection.clone();
    first.xyxy[2] = (boundary + (height as u32 / 40).min(best.len() as u32)).min(right) as f32;
    let mut second = detection.clone();
    second.xyxy[0] = boundary as f32;
    Some([first, second])
}

fn horizontal_band_sizes(image: &image::RgbImage, [left, top, right, bottom]: [u32; 4]) -> (usize, usize) {
    let inset = (right - left) / 20;
    let ink_floor = ((right - left) / 17).max(3) as usize;
    let rows: Vec<_> = (top..bottom).map(|y| {
        (left + inset..right - inset).filter(|&x| dark_pixel(image, x, y)).take(ink_floor).count() >= ink_floor
    }).collect();
    let mut sizes: Vec<_> = rows.chunk_by(|a, b| a == b)
        .filter(|run| run[0] && run.len() >= 4).map(|run| run.len()).collect();
    sizes.sort_unstable();
    (sizes.len(), sizes.get(sizes.len() / 2).copied().unwrap_or(0))
}

/// The right lobe ends well above the left one. A quiet row band on each side
/// lets us remove the outline above the left text and the artwork below the right text.
fn staggered_bounds(
    image: &image::RgbImage,
    [left, top, left_end, bottom]: [u32; 4],
    [right_start, _, right, _]: [u32; 4],
) -> Option<(u32, u32)> {
    let height = bottom - top;
    let find_gap = |x1: u32, x2: u32, min_start: u32, max_start: u32, max_end: u32| {
        let limit = ((x2 - x1) / 30) as usize;
        let quiet: Vec<_> = (top..bottom).map(|y| {
            (x1..x2).filter(|&x| dark_pixel(image, x, y)).take(limit + 1).count() <= limit
        }).collect();
        let mut offset = 0;
        let mut gaps = quiet.chunk_by(|a, b| a == b).filter_map(|run| {
            let start = offset;
            offset += run.len() as u32;
            (run[0] && start >= min_start && start <= max_start && offset <= max_end
                && offset - start >= height / 12).then_some(start..offset)
        });
        gaps.next()
    };
    let leading = find_gap(left, left_end, height / 10, height / 5, height * 2 / 5)?;
    let trailing = find_gap(right_start, right, height / 3, height * 2 / 3, height * 4 / 5)?;
    let margin = height / 40;
    Some((top + leading.end - margin, top + trailing.start + margin))
}

fn trim_outline(image: &image::RgbImage, detection: &mut BoxDetection,
                left: u32, top: u32, right: u32, bottom: u32) {
    let width = right - left;
    let height = bottom - top;
    let rows: Vec<_> = (top..bottom)
        .map(|y| (left..right).filter(|&x| dark_pixel(image, x, y)).count())
        .collect();
    let sparse = |n: usize| n <= (width / 25).max(2) as usize;
    let mut offset = 0;
    for run in rows.chunk_by(|a, b| sparse(*a) == sparse(*b)) {
        let start = offset as u32;
        offset += run.len();
        let end = offset as u32;
        if !sparse(run[0]) || run.len() < 6 {
            continue;
        }
        let padding = 5u32.min((end - start) / 2);
        if end <= height / 5 && outline_only(image, left, top, right, top + start) {
            detection.xyxy[1] = (top + end - padding) as f32;
        }
        if start >= height * 4 / 5 && outline_only(image, left, top + end, right, bottom) {
            detection.xyxy[3] = (top + start + padding) as f32;
            break;
        }
    }
}

/// Trim only detached edge bands dominated by an outline spanning most of the crop.
fn outline_only(image: &image::RgbImage, left: u32, top: u32, right: u32, bottom: u32) -> bool {
    let width = (right - left) as usize;
    let height = (bottom - top) as usize;
    let mut ink: Vec<_> = (top..bottom)
        .flat_map(|y| (left..right).map(move |x| dark_pixel(image, x, y)))
        .collect();
    let mut outline = false;
    let mut left_arc = false;
    let mut right_arc = false;
    let mut other = 0;
    for start in 0..ink.len() {
        if !std::mem::replace(&mut ink[start], false) {
            continue;
        }
        let mut pending = vec![start];
        let (mut min, mut max, mut count) = (width, 0, 0);
        let mut touches_edge = false;
        while let Some(pixel) = pending.pop() {
            let (x, y) = (pixel % width, pixel / width);
            touches_edge |= y == 0 || y + 1 == height;
            min = min.min(x);
            max = max.max(x);
            count += 1;
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let next = ny * width + nx;
                    if std::mem::replace(&mut ink[next], false) {
                        pending.push(next);
                    }
                }
            }
        }
        let span = max - min + 1;
        if span * 3 >= width * 2 {
            outline = true;
        } else if touches_edge && span * 6 >= width && max < width / 3 {
            left_arc = true;
        } else if touches_edge && span * 6 >= width && min >= width * 2 / 3 {
            right_arc = true;
        } else {
            other += count;
        }
    }
    (outline || (left_arc && right_arc)) && other <= width
}

fn nms(mut candidates: Vec<BoxDetection>, threshold: f32) -> Vec<BoxDetection> {
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<BoxDetection> = Vec::new();
    for candidate in candidates {
        if kept
            .iter()
            .all(|b| b.class != candidate.class || iou(&b.xyxy, &candidate.xyxy) <= threshold)
        {
            kept.push(candidate);
            if kept.len() == 300 {
                break;
            }
        }
    }
    kept
}
/// Tile origins and sizes along one axis: tiles of [`SIZE`] px overlapping by [`TILE_OVERLAP`], the last
/// one aligned to the image end. Axes not longer than a tile give one span.
fn tile_spans(length: u32) -> Vec<(u32, u32)> {
    let tile = SIZE as u32;
    if length <= tile {
        return vec![(0, length)];
    }
    let stride = tile - TILE_OVERLAP;
    let mut spans = Vec::new();
    let mut start = 0;
    while start + tile < length {
        spans.push((start, tile));
        start += stride;
    }
    spans.push((length - tile, tile));
    spans
}
/// True when the box touches a tile edge that is not the image border (it may be a fragment).
fn cut_by_seam(b: &[f32; 4], tile: (u32, u32, u32, u32), image: (u32, u32)) -> bool {
    let (x, y, tw, th) = (tile.0 as f32, tile.1 as f32, tile.2 as f32, tile.3 as f32);
    let (w, h) = (image.0 as f32, image.1 as f32);
    (x > 0.0 && b[0] <= x + SEAM_TOLERANCE)
        || (y > 0.0 && b[1] <= y + SEAM_TOLERANCE)
        || (x + tw < w && b[2] >= x + tw - SEAM_TOLERANCE)
        || (y + th < h && b[3] >= y + th - SEAM_TOLERANCE)
}
fn area(b: &[f32; 4]) -> f32 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}
fn intersection(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0)
}
/// Drop a box that lies (>= 85%) inside a larger one of similar confidence, whatever the class:
/// CTD can report one region as both its "eng" and "ja" class, which would otherwise be read twice.
fn suppress_contained(mut boxes: Vec<BoxDetection>) -> Vec<BoxDetection> {
    // Near-identical boxes can survive class-aware NMS. Keep the stronger
    // detection before applying the size-based containment rule.
    boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut distinct: Vec<BoxDetection> = Vec::new();
    for detection in boxes {
        if distinct.iter().all(|other| iou(&other.xyxy, &detection.xyxy) < 0.85) {
            distinct.push(detection);
        }
    }
    let mut boxes = distinct;
    boxes.sort_by(|a, b| area(&b.xyxy).total_cmp(&area(&a.xyxy)));
    let mut kept: Vec<BoxDetection> = Vec::new();
    for b in boxes {
        let own = area(&b.xyxy);
        let duplicate = kept.iter().any(|k| {
            own > 0.0 && own >= area(&k.xyxy) * 0.5 && intersection(&k.xyxy, &b.xyxy) / own >= 0.85 && k.score >= b.score - 0.2
        });
        if !duplicate {
            kept.push(b);
        }
    }
    kept
}

/// A coarse detection can repeat two separately detected text regions.
fn suppress_composite_detections(boxes: Vec<BoxDetection>) -> Vec<BoxDetection> {
    let duplicates: Vec<_> = boxes.iter().map(|parent| {
        let [left, top, right, bottom] = parent.xyxy;
        let parent_area = area(&parent.xyxy);
        let children: Vec<_> = boxes.iter().filter(|child| {
            let child_area = area(&child.xyxy);
            child_area >= parent_area * 0.10
                && child_area <= parent_area * 0.70
                && child.score >= parent.score - 0.15
                && intersection(&parent.xyxy, &child.xyxy) >= child_area * 0.9
        }).collect();
        children.iter().enumerate().any(|(i, first)| {
            children[i + 1..].iter().any(|second| {
                let a = first.xyxy;
                let b = second.xyxy;
                let union_width = a[2].max(b[2]).min(right) - a[0].min(b[0]).max(left);
                let union_height = a[3].max(b[3]).min(bottom) - a[1].min(b[1]).max(top);
                union_width >= (right - left) * 0.9
                    && union_height >= (bottom - top) * 0.9
                    && intersection(&a, &b) <= area(&a).min(area(&b)) * 0.15
            })
        })
    }).collect();
    boxes.into_iter().zip(duplicates)
        .filter_map(|(detection, duplicate)| (!duplicate).then_some(detection))
        .collect()
}
/// Tile boxes win over whole-page boxes covering the same text; whole-page boxes with no tile
/// counterpart (e.g. taller than the tile overlap) are kept.
fn merge_tiles(global: Vec<BoxDetection>, tiles: Vec<BoxDetection>) -> Vec<BoxDetection> {
    let tiles = suppress_contained(nms(tiles, 0.35));
    let mut out: Vec<BoxDetection> = global
        .into_iter()
        .filter(|g| {
            !tiles.iter().any(|t| iou(&g.xyxy, &t.xyxy) > 0.3)
                && tiles.iter().filter(|t| intersection(&g.xyxy, &t.xyxy) >= 0.85 * area(&t.xyxy)).map(|t| intersection(&g.xyxy, &t.xyxy)).sum::<f32>() < 0.35 * area(&g.xyxy)
        })
        .collect();
    out.extend(tiles);
    suppress_contained(out)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unverified_segmenter_before_parsing() {
        let model = tempfile::NamedTempFile::new().unwrap();
        let error = verified_segmenter(model.path(), DetectorKind::ComicTextSeg).unwrap_err();
        assert_eq!(error.to_string(), SEGMENTER_INTEGRITY_ERROR);
    }

    #[test]
    fn ctd_stays_the_default_and_the_segmenter_resolves_its_own_model() {
        let mut profile = crate::profile::OcrProfile::default();
        let ctd = Path::new("models").join("comictextdetector.pt.onnx");
        assert_eq!(profile.setting(DETECTOR_ENGINE), ENGINE_CTD);
        assert_eq!(DetectorKind::from_profile(&profile), DetectorKind::Ctd);
        assert_eq!(effective_model(&profile, &ctd), ctd);

        profile.settings.insert(DETECTOR_ENGINE.into(), ENGINE_SEGMENTER.into());
        assert_eq!(DetectorKind::from_profile(&profile), DetectorKind::ComicTextSeg);
        let default = Path::new("models").join(SEGMENTER_FILE);
        assert_eq!(effective_model(&profile, &ctd), default);
        // Callers may pass the already-resolved path again.
        assert_eq!(effective_model(&profile, &default), default);

        profile.settings.insert(SEGMENTER_PATH.into(), " D:/models/seg.onnx ".into());
        assert_eq!(effective_model(&profile, &ctd), PathBuf::from("D:/models/seg.onnx"));

        profile.settings.insert(DETECTOR_ENGINE.into(), ENGINE_HYBRID.into());
        assert_eq!(DetectorKind::from_profile(&profile), DetectorKind::ComicTextSeg);
        assert_eq!(effective_model(&profile, &ctd), PathBuf::from("D:/models/seg.onnx"));

        // An unknown or empty engine value falls back to CTD.
        profile.settings.insert(DETECTOR_ENGINE.into(), "".into());
        assert_eq!(DetectorKind::from_profile(&profile), DetectorKind::Ctd);
    }

    #[test]
    fn narrow_gutter_splits_different_stacks_of_lettering_but_not_a_single_stack() {
        let area = BoxDetection { xyxy: [0., 0., 260., 164.], score: 0.9, class: 1 };
        let page = |different| image::RgbImage::from_fn(260, 164, |x, y| {
            let small = y >= 6 && (y - 6) % 22 < 10;
            let large = y >= 10 && (y - 10) % 32 < 21;
            let ink = (8..90).contains(&x) && small
                || (95..252).contains(&x) && if different { large } else { small };
            image::Rgb([if ink { 0 } else { 255 }; 3])
        });
        let [left, right] = split_side_by_side(&page(true), &area, false).unwrap();
        assert!((94.0..=100.0).contains(&left.xyxy[2]));
        assert!((90.0..=95.0).contains(&right.xyxy[0]));
        assert!(split_side_by_side(&page(false), &area, false).is_none());
        assert!(split_side_by_side(&page(true), &area, true).is_none());
    }

    #[test]
    fn nearly_identical_cross_class_boxes_keep_the_stronger_detection() {
        let boxes = vec![
            BoxDetection { xyxy: [10., 10., 210., 110.], score: 0.54, class: 1 },
            BoxDetection { xyxy: [11., 11., 208., 109.], score: 0.80, class: 0 },
        ];
        let result = suppress_contained(boxes);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].score, 0.80);
    }

    #[test]
    fn tile_mode_detects_long_strips_and_preserves_explicit_choices() {
        let auto = |w, h| use_native_tiles("Auto", w, h, strip_order(ReadingOrder::Auto, w, h));
        assert!(auto(720, 4800));
        assert!(auto(1080, 3600));
        assert!(!auto(1400, 2100));
        assert!(!auto(400, 1200));
        assert_eq!(strip_order(ReadingOrder::Manga, 720, 4800), ReadingOrder::Manga);
        assert!(!use_native_tiles("Auto", 720, 4800, ReadingOrder::Manga));
        assert!(!use_native_tiles("false", 720, 4800, ReadingOrder::Manhwa));
        assert!(use_native_tiles("true", 1400, 2100, ReadingOrder::Manga));
        assert!(!use_native_tiles("On", 1200, 1500, ReadingOrder::Manga));
    }

    #[test]
    fn spaces_between_words_do_not_split_a_wide_manhwa_line_in_either_class() {
        let page = image::RgbImage::from_fn(240, 72, |x, y| {
            let word = (16..69).contains(&x) || (93..148).contains(&x) || (172..221).contains(&x);
            let ink = word && (23..49).contains(&y) && x % 9 < 7;
            image::Rgb([if ink { 0 } else { 255 }; 3])
        });
        let separate = image::RgbImage::from_fn(240, 72, |x, y| {
            let ink = ((16..76).contains(&x) || (154..222).contains(&x)) && (23..49).contains(&y);
            image::Rgb([if ink { 0 } else { 255 }; 3])
        });
        for class in [0, 1] {
            let line = BoxDetection { xyxy: [0., 0., 240., 72.], score: 0.9, class };
            assert!(split_side_by_side(&page, &line, true).is_none());
            assert!(split_side_by_side(&page, &line, false).is_some());
            assert!(split_side_by_side(&separate, &line, true).is_some());
        }
    }

    #[test]
    fn large_weak_mask_is_not_evidence_of_text_on_a_manhwa_tile() {
        let area = [4., 5., 124., 85.];
        let mask = |value| image::GrayImage::from_fn(130, 90, |x, y| {
            let ink = (20..110).contains(&x) && y % 18 < 7;
            image::Luma([if ink { value } else { 0 }])
        });
        assert!(!has_text_mask_support(&mask(100), &area));
        assert!(has_text_mask_support(&mask(240), &area));
    }

    #[test]
    fn detector_device_respects_explicit_choices_and_batch_size() {
        assert!(!prefer_gpu("Auto", 0));
        assert!(prefer_gpu("Auto", 1));
        assert!(prefer_gpu("Auto", 8));
        assert!(!prefer_gpu("CPU", 40));
        assert!(prefer_gpu("GPU", 1));
        assert!(prefer_gpu("GPU:8086:1234:00000000:00:0", 1));
    }
    #[test]
    fn detector_reports_cpu_fallback_reason() {
        let mut detector = Detector {
            path: PathBuf::new(),
            kind: DetectorKind::Ctd,
            backend: Mutex::new(DetectorBackend::Cpu(Some("selected GPU unavailable"))),
            cpu: OnceLock::new(),
            balloons: OnceLock::new(), readernet: OnceLock::new(),
            report_device: None,
        };
        let (sender, receiver) = std::sync::mpsc::channel();
        detector.report_devices_with(move |device| sender.send(device).unwrap());
        assert_eq!(receiver.try_recv().unwrap(), "CPU (selected GPU unavailable)");
    }
    #[test]
    fn readernet_unavailable_keeps_legacy_panel_order_and_all_boxes() {
        let detector = Detector {
            path: PathBuf::new(),
            kind: DetectorKind::Ctd,
            backend: Mutex::new(DetectorBackend::Cpu(None)),
            cpu: OnceLock::new(),
            balloons: OnceLock::new(), readernet: OnceLock::from(None),
            report_device: None,
        };
        let mut profile = crate::profile::OcrProfile { order: ReadingOrder::Manga, ..Default::default() };
        profile.settings.insert(crate::readernet::SETTING.into(), crate::readernet::READERNET.into());
        let mut page = image::RgbImage::from_pixel(200, 200, image::Rgb([255; 3]));
        for y in 0..200 {
            for x in [94, 105] { page.put_pixel(x, y, image::Rgb([0; 3])); }
        }
        let left = [30., 20., 80., 60.];
        let right = [115., 100., 150., 140.];
        for _ in 0..2 {
            let result = crate::readernet::order(&detector, &page, vec![left, right], &profile, |b| *b);
            assert_eq!(result, [right, left]);
        }
    }

    #[test]
    fn letterbox_dimensions() {
        assert_eq!(scaled_size(500, 1000), (512, 1024));
        assert_eq!(scaled_size(1000, 500), (1024, 512));
    }
    #[test]
    fn nms_preserves_classes() {
        let a = BoxDetection {
            xyxy: [0., 0., 10., 10.],
            score: 0.9,
            class: 0,
        };
        let mut b = a.clone();
        b.score = 0.8;
        let mut c = b.clone();
        c.class = 1;
        let out = nms(vec![b, c, a], 0.35);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].score, 0.9);
    }
    #[test]
    fn no_overlap() {
        assert_eq!(iou(&[0., 0., 5., 5.], &[10., 10., 15., 15.]), 0.0);
    }
    fn det(x: [f32; 4], score: f32, class: usize) -> BoxDetection {
        BoxDetection { xyxy: x, score, class }
    }
    #[test]
    fn stacked_text_splits_into_two_boxes_despite_a_thin_outline() {
        let mut page = image::RgbImage::from_fn(120, 420, |x, y| {
            let text = (30..85).contains(&x) && !(135..275).contains(&y);
            let outline = y == 200 && x < 28;
            image::Rgb([if text || outline { 0 } else { 255 }; 3])
        });
        let original = det([0., 0., 120., 420.], 0.9, 1);
        let [upper, lower] = split_stacked_box(&page, &original).unwrap();
        assert_eq!(upper.xyxy, [0., 0., 120., 142.]);
        assert_eq!(lower.xyxy, [0., 268., 120., 420.]);
        assert_eq!((upper.score, lower.class), (original.score, original.class));

        // A continuous off-center band is still content, even with a clear center.
        for y in 135..275 {
            for x in 5..18 {
                page.put_pixel(x, y, image::Rgb([0; 3]));
            }
        }
        assert!(split_stacked_box(&page, &original).is_none());
    }

    #[test]
    fn ordinarily_spaced_vertical_text_stays_in_one_box() {
        let page = image::RgbImage::from_fn(60, 420, |x, y| {
            image::Rgb([if (15..46).contains(&x) && y % 60 < 32 { 0 } else { 255 }; 3])
        });
        assert!(split_stacked_box(&page, &det([0., 0., 60., 420.], 0.9, 1)).is_none());
    }

    #[test]
    fn side_by_side_dialogue_splits_even_when_the_outline_bridges_it() {
        let page = image::RgbImage::from_fn(300, 180, |x, y| {
            let dialogue = (20..112).contains(&x) || (182..280).contains(&x);
            let mark = dialogue && (24..148).contains(&y) && y % 20 < 10;
            let outline = !(2..=175).contains(&y);
            image::Rgb([if mark || outline { 0 } else { 255 }; 3])
        });
        let [left, right] = split_side_by_side(&page, &det([0., 0., 300., 180.], 0.9, 1), false).unwrap();
        assert_eq!(left.xyxy, [0., 19., 116., 153.]);
        assert_eq!(right.xyxy, [178., 19., 300., 153.]);

        let mut linked = page;
        for x in 112..182 {
            for y in 70..76 {
                linked.put_pixel(x, y, image::Rgb([0; 3]));
            }
        }
        assert!(split_side_by_side(&linked, &det([0., 0., 300., 180.], 0.9, 1), false).is_none());
    }

    #[test]
    fn compact_connected_balloons_split_vertically_or_horizontally() {
        use crate::profile::ReadingOrder::Comic;
        let stacked = image::RgbImage::from_fn(60, 150, |x, y| {
            let text = (15..46).contains(&x) && !(45..105).contains(&y);
            image::Rgb([if text { 0 } else { 255 }; 3])
        });
        let adjacent = image::RgbImage::from_fn(175, 96, |x, y| {
            let text = ((12..60).contains(&x) || (105..161).contains(&x))
                && (17..80).contains(&y) && y % 14 < 8;
            image::Rgb([if text { 0 } else { 255 }; 3])
        });
        for (image, axis) in [(&stacked, 1), (&adjacent, 0)] {
            let bounds = [0.0, 0.0, image.width() as f32, image.height() as f32];
            let parts = split_in_reading_order(vec![det(bounds, 0.9, 1)], image, Comic, None);
            assert_eq!(parts.len(), 2);
            assert!(parts[0].xyxy[axis + 2] < parts[1].xyxy[axis]);
        }
    }

    #[test]
    fn triple_balloon_splits_all_lobes_in_reading_order() {
        use crate::profile::ReadingOrder::{Comic, Manga};
        let image = image::RgbImage::from_fn(420, 128, |x, y| {
            let text = ((20..100).contains(&x) || (170..245).contains(&x) || (315..396).contains(&x))
                && (24..110).contains(&y) && y % 14 < 8;
            image::Rgb([if text { 0 } else { 255 }; 3])
        });
        let original = det([0., 0., 420., 128.], 0.9, 1);
        let comic = split_in_reading_order(vec![original.clone()], &image, Comic, None);
        let manga = split_in_reading_order(vec![original], &image, Manga, None);
        assert_eq!(comic.len(), 3);
        assert!(comic.windows(2).all(|pair| pair[0].xyxy[2] < pair[1].xyxy[0]));
        assert_eq!(
            comic.iter().map(|part| part.xyxy).collect::<Vec<_>>(),
            manga.iter().rev().map(|part| part.xyxy).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn staggered_balloon_halves_stay_together_in_manga_reading_order() {
        let mut page = image::RgbImage::from_fn(240, 145, |x, y| {
            let left_outline = x < 80 && y < 20;
            let left_text = (8..80).contains(&x) && (49..140).contains(&y) && y % 16 < 11;
            let right_text = (106..131).contains(&x) && y < 66 && y % 12 < 9;
            let right_outline = (115..119).contains(&x) && y >= 96;
            image::Rgb([if left_outline || left_text || right_text || right_outline { 0 } else { 255 }; 3])
        });
        let parent = det([0., 0., 134., 144.], 0.9, 1);
        let next = det([180., 100., 210., 140.], 0.9, 1);
        let out = split_in_reading_order(
            vec![parent.clone(), next.clone()], &page, crate::profile::ReadingOrder::Manga, None,
        );
        assert_eq!(out.len(), 3);
        assert!(out[0].xyxy[0] > 95.0 && out[0].xyxy[3] < 75.0);
        assert!(out[1].xyxy[1] > 40.0 && out[1].xyxy[2] < 95.0);
        assert_eq!(out[2].xyxy, next.xyxy);

        for y in 20..49 {
            for x in 8..80 {
                page.put_pixel(x, y, image::Rgb([0; 3]));
            }
        }
        assert!(split_side_by_side(&page, &parent, false).is_none());
    }

    #[test]
    fn contained_duplicates_across_classes_are_dropped() {
        let out = suppress_contained(vec![
            det([0., 0., 100., 100.], 0.9, 0),
            det([5., 5., 95., 95.], 0.8, 1),
            det([200., 0., 250., 50.], 0.5, 1),
        ]);
        assert_eq!(out.len(), 2);
        // a confident small box inside a weak large one survives
        let out = suppress_contained(vec![det([0., 0., 100., 100.], 0.4, 0), det([10., 10., 40., 40.], 0.9, 1)]);
        assert_eq!(out.len(), 2);
    }
    #[test]
    fn a_coarse_box_is_removed_only_when_two_distinct_detections_span_it() {
        let parent = det([0., 0., 200., 250.], 0.83, 1);
        let first = det([136., 0., 200., 94.], 0.81, 1);
        let second = det([2., 88., 99., 250.], 0.80, 1);
        let out = suppress_composite_detections(vec![first.clone(), parent.clone(), second.clone()]);
        assert_eq!(out.iter().map(|b| b.xyxy).collect::<Vec<_>>(), [first.xyxy, second.xyxy]);

        let incomplete = det([2., 88., 99., 175.], 0.80, 1);
        let out = suppress_composite_detections(vec![parent, first, incomplete]);
        assert_eq!(out.len(), 3);
    }
    #[test]
    fn tile_spans_cover_the_axis_with_overlap() {
        assert_eq!(tile_spans(900), vec![(0, 900)]);
        assert_eq!(tile_spans(1024), vec![(0, 1024)]);
        assert_eq!(tile_spans(2000), vec![(0, 1024), (768, 1024), (976, 1024)]);
        for length in [1025, 1537, 3000, 10_000] {
            let spans = tile_spans(length);
            assert_eq!(spans[0].0, 0);
            let last = spans.last().unwrap();
            assert_eq!(last.0 + last.1, length);
            for pair in spans.windows(2) {
                assert!(pair[0].0 + pair[0].1 >= pair[1].0 + TILE_OVERLAP.min(pair[1].1), "{length}");
            }
        }
    }
    #[test]
    fn seam_cut_boxes_are_detected_but_image_borders_are_not() {
        let tile = (0, 768, 1024, 1024); // image 1024 x 2000: top seam at y=768 is interior
        assert!(cut_by_seam(&[10., 768., 60., 800.], tile, (1024, 2000)));
        assert!(cut_by_seam(&[10., 800., 60., 1792.], tile, (1024, 2000)));
        assert!(!cut_by_seam(&[10., 800., 60., 1700.], tile, (1024, 2000)));
        assert!(!cut_by_seam(&[0., 900., 50., 950.], tile, (1024, 2000)));
        assert!(cut_by_seam(&[0., 900., 50., 1791.], (0, 768, 1024, 1024), (1024, 4000)));
    }
    #[test]
    fn tile_boxes_replace_overlapping_global_ones_and_keep_unmatched_global() {
        let global = vec![
            det([100., 100., 200., 300.], 0.7, 0), // coarse version of the tile box
            det([500., 100., 600., 1300.], 0.8, 0), // taller than the overlap, no tile box
            det([300., 1000., 700., 1100.], 0.6, 0), // merged two bubbles
        ];
        let tiles = vec![
            det([105., 110., 195., 290.], 0.9, 0),
            det([310., 1005., 390., 1095.], 0.9, 0),
            det([610., 1005., 690., 1095.], 0.9, 0),
        ];
        let out = merge_tiles(global, tiles);
        assert_eq!(out.len(), 4);
        assert!(out.iter().any(|b| b.xyxy[1] == 100. && b.xyxy[3] == 1300.));
        assert!(!out.iter().any(|b| b.xyxy == [300., 1000., 700., 1100.]));
    }
    #[test]
    #[ignore = "diagnosis: set LASDA_CTD (onnx), LASDA_PAGE (image) and optionally LASDA_OUT (png)"]
    fn diagnose_page() {
        let detector = Detector::load(Path::new(&std::env::var("LASDA_CTD").unwrap())).unwrap();
        let page = image::open(std::env::var("LASDA_PAGE").unwrap()).unwrap().to_rgb8();
        let global = detector.boxes(&page).unwrap();
        let tiled = detector.boxes_tiled(&page, false).unwrap();
        for (name, boxes) in [("global", &global), ("tiled", &tiled)] {
            println!("{name}: {} boxes", boxes.len());
            for b in boxes {
                println!("  {:?} score={:.2} class={}", b.xyxy.map(|v| v.round() as i32), b.score, b.class);
            }
        }
        if let Ok(out) = std::env::var("LASDA_OUT") {
            let mut img = image::DynamicImage::ImageRgb8(page).into_rgba8();
            for (boxes, color) in [(&global, [0, 90, 255, 255]), (&tiled, [255, 40, 30, 255])] {
                for b in boxes.iter() {
                    let [x1, y1, x2, y2] = b.xyxy.map(|v| v as u32);
                    for x in x1..x2.min(img.width()) { img.put_pixel(x, y1.min(img.height() - 1), image::Rgba(color)); img.put_pixel(x, y2.min(img.height() - 1), image::Rgba(color)); }
                    for y in y1..y2.min(img.height()) { img.put_pixel(x1.min(img.width() - 1), y, image::Rgba(color)); img.put_pixel(x2.min(img.width() - 1), y, image::Rgba(color)); }
                }
            }
            img.save(out).unwrap();
        }
    }
}
