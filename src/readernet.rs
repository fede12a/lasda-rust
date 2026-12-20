use crate::profile::{OcrProfile, ReadingOrder};
use image::RgbImage;

pub const SETTING: &str = "Bubble Sorter";
pub const LEGACY: &str = "Legacy";
pub const READERNET: &str = "ReaderNet";

pub fn selected(profile: &OcrProfile) -> bool {
    profile.setting(SETTING) == READERNET
        && matches!(profile.order, ReadingOrder::Manga | ReadingOrder::Auto)
}

#[cfg(test)]
#[test]
fn readernet_selection_survives_profile_reload_and_preserves_old_defaults() {
    let location = |label| {
        crate::profile::sections()
            .iter()
            .find(|section| section.fields.iter().any(|field| field.label == label))
            .map(|section| section.name.as_str())
    };
    assert_eq!(location(SETTING), Some("Preprocessor"));
    assert_eq!(location("Ocr Engine"), Some("Text Detector"));
    assert_eq!(location("Secondary OCR"), Some("Text Detector"));

    let mut profile: OcrProfile = serde_json::from_str("{}").unwrap();
    assert!(!selected(&profile));
    profile.settings.insert(SETTING.into(), READERNET.into());
    let saved = serde_json::to_string(&profile).unwrap();
    let mut reloaded: OcrProfile = serde_json::from_str(&saved).unwrap();
    assert!(selected(&reloaded));
    reloaded.order = ReadingOrder::Comic;
    assert!(!selected(&reloaded));
    reloaded.order = ReadingOrder::Manhwa;
    assert!(!selected(&reloaded));
}

type Area = [f32; 4];

pub fn order<T: Clone>(
    detector: &crate::detector::Detector,
    image: &RgbImage,
    boxes: Vec<T>,
    profile: &OcrProfile,
    area: fn(&T) -> Area,
) -> Vec<T> {
    let order = crate::detector::strip_order(profile.order, image.width(), image.height());
    if boxes.len() >= 2
        && selected(profile)
        && order != ReadingOrder::Manhwa
        && let Some(model) = detector.readernet()
    {
        let areas: Vec<_> = boxes.iter().map(area).collect();
        let ranked = model.lock()
            .map_err(|_| anyhow::anyhow!("ReaderNet stopped unexpectedly"))
            .and_then(|mut model| model.order(image, &areas));
        match ranked {
            Ok(Some(indices)) => return indices.into_iter().map(|i| boxes[i].clone()).collect(),
            Ok(None) => crate::log::warn("ReaderNet found no panels; using Legacy order for this page"),
            Err(error) => crate::log::warn(format!("ReaderNet failed, using Legacy for this page: {error:#}")),
        }
    }
    if order == ReadingOrder::Manga {
        crate::review::order_manga_panels_by(image, boxes, area)
    } else {
        boxes
    }
}

#[cfg(windows)]
pub(crate) use windows_backend::Model;

#[cfg(not(windows))]
pub(crate) struct Model;

#[cfg(not(windows))]
impl Model {
    pub fn load() -> anyhow::Result<Self> {
        anyhow::bail!("ReaderNet requires ONNX Runtime on Windows")
    }

    fn order(&mut self, _: &RgbImage, _: &[Area]) -> anyhow::Result<Option<Vec<usize>>> {
        anyhow::bail!("ReaderNet requires ONNX Runtime on Windows")
    }
}

#[cfg(windows)]
mod windows_backend {
    use super::*;
    use anyhow::{Context, Result, ensure};
    use ort::{session::Session, value::TensorRef};
    use std::{
        fs,
        io::{Read, Write},
        path::Path,
        time::Duration,
    };

    const RELEASE: &str = "https://huggingface.co/Remidesbois/Poneglyph-ReaderNet/resolve/0f3cc90737d90d8c3810b7397c923a2fc7be24e9";
    const INPUT_SIZE: u32 = 1504;
    const PANEL_FEATURES: usize = 96;
    const BUBBLE_FEATURES: usize = 102;
    const PAIR_BATCH: usize = 1024;

    pub(crate) struct Model {
        detector: Session,
        sorter: Session,
    }

    impl Model {
        pub fn load() -> Result<Self> {
            let profile = crate::profile::Profiles::path()?;
            let directory = profile.with_file_name("readernet");
            Self::load_at(&directory)
        }

        fn load_at(directory: &Path) -> Result<Self> {
            let client = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(60))
                .build()?;
            let detector = model_bytes(
                directory,
                &client,
                "panel_detector.onnx",
                12457857,
                "67a9b0128a49cf8c1c0a7e1907e0e943fdedcaedf0877894b0fb87d9283c597f",
            )?;
            let sorter = model_bytes(
                directory,
                &client,
                "ordering.onnx",
                280470,
                "e5c92135ccdbcb7cb678ec05388be03348d8b2eff7f7d24b9ef7644e2a23df94",
            )?;
            Ok(Self {
                detector: crate::directml::load_cpu_model(&detector)
                    .context("Could not load ReaderNet panel detector")?,
                sorter: crate::directml::load_cpu_model(&sorter)
                    .context("Could not load ReaderNet sorter")?,
            })
        }

        pub fn order(&mut self, image: &RgbImage, boxes: &[Area]) -> Result<Option<Vec<usize>>> {
            let panels = self.panels(image)?;
            if panels.is_empty() {
                return Ok(None);
            }
            let panel_order = self.rank(panels.len(), Head::Panel, |i, j, features| {
                panel_features(panels[i], panels[j], features);
            })?;
            let mut groups = vec![Vec::new(); panels.len()];
            let ranked_panels: Vec<_> =
                panel_order.into_iter().map(|index| panels[index]).collect();
            let bubbles: Vec<_> = boxes
                .iter()
                .map(|&area| Bounds::normalized(area, image))
                .collect();
            for (index, &bubble) in bubbles.iter().enumerate() {
                groups[assign(bubble, &ranked_panels)].push(index);
            }
            let mut order = Vec::with_capacity(boxes.len());
            for (panel, group) in ranked_panels.into_iter().zip(groups) {
                let ranked = self.rank(group.len(), Head::Bubble, |i, j, features| {
                    bubble_features(bubbles[group[i]], bubbles[group[j]], panel, features);
                })?;
                order.extend(ranked.into_iter().map(|index| group[index]));
            }
            Ok(Some(order))
        }

        fn panels(&mut self, image: &RgbImage) -> Result<Vec<Bounds>> {
            let (width, height) = image.dimensions();
            ensure!(
                width != 0 && height != 0,
                "ReaderNet received an empty image"
            );
            let scale = f64::from(INPUT_SIZE) / f64::from(width.max(height));
            let scaled = |size| (f64::from(size) * scale).round().max(1.0) as u32;
            let resized = image::imageops::resize(
                image,
                scaled(width),
                scaled(height),
                image::imageops::FilterType::Triangle,
            );
            let left = (INPUT_SIZE - resized.width()) / 2;
            let top = (INPUT_SIZE - resized.height()) / 2;
            let size = INPUT_SIZE as usize;
            let plane = size * size;
            let mut pixels = vec![128.0 / 255.0; 3 * plane];
            for (x, y, pixel) in resized.enumerate_pixels() {
                let index = (y + top) as usize * size + (x + left) as usize;
                for channel in 0..3 {
                    pixels[channel * plane + index] = f32::from(pixel[channel]) / 255.0;
                }
            }
            let input = TensorRef::from_array_view(([1, 3, size, size], pixels.as_slice()))?;
            let outputs = self.detector.run(ort::inputs!["images" => input])?;
            let (shape, data) = outputs
                .get("output0")
                .context("ReaderNet panel output missing")?
                .try_extract_tensor::<f32>()?;
            ensure!(
                shape[..] == [1, 300, 38],
                "Unexpected ReaderNet panel output shape: {shape:?}"
            );
            let mut proposals: Vec<_> = data
                .as_chunks::<38>().0.iter()
                .filter(|row| {
                    row[..5].iter().all(|v| v.is_finite())
                        && row[4] >= 0.25
                        && row[2] > row[0]
                        && row[3] > row[1]
                })
                .map(|r| (r[4], Bounds::from_area([r[0], r[1], r[2], r[3]])))
                .collect();
            proposals.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut kept: Vec<Bounds> = Vec::new();
            for (_, proposal) in proposals {
                if kept.iter().all(|other| proposal.iou(*other) <= 0.5) {
                    kept.push(proposal);
                }
            }
            Ok(kept
                .into_iter()
                .filter_map(|b| {
                    let x = |value: f64| {
                        ((value - f64::from(left)) / scale).clamp(0.0, f64::from(width))
                    };
                    let y = |value: f64| {
                        ((value - f64::from(top)) / scale).clamp(0.0, f64::from(height))
                    };
                    let (x1, y1, x2, y2) = (x(b.l), y(b.t), x(b.r), y(b.b));
                    (x2 - x1 > 1.0 && y2 - y1 > 1.0).then_some(Bounds {
                        l: x1 / f64::from(width),
                        t: y1 / f64::from(height),
                        r: x2 / f64::from(width),
                        b: y2 / f64::from(height),
                    })
                })
                .collect())
        }

        fn rank(
            &mut self,
            count: usize,
            head: Head,
            features: impl Fn(usize, usize, &mut Vec<f32>),
        ) -> Result<Vec<usize>> {
            let mut ranking: Vec<_> = (0..count).collect();
            if count < 2 {
                return Ok(ranking);
            }
            let mut scores = vec![0.0_f32; count];
            let mut pairs = Vec::with_capacity(PAIR_BATCH);
            let mut rows = Vec::with_capacity(PAIR_BATCH * head.features());
            for i in 0..count {
                for j in (0..count).filter(|&j| j != i) {
                    features(i, j, &mut rows);
                    pairs.push(i);
                    if pairs.len() == PAIR_BATCH {
                        self.accumulate(head, &pairs, &rows, &mut scores)?;
                        pairs.clear();
                        rows.clear();
                    }
                }
            }
            if !pairs.is_empty() {
                self.accumulate(head, &pairs, &rows, &mut scores)?;
            }
            ranking.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            Ok(ranking)
        }

        fn accumulate(
            &mut self,
            head: Head,
            pairs: &[usize],
            rows: &[f32],
            scores: &mut [f32],
        ) -> Result<()> {
            let empty_panel = [0.0_f32; PANEL_FEATURES];
            let empty_bubble = [0.0_f32; BUBBLE_FEATURES];
            let (panel, bubble, name) = match head {
                Head::Panel => (
                    (pairs.len(), rows),
                    (1, empty_bubble.as_slice()),
                    "panel_logits",
                ),
                Head::Bubble => (
                    (1, empty_panel.as_slice()),
                    (pairs.len(), rows),
                    "bubble_logits",
                ),
            };
            let panel = TensorRef::from_array_view(([panel.0, PANEL_FEATURES], panel.1))?;
            let bubble = TensorRef::from_array_view(([bubble.0, BUBBLE_FEATURES], bubble.1))?;
            let result = self
                .sorter
                .run(ort::inputs!["panel_features" => panel, "bubble_features" => bubble])?;
            let (_, logits) = result
                .get(name)
                .context("ReaderNet ordering output missing")?
                .try_extract_tensor::<f32>()?;
            ensure!(
                logits.len() == pairs.len() && logits.iter().all(|v| v.is_finite()),
                "Invalid ReaderNet ordering output"
            );
            for (&index, &logit) in pairs.iter().zip(logits) {
                let probability = 1.0 / (1.0 + (-f64::from(logit)).exp());
                scores[index] = (f64::from(scores[index]) + probability) as f32;
            }
            Ok(())
        }
    }

    #[derive(Clone, Copy)]
    enum Head {
        Panel,
        Bubble,
    }

    impl Head {
        fn features(self) -> usize {
            match self {
                Self::Panel => PANEL_FEATURES,
                Self::Bubble => BUBBLE_FEATURES,
            }
        }
    }

    fn model_bytes(
        dir: &Path,
        client: &reqwest::blocking::Client,
        name: &str,
        length: usize,
        sha256: &str,
    ) -> Result<Vec<u8>> {
        let path = dir.join(name);
        let valid = |bytes: &[u8]| {
            bytes.len() == length
                && ring::digest::digest(&ring::digest::SHA256, bytes)
                    .as_ref()
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
                    == sha256
        };
        if fs::metadata(&path).is_ok_and(|metadata| metadata.len() == length as u64)
            && let Ok(bytes) = fs::read(&path)
            && valid(&bytes)
        {
            return Ok(bytes);
        }
        crate::log::info(format!("Downloading ReaderNet model: {name}"));
        let response = client
            .get(format!("{RELEASE}/{name}"))
            .send()
            .map_err(|error| error.without_url())
            .with_context(|| format!("Could not download ReaderNet model {name}"))?
            .error_for_status()
            .map_err(|error| error.without_url())
            .with_context(|| format!("Could not download ReaderNet model {name}"))?;
        let mut bytes = Vec::with_capacity(length);
        response.take(length as u64 + 1).read_to_end(&mut bytes)?;
        ensure!(valid(&bytes), "ReaderNet model failed verification: {name}");
        fs::create_dir_all(dir)?;
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        file.write_all(&bytes)?;
        file.persist(&path)?;
        Ok(bytes)
    }

    #[derive(Clone, Copy)]
    struct Bounds {
        l: f64,
        t: f64,
        r: f64,
        b: f64,
    }

    impl Bounds {
        fn from_area(area: Area) -> Self {
            let [l, t, r, b] = area.map(f64::from);
            Self { l, t, r, b }
        }

        fn normalized(area: Area, image: &RgbImage) -> Self {
            let b = Self::from_area(area);
            let (w, h) = (f64::from(image.width()), f64::from(image.height()));
            Self {
                l: b.l / w,
                t: b.t / h,
                r: b.r / w,
                b: b.b / h,
            }
        }

        fn width(self) -> f64 {
            self.r - self.l
        }
        fn height(self) -> f64 {
            self.b - self.t
        }
        fn area(self) -> f64 {
            self.width() * self.height()
        }
        fn center(self) -> [f64; 2] {
            [(self.l + self.r) * 0.5, (self.t + self.b) * 0.5]
        }

        fn overlap(self, other: Self) -> [f64; 2] {
            [
                (self.r.min(other.r) - self.l.max(other.l)).max(0.0),
                (self.b.min(other.b) - self.t.max(other.t)).max(0.0),
            ]
        }

        fn iou(self, other: Self) -> f64 {
            let [x, y] = self.overlap(other);
            x * y / (self.area() + other.area() - x * y + 1e-6)
        }

        fn distance(self, [x, y]: [f64; 2]) -> f64 {
            let dx = (self.l - x).max(x - self.r);
            let dy = (self.t - y).max(y - self.b);
            let outside = dx.max(0.0).hypot(dy.max(0.0));
            if outside <= 1e-9 {
                (-dx.max(dy)).max(0.0)
            } else {
                -outside
            }
        }

        fn panel_descriptor(self) -> [f64; 22] {
            let Self { l, t, r, b } = self;
            let [cx, cy] = self.center();
            let (w, h) = (self.width(), self.height());
            // The pinned detector emits axis-aligned rectangles. The four vertices
            // follow the model's clockwise order, starting at top left.
            [
                l,
                t,
                r,
                t,
                r,
                b,
                l,
                b,
                cx,
                cy,
                l,
                t,
                r,
                b,
                w,
                h,
                w * h,
                w / h.max(1e-6),
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        }

        fn bubble_descriptor(self, panel: Self) -> [f64; 18] {
            let Self { l, t, r, b } = self;
            let [cx, cy] = self.center();
            let (w, h) = (self.width(), self.height());
            let (pw, ph) = (panel.width().max(1e-6), panel.height().max(1e-6));
            [
                l,
                t,
                r,
                b,
                cx,
                cy,
                w,
                h,
                w * h,
                w / h.max(1e-6),
                (l - panel.l) / pw,
                (t - panel.t) / ph,
                (r - panel.l) / pw,
                (b - panel.t) / ph,
                (cx - panel.l) / pw,
                (cy - panel.t) / ph,
                w / pw,
                h / ph,
            ]
        }
    }

    fn assign(bubble: Bounds, panels: &[Bounds]) -> usize {
        let center = bubble.center();
        let mut best = 0;
        let mut distance = f64::NEG_INFINITY;
        for (index, panel) in panels.iter().enumerate() {
            let candidate = panel.distance(center);
            if if candidate >= 0.0 && distance >= 0.0 {
                panel.area() < panels[best].area()
            } else {
                candidate > distance
            } {
                best = index;
                distance = candidate;
            }
        }
        best
    }

    fn descriptors<const N: usize>(a: [f64; N], b: [f64; N], out: &mut Vec<f32>) {
        out.extend(a.into_iter().chain(b).map(|x| x as f32));
        out.extend(a.into_iter().zip(b).map(|(a, b)| (a - b) as f32));
        out.extend(a.into_iter().zip(b).map(|(a, b)| (a - b).abs() as f32));
    }

    fn relative(a: Bounds, b: Bounds, out: &mut Vec<f32>) {
        let [ax, ay] = a.center();
        let [bx, by] = b.center();
        let [x, y] = a.overlap(b);
        let (dx, dy) = (ax - bx, ay - by);
        out.extend(
            [
                dx,
                dy,
                dx.abs(),
                dy.abs(),
                x / a.width().min(b.width()).max(1e-6),
                y / a.height().min(b.height()).max(1e-6),
                f64::from(u8::from(ax > bx)),
                f64::from(u8::from(ay < by)),
            ]
            .map(|x| x as f32),
        );
    }

    fn panel_features(a: Bounds, b: Bounds, out: &mut Vec<f32>) {
        descriptors(a.panel_descriptor(), b.panel_descriptor(), out);
        relative(a, b, out);
    }

    fn bubble_features(a: Bounds, b: Bounds, panel: Bounds, out: &mut Vec<f32>) {
        descriptors(a.bubble_descriptor(panel), b.bubble_descriptor(panel), out);
        out.extend(panel.panel_descriptor().map(|x| x as f32));
        relative(a, b, out);
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn readernet_feature_dimensions_and_direction() {
            let panel = Bounds::from_area([0.0, 0.0, 1.0, 1.0]);
            let right = Bounds::from_area([0.7, 0.1, 0.9, 0.3]);
            let left = Bounds::from_area([0.1, 0.4, 0.3, 0.7]);
            let mut features = Vec::new();
            panel_features(right, left, &mut features);
            assert_eq!(features.len(), PANEL_FEATURES);
            assert_eq!(&features[PANEL_FEATURES - 2..], &[1.0, 1.0]);
            features.clear();
            bubble_features(right, left, panel, &mut features);
            assert_eq!(features.len(), BUBBLE_FEATURES);
            assert_eq!(&features[BUBBLE_FEATURES - 2..], &[1.0, 1.0]);
        }

        #[test]
        fn readernet_prefers_the_smallest_containing_panel_or_nearest_boundary() {
            let full = Bounds::from_area([0.0, 0.0, 1.0, 1.0]);
            let right = Bounds::from_area([0.5, 0.0, 0.9, 0.8]);
            let left = Bounds::from_area([0.1, 0.1, 0.4, 0.7]);
            let bubble = Bounds::from_area([0.6, 0.1, 0.8, 0.3]);
            let outside = Bounds::from_area([0.6, 0.8, 0.8, 0.95]);
            assert_eq!(assign(bubble, &[full, right]), 1);
            assert_eq!(assign(outside, &[left, right]), 1);
            assert_eq!(assign(bubble, &[right, right]), 0);
        }

        #[test]
        fn readernet_matches_reference_manga_pages_when_models_are_available() -> Result<()> {
            let Some(root) =
                std::env::var_os("LASDA_READERNET_REFERENCE").map(std::path::PathBuf::from)
            else {
                return Ok(());
            };
            let mut model = Model::load_at(&root.join("models"))?;
            let reference: serde_json::Value =
                serde_json::from_slice(&fs::read(root.join("results.json"))?)?;
            for page in reference.as_array().context("Missing reference pages")? {
                let id = page["page"].as_str().context("Missing reference page ID")?;
                let image =
                    crate::input_image::open(root.join("input").join(format!("{id}.jpg")))?
                        .into_rgb8();
                let boxes: Vec<Area> = page["bubbles"]
                    .as_array()
                    .context("Missing reference boxes")?
                    .iter()
                    .map(|bubble| {
                        let n = |k: &str| bubble[k].as_f64().expect("coordinate") as f32;
                        [n("x"), n("y"), n("x") + n("w"), n("y") + n("h")]
                    })
                    .collect();
                let result = model.order(&image, &boxes)?.context("No panels")?;
                let expected: Vec<usize> = serde_json::from_value(page["after"].clone())?;
                assert_eq!(
                    result.iter().map(|index| index + 1).collect::<Vec<_>>(),
                    expected,
                    "page {id}"
                );
            }
            Ok(())
        }
    }
}
