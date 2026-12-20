use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    sync::OnceLock,
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
pub enum Engine {
    #[default]
    #[serde(alias = "Mistral")]
    MangaOcr,
    PaddleOcr,
    Hayai,
    OneOcr,
    Gemini,
    Zai,
}

impl Engine {
    pub const OPTIONS: [Self; 6] = [
        Self::MangaOcr,
        Self::PaddleOcr,
        Self::Hayai,
        Self::OneOcr,
        Self::Gemini,
        Self::Zai,
    ];
    pub fn provider(self) -> Option<crate::ocr::Provider> {
        match self {
            Self::MangaOcr | Self::PaddleOcr | Self::Hayai | Self::OneOcr => None,
            Self::Gemini => Some(crate::ocr::Provider::Gemini),
            Self::Zai => Some(crate::ocr::Provider::Zai),
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::MangaOcr => "MangaOCR (local)",
            Self::PaddleOcr => "PaddleOCR / ocr-rs (local)",
            Self::Hayai => "Hayai OCR v2.5 Nova (local)",
            Self::OneOcr => "OneOCR (Windows, local)",
            Self::Gemini => "Gemini",
            Self::Zai => crate::ocr::Provider::Zai.label(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
pub enum ReadingOrder {
    #[default]
    Auto,
    Manga,
    Manhwa,
    Comic,
}

impl ReadingOrder {
    pub const OPTIONS: [Self; 4] = [Self::Auto, Self::Manga, Self::Manhwa, Self::Comic];
    pub fn instruction(self) -> &'static str {
        match self {
            Self::Auto => "Use the natural reading order of the page.",
            Self::Manga => {
                "Read panels and text blocks from top to bottom, right to left within each row, as in Japanese manga."
            }
            Self::Manhwa => {
                "Read text blocks in the vertical scroll sequence, from top to bottom, breaking ties from left to right, as in manhwa."
            }
            Self::Comic => {
                "Read panels and text blocks from top to bottom, left to right within each row, as in Western comics."
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct OcrProfile {
    pub engine: Engine,
    pub order: ReadingOrder,
    pub gemini_model: String,
    pub secondary_ocr: Option<Engine>,
    pub zai_model: String,
    pub paddle_folder: String,
    pub hayai_folder: String,
    pub notes: String,
    pub settings: BTreeMap<String, String>,
    pub cleaning_output: CleaningOutput,
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct CleaningOutput {
    pub cleaned_image: bool,
    pub mask: bool,
    pub isolated_text: bool,
}

impl Default for CleaningOutput {
    fn default() -> Self {
        Self {
            cleaned_image: true,
            mask: true,
            isolated_text: false,
        }
    }
}

#[derive(Deserialize)]
pub struct Section {
    pub name: String,
    pub fields: Vec<Field>,
}

#[derive(Deserialize)]
pub struct Field {
    pub label: String,
    pub value: String,
    pub help: String,
}

pub const MANGAOCR_WORKERS: &str = "MangaOCR workers";
pub const FURIGANA_FORMAT: &str = "Furigana Format";
pub const READ_FURIGANA: &str = "Read Furigana";
pub const REMOTE_OCR_ATTEMPTS: &str = "Remote OCR Attempts";
pub const MAX_REMOTE_OCR_ATTEMPTS: u32 = 5;

pub fn cpu_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from))
}

fn worker_limit(threads: usize) -> usize {
    (threads * 7 / 10).max(1)
}

pub fn manga_worker_limit() -> usize {
    worker_limit(cpu_threads())
}

fn worker_count(setting: &str, threads: usize) -> usize {
    // Auto stays within the range benchmarked for MangaOCR.
    let auto = threads.div_ceil(4).clamp(1, 4);
    setting.parse::<usize>().unwrap_or(auto).clamp(1, worker_limit(threads))
}

impl Field {
    pub fn applies(&self) -> bool {
        matches!(
            self.label.as_str(),
            "Ocr Engine"
                | "Secondary OCR"
                | REMOTE_OCR_ATTEMPTS
                | "Reading Order"
                | crate::readernet::SETTING
                | "Ocr Enabled"
                | READ_FURIGANA | FURIGANA_FORMAT
                | "Model Path"
                | "Input Height Lower Target"
                | "Input Height Upper Target"
                | "Detector Tiles"
                | crate::detector::DETECTOR_DEVICE
                | crate::detector::DETECTOR_ENGINE
                | crate::detector::SEGMENTER_PATH
                | MANGAOCR_WORKERS
                | "Box Min Size"
                | "Box Padding Initial"
                | "Box Right Padding Initial"
                | "Preferred File Type"
                | "Preferred Mask File Type"
                | "Box Padding Extended"
                | "Box Right Padding Extended"
                | "Box Reference Padding"
                | "Mask Growth Step Pixels"
                | "Mask Growth Steps"
                | "Min Mask Thickness"
                | "Off White Max Threshold"
                | "Mask Max Standard Deviation"
                | "Mask Improvement Threshold"
                | "Mask Selection Fast"
                | "Restore Screentones"
                | "Denoising Enabled"
                | "Noise Min Standard Deviation"
                | "Noise Outline Size"
                | "Noise Fade Radius"
                | "Colored Images"
                | "Filter Strength"
                | "Color Filter Strength"
                | crate::cloudflare_inpaint::ENABLED
                | crate::cloudflare_inpaint::ACCOUNT
                | crate::cloudflare_inpaint::TOKEN
                | "Inpainting Min Std Dev"
                | "Inpainting Max Mask Radius"
                | "Min Inpainting Radius"
                | "Inpainting Radius Multiplier"
                | "Max Inpainting Radius"
                | "Inpainting Isolation Radius"
        )
    }

    pub fn integer_range(&self) -> std::ops::RangeInclusive<i64> {
        match self.label.as_str() {
            REMOTE_OCR_ATTEMPTS => 1..=i64::from(MAX_REMOTE_OCR_ATTEMPTS),
            "Off White Max Threshold" => 0..=255,
            "Concurrent Models" => 1..=64,
            "Mask Growth Step Pixels"
            | "Mask Growth Steps"
            | "Min Mask Thickness"
            | "Template Window Size"
            | "Search Window Size" => 1..=10000,
            "Box Min Size" | "Suspicious Box Min Size" | "Ocr Max Size" => 0..=100_000_000,
            "Input Height Lower Target" | "Input Height Upper Target" => 0..=100_000,
            _ => 0..=10_000,
        }
    }
}

pub fn sections() -> &'static [Section] {
    static SECTIONS: OnceLock<Vec<Section>> = OnceLock::new();
    SECTIONS.get_or_init(|| {
        serde_json::from_str(include_str!("../assets/profile.json"))
            .expect("invalid built-in profile settings")
    })
}

impl OcrProfile {
    pub fn manga_workers(&self) -> usize {
        worker_count(self.setting(MANGAOCR_WORKERS), cpu_threads())
    }

    pub fn manga_workers_requested(&self) -> Option<usize> {
        self.setting(MANGAOCR_WORKERS).parse().ok()
    }

    #[cfg(test)]
    pub fn manga_workers_auto(&self) -> bool {
        self.manga_workers_requested().is_none()
    }

    pub fn setting(&self, label: &str) -> &str {
        self.settings
            .get(label)
            .map(String::as_str)
            .unwrap_or_else(|| {
                sections()
                    .iter()
                    .flat_map(|section| &section.fields)
                    .find(|field| field.label == label)
                    .map_or("", |field| &field.value)
            })
    }

    pub fn number(&self, label: &str) -> u32 {
        self.setting(label).parse().unwrap_or_else(|_| {
            sections()
                .iter()
                .flat_map(|section| &section.fields)
                .find(|field| field.label == label)
                .and_then(|field| field.value.parse().ok())
                .unwrap_or(0)
        })
    }

    pub fn ocr_enabled(&self) -> bool {
        !self.setting("Ocr Enabled").eq_ignore_ascii_case("false")
    }

    pub fn remote_ocr_attempts(&self) -> u32 {
        self.number(REMOTE_OCR_ATTEMPTS).clamp(1, MAX_REMOTE_OCR_ATTEMPTS)
    }

    pub fn read_furigana(&self) -> bool {
        self.setting(READ_FURIGANA).eq_ignore_ascii_case("true")
    }

    pub fn processing_size(&self, width: u32, height: u32) -> (u32, u32) {
        let lower = self.number("Input Height Lower Target");
        let upper = self.number("Input Height Upper Target");
        if lower == 0 || upper == 0 || height <= upper {
            return (width, height);
        }
        let divisor = height.div_ceil(upper);
        let target = if lower >= upper {
            upper
        } else if height / divisor >= lower {
            (height as f64 / divisor as f64).round_ties_even() as u32
        } else {
            let aligned = upper / 4 * 4;
            if aligned >= lower { aligned } else { upper }
        };
        let scale = target as f64 / height as f64;
        (
            (width as f64 * scale).round_ties_even().max(1.0) as u32,
            target,
        )
    }
    pub fn model(&self, provider: crate::ocr::Provider) -> &str {
        match provider {
            crate::ocr::Provider::Gemini => &self.gemini_model,
            crate::ocr::Provider::Zai => &self.zai_model,
        }
    }

    pub fn model_mut(&mut self, provider: crate::ocr::Provider) -> &mut String {
        match provider {
            crate::ocr::Provider::Gemini => &mut self.gemini_model,
            crate::ocr::Provider::Zai => &mut self.zai_model,
        }
    }
}

impl OcrProfile {
    pub fn secondary_engine(&self) -> Option<Engine> {
        self.engine.provider()?;
        self.secondary_ocr.filter(|engine| *engine != self.engine)
    }
}

impl Default for OcrProfile {
    fn default() -> Self {
        Self {
            engine: Engine::default(),
            order: ReadingOrder::default(),
            gemini_model: "gemini-flash-latest".into(),
            secondary_ocr: None,
            zai_model: crate::ocr::ZAI_DEFAULT_MODEL.into(),
            paddle_folder: String::new(),
            hayai_folder: String::new(),
            notes: String::new(),
            settings: BTreeMap::new(),
            cleaning_output: CleaningOutput::default(),
        }
    }
}

#[derive(Clone, Deserialize, Serialize)]
pub struct Profiles {
    pub selected: String,
    pub items: BTreeMap<String, OcrProfile>,
}

impl Default for Profiles {
    fn default() -> Self {
        Self {
            selected: "Default".into(),
            items: BTreeMap::from([("Default".into(), OcrProfile::default())]),
        }
    }
}

impl Profiles {
    pub fn path() -> Result<PathBuf> {
        Ok(
            PathBuf::from(std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA is unavailable")?)
                .join("LasdaCleanerRust")
                .join("ocr-profiles.json"),
        )
    }

    pub fn load(path: &Path) -> Result<Self> {
        match fs::read(path) {
            Ok(bytes) => {
                let mut profiles: Self = serde_json::from_slice(&bytes)?;
                profiles.items.entry("Default".into()).or_default();
                if !profiles.items.contains_key(&profiles.selected) {
                    profiles.selected = "Default".into();
                }
                Ok(profiles)
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(error.into()),
        }
    }

    pub fn insert_new(&mut self, name: &str, profile: OcrProfile) -> Result<()> {
        let name = name.trim();
        ensure!(
            !name.is_empty() && name.chars().count() <= 60 && !name.chars().any(char::is_control),
            "Enter a profile name of 1–60 characters."
        );
        ensure!(
            !self.items.keys().any(|key| key.eq_ignore_ascii_case(name)),
            "A profile with that name already exists."
        );
        self.items.insert(name.into(), profile);
        self.selected = name.into();
        Ok(())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let dir = path.parent().context("Invalid profile path")?;
        fs::create_dir_all(dir)?;
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        serde_json::to_writer_pretty(file.as_file_mut(), self)?;
        file.as_file().sync_all()?;
        file.persist(path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secondary_engine_round_trips_and_old_mistral_profiles_load() {
        let mut profile: OcrProfile = serde_json::from_str(
            r#"{"engine":"Mistral","mistral_model":"old","order":"Manga"}"#,
        ).unwrap();
        assert_eq!(profile.engine, Engine::MangaOcr);
        assert_eq!(profile.order, ReadingOrder::Manga);
        assert!(profile.secondary_engine().is_none());
        profile.engine = Engine::Gemini;
        profile.secondary_ocr = Some(Engine::Hayai);
        let serialized = serde_json::to_string(&profile).unwrap();
        assert!(!serialized.contains("mistral_model"));
        assert_eq!(serde_json::from_str::<OcrProfile>(&serialized).unwrap().secondary_engine(), Some(Engine::Hayai));
        profile.secondary_ocr = Some(Engine::Gemini);
        assert!(profile.secondary_engine().is_none());
    }

    #[test]
    fn old_profiles_keep_defaults_and_new_fields_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profiles.json");
        fs::write(
            &path,
            r#"{"selected":"Scan","items":{"Scan":{"engine":"MangaOcr","order":"Manga"}}}"#,
        )
        .unwrap();
        let mut profiles = Profiles::load(&path).unwrap();
        let scan = profiles.items.get_mut("Scan").unwrap();
        assert_eq!(scan.number("Mask Growth Steps"), 11);
        assert!(scan.manga_workers_auto());
        assert!(scan.read_furigana());
        assert_eq!(scan.remote_ocr_attempts(), 3);
        assert_eq!(scan.manga_workers(), worker_count("Auto", cpu_threads()));
        assert_eq!(scan.processing_size(1370, 2000), (1370, 2000));
        scan.notes = "Profile notes".into();
        scan.settings
            .insert("Mask Growth Steps".into(), "15".into());
        scan.settings
            .insert("Input Height Upper Target".into(), "1200".into());
        scan.settings.insert("Ocr Enabled".into(), "false".into());
        scan.settings.insert(READ_FURIGANA.into(), "false".into());
        scan.settings.insert(MANGAOCR_WORKERS.into(), "1".into());
        scan.settings.insert(REMOTE_OCR_ATTEMPTS.into(), "4".into());
        profiles.save(&path).unwrap();
        let restored = Profiles::load(&path).unwrap();
        let scan = &restored.items["Scan"];
        assert_eq!(scan.order, ReadingOrder::Manga);
        assert_eq!(scan.notes, "Profile notes");
        assert_eq!(scan.number("Mask Growth Steps"), 15);
        assert_eq!(scan.manga_workers(), 1);
        assert!(!scan.manga_workers_auto());
        assert_eq!(scan.processing_size(1370, 2000), (685, 1000));
        assert!(!scan.ocr_enabled());
        assert!(!scan.read_furigana());
        assert_eq!(scan.remote_ocr_attempts(), 4);
        assert_eq!(restored.items["Default"].number("Mask Growth Steps"), 11);
    }

    #[test]
    fn remote_ocr_attempts_stay_in_range() {
        let mut profile = OcrProfile::default();
        for (saved, expected) in [("0", 1), ("1", 1), ("5", 5), ("6", 5), ("invalid", 3)] {
            profile.settings.insert(REMOTE_OCR_ATTEMPTS.into(), saved.into());
            assert_eq!(profile.remote_ocr_attempts(), expected);
        }
    }

    #[test]
    fn profiles_keep_distinct_engine_order_and_model_after_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profiles.json");
        let mut profiles = Profiles::load(&path).unwrap();
        let gemini = OcrProfile {
            engine: Engine::Gemini,
            order: ReadingOrder::Manhwa,
            gemini_model: "my-gemini-model".into(),
            ..OcrProfile::default()
        };
        let zai = OcrProfile {
            engine: Engine::Zai,
            order: ReadingOrder::Manga,
            ..OcrProfile::default()
        };
        profiles.insert_new("Manhwa", gemini.clone()).unwrap();
        profiles.save(&path).unwrap();
        profiles.insert_new("Manga", zai.clone()).unwrap();
        assert!(profiles.insert_new(" manhwa ", gemini.clone()).is_err());
        profiles.save(&path).unwrap();
        let restored = Profiles::load(&path).unwrap();
        assert_eq!(restored.selected, "Manga");
        assert_eq!(restored.items["Manga"], zai);
        assert_eq!(restored.items["Manhwa"], gemini);
        assert_eq!(restored.items["Default"], OcrProfile::default());
    }

    #[test]
    fn manga_auto_workers_follow_cpu_capacity_and_manual_values() {
        for (threads, expected) in [(1, 1), (4, 1), (8, 2), (16, 4), (32, 4)] {
            assert_eq!(worker_count("Auto", threads), expected);
        }
        assert_eq!(worker_count("7", 16), 7);
        assert_eq!(worker_count("4", 5), 3);
        assert_eq!(worker_count("4", 6), 4);
        assert_eq!(worker_count("99", 16), 11);
        assert_eq!(worker_count("invalid", 8), 2);
    }
}
