#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod batch;
mod cleaner;
mod credentials;
mod ctd_layout;
mod detector;
mod segmenter;
#[cfg(windows)]
mod cuda;
#[cfg(windows)]
mod cuda_setup;
#[cfg(windows)]
mod gpu_support;
#[cfg(windows)]
mod directml;
mod manga;
mod cloudflare_inpaint;
mod furigana;
mod hayai;
mod log;
mod runtime;
mod ocr;
mod oneocr;
mod paddle;
mod input_image;
mod locale;
use crate::locale::tr;
mod preview;
mod profile;
mod reader;
mod readernet;
mod review;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
enum Event {
    DetectorDevice(String),
    Detected(usize, Result<detector::Detection, String>),
    Progress(usize, usize),
    Done(Result<review::Pages, String>, Option<String>, Instant, Option<&'static str>),
    Cleaned(Result<cleaner::Batch, String>),
    PageResult(PathBuf, Result<Vec<review::Block>, String>, Engine),
}
mod original_ui;
use credentials::ProtectedKey;
use eframe::egui;
use ocr::Provider;
use profile::{Engine, OcrProfile, Profiles};
use std::{path::PathBuf, sync::mpsc, thread};
use std::time::{Duration, Instant};
use zeroize::{Zeroize, Zeroizing};

struct Page {
    path: PathBuf,
    width: u32,
    height: u32,
    bytes: u64,
    thumbnail: Option<egui::TextureHandle>,
    color_mode: &'static str,
    thumbnail_failed: bool,
    thumbnail_load: Option<mpsc::Receiver<Option<(egui::ColorImage, &'static str)>>>,
}
impl Page {
    fn load_thumbnail(&mut self, ctx: &egui::Context) {
        if self.thumbnail.is_some() || self.thumbnail_failed {
            return;
        }
        if let Some(receiver) = &self.thumbnail_load {
            match receiver.try_recv() {
                Ok(Some((pixels, mode))) => {
                    self.color_mode = mode;
                    self.thumbnail = Some(ctx.load_texture("file thumbnail", pixels, egui::TextureOptions::LINEAR));
                }
                Err(mpsc::TryRecvError::Empty) => return,
                _ => self.thumbnail_failed = true,
            }
            self.thumbnail_load = None;
            return;
        }
        type Task = (PathBuf, egui::Context, mpsc::Sender<Option<(egui::ColorImage, &'static str)>>);
        static WORKER: std::sync::OnceLock<mpsc::SyncSender<Task>> = std::sync::OnceLock::new();
        let worker = WORKER.get_or_init(|| {
            let (sender, receiver) = mpsc::sync_channel::<Task>(16);
            thread::spawn(move || {
                while let Ok((path, ctx, reply)) = receiver.recv() {
                    let thumbnail = crate::input_image::open(path).ok().map(|image| {
                        let mode = match image.color() {
                            image::ColorType::L8 | image::ColorType::L16 => "Grayscale",
                            image::ColorType::La8 | image::ColorType::La16 => "Grayscale + alpha",
                            image::ColorType::Rgba8 | image::ColorType::Rgba16 | image::ColorType::Rgba32F => "RGBA",
                            _ => "RGB",
                        };
                        let thumb = image.thumbnail(64, 64).into_rgba8();
                        let size = [thumb.width() as usize, thumb.height() as usize];
                        (egui::ColorImage::from_rgba_unmultiplied(size, thumb.as_raw()), mode)
                    });
                    if reply.send(thumbnail).is_ok() {
                        ctx.request_repaint();
                    }
                }
            });
            sender
        });
        let (reply, receiver) = mpsc::channel();
        match worker.try_send((self.path.clone(), ctx.clone(), reply)) {
            Ok(()) => self.thumbnail_load = Some(receiver),
            Err(mpsc::TrySendError::Full(_)) => ctx.request_repaint_after(Duration::from_millis(50)),
            Err(mpsc::TrySendError::Disconnected(_)) => self.thumbnail_failed = true,
        }
    }
}

type ImageImport = Result<(Vec<Page>, Option<String>), String>;

struct App {
    pages: Vec<Page>,
    selected: Option<usize>,
    preview: Option<preview::ImagePreview>,
    preview_load: Option<(PathBuf, mpsc::Receiver<Result<preview::ImagePreview, String>>)>,
    preview_failed: bool,
    image_import: Option<mpsc::Receiver<ImageImport>>,
    profiles: Profiles,
    config: OcrProfile,
    new_profile: Option<String>,
    new_profile_error: String,
    keys: std::collections::HashMap<Provider, ProtectedKey>,
    settings_engine: Engine,
    #[cfg(windows)]
    gpu_support: gpu_support::Window,
    key_draft: Zeroizing<String>,
    cloudflare_token_draft: Zeroizing<String>,
    settings_message: String,
    manga_dir: PathBuf,
    text: String,
    status: String,
    ocr_started_at: Option<Instant>,
    last_ocr_duration: Option<Duration>,
    detector_device: Option<String>,
    log_window: log::Window,
    receiver: Option<mpsc::Receiver<Event>>,
    settings: bool,
    cancel: Arc<AtomicBool>,
    pending_output: Option<PathBuf>,
    review_after_ocr: bool,
    review_open: bool,
    review_finished: bool,
    reviewing_existing_output: bool,
    cleaning_review: Option<cleaner::Review>,
    review_cleaning_on_completion: bool,
    review: Option<review::Review>,
    batch_csv: bool,
    batch_engine: Engine,
    box_worker: Option<ocr::BoxWorker>,
    ocr_job: Option<batch::OcrJob>,
    retry_pending: bool,
    checkpoint_path: Option<PathBuf>,
    layout: original_ui::LayoutState,
}
impl Default for App {
    fn default() -> Self {
        Self {
            pages: vec![],
            selected: None,
            preview: None,
            preview_load: None,
            preview_failed: false,
            image_import: None,
            profiles: Profiles::default(),
            config: OcrProfile::default(),
            new_profile: None,
            new_profile_error: String::new(),
            keys: Default::default(),
            settings_engine: Engine::MangaOcr,
            #[cfg(windows)]
            gpu_support: gpu_support::Window::default(),
            key_draft: Zeroizing::new(String::new()),
            cloudflare_token_draft: Zeroizing::new(String::new()),
            settings_message: String::new(),
            manga_dir: std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|p| p.join("models/manga-ocr")))
                .unwrap_or_else(|| PathBuf::from("models/manga-ocr")),
            text: String::new(),
            status: "Ready".into(),
            ocr_started_at: None,
            last_ocr_duration: None,
            detector_device: None,
            log_window: log::Window::default(),
            receiver: None,
            settings: false,
            cancel: Arc::new(AtomicBool::new(false)),
            pending_output: None,
            review_after_ocr: false,
            review_open: false,
            review_finished: false,
            reviewing_existing_output: false,
            cleaning_review: None,
            review_cleaning_on_completion: false,
            review: None,
            batch_csv: false,
            batch_engine: Engine::default(),
            box_worker: None,
            ocr_job: None,
            retry_pending: false,
            checkpoint_path: None,
            layout: Default::default(),
        }
    }
}
fn pick_review_output(suggested: &std::path::Path, csv: bool) -> Option<PathBuf> {
    let (label, extension, fallback) = if csv {
        ("CSV spreadsheet", "csv", "detected_text.csv")
    } else {
        ("Text file", "txt", "detected_text.txt")
    };
    let mut dialog = rfd::FileDialog::new()
        .set_title(tr("Save reviewed OCR output"))
        .add_filter(label, &[extension])
        .set_file_name(suggested.file_name().and_then(|name| name.to_str()).unwrap_or(fallback));
    if let Some(folder) = suggested.parent().filter(|folder| folder.is_dir()) {
        dialog = dialog.set_directory(folder);
    }
    dialog.save_file().map(|mut path| {
        if path.extension().is_none() {
            path.set_extension(extension);
        }
        path
    })
}

type Remote = (Provider, Zeroizing<String>, String);

enum BatchReader {
    Remote(Remote),
    Crops(Box<dyn reader::CropReader>),
    Paddle(Box<paddle::PaddleOcr>),
}

impl BatchReader {
    fn load(profile: &OcrProfile, remote: Option<Remote>, manga_dir: &std::path::Path, detector_available: bool) -> Result<Self, String> {
        let reader: Box<dyn reader::CropReader> = match profile.engine {
            Engine::Gemini | Engine::Zai => return remote.map(Self::Remote).ok_or_else(|| "Remote OCR is not configured.".into()),
            Engine::PaddleOcr => {
                let paddle = Box::new(paddle::PaddleOcr::load(&paddle::folder(&profile.paddle_folder))
                    .map_err(|error| format!("{error:#}"))?);
                if !detector_available && !detector::uses_segmenter(profile) {
                    return Ok(Self::Paddle(paddle));
                }
                paddle
            }
            Engine::OneOcr => reader::layout_reader(
                log::result("load OneOCR", oneocr::OneOcr::load()).map_err(|error| format!("{error:#}"))?,
                profile,
            ),
            Engine::Hayai => reader::layout_reader(
                hayai::HayaiOcr::load(&hayai::folder(&profile.hayai_folder))
                    .map_err(|error| format!("Could not load Hayai OCR: {error:#}"))?,
                profile,
            ),
            Engine::MangaOcr => Box::new(
                manga::MangaOcr::load_with_workers(manga_dir,
                    profile.manga_workers_requested().unwrap_or_else(|| profile.manga_workers()))
                    .map_err(|error| format!("Could not load MangaOCR: {error:#}"))?,
            ),
        };
        Ok(Self::Crops(reader))
    }

    fn read(
        &self,
        path: &std::path::Path,
        detector: Option<&detector::Detector>,
        profile: &OcrProfile,
        cancel: &AtomicBool,
    ) -> Result<Vec<review::Block>, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        match self {
            Self::Remote((provider, key, model)) => {
                let options = ocr::TranscriptionOptions::from(profile);
                if let Some(detector) = detector {
                    ocr::extract_remote_blocks(path, detector, profile, (*provider, key, model), options, cancel)
                } else {
                    ocr::extract_cancel(path, *provider, key, model, options, cancel)
                        .map(|text| vec![review::Block::new(None, text)])
                }
            }
            Self::Crops(reader) => review::local_blocks(
                path, detector.ok_or("The selected text detector is unavailable.")?,
                reader.as_ref(), profile, cancel,
            ).map_err(|error| format!("{error:#}")),
            Self::Paddle(reader) => {
                let image = crate::input_image::open(path).map_err(|error| error.to_string())?;
                reader.page_blocks(&image, profile.order, cancel).map_err(|error| format!("{error:#}"))
            }
        }
    }
}

impl App {
    fn restore_checkpoint(&mut self, mut job: batch::OcrJob, path: PathBuf) {
        if self.list_edit_blocked() { return; }
        self.clear_pages();
        let mut aliases = std::collections::HashMap::new();
        for path in &mut job.paths {
            if let Ok(resolved) = path.canonicalize()
                && let Ok(page) = Self::read_page(resolved.clone())
            {
                if *path != resolved {
                    aliases.insert(std::mem::replace(path, resolved.clone()), resolved);
                }
                self.pages.push(page);
            }
        }
        for path in job.completed.iter_mut().map(|(path, _)| path)
            .chain(job.failed.iter_mut().map(|(path, _)| path))
        {
            if let Some(resolved) = aliases.get(path) {
                path.clone_from(resolved);
            }
        }
        self.batch_csv = self.layout.csv;
        let pages = job.pages();
        let pending = job.pending().len();
        self.retry_pending = pending != 0;
        let unavailable = job.paths.len().saturating_sub(self.pages.len());
        self.review = (!pages.is_empty())
            .then(|| review::Review::new(pages, self.batch_csv, self.config.engine));

        self.review_open = false;
        self.review_finished = false;
        self.pending_output = None;
        self.ocr_job = Some(job);
        self.checkpoint_path = Some(path);
        self.status = if pending == 0 {
            "Checkpoint loaded. Select OCR and Continue review.".into()
        } else {
            format!("Checkpoint loaded. Select OCR and Retry pending pages ({pending}).")
        };
        if unavailable > 0 {
            self.status.push_str(&format!(" Source images unavailable: {unavailable}."));
        }
    }
    fn load_keys(&mut self) {
        for provider in Provider::OPTIONS {
            match ProtectedKey::path(provider).and_then(|path| ProtectedKey::load(&path, provider))
            {
                Ok(Some(key)) => {
                    self.keys.insert(provider, key);
                }
                Ok(None) => {}
                Err(error) => {
                    log::error(format!("load {} API key: FAILED - {error}", provider.label()));
                    self.status = format!("Could not unlock {} API key: {error}", provider.label())
                }
            }
        }
    }

    /// Engines offered in the profile: every local engine (a missing model is reported when
    /// Start is pressed, with the folder it expects) plus the remote engines that are configured.
    fn selectable_engines(&self) -> Vec<Engine> {
        Engine::OPTIONS
            .into_iter()
            .filter(|engine| match engine.provider() {
                None => true,
                Some(provider) => {
                    self.keys.contains_key(&provider) && provider.model_configured(self.config.model(provider))
                }
            })
            .collect()
    }

    fn available_engines(&self) -> Vec<Engine> {
        Engine::OPTIONS
            .into_iter()
            .filter(|engine| {
                if *engine == Engine::PaddleOcr {
                    return paddle::ready(&paddle::folder(&self.config.paddle_folder));
                }
                if *engine == Engine::Hayai {
                    return hayai::ready(&hayai::folder(&self.config.hayai_folder));
                }
                if *engine == Engine::OneOcr {
                    return oneocr::ready();
                }
                engine.provider().is_none_or(|provider| {
                    self.keys.contains_key(&provider)
                        && provider.model_configured(self.config.model(provider))
                })
            })
            .collect()
    }

    fn remote_settings(&self, engine: Engine) -> Result<Option<Remote>, String> {
        let Some(provider) = engine.provider() else {
            return Ok(None);
        };
        let model = self.config.model(provider).trim();
        let key = self
            .keys
            .get(&provider)
            .filter(|_| provider.model_configured(model))
            .ok_or_else(|| format!("Configure the {} API key and model.", provider.label()))?;
        let key = key
            .reveal(provider)
            .map_err(|error| format!("Could not unlock {} API key: {error}", provider.label()))?;
        Ok(Some((provider, key, model.to_owned())))
    }

    fn load_profiles(&mut self) {
        match Profiles::path().and_then(|path| Profiles::load(&path)) {
            Ok(profiles) => {
                self.config = profiles.items[&profiles.selected].clone();
                self.profiles = profiles;
                log::info(format!("Profile loaded: {}", self.profiles.selected));
            }
            Err(error) => {
                log::error(format!("load OCR profiles: FAILED - {error}"));
                self.status = format!("Could not load OCR profiles: {error}");
            }
        }
    }

    fn save_profile(&mut self) {
        let mut updated = self.profiles.clone();
        updated
            .items
            .insert(updated.selected.clone(), self.config.clone());
        match Profiles::path().and_then(|path| updated.save(&path)) {
            Ok(()) => {
                self.profiles = updated;
                self.status = "Profile saved.".into();
                log::info(format!("Profile saved: {}", self.profiles.selected));
            }
            Err(error) => {
                log::error(format!("save profile {}: FAILED - {error}", self.profiles.selected));
                self.status = format!("Could not save profile: {error}");
            }
        }
    }

    fn save_ocr_model(&mut self, provider: Provider, path: &std::path::Path) -> anyhow::Result<()> {
        let model = self.config.model(provider).trim();
        anyhow::ensure!(provider.model_configured(model), "Invalid OCR model name.");
        let mut updated = self.profiles.clone();
        let saved = updated.items.get_mut(&updated.selected)
            .ok_or_else(|| anyhow::anyhow!("Active profile is missing."))?;
        *saved.model_mut(provider) = model.to_owned();
        updated.save(path)?;
        *self.config.model_mut(provider) = model.to_owned();
        self.profiles = updated;
        Ok(())
    }

    fn create_profile(&mut self, name: &str) -> anyhow::Result<()> {
        let mut updated = self.profiles.clone();
        updated.insert_new(name, self.config.clone())?;
        updated.save(&Profiles::path()?)?;
        self.profiles = updated;
        self.status = format!("Profile created: {}", self.profiles.selected);
        log::info(format!("Profile created: {}", self.profiles.selected));
        Ok(())
    }

    fn detect_local(&mut self, ctx: &egui::Context) {
        if !self.can_edit_pages() {
            return;
        }
        let Some(index) = self.selected else {
            self.status = "Select an image first.".into();
            return;
        };
        let model_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|p| p.join("models")))
            .unwrap_or_else(|| PathBuf::from("models"));
        let configured = self.config.setting("Model Path").trim();
        let model = if detector::uses_segmenter(&self.config) {
            if configured.is_empty() {
                model_dir.join("comictextdetector.pt.onnx")
            } else {
                PathBuf::from(configured)
            }
        } else if configured.is_empty() {
            let Some(path) = rfd::FileDialog::new()
                .set_directory(model_dir)
                .add_filter("Comic Text Detector", &["onnx"])
                .pick_file()
            else {
                return;
            };
            path
        } else {
            PathBuf::from(configured)
        };
        let profile = self.config.clone();
        let path = self.pages[index].path.clone();
        let ctx = ctx.clone();
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.detector_device = None;
        self.cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.cancel.clone();
        self.status = "Loading local text detector…".into();
        log::info("Detection started: 1 page");
        thread::spawn(move || {
            let result = detector::Detector::load_for_profile(&model, &profile, 1)
                .and_then(|mut m| {
                    m.report_devices_with(detector_device_reporter(&sender, &ctx));
                    anyhow::ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
                    m.detect(&path, &profile)
                })
                .map_err(|e| format!("{e:#}"));
            let result = if cancel.load(Ordering::Relaxed) {
                Err("Cancelled; result discarded.".into())
            } else {
                result
            };
            match &result {
                Ok(detection) => log::info(format!("Detection finished: 1 page ({}), {} boxes", log::name(&path), detection.boxes.len())),
                Err(error) if cancel.load(Ordering::Relaxed) => log::warn(format!("Detection aborted: 0/1 pages; {error}")),
                Err(error) => log::error(format!("Detection failed for {}: {error}", log::name(&path))),
            }
            let _ = sender.send(Event::Detected(index, result));
            ctx.request_repaint();
        });
    }
    fn list_locked(&self) -> bool {
        self.receiver.is_some() || self.image_import.is_some() || self.review_open || self.cleaning_review.is_some()
    }
    /// A review that was paused (closed without saving) still owns the pages it was built from.
    pub(crate) fn review_paused(&self) -> bool {
        !self.review_open && (self.review.is_some() || self.reviewing_existing_output)
    }
    pub(crate) fn can_edit_pages(&self) -> bool {
        !self.list_locked() && !self.review_paused()
    }
    fn open_existing_output(&mut self, path: &std::path::Path, text: &str) {
        if !self.can_edit_pages() {
            return;
        }
        self.text = batch::strip_bom(text).to_owned();
        self.review_finished = false;
        self.reviewing_existing_output = true;
        self.pending_output = Some(path.to_owned());
        self.batch_csv = path.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("csv"));
        self.review_open = true;
        self.status = format!("Opened {}", path.display());
    }
    fn show_process_report(&mut self, text: String) {
        self.review_finished = false;
        self.pending_output = None;
        self.text = text;
    }
    fn list_edit_blocked(&mut self) -> bool {
        if self.can_edit_pages() {
            return false;
        }
        self.status = if self.review_open || self.review_paused() {
            "Finish or discard the review before changing the image list."
        } else {
            "Wait for the current job to finish before changing the image list."
        }.into();
        true
    }
    /// Remove the selected image from the list (an image added by mistake).
    pub(crate) fn remove_selected_page(&mut self) {
        match self.selected.filter(|index| *index < self.pages.len()) {
            Some(index) => self.remove_page(index),
            None => self.status = "Select an image to remove first.".into(),
        }
    }
    pub(crate) fn remove_page(&mut self, index: usize) {
        if index >= self.pages.len() || self.list_edit_blocked() {
            return;
        }
        let page = self.pages.remove(index);
        if let Some(job) = &mut self.ocr_job {
            job.paths.retain(|path| *path != page.path);
            job.failed.retain(|(path, _)| *path != page.path);
            job.completed.retain(|(path, _)| *path != page.path);
            self.retry_pending = !job.pending().is_empty();
        }
        self.selected = None;
        self.preview = None;
        log::info(format!("Image removed: {}; total: {}", log::name(&page.path), self.pages.len()));
        self.status = format!("Removed {}.", page.path.display());
    }
    /// Empty the list to start another chapter. Also forgets the previous OCR job and output.
    pub(crate) fn clear_pages(&mut self) {
        if self.list_edit_blocked() {
            return;
        }
        let count = self.pages.len();
        self.pages.clear();
        self.selected = None;
        self.preview = None;
        self.review = None;
        self.review_finished = false;
        self.reviewing_existing_output = false;
        self.ocr_job = None;
        self.retry_pending = false;
        self.checkpoint_path = None;
        self.pending_output = None;
        self.text.clear();
        log::info(format!("Image list cleared: {count} images"));
        self.status = "Image list cleared.".into();
    }
    /// Drop a paused review (and its unsaved edits) so another list can be processed.
    pub(crate) fn discard_review(&mut self) {
        if self.list_locked() || !self.review_paused() {
            return;
        }
        self.text.clear();
        if self.review.take().is_some() {
            self.ocr_job = None;
            self.retry_pending = false;
            self.checkpoint_path = None;
        }
        self.review_finished = false;
        self.reviewing_existing_output = false;
        self.pending_output = None;
        log::info("Paused review discarded");
        self.status = "Review discarded. You can start a new OCR run.".into();
    }
    fn read_page(path: PathBuf) -> image::ImageResult<Page> {
        let (width, height) = crate::input_image::dimensions(&path)?;
        Ok(Page {
            bytes: path.metadata().map(|m| m.len()).unwrap_or(0),
            path, width, height, thumbnail: None, color_mode: "",
            thumbnail_failed: false, thumbnail_load: None,
        })
    }

    fn scan_images(paths: Vec<PathBuf>) -> ImageImport {
        let mut pages = Vec::new();
        let mut error = None;
        for path in batch::discover(paths)? {
            match Self::read_page(path.clone()) {
                Ok(page) => pages.push(page),
                Err(e) => {
                    log::error(format!("read image {}: FAILED - {e}", log::name(&path)));
                    error = Some(format!("Could not open {}: {e}", path.display()));
                }
            }
        }
        Ok((pages, error))
    }

    fn merge_images(&mut self, result: ImageImport) {
        let (pages, error) = match result {
            Ok(result) => result,
            Err(error) => {
                self.status = error;
                return;
            }
        };
        let previous_count = self.pages.len();
        let mut known: std::collections::HashSet<_> = self.pages.iter().map(|p| p.path.clone()).collect();
        self.pages.extend(pages.into_iter().filter(|page| known.insert(page.path.clone())));
        let count = self.pages.len() - previous_count;
        self.status = error.unwrap_or_else(|| format!("Added {count} images."));
        if count > 0 {
            log::info(format!("Images added: {count}; total: {}", self.pages.len()));
        }
    }

    #[cfg(test)]
    fn add(&mut self, paths: Vec<PathBuf>) {
        if !paths.is_empty() && !self.list_edit_blocked() {
            self.merge_images(Self::scan_images(paths));
        }
    }

    fn import_images(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        if paths.is_empty() || self.list_edit_blocked() { return; }
        let (sender, receiver) = mpsc::channel();
        self.image_import = Some(receiver);
        self.status = "Scanning for images…".into();
        let ctx = ctx.clone();
        thread::spawn(move || {
            let _ = sender.send(Self::scan_images(paths));
            ctx.request_repaint();
        });
    }

    fn poll_import(&mut self, ctx: &egui::Context) {
        let Some(receiver) = &self.image_import else { return; };
        let result = match receiver.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(100));
                return;
            }
            Err(mpsc::TryRecvError::Disconnected) => Err("Image import stopped unexpectedly.".into()),
        };
        self.image_import = None;
        self.merge_images(result);
    }

    fn select(&mut self, index: usize) {
        if self.selected != Some(index) || self.preview_failed {
            self.preview = None;
            self.preview_failed = false;
            self.selected = Some(index);
        }
    }

    fn poll_preview(&mut self, ctx: &egui::Context) {
        let selected = self.selected.and_then(|i| self.pages.get(i)).map(|page| &page.path);
        if let Some((path, receiver)) = &self.preview_load {
            let result = match receiver.try_recv() {
                Ok(result) => result,
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => Err("Preview loading stopped unexpectedly.".into()),
            };
            if selected == Some(path) && self.preview.is_none() {
                match result {
                    Ok(preview) => self.preview = Some(preview),
                    Err(error) => {
                        self.status = error;
                        self.preview_failed = true;
                    }
                }
            }
            self.preview_load = None;
        }
        if !self.layout.preview || self.preview.is_some() || self.preview_failed { return; }
        let Some(path) = selected.cloned() else { return; };
        let (sender, receiver) = mpsc::channel();
        self.preview_load = Some((path.clone(), receiver));
        let ctx = ctx.clone();
        let side = preview::ImagePreview::texture_side(&ctx);
        thread::spawn(move || {
            let result = crate::input_image::open(&path)
                .map(|image| preview::ImagePreview::prepare(image, 1600, side))
                .map_err(|error| format!("Could not preview {}: {error}", log::name(&path)));
            let _ = sender.send(result);
            ctx.request_repaint();
        });
    }

    fn start_cleaning(&mut self, ctx: &egui::Context) {
        if !self.can_edit_pages() {
            return;
        }
        if self.pages.is_empty() {
            self.status = "Add images first.".into();
            return;
        }
        let Some(target) = self.layout.cleaning_target() else {
            self.status = "Choose a parent directory for cleaning output.".into();
            return;
        };
        let paths = self
            .pages
            .iter()
            .map(|page| page.path.clone())
            .collect::<Vec<_>>();
        let configured = self.config.setting("Model Path").trim();
        let model = if configured.is_empty() {
            self.manga_dir
                .parent()
                .unwrap_or(&self.manga_dir)
                .join("comictextdetector.pt.onnx")
        } else {
            PathBuf::from(configured)
        };
        let profile = self.config.clone();
        self.cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.cancel.clone();
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.detector_device = None;
        self.review_cleaning_on_completion = self.layout.review;
        self.status = "Cleaning images locally on CPU…".into();
        log::info(format!("Cleaning started: {} pages", paths.len()));
        let ctx = ctx.clone();
        thread::spawn(move || {
            let mut completed = 0;
            let result = cleaner::run(&paths, &target, &model, &profile, &cancel, |done, total| {
                completed = done;
                let _ = sender.send(Event::Progress(done, total));
                ctx.request_repaint();
            })
            .map_err(|error| format!("{error:#}"));
            match &result {
                Ok(batch) => log::info(format!("Cleaning finished: {}/{} pages", batch.pages.len(), paths.len())),
                Err(error) if cancel.load(Ordering::Relaxed) => log::warn(format!("Cleaning aborted: {completed}/{} pages; {error}", paths.len())),
                Err(error) => log::error(format!("Cleaning failed after {completed}/{} pages, next page {}: {error}", paths.len(), paths.get(completed).map(|p| log::name(p)).unwrap_or_default())),
            }
            let _ = sender.send(Event::Cleaned(result));
            ctx.request_repaint();
        });
    }

    fn render_cleaning_review(&mut self, ctx: &egui::Context) {
        if self.cleaning_review.is_none() {
            return;
        }
        let action = ctx.show_viewport_immediate(
            egui::ViewportId::from_hash_of("cleaning_review"),
            egui::ViewportBuilder::default()
                .with_title(tr("Review Cleaning — Lasda Cleaner"))
                .with_icon(app_icon())
                .with_inner_size([1000.0, 700.0])
                .with_min_inner_size([640.0, 420.0])
                .with_resizable(true)
                .with_minimize_button(true)
                .with_maximize_button(true)
                .with_close_button(true),
            |child, class| {
                if class != egui::ViewportClass::Embedded
                    && child.input(|i| i.viewport().close_requested())
                {
                    return Some(false);
                }
                let mut content = |ui: &mut egui::Ui| {
                    let mut action = None;
                    ui.horizontal(|ui| {
                        if ui.button(tr("Save selected outputs")).clicked() {
                            action = Some(true);
                        }
                        if ui.button(tr("Discard")).clicked() {
                            action = Some(false);
                        }
                    });
                    self.cleaning_review.as_mut().unwrap().show(ui);
                    action
                };
                if class == egui::ViewportClass::Embedded {
                    egui::Window::new(tr("Review Cleaning"))
                        .default_size([900.0, 600.0])
                        .show(child, &mut content)
                        .and_then(|r| r.inner.flatten())
                } else {
                    egui::CentralPanel::default()
                        .show(child, &mut content)
                        .inner
                }
            },
        );
        if let Some(save) = action {
            ctx.send_viewport_cmd_to(
                egui::ViewportId::from_hash_of("cleaning_review"),
                egui::ViewportCommand::Close,
            );
            ctx.request_repaint();
            let review = self.cleaning_review.take().unwrap();
            if save {
                self.status = match review.batch.commit() {
                    Ok(path) => format!("Cleaning output saved: {}", path.display()),
                    Err(error) => format!("Could not save cleaning output: {error:#}"),
                };
            } else {
                self.status = "Cleaning output discarded. Original images preserved.".into();
            }
        }
    }

    fn start(&mut self, ctx: &egui::Context) {
        self.start_ocr(ctx, false);
    }
    fn can_retry_ocr(&self) -> bool {
        !self.list_locked() && !self.reviewing_existing_output
            && !self.review.as_ref().is_some_and(review::Review::busy)
    }
    fn retry_ocr(&mut self, ctx: &egui::Context) {
        if self.can_retry_ocr() {
            self.start_ocr(ctx, true);
        }
    }
    fn start_ocr(&mut self, ctx: &egui::Context, retry: bool) {
        if self.review_paused() && !retry {
            self.review_open = true;
            self.status = "Finish or continue the current review first.".into();
            return;
        }
        if self.list_locked() {
            return;
        }
        if self.reviewing_existing_output {
            return;
        }
        if self.layout.save && self.layout.ocr_output.trim().is_empty() {
            self.status = "Choose an OCR output file before starting.".into();
            return;
        }
        if self.pages.is_empty() && !retry {
            self.status = "Add images first.".into();
            return;
        }
        if !self.config.ocr_enabled() {
            self.status = "Enable OCR in Profile > Preprocessor before starting.".into();
            return;
        }
        let remote = match self.remote_settings(self.config.engine) {
            Ok(remote) => remote,
            Err(error) => {
                log::error(format!("start OCR: FAILED - {error}"));
                self.status = error;
                self.settings_engine = self.config.engine;
                self.settings = true;
                return;
            }
        };
        if self.config.engine == Engine::OneOcr && !oneocr::ready() {
            self.status = oneocr::UNAVAILABLE.into();
            log::warn(oneocr::UNAVAILABLE);
            return;
        }
        let missing = match self.config.engine {
            Engine::PaddleOcr if !paddle::ready(&paddle::folder(&self.config.paddle_folder)) => {
                Some(("PaddleOCR", paddle::folder(&self.config.paddle_folder)))
            }
            Engine::Hayai if !hayai::ready(&hayai::folder(&self.config.hayai_folder)) => {
                Some(("Hayai OCR", hayai::folder(&self.config.hayai_folder)))
            }
            Engine::MangaOcr if !self.manga_dir.join("encoder_model.onnx").is_file() => {
                Some(("MangaOCR", self.manga_dir.clone()))
            }
            _ => None,
        };
        if let Some((name, folder)) = missing {
            let message = format!("{name} model files not found. Put them in {}", folder.display());
            log::error(format!("start OCR: FAILED - {message}"));
            self.status = message;
            return;
        }
        let mut job = if retry {
            let Some(job) = self.ocr_job.clone() else {
                return;
            };
            job
        } else {
            let mut paths = self
                .pages
                .iter()
                .map(|page| page.path.clone())
                .collect::<Vec<_>>();
            paths.sort_by(|a, b| {
                natord::compare(&a.to_string_lossy(), &b.to_string_lossy()).then(a.cmp(b))
            });
            batch::OcrJob {
                paths,
                completed: Vec::new(),
                failed: Vec::new(),
            }
        };
        let checkpoint = if retry {
            let Some(path) = self.checkpoint_path.clone() else {
                return;
            };
            path
        } else {
            match job.create_checkpoint() {
                Ok(path) => path,
                Err(error) => {
                    log::error(format!("create OCR checkpoint: FAILED - {error}"));
                    self.status = format!("Could not create OCR checkpoint: {error}");
                    return;
                }
            }
        };
        self.ocr_job = Some(job.clone());
        self.checkpoint_path = Some(checkpoint.clone());
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.detector_device = None;
        self.text.clear();
        self.status = "OCR batch running…".into();
        self.ocr_started_at = Some(Instant::now());
        ctx.request_repaint();
        let paths = job.pending();
        self.retry_pending = !paths.is_empty();
        log::info(format!("OCR started: {} pending pages; engine {}", paths.len(), self.config.engine.label()));
        self.cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.cancel.clone();
        self.batch_csv = self.layout.csv;
        self.batch_engine = self.config.engine;
        self.review_after_ocr = true;
        self.review_finished = false;
        let profile = self.config.clone();
        let order = profile.order;
        let options = ocr::TranscriptionOptions::from(&profile);
        let manga_dir = self.manga_dir.clone();
        let secondary_profile = profile.secondary_engine().map(|engine| OcrProfile { engine, ..profile.clone() });
        let mut secondary_remote = secondary_profile.as_ref().map(|fallback| self.remote_settings(fallback.engine));
        self.pending_output = if self.layout.save {
            Some(PathBuf::from(&self.layout.ocr_output))
        } else {
            None
        };
        let ctx = ctx.clone();
        thread::spawn(move || {
            let mut checkpoint_error = None;
            let mut pause_reason = None;
            let result = (|| {
                let configured = profile.setting("Model Path").trim();
                let ctd = if configured.is_empty() {
                    manga_dir.parent().unwrap_or(&manga_dir).join("comictextdetector.pt.onnx")
                } else {
                    PathBuf::from(configured)
                };
                let model = detector::effective_model(&profile, &ctd);
                let detector_available = model.is_file();
                let primary = BatchReader::load(&profile, remote, &manga_dir, detector_available)?;
                let detector = if detector_available || matches!(&primary, BatchReader::Crops(_)) {
                    let mut detector = detector::Detector::load_for_profile(&ctd, &profile, paths.len())
                        .map_err(|error| format!("Could not load detector {}: {error:#}", model.display()))?;
                    let name = profile.engine.provider().map_or("OCR", Provider::label);
                    log::info(format!("{name} text detector: {}; reading order: {order:?}", detector.model_name()));
                    detector.report_devices_with(detector_device_reporter(&sender, &ctx));
                    Some(detector)
                } else {
                    if let Some(provider) = profile.engine.provider() {
                        log::warn(format!("{} text detector unavailable; using whole-page OCR.", provider.label()));
                    }
                    None
                };
                let mut secondary_reader: Option<Result<BatchReader, String>> = None;
                let mut fallback_used = false;
                let outcome = batch::run(
                    &paths,
                    &cancel,
                    |path| {
                        let mut result = ocr::read_with_secondary(
                            &mut fallback_used,
                            &cancel,
                            || primary.read(path, detector.as_ref(), &profile, &cancel),
                            secondary_profile.as_ref().map(|fallback| {
                                let secondary_remote = &mut secondary_remote;
                                let secondary_reader = &mut secondary_reader;
                                let detector = detector.as_ref();
                                let manga_dir = &manga_dir;
                                let cancel = &cancel;
                                let primary_engine = profile.engine;
                                move |failure: Option<&str>| {
                                    if let Some(error) = failure {
                                        log::warn(format!("{} failed on {}; switching to secondary OCR {}: {error}",
                                            primary_engine.label(), log::name(path), fallback.engine.label()));
                                    }
                                    let reader = secondary_reader.get_or_insert_with(|| {
                                        let remote = secondary_remote.take().transpose()?.flatten();
                                        let reader = BatchReader::load(fallback, remote, manga_dir, detector.is_some())?;
                                        if detector.is_none() && matches!(&reader, BatchReader::Crops(_)) {
                                            return Err("The selected text detector is unavailable.".into());
                                        }
                                        Ok(reader)
                                    });
                                    reader.as_ref().map_err(|error| format!("Could not start secondary OCR: {error}"))?
                                        .read(path, detector, fallback, cancel)
                                }
                            }),
                        );
                        if let Ok(blocks) = &mut result {
                            for block in blocks {
                                block.text = options.format_furigana(std::mem::take(&mut block.text));
                            }
                        }
                        match &result {
                            Ok(blocks) => log::info(format!("OCR page completed: {}; {} boxes", log::name(path), blocks.len())),
                            Err(error) if error.starts_with("Cancelled") => log::warn(format!("OCR page cancelled, left pending: {}", log::name(path))),
                            Err(error) => log::error(format!("OCR page failed: {}: {error}", log::name(path))),
                        }
                        let active_engine = secondary_profile.as_ref()
                            .filter(|_| fallback_used && secondary_reader.as_ref().is_some_and(Result::is_ok))
                            .map_or(profile.engine, |fallback| fallback.engine);
                        if let Err(error) = &result {
                            let reason = if secondary_reader.as_ref().is_some_and(Result::is_err) {
                                Some("secondary engine unavailable")
                            } else if active_engine.provider().is_some() {
                                ocr::batch_pause_reason(error)
                            } else {
                                None
                            };
                            if reason.is_some() {
                                pause_reason = reason;
                                cancel.store(true, Ordering::Relaxed);
                            }
                        }
                        job.record(path, &result);
                        if let Err(error) = job.save(&checkpoint) {
                            checkpoint_error = Some(error);
                            cancel.store(true, Ordering::Relaxed);
                        }
                        // The UI already has the previous pages. Send only this page's changes.
                        let outcome = result.as_ref().map(|_| ()).map_err(Clone::clone);
                        let _ = sender.send(Event::PageResult(path.to_owned(), result, active_engine));
                        ctx.request_repaint();
                        outcome
                    },
                    |done, total| {
                        let _ = sender.send(Event::Progress(done, total));
                        ctx.request_repaint();
                    },
                );
                let _ = (
                    outcome.rows.len(),
                    outcome.failures.len(),
                    outcome.cancelled,
                );
                Ok(job.pages())
            })();
            if let Some(reason) = pause_reason {
                log::warn(format!("OCR paused ({reason}): {}/{} pages completed", job.completed.len(), job.paths.len()));
            } else if cancel.load(Ordering::Relaxed) {
                log::warn(format!("OCR aborted: {}/{} pages completed, {} failed", job.completed.len(), job.paths.len(), job.failed.len()));
            } else {
                match &result {
                    Ok(pages) => log::info(format!("OCR finished: {}/{} pages completed, {} failed", pages.len(), job.paths.len(), job.failed.len())),
                    Err(error) => log::error(format!("OCR failed: {error}")),
                }
            }
            let _ = sender.send(Event::Done(result, checkpoint_error, Instant::now(), pause_reason));
            ctx.request_repaint();
        });
    }

    fn finish_ocr(&mut self, text: String) {
        self.text = text;
        self.review_finished = false;
        self.status = "OCR complete. Review and press Finish to apply your edits.".into();
        self.review_open = true;
    }

    fn save_pending_output(&mut self) {
        let Some(path) = self.pending_output.clone() else {
            return;
        };
        use std::io::Write;
        let result = (|| -> std::io::Result<()> {
            if path.as_os_str().is_empty() {
                return Err(std::io::Error::other("Choose a nonempty output path"));
            }
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(std::path::Path::new("."));
            let mut file = tempfile::NamedTempFile::new_in(parent)?;
            let csv = self.batch_csv || path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("csv"));
            file.write_all(&batch::file_bytes(&self.text, csv)?)?;
            file.as_file().sync_all()?;
            file.persist(&path).map_err(|e| e.error)?;
            Ok(())
        })();
        let result = log::result(&format!("save output file {}", log::name(&path)), result);
        self.status = match result {
            Ok(()) => {
                self.pending_output = None;
                format!("Saved: {}", path.display())
            }
            Err(error) => format!("Text available. Could not save {}: {error}", path.display()),
        };
    }

    fn render_review(&mut self, ctx: &egui::Context) {
        if !self.review_open {
            // The child viewport stops painting while paused, but its last OCR can still finish.
            if let Some(review) = &mut self.review && review.busy() {
                review.poll_ocr(ctx);
                if !review.busy() {
                    self.checkpoint_paused_review();
                    ctx.request_repaint();
                }
            }
            return;
        }
        let builder = egui::ViewportBuilder::default()
            .with_title(tr("Review OCR Output — Lasda Cleaner"))
            .with_icon(app_icon())
            .with_inner_size([1120.0, 680.0])
            .with_min_inner_size([720.0, 420.0])
            .with_resizable(true)
            .with_decorations(true)
            .with_taskbar(true)
            .with_minimize_button(true)
            .with_maximize_button(true)
            .with_close_button(true);
        let action = ctx.show_viewport_immediate(
            egui::ViewportId::from_hash_of("ocr_review_window"),
            builder,
            |child, class| {
                if let Some(review) = &mut self.review {
                    review.poll_ocr(child);
                }
                let action = if class == egui::ViewportClass::Embedded {
                    // Backends without native viewports, including headless tests.
                    let mut open = true;
                    let result = egui::Window::new(tr("Review OCR Output"))
                        .open(&mut open)
                        .resizable(true)
                        .default_size([960.0, 560.0])
                        .show(child, |ui| self.review_contents(ui))
                        .and_then(|window| window.inner.flatten());
                    result.or_else(|| (!open).then_some(false))
                } else if child.input(|input| input.viewport().close_requested()) {
                    Some(false)
                } else {
                    let action = egui::TopBottomPanel::bottom("review_footer")
                        .show(child, |ui| self.review_buttons(ui, pick_review_output))
                        .inner;
                    egui::CentralPanel::default().show(child, |ui| self.review_editor(ui));
                    action
                };
                if action.is_none() {
                    self.start_box_ocr(child);
                } else if class != egui::ViewportClass::Embedded {
                    child.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                action
            },
        );
        if let Some(save) = action {
            self.finish_review(save);
            ctx.request_repaint();
        }
    }

    fn review_contents(&mut self, ui: &mut egui::Ui) -> Option<bool> {
        self.review_editor(ui);
        ui.separator();
        self.review_buttons(ui, pick_review_output)
    }

    fn review_editor(&mut self, ui: &mut egui::Ui) {
        let available = self.available_engines();
        let height = ui.available_height();
        if let Some(review) = &mut self.review {
            review.show(ui, &mut self.pages, height, &available);
        } else {
            ui.label(tr("Review and edit the recognized text."));
            let height = ui.available_height().max(100.0);
            egui::ScrollArea::vertical()
                .max_height(height)
                .show(ui, |ui| {
                    ui.add(
                        egui::TextEdit::multiline(&mut self.text)
                            .desired_width(f32::INFINITY)
                            .desired_rows((height / 20.0).max(1.0) as usize),
                    );
                });
        }
    }

    fn review_output_path(&self) -> Option<PathBuf> {
        if !self.layout.save {
            return None;
        }
        self.pending_output.clone().or_else(|| {
            (!self.reviewing_existing_output)
                .then(|| PathBuf::from(self.layout.ocr_output.trim()))
        })
    }

    fn review_buttons(
        &mut self,
        ui: &mut egui::Ui,
        pick_output: impl FnOnce(&std::path::Path, bool) -> Option<PathBuf>,
    ) -> Option<bool> {
        let busy = self.review.as_ref().is_some_and(review::Review::busy);
        ui.horizontal(|ui| {
            if ui.add_enabled(!busy, egui::Button::new(tr("Finish"))).clicked() {
                if let Some(suggested) = self.review_output_path() {
                    let path = pick_output(&suggested, self.batch_csv)?;
                    self.pending_output = Some(path);
                } else {
                    self.pending_output = None;
                }
                return Some(true);
            }
            if ui.button(tr("Close without saving")).clicked() {
                return Some(false);
            }
            None
        })
        .inner
    }

    fn checkpoint_paused_review(&mut self) {
        if let (Some(review), Some(job)) = (&self.review, &mut self.ocr_job) {
            for (path, blocks) in review.snapshot() {
                if job.paths.contains(&path) {
                    job.record(&path, &Ok(blocks));
                }
            }
            if let Some(path) = &self.checkpoint_path
                && let Err(error) = job.save(path)
            {
                self.status = format!("Review remains openable. Could not checkpoint edits: {error}");
            }
        }
    }

    fn finish_review(&mut self, save: bool) {
        self.review_open = false;
        if !save {
            self.review_finished = false;
            self.status = "Review paused. Continue review and press Finish to apply your edits.".into();
            self.checkpoint_paused_review();
            log::info("Review paused");
            return;
        }
        let mut unfinished = false;
        let mut checkpoint_saved = false;
        let mut checkpoint_error = None;
        if let Some(review) = self.review.take() {
            unfinished = review.busy();
            self.text = review.output();
            if let Some(job) = &mut self.ocr_job {
                for (path, blocks) in review.into_pages() {
                    if job.paths.contains(&path) {
                        job.record(&path, &Ok(blocks));
                    }
                }
                if let Some(path) = &self.checkpoint_path {
                    match job.save(path) {
                        Ok(()) => checkpoint_saved = true,
                        Err(error) => checkpoint_error = Some(error),
                    }
                }
            }
        }
        log::info(if checkpoint_saved { "Review edits saved to checkpoint" } else { "Review finished" });
        self.status = if unfinished {
            "Review closed. In-progress box OCR result discarded.".into()
        } else {
            "OCR text available in the output panel.".into()
        };
        self.reviewing_existing_output = false;
        self.review_finished = true;
        self.save_pending_output();
        if let Some(error) = checkpoint_error {
            self.status.push_str(&format!(" Checkpoint update failed: {error}"));
        }
    }

    fn record_page(&mut self, path: &std::path::Path, result: &Result<Vec<review::Block>, String>, engine: Engine) {
        if let Some(job) = &mut self.ocr_job {
            job.record(path, result);
            if result.is_ok() {
                self.batch_engine = engine;
            }
        }
    }

    fn complete_ocr(&mut self, pages: review::Pages, checkpoint_error: Option<String>) {
        self.refresh_retry_pending();
        if self.retry_pending {
            self.pending_output = None;
        }
        let checkpoint = self.checkpoint_path.as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_default();
        if pages.is_empty() {
            self.status = format!("No pages completed. Retry pending pages. Checkpoint: {checkpoint}");
        } else {
            let review = review::Review::new(pages, self.batch_csv, self.batch_engine);
            let output = if self.review_after_ocr { String::new() } else { review.output() };
            self.review = self.review_after_ocr.then_some(review);
            self.finish_ocr(output);
            if let Some(job) = self.ocr_job.as_ref().filter(|_| self.retry_pending) {
                self.status = format!(
                    "Partial OCR: {}/{} pages completed. Retry pending pages. Checkpoint: {checkpoint}",
                    job.completed.len(), job.paths.len()
                );
            }
        }
        if let Some(error) = checkpoint_error {
            self.status.push_str(&format!(" Checkpoint update failed: {error}"));
        }
    }

    fn ocr_elapsed_at(&self, now: Instant) -> Option<Duration> {
        self.ocr_started_at
            .map(|started| now.saturating_duration_since(started))
            .or(self.last_ocr_duration)
    }

    fn stop_ocr_timer(&mut self, finished: Instant) {
        if let Some(started) = self.ocr_started_at.take() {
            self.last_ocr_duration = Some(finished.saturating_duration_since(started));
        }
    }

    // Refresh when the batch stops. Building the list on every repaint slows large chapters.
    fn refresh_retry_pending(&mut self) {
        self.retry_pending = self.ocr_job.as_ref().is_some_and(|job| !job.pending().is_empty());
    }

    fn recover_disconnected_worker(&mut self, disconnected: bool) {
        if disconnected && self.receiver.take().is_some() {
            self.refresh_retry_pending();
            self.stop_ocr_timer(Instant::now());
            self.cancel.store(true, Ordering::Relaxed);
            self.pending_output = None;
            log::error(format!("Worker stopped unexpectedly; completed checkpoint: {}", self.checkpoint_path.as_ref().map(|p| log::name(p)).unwrap_or_default()));
            self.status = format!(
                "Worker stopped unexpectedly. Start is available again. Completed OCR checkpoint: {}",
                self.checkpoint_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default()
            );
        }
    }

    fn render_ocr_settings(&mut self, ctx: &egui::Context) {
        if !self.settings {
            return;
        }
        let mut open = true;
        egui::Window::new(tr("OCR Configuration")).open(&mut open).show(ctx, |ui| {
            let previous = self.settings_engine;
            ui.label(tr("Configure engine"));
            let configured = self.selectable_engines();
            ui.horizontal(|ui| {
                original_ui::engine_picker(ui, &mut self.settings_engine, "settings_engine", &configured);
                let missing = Engine::OPTIONS.into_iter()
                    .filter(|engine| engine.provider().is_some() && !configured.contains(engine));
                if missing.clone().next().is_some() {
                    ui.menu_button(tr("Add OCR provider…"), |ui| {
                        for engine in missing {
                            if ui.button(engine.label()).clicked() {
                                self.settings_engine = engine;
                                ui.close();
                            }
                        }
                    });
                }
            });
            if previous != self.settings_engine {
                self.key_draft.zeroize();
                self.settings_message.clear();
            }
            let Some(provider) = self.settings_engine.provider() else {
                if self.settings_engine == Engine::OneOcr {
                    ui.label("Offline OCR from Windows Snipping Tool. Uses the shared balloon detector.");
                    ui.label(if oneocr::ready() { "OneOCR ready." } else { oneocr::UNAVAILABLE });
                    return;
                }
                if self.settings_engine == Engine::PaddleOcr {
                    ui.label("Offline PaddleOCR v5 (ocr-rs + MNN). Chinese, English and Japanese; no API key.");
                    let folder = paddle::folder(&self.config.paddle_folder);
                    ui.label(folder.display().to_string());
                    ui.label(if paddle::ready(&folder) { "Models ready." } else { "Models missing: detection, recognition or dictionary." });
                    if ui.button("Select PaddleOCR model folder…").clicked()
                        && let Some(dir) = rfd::FileDialog::new().set_directory(&folder).pick_folder()
                    { self.config.paddle_folder = dir.to_string_lossy().into_owned(); }
                    ui.label("Save the profile to keep its model folder. Uses about 70% of logical cores; this is not a strict CPU cap.");
                    return;
                }
                if self.settings_engine == Engine::Hayai {
                    ui.label("Offline Hayai OCR v2.5 Nova (candle, CPU). Reads the boxes found by the local detector; no API key.");
                    let folder = hayai::folder(&self.config.hayai_folder);
                    ui.label(folder.display().to_string());
                    ui.label(if hayai::ready(&folder) { "Model ready." } else { "Model missing: config.json, model.safetensors or tokenizer.json." });
                    if ui.button("Select Hayai OCR model folder…").clicked()
                        && let Some(dir) = rfd::FileDialog::new().set_directory(&folder).pick_folder()
                    { self.config.hayai_folder = dir.to_string_lossy().into_owned(); }
                    ui.label("Save the profile to keep its model folder. Uses about 70% of logical cores; this is not a strict CPU cap.");
                    return;
                }
                ui.label("Offline Japanese OCR. The detector and MangaOCR run locally.");
                ui.label(self.manga_dir.display().to_string());
                if ui.button("Select model folder…").clicked()
                    && let Some(dir) = rfd::FileDialog::new().set_directory(&self.manga_dir).pick_folder()
                { self.manga_dir = dir; }
                return;
            };
            ui.label(if self.keys.contains_key(&provider) { "API key saved for this Windows account." } else { "No API key saved." });
            ui.add(egui::TextEdit::singleline(&mut *self.key_draft).password(true).hint_text("Enter a new API key"));
            ui.horizontal(|ui| {
                if ui.add_enabled(!self.key_draft.trim().is_empty(), egui::Button::new("Save encrypted key")).clicked() {
                    match ProtectedKey::path(provider).and_then(|path| ProtectedKey::save(&path, provider, &self.key_draft)) {
                        Ok(key) => {
                            self.keys.insert(provider, key);
                            self.key_draft.zeroize();
                            self.settings_message = format!("{} key saved.", provider.label());
                        }
                        Err(error) => self.settings_message = format!("Could not save API key: {error}"),
                    }
                }
                if ui.add_enabled(self.keys.contains_key(&provider), egui::Button::new("Remove saved key")).clicked() {
                    match ProtectedKey::path(provider).and_then(|path| ProtectedKey::remove(&path)) {
                        Ok(()) => {
                            self.keys.remove(&provider);
                            self.key_draft.zeroize();
                            self.settings_message = format!("{} key removed.", provider.label());
                        }
                        Err(error) => self.settings_message = format!("Could not remove API key: {error}"),
                    }
                }
            });
            ui.label(tr("Model for the current profile"));
            ui.horizontal(|ui| {
                ui.text_edit_singleline(self.config.model_mut(provider));
                if ui.add_enabled(provider.model_configured(self.config.model(provider)),
                    egui::Button::new(tr("Save model"))).clicked()
                {
                    match Profiles::path().and_then(|path| self.save_ocr_model(provider, &path)) {
                        Ok(()) => {
                            log::info(format!("{} OCR model saved for profile {}", provider.label(), self.profiles.selected));
                            self.settings_message = tr("OCR model saved for this profile.").into();
                        }
                        Err(error) => {
                            log::error(format!("save {} OCR model for profile {}: FAILED - {error}", provider.label(), self.profiles.selected));
                            self.settings_message = format!("{} {error}", tr("Could not save OCR model."));
                        }
                    }
                }
            });
            if provider == Provider::Zai {
                ui.label(tr("Default Z.AI vision model: glm-4.6v-flash."));
            }
            ui.label(tr("OCR sends images to the selected provider."));
            if !self.settings_message.is_empty() { ui.label(&self.settings_message); }
        });
        self.settings = open;
        if !open {
            self.key_draft.zeroize();
            self.settings_message.clear();
        }
    }

    fn start_box_ocr(&mut self, ctx: &egui::Context) {
        let Some(request) = self.review.as_mut().and_then(review::Review::take_request) else {
            return;
        };
        let remote = self.remote_settings(request.engine);
        let review = self.review.as_mut().unwrap();
        let remote = match remote {
            Ok(remote) => remote,
            Err(error) => {
                review.message = error;
                return;
            }
        };
        let folder = match request.engine {
            Engine::PaddleOcr => paddle::folder(&self.config.paddle_folder),
            Engine::Hayai => hayai::folder(&self.config.hayai_folder),
            _ => self.manga_dir.clone(),
        };
        let engine = request.engine;
        let options = ocr::TranscriptionOptions::from(&self.config);
        let worker = self
            .box_worker
            .get_or_insert_with(ocr::BoxWorker::new)
            .clone();
        review.launch_ocr(ctx, request, move |crop, (width, height)| {
            worker.recognize(crop, folder, remote, options.for_page(width, height), engine)
        });
    }
}
impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        let mut events = Vec::new();
        let mut disconnected = false;
        if let Some(receiver) = &self.receiver {
            loop {
                match receiver.try_recv() {
                    Ok(event) => events.push(event),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
        for event in events {
            match event {
                Event::DetectorDevice(device) => self.detector_device = Some(device),
                Event::PageResult(path, result, engine) => self.record_page(&path, &result, engine),
                Event::Cleaned(result) => {
                    self.receiver = None;
                    if self.cancel.load(Ordering::Relaxed) {
                        self.status = "Cancelled. No cleaning output published.".into();
                        continue;
                    }
                    match result {
                        Ok(batch) => {
                            self.show_process_report(batch
                                .pages
                                .iter()
                                .map(|page| page.report.as_str())
                                .collect::<Vec<_>>()
                                .join("\n"));
                            if self.review_cleaning_on_completion {
                                self.cleaning_review = Some(cleaner::Review::new(batch));
                                self.status = "Cleaning complete. Review before saving.".into();
                            } else {
                                self.status = match batch.commit() {
                                    Ok(path) => {
                                        format!("Cleaning output saved: {}", path.display())
                                    }
                                    Err(error) => {
                                        format!("Could not save cleaning output: {error:#}")
                                    }
                                };
                            }
                        }
                        Err(error) => self.status = error,
                    }
                }
                Event::Detected(index, result) => {
                    match result {
                        Ok(result) => {
                            self.selected = Some(index);
                            self.status = format!(
                                "Local detector: {} text boxes. Select Cleaning to clean uniform backgrounds.",
                                result.boxes.len()
                            );
                            self.show_process_report(result
                                .boxes
                                .iter()
                                .map(|b| format!("{:?}  {:.3}  class {}", b.xyxy, b.score, b.class))
                                .collect::<Vec<_>>()
                                .join("\n"));
                            self.preview = Some(preview::ImagePreview::new(
                                ctx, image::DynamicImage::ImageRgba8(result.preview), 1600,
                            ));
                            self.layout.preview = true;
                        }
                        Err(error) => self.status = format!("Local detector failed: {error}"),
                    }
                    self.receiver = None;
                }
                Event::Progress(done, total) => {
                    self.status = format!("Images Processed: {done} / {total}")
                }
                Event::Done(result, checkpoint_error, finished, pause_reason) => {
                    self.stop_ocr_timer(finished);
                    match result {
                        Ok(pages) => {
                            self.complete_ocr(pages, checkpoint_error);
                            if let Some(reason) = pause_reason {
                                self.status = format!("Remote OCR paused ({reason}). {}", self.status);
                            }
                        }
                        Err(error) => {
                            self.status = error;
                            self.pending_output = None;
                        }
                    }
                    self.receiver = None;
                }
            }
        }
        self.recover_disconnected_worker(disconnected);
        let drops = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect::<Vec<_>>()
        });
        self.poll_import(ctx);
        self.import_images(drops, ctx);
        original_ui::render(self, ctx);
        self.poll_preview(ctx);
        self.render_review(ctx);
        self.render_cleaning_review(ctx);
        self.render_ocr_settings(ctx);
        #[cfg(windows)]
        self.gpu_support.show(ctx);
        self.log_window.show(ctx);
        if let Some(mut name) = self.new_profile.take() {
            let dialog = egui::Modal::new(egui::Id::new("new_ocr_profile")).show(ctx, |ui| {
                ui.heading(tr("New Profile"));
                ui.label(tr("Copy the current OCR settings into a named profile."));
                ui.text_edit_singleline(&mut name);
                if !self.new_profile_error.is_empty() {
                    ui.label(&self.new_profile_error);
                }
                ui.horizontal(|ui| (ui.button(tr("Create")).clicked(), ui.button(tr("Cancel")).clicked()))
                    .inner
            });
            let (create, cancel) = dialog.inner;
            if create {
                if let Err(error) = self.create_profile(&name) {
                    self.new_profile_error = error.to_string();
                    log::error(format!("Profile creation failed: {error}"));
                    self.new_profile = Some(name);
                }
            } else if !cancel && !dialog.should_close() {
                self.new_profile = Some(name);
            }
        }
    }
}

fn detector_device_reporter(sender: &mpsc::Sender<Event>, ctx: &egui::Context) -> impl Fn(String) + Send + Sync + 'static {
    let sender = sender.clone();
    let ctx = ctx.clone();
    move |device| {
        let _ = sender.send(Event::DetectorDevice(device));
        ctx.request_repaint();
    }
}

fn app_icon() -> std::sync::Arc<egui::IconData> {
    static ICON: std::sync::OnceLock<std::sync::Arc<egui::IconData>> = std::sync::OnceLock::new();
    ICON.get_or_init(|| {
        let image = image::load_from_memory(include_bytes!("../assets/tamt.png"))
            .expect("invalid built-in logo")
            .thumbnail(256, 256)
            .into_rgba8();
        let (width, height) = image.dimensions();
        std::sync::Arc::new(egui::IconData {
            rgba: image.into_raw(),
            width,
            height,
        })
    })
    .clone()
}

fn main() -> eframe::Result {
    let args: Vec<_> = std::env::args_os().collect();
    runtime::attach_cli_console(&args);
    runtime::install_panic_hook();
    log::info("Application started: Lasda Cleaner Rust");
    if args.get(1).is_some_and(|arg| arg == "--one-ocr") {
        let result = (|| -> anyhow::Result<String> {
            anyhow::ensure!(args.len() == 3, "Usage: lasda-rust --one-ocr IMAGE");
            let image = crate::input_image::open(std::path::Path::new(&args[2]))?.into_rgb8();
            let model = oneocr::OneOcr::load()?;
            reader::CropReader::read(&model, &image, false, &AtomicBool::new(false))
        })();
        match result {
            Ok(text) => println!("{text}"),
            Err(error) => {
                eprintln!("{error:#}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }
    if args.get(1).is_some_and(|x| x == "--paddle-ocr") {
        if args.len() != 4 {
            eprintln!("Usage: lasda-rust --paddle-ocr MODEL_FOLDER IMAGE");
            std::process::exit(2);
        }
        let folder = std::path::Path::new(&args[2]);
        let path = std::path::Path::new(&args[3]);
        let result = paddle::PaddleOcr::load(folder).and_then(|model| {
            let cancel = AtomicBool::new(false);
            if let Some(layout_model) = folder.parent()
                .map(|parent| parent.join("comictextdetector.pt.onnx"))
                .filter(|path| path.is_file())
            {
                let profile = OcrProfile::default();
                let detector = detector::Detector::load_for_profile(&layout_model, &profile, 1)?;
                return review::local_blocks(path, &detector, &model, &profile, &cancel);
            }
            let image = crate::input_image::open(path)?;
            model.page_blocks(
                &image,
                profile::ReadingOrder::Manga,
                &cancel,
            )
        });
        match result {
            Ok(blocks) => {
                for block in blocks {
                    println!("{}", block.text);
                }
            }
            Err(error) => {
                eprintln!("{error:#}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }
    if args.get(1).is_some_and(|x| x == "--hayai-ocr") {
        if args.len() != 4 {
            eprintln!("Usage: lasda-rust --hayai-ocr MODEL_FOLDER IMAGE");
            std::process::exit(2);
        }
        let result = hayai::HayaiOcr::load(std::path::Path::new(&args[2])).and_then(|model| {
            let image = crate::input_image::open(&args[3])?.into_rgb8();
            model.extract_with_furigana(&image, &AtomicBool::new(false))
        });
        match result {
            Ok(text) => println!("{text}"),
            Err(error) => {
                eprintln!("{error:#}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }
    if args.get(1).is_some_and(|x| x == "--manga-ocr") {
        if args.len() < 4 {
            eprintln!("Usage: lasda-rust --manga-ocr MODEL_FOLDER IMAGE [IMAGE ...]");
            std::process::exit(2);
        }
        let workers = std::env::var("LASDA_MANGAOCR_THREADS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or_else(|| OcrProfile::default().manga_workers());
        let result = manga::MangaOcr::load_with_workers(std::path::Path::new(&args[2]), workers).and_then(|model| {
            let cancel = AtomicBool::new(false);
            reader::map_crops(model.crop_pool(), usize::MAX, args[3..].iter().collect(), |path| {
                model.extract(std::path::Path::new(path), &cancel)
            })
        });
        match result {
            Ok(texts) => {
                for text in texts {
                    println!("{text}");
                }
            }
            Err(error) => {
                eprintln!("{error:#}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }
    if args.get(1).is_some_and(|x| x == "--detect") {
        if args.len() != 5 {
            eprintln!("Usage: lasda-rust --detect MODEL.onnx INPUT OUTPUT.png");
            std::process::exit(2);
        }
        let mut profile = OcrProfile::default();
        // LASDA_DETECTOR_ENGINE="Comic Text Segmenter" treats MODEL.onnx as the segmenter model.
        if let Ok(engine) = std::env::var("LASDA_DETECTOR_ENGINE") {
            profile.settings.insert(detector::DETECTOR_ENGINE.into(), engine);
            profile.settings.insert(detector::SEGMENTER_PATH.into(), args[2].to_string_lossy().into_owned());
        }
        let requested_device = std::env::var("LASDA_DETECTOR_DEVICE").ok();
        if let Some(device) = &requested_device {
            profile.settings.insert(detector::DETECTOR_DEVICE.into(), device.clone());
        }
        let result = detector::Detector::load_for_profile(std::path::Path::new(&args[2]), &profile, 1)
            .and_then(|m| {
                let result = m.detect(std::path::Path::new(&args[3]), &profile)?;
                if requested_device.is_some() {
                    eprintln!("Detector backend: {}", m.device_name());
                }
                Ok(result)
            })
            .and_then(|r| {
                r.preview.save(&args[4])?;
                println!("Detected {} boxes", r.boxes.len());
                for b in r.boxes {
                    println!("{:?} {:.3} class={}", b.xyxy, b.score, b.class);
                }
                Ok(())
            });
        if let Err(error) = result {
            eprintln!("{error:#}");
            std::process::exit(1);
        }
        return Ok(());
    }
    log::info(format!(
        "CPU threads available: {}; automatic MangaOCR workers: {}",
        profile::cpu_threads(),
        OcrProfile::default().manga_workers()
    ));
    std::thread::spawn(oneocr::detect_runtime);
    eframe::run_native(
        "Lasda Cleaner — Rust",
        eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_icon(app_icon())
                .with_inner_size([1280.0, 680.0])
                .with_min_inner_size([1000.0, 600.0]),
            ..Default::default()
        },
        Box::new(|cc| {
            original_ui::configure(&cc.egui_ctx);
            #[cfg(windows)]
            directml::start_adapter_discovery(cc.egui_ctx.clone());
            let mut app = App::default();
            crate::locale::load();
            app.load_profiles();
            app.load_keys();
            Ok(Box::new(app))
        }),
    )
}

#[cfg(test)]
mod ui_regressions {
    #[test]
    fn save_ocr_model_persists_only_that_provider_for_the_active_profile() {
        let mut app = App::default();
        app.profiles.insert_new("Manga", app.config.clone()).unwrap();
        let saved_order = app.config.order;
        app.config.order = profile::ReadingOrder::Comic;
        *app.config.model_mut(Provider::Gemini) = " gemini-3.5-flash-lite ".into();
        *app.config.model_mut(Provider::Zai) = "unsaved-zai-edit".into();

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profiles.json");
        app.save_ocr_model(Provider::Gemini, &path).unwrap();
        let reloaded = Profiles::load(&path).unwrap();
        assert_eq!(reloaded.selected, "Manga");
        assert_eq!(reloaded.items["Manga"].model(Provider::Gemini), "gemini-3.5-flash-lite");
        assert_eq!(reloaded.items["Manga"].model(Provider::Zai), ocr::ZAI_DEFAULT_MODEL);
        assert_eq!(reloaded.items["Manga"].order, saved_order);
        assert_eq!(reloaded.items["Default"].model(Provider::Gemini), "gemini-flash-latest");
        assert_eq!(app.config.model(Provider::Gemini), "gemini-3.5-flash-lite");
        assert_eq!(app.config.order, profile::ReadingOrder::Comic);
    }

    use super::*;

    #[test]
    fn ocr_timer_tracks_a_run_and_keeps_its_completed_duration() {
        let start = Instant::now();
        let mut app = App::default();
        assert_eq!(app.ocr_elapsed_at(start), None);
        app.ocr_started_at = Some(start);
        assert_eq!(app.ocr_elapsed_at(start + Duration::from_secs(3)), Some(Duration::from_secs(3)));
        app.stop_ocr_timer(start + Duration::from_secs(7));
        let later = start + Duration::from_secs(10);
        assert_eq!(app.ocr_elapsed_at(later), Some(Duration::from_secs(7)));
        app.ocr_started_at = Some(later);
        assert_eq!(app.ocr_elapsed_at(later), Some(Duration::ZERO));
    }

    #[test]
    fn disconnected_worker_releases_start_without_erasing_completed_text() {
        let (sender, receiver) = mpsc::channel();
        drop(sender);
        let mut app = App {
            receiver: Some(receiver),
            text: "Completed page".into(),
            pending_output: Some("unused.txt".into()),
            ..Default::default()
        };
        assert!(matches!(
            app.receiver.as_ref().unwrap().try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        ));
        app.recover_disconnected_worker(true);
        assert!(app.receiver.is_none());
        assert!(app.pending_output.is_none());
        assert_eq!(app.text, "Completed page");
    }

    #[test]
    fn cleaning_output_checkboxes_toggle_and_survive_profile_reload() {
        let ctx = egui::Context::default();
        let mut app = App::default();
        let mut frame = |events| {
            let mut input = frame_input();
            input.events = events;
            ctx.run(input, |ctx| original_ui::render(&mut app, ctx))
        };
        let _ = frame(vec![]);
        for label in ["Cleaned Image", "Mask", "Isolated Text"] {
            let output = frame(vec![]);
            let pos = output
                .shapes
                .iter()
                .find_map(|shape| {
                    if let egui::Shape::Text(text) = &shape.shape
                        && text.galley.text() == label
                    {
                        Some(text.pos + text.galley.rect.center().to_vec2())
                    } else {
                        None
                    }
                })
                .expect("checkbox label missing");
            let button = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            let _ = frame(vec![egui::Event::PointerMoved(pos), button(true)]);
            let _ = frame(vec![button(false)]);
        }
        let _ = frame(vec![]);
        let expected = profile::CleaningOutput {
            cleaned_image: false,
            mask: false,
            isolated_text: true,
        };
        assert_eq!(app.config.cleaning_output, expected);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profiles.json");
        let mut profiles = Profiles::default();
        profiles.insert_new("Outputs", app.config).unwrap();
        profiles.save(&path).unwrap();
        let restored = Profiles::load(&path).unwrap();
        assert_eq!(restored.items["Outputs"].cleaning_output, expected);
        assert_eq!(
            restored.items["Default"].cleaning_output,
            profile::CleaningOutput::default()
        );
    }

    #[test]
    fn paddle_visibility_and_profile_follow_local_model_files() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = App::default();
        app.config.paddle_folder = dir.path().to_string_lossy().into_owned();
        app.config.engine = Engine::PaddleOcr;
        assert!(!app.available_engines().contains(&Engine::PaddleOcr));
        for name in [
            "PP-OCRv5_mobile_det_fp16.mnn",
            "PP-OCRv5_mobile_rec_fp16.mnn",
            "ppocr_keys_v5.txt",
        ] {
            std::fs::write(dir.path().join(name), [0]).unwrap();
        }
        assert!(app.available_engines().contains(&Engine::PaddleOcr));
        assert!(app.remote_settings(Engine::PaddleOcr).unwrap().is_none());
        let restored: OcrProfile =
            serde_json::from_str(&serde_json::to_string(&app.config).unwrap()).unwrap();
        assert_eq!(restored, app.config);
        std::fs::remove_file(dir.path().join("ppocr_keys_v5.txt")).unwrap();
        assert!(!app.available_engines().contains(&Engine::PaddleOcr));
    }

    #[test]
    fn hayai_visibility_and_profile_follow_local_model_files() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = App::default();
        app.config.hayai_folder = dir.path().to_string_lossy().into_owned();
        app.config.engine = Engine::Hayai;
        assert!(!app.available_engines().contains(&Engine::Hayai));
        for name in hayai::FILES {
            std::fs::write(dir.path().join(name), [0]).unwrap();
        }
        assert!(app.available_engines().contains(&Engine::Hayai));
        assert!(app.remote_settings(Engine::Hayai).unwrap().is_none());
        let restored: OcrProfile =
            serde_json::from_str(&serde_json::to_string(&app.config).unwrap()).unwrap();
        assert_eq!(restored, app.config);
        std::fs::remove_file(dir.path().join("tokenizer.json")).unwrap();
        assert!(!app.available_engines().contains(&Engine::Hayai));
    }

    #[test]
    fn profiles_saved_before_hayai_still_load() {
        let old = r#"{"engine":"PaddleOcr","order":"Manga","paddle_folder":"D:/p","notes":"n"}"#;
        let profile: OcrProfile = serde_json::from_str(old).unwrap();
        assert_eq!(profile.engine, Engine::PaddleOcr);
        assert!(profile.hayai_folder.is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn only_configured_engines_are_available_after_key_reload() {
        let dir = tempfile::tempdir().unwrap();
        let gemini_path = dir.path().join("gemini.dpapi");
        let mut app = App::default();
        assert_eq!(app.available_engines(), [Engine::MangaOcr]);
        assert!(app.remote_settings(Engine::Gemini).is_err());

        let fake_key = "synthetic-key-for-local-dpapi-test";
        ProtectedKey::save(&gemini_path, Provider::Gemini, fake_key).unwrap();
        let stored = std::fs::read(&gemini_path).unwrap();
        assert!(
            !stored
                .windows(fake_key.len())
                .any(|bytes| bytes == fake_key.as_bytes())
        );
        assert!(ProtectedKey::load(&gemini_path, Provider::Zai).is_err());
        app.keys.insert(
            Provider::Gemini,
            ProtectedKey::load(&gemini_path, Provider::Gemini)
                .unwrap()
                .unwrap(),
        );
        assert_eq!(app.available_engines(), [Engine::MangaOcr, Engine::Gemini]);
        assert!(app.selectable_engines().contains(&Engine::Gemini));
        assert!(!app.selectable_engines().contains(&Engine::Zai));
        assert_eq!(
            &*app.remote_settings(Engine::Gemini).unwrap().unwrap().1,
            fake_key
        );

        app.config.gemini_model.clear();
        assert_eq!(app.available_engines(), [Engine::MangaOcr]);
        assert!(app.remote_settings(Engine::Gemini).is_err());

        ProtectedKey::remove(&gemini_path).unwrap();
        app.keys.remove(&Provider::Gemini);
        assert!(ProtectedKey::load(&gemini_path, Provider::Gemini).unwrap().is_none());

        let zai_path = dir.path().join("zai.dpapi");
        ProtectedKey::save(&zai_path, Provider::Zai, fake_key).unwrap();
        assert!(ProtectedKey::load(&zai_path, Provider::Gemini).is_err());
        app.keys.insert(Provider::Zai, ProtectedKey::load(&zai_path, Provider::Zai).unwrap().unwrap());
        assert_eq!(app.available_engines(), [Engine::MangaOcr, Engine::Zai]);
        let (provider, key, model) = app.remote_settings(Engine::Zai).unwrap().unwrap();
        assert_eq!(provider, Provider::Zai);
        assert_eq!(&*key, fake_key);
        assert_eq!(model, ocr::ZAI_DEFAULT_MODEL);
    }

    fn frame_input() -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 720.0),
            )),
            ..Default::default()
        }
    }

    fn wait_for_import_and_thumbnail(app: &mut App, ctx: &egui::Context) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            let _ = ctx.run(frame_input(), |ctx| {
                app.poll_import(ctx);
                original_ui::render(app, ctx);
            });
            if app.pages.first().is_some_and(|page| page.thumbnail.is_some()) {
                return;
            }
            thread::sleep(Duration::from_millis(5));
        }
        panic!("Thumbnail did not load: {}", app.status);
    }

    #[test]
    fn added_image_has_a_thumbnail_and_color_mode() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("2.png");
        image::GrayImage::from_pixel(48, 96, image::Luma([160]))
            .save(&path)
            .unwrap();
        let ctx = egui::Context::default();
        let mut app = App::default();
        std::fs::copy(&path, dir.path().join("10.png")).unwrap();
        app.import_images(vec![dir.path().to_owned()], &ctx);
        assert!(app.list_locked() && app.pages.is_empty());
        wait_for_import_and_thumbnail(&mut app, &ctx);
        assert!(!app.list_locked());
        assert_eq!(app.pages.len(), 2);
        let page = &app.pages[0];
        assert_eq!(page.path.file_name(), path.file_name());
        assert_eq!(
            (page.width, page.height, page.color_mode),
            (48, 96, "Grayscale")
        );
        assert_eq!(page.thumbnail.as_ref().unwrap().size(), [32, 64]);
        if let Some(sample) = std::env::var_os("LASDA_UI_SAMPLE") {
            let mut app = App::default();
            app.import_images(vec![PathBuf::from(sample)], &ctx);
            wait_for_import_and_thumbnail(&mut app, &ctx);
            assert_eq!(app.pages.len(), 1, "{}", app.status);
            let page = &app.pages[0];
            assert!(page.thumbnail.is_some());
            println!(
                "{} × {}, {:.2} KiB, {}",
                page.width,
                page.height,
                page.bytes as f64 / 1024.0,
                page.color_mode
            );
        }
    }

    #[test]
    fn empty_checkpoint_has_no_review_and_preserves_pending_pages() {
        let mut app = App::default();
        let path = PathBuf::from("failed-page.png");
        app.restore_checkpoint(
            batch::OcrJob {
                paths: vec![path.clone()],
                completed: vec![],
                failed: vec![(path.clone(), "quota".into())],
            },
            PathBuf::from("checkpoint.json"),
        );
        assert!(app.review.is_none());
        assert!(!app.review_open);
        assert!(app.retry_pending);
        assert_eq!(app.ocr_job.as_ref().unwrap().pending(), [path]);
        assert!(app.status.contains("Source images unavailable: 1"));
    }

    #[test]
    fn restored_failed_page_can_be_removed_before_retry() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("nested");
        std::fs::create_dir(&nested).unwrap();
        let path = nested.join("..").join("page.png");
        image::GrayImage::new(8, 8).save(&path).unwrap();
        let mut app = App::default();
        app.restore_checkpoint(batch::OcrJob {
            paths: vec![path.clone()], completed: vec![], failed: vec![(path, "quota".into())],
        }, dir.path().join("checkpoint.json"));
        app.remove_page(0);
        let job = app.ocr_job.unwrap();
        assert!(!app.retry_pending);
        assert!(job.pending().is_empty() && job.failed.is_empty());
    }

    #[test]
    fn reselecting_failed_preview_retries_when_file_becomes_available() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("page.png");
        let mut page = page_for_test("page.png");
        page.path = path.clone();
        let mut app = App { pages: vec![page], ..App::default() };
        app.layout.preview = true;
        let ctx = egui::Context::default();
        for success in [false, true] {
            if success { image::GrayImage::new(8, 8).save(&path).unwrap(); }
            app.select(0);
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            loop {
                app.poll_preview(&ctx);
                if app.preview_load.is_none() { break; }
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(app.preview.is_some(), success);
            assert_ne!(app.preview_failed, success);
        }
    }

    #[test]
    fn restored_csv_checkpoint_replaces_page_list_and_exports_with_bom() {
        let dir = tempfile::tempdir().unwrap();
        let unrelated = dir.path().join("unrelated.png");
        let page = dir.path().join("chapter.png");
        for path in [&unrelated, &page] {
            image::GrayImage::new(8, 8).save(path).unwrap();
        }
        let canonical = page.canonicalize().unwrap();
        let mut app = App::default();
        app.layout.csv = true;
        app.add(vec![unrelated]);
        app.selected = Some(0);
        app.restore_checkpoint(
            batch::OcrJob {
                paths: vec![page.clone()],
                completed: vec![(page.clone(), vec![review::Block::new(None, "Japanese text".into())])],
                failed: vec![],
            },
            dir.path().join("checkpoint.json"),
        );
        assert_eq!(app.pages.len(), 1);
        assert_eq!(app.pages[0].path, canonical);
        assert_eq!(app.review.as_ref().unwrap().snapshot()[0].0, canonical);
        assert_eq!(app.selected, None);
        assert!(app.review_paused());
        assert!(app.status.contains("Continue review"));
        assert!(app.batch_csv);
        assert!(app.text.is_empty());
        app.finish_review(true);
        let output = dir.path().join("restored.csv");
        app.pending_output = Some(output.clone());
        app.save_pending_output();
        assert!(std::fs::read(output).unwrap().starts_with(b"\xef\xbb\xbfFile,Text\r\n"));
    }

    #[test]
    fn output_replace_is_atomic_and_failure_keeps_pending_path() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("existing.txt");
        std::fs::write(&path, "Longer old contents").unwrap();
        let mut app = App {
            text: "New".into(),
            pending_output: Some(path.clone()),
            ..Default::default()
        };
        app.save_pending_output();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "New");
        assert!(app.pending_output.is_none());
        let failed = dir.path().join("missing-parent/output.txt");
        app.pending_output = Some(failed.clone());
        app.save_pending_output();
        assert_eq!(app.pending_output, Some(failed));
        assert_eq!(std::fs::read_to_string(path).unwrap(), "New");
    }
    fn page_for_test(path: &str) -> Page {
        Page { path: PathBuf::from(path), width: 1, height: 1, bytes: 1, thumbnail: None, color_mode: "", thumbnail_failed: false, thumbnail_load: None }
    }
    #[test]
    fn a_mistaken_image_can_be_removed_and_the_list_cleared() {
        let mut app = App { pages: vec![page_for_test("a.png"), page_for_test("b.png"), page_for_test("c.png")], selected: Some(1), ..App::default() };
        app.remove_selected_page();
        assert_eq!(app.pages.iter().map(|p| p.path.to_string_lossy().into_owned()).collect::<Vec<_>>(), ["a.png", "c.png"]);
        assert!(app.selected.is_none());
        app.remove_selected_page();
        assert_eq!(app.pages.len(), 2, "nothing selected: nothing removed");
        app.ocr_job = Some(batch::OcrJob { paths: vec!["a.png".into(), "c.png".into()], completed: vec![("a.png".into(), vec![])], failed: vec![] });
        app.selected = Some(0);
        app.remove_selected_page();
        assert_eq!(app.ocr_job.as_ref().unwrap().paths, [PathBuf::from("c.png")]);
        assert!(app.ocr_job.as_ref().unwrap().completed.is_empty());
        app.remove_page(7);
        assert_eq!(app.pages.len(), 1, "out-of-range index is ignored");
        app.remove_page(0);
        assert!(app.pages.is_empty());
        app.pages = vec![page_for_test("a.png")];
        app.text = "old chapter".into();
        app.clear_pages();
        assert!(app.pages.is_empty() && app.ocr_job.is_none() && app.text.is_empty());
    }
    #[test]
    fn list_cannot_change_with_a_paused_review_until_it_is_discarded() {
        let dir = tempfile::tempdir().unwrap();
        let new_page = dir.path().join("b.png");
        image::RgbImage::new(2, 2).save(&new_page).unwrap();
        let mut app = App { pages: vec![page_for_test("a.png")], selected: Some(0), ..App::default() };
        app.review = Some(review::Review::new(vec![(PathBuf::from("a.png"), vec![])], false, Engine::MangaOcr));
        app.review_open = true;
        assert!(!app.can_edit_pages());
        app.add(vec![new_page.clone()]);
        app.remove_selected_page();
        assert_eq!(app.pages.len(), 1, "review window open");
        app.finish_review(false);
        assert!(app.review_paused());
        assert!(!app.can_edit_pages());
        app.add(vec![new_page.clone()]);
        app.remove_selected_page();
        app.clear_pages();
        assert_eq!(app.pages.len(), 1, "a paused review owns the pages");
        app.start_ocr(&egui::Context::default(), false);
        assert!(app.status.contains("Finish or continue"));
        app.review_open = false;
        app.discard_review();
        assert!(!app.review_paused() && app.review.is_none());
        assert!(app.can_edit_pages());
        app.remove_selected_page();
        assert!(app.pages.is_empty());
        app.add(vec![new_page]);
        assert_eq!(app.pages.len(), 1);
    }
    #[test]
    fn existing_csv_can_be_paused_without_losing_edits() {
        let mut app = App::default();
        app.open_existing_output(std::path::Path::new("existing.CSV"), "\u{feff}File,Text\r\n");
        assert!(app.review_open && app.batch_csv);
        assert_eq!(app.text, "File,Text\r\n");
        app.text.push_str("page.png,edited\r\n");
        app.finish_review(false);
        assert!(app.review_paused());
        assert!(!app.can_edit_pages());

        app.open_existing_output(std::path::Path::new("other.txt"), "replacement");
        app.retry_ocr(&egui::Context::default());
        assert_eq!(app.text, "File,Text\r\npage.png,edited\r\n");
        assert!(app.receiver.is_none());

        app.layout.save = true;
        app.layout.ocr_output.clear();
        app.start_ocr(&egui::Context::default(), false);
        assert!(app.review_open);
    }

    #[test]
    fn process_reports_invalidate_the_ocr_export() {
        let mut app = App {
            review_finished: true,
            pending_output: Some("old-ocr.txt".into()),
            text: "approved transcription".into(),
            ..App::default()
        };
        app.show_process_report("Detected 3 boxes".into());
        assert_eq!(app.text, "Detected 3 boxes");
        assert!(!app.review_finished);
        assert!(app.pending_output.is_none());
    }

    #[test]
    fn checkpoint_write_failure_leaves_ocr_editable_and_exportable() {
        let dir = tempfile::tempdir().unwrap();
        let image = PathBuf::from("page.png");
        let output = dir.path().join("reviewed.txt");
        let pages = vec![(image.clone(), vec![review::Block::new(None, "recognized".into())])];
        let mut app = App {
            review_after_ocr: true,
            ocr_job: Some(batch::OcrJob {
                paths: vec![image],
                completed: pages.clone(),
                failed: Vec::new(),
            }),
            checkpoint_path: Some(dir.path().join("missing").join("checkpoint.json")),
            pending_output: Some(output.clone()),
            ..App::default()
        };
        app.complete_ocr(pages, Some("checkpoint directory unavailable".into()));
        assert!(app.review_open);
        assert!(app.status.contains("Checkpoint update failed"));
        assert!(!output.exists());

        app.finish_review(true);
        assert!(app.review_finished);
        assert!(app.status.contains("Checkpoint update failed"));
        assert!(std::fs::read_to_string(output).unwrap().contains("recognized"));
    }

    #[test]
    fn finish_button_exports_only_when_an_output_was_requested() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("reviewed.txt");
        for (requested, save, cancel) in [
            (false, false, false), (true, false, false), (false, true, false),
            (true, true, false), (true, true, true),
        ] {
            let ctx = egui::Context::default();
            let mut app = App::default();
            app.layout.save = save;
            app.layout.ocr_output = path.to_string_lossy().into_owned();
            app.pending_output = requested.then(|| path.clone());
            app.finish_ocr("Reviewed text".into());
            let picked = dir.path().join("chosen.txt");
            let mut opened_dialog = false;
            let mut frame = |events| {
                ctx.run(egui::RawInput { events, ..frame_input() }, |ctx| {
                    let action = egui::CentralPanel::default()
                        .show(ctx, |ui| app.review_buttons(ui, |suggested, csv| {
                            assert_eq!(suggested, path);
                            assert!(!csv);
                            opened_dialog = true;
                            (!cancel).then(|| picked.clone())
                        }))
                        .inner;
                    if let Some(finish) = action {
                        app.finish_review(finish);
                    }
                })
            };
            let output = frame(vec![]);
            let pos = output.shapes.iter().find_map(|shape| {
                if let egui::Shape::Text(text) = &shape.shape && text.galley.text() == "Finish" {
                    Some(text.pos + text.galley.rect.center().to_vec2())
                } else {
                    None
                }
            }).expect("Finish button");
            let button = |pressed| egui::Event::PointerButton {
                pos, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE,
            };
            let _ = frame(vec![egui::Event::PointerMoved(pos), button(true)]);
            let _ = frame(vec![button(false)]);
            assert_eq!(opened_dialog, save);
            assert_eq!(app.review_finished, !cancel);
            assert_eq!(app.review_open, cancel);
            assert_eq!(app.text, "Reviewed text");
            assert!(!path.exists());
            assert_eq!(picked.exists(), save && !cancel);
            if save && !cancel {
                assert_eq!(std::fs::read_to_string(&picked).unwrap(), "Reviewed text");
                std::fs::remove_file(&picked).unwrap();
            }
        }
    }

    #[test]
    fn existing_output_respects_save_and_suggests_the_edited_filename() {
        let mut app = App::default();
        let original = std::path::Path::new("chapter/edited.csv");
        app.open_existing_output(original, "File,Text");
        assert!(app.review_output_path().is_none());
        app.layout.save = true;
        assert_eq!(app.review_output_path().as_deref(), Some(original));
    }

    #[test]
    fn finishing_a_review_leaves_no_continue_review_state() {
        let mut app = App { review_after_ocr: true, ..App::default() };
        app.finish_ocr("draft".into());
        app.finish_review(true);
        assert!(app.review.is_none() && app.review_finished && !app.review_paused());
    }
    #[test]
    fn process_lists_every_local_engine_and_start_reports_the_missing_folder_without_a_dialog() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = App { pages: vec![page_for_test("a.png")], manga_dir: dir.path().join("manga"), ..App::default() };
        app.config.paddle_folder = dir.path().join("paddle").display().to_string();
        app.config.hayai_folder = dir.path().join("hayai").display().to_string();
        assert_eq!(app.selectable_engines(), [Engine::MangaOcr, Engine::PaddleOcr, Engine::Hayai, Engine::OneOcr]);
        assert!(!app.available_engines().contains(&Engine::Hayai), "review still lists only usable engines");
        for (engine, name) in [(Engine::PaddleOcr, "paddle"), (Engine::Hayai, "hayai"), (Engine::MangaOcr, "manga")] {
            app.config.engine = engine;
            app.start_ocr(&egui::Context::default(), false);
            assert!(!app.settings, "no configuration window for {name}");
            assert!(app.receiver.is_none());
            assert!(app.status.contains("model files not found") && app.status.contains(name), "{}", app.status);
        }
    }
    #[test]
    fn blank_configured_output_is_rejected_before_starting_ocr() {
        let mut app = App::default();
        app.layout.save = true;
        app.layout.ocr_output = "  ".into();
        app.start_ocr(&egui::Context::default(), false);
        assert!(app.receiver.is_none());
        assert!(app.status.contains("output file"));
    }
    #[test]
    #[ignore = "requires the portable Windows runtime, models, and chapter 43"]
    fn gui_oneocr_batch_splits_chapter43_and_keeps_short_dialogue() {
        let folder = PathBuf::from(std::env::var_os("LASDA_LAYOUT_CHAPTER").unwrap());
        let models = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        oneocr::detect_runtime();
        assert!(oneocr::ready());
        let mut app = App {
            config: OcrProfile {
                engine: Engine::OneOcr,
                paddle_folder: models.join("paddle-ocr").to_string_lossy().into_owned(),
                ..OcrProfile::default()
            },
            manga_dir: models.join("manga-ocr"),
            ..App::default()
        };
        let later_pages = std::env::var_os("LASDA_LAYOUT_PAGES_16_21").is_some();
        let expected: &[(u32, usize)] = if later_pages {
            &[(16, 11), (21, 9)]
        } else {
            &[(1, 11), (2, 10), (3, 7), (5, 3)]
        };
        let requested: Vec<_> = expected.iter().map(|(n, _)| folder.join(format!("pag_{n:03}.png"))).collect();
        let paths = if std::env::var_os("LASDA_LAYOUT_FULL_CHAPTER").is_some() {
            std::fs::read_dir(&folder).unwrap().map(|entry| entry.unwrap().path())
                .filter(|path| path.extension().is_some_and(|ext| ext == "png")).collect()
        } else {
            requested.to_vec()
        };
        app.add(paths);
        app.start_ocr(&egui::Context::default(), false);
        let receiver = app.receiver.take().unwrap_or_else(|| panic!("{}", app.status));
        let pages = loop {
            match receiver.recv_timeout(Duration::from_secs(120)).unwrap() {
                Event::Done(result, checkpoint_error, ..) => {
                    assert!(checkpoint_error.is_none());
                    break result.unwrap();
                }
                _ => continue,
            }
        };
        let job = batch::OcrJob::load(app.checkpoint_path.as_deref().unwrap()).unwrap();
        assert!(job.failed.is_empty(), "{:?}", job.failed);
        assert_eq!(pages.len(), app.pages.len());
        for (path, &(number, expected_count)) in requested.iter().zip(expected) {
            let (_, blocks) = pages.iter().find(|(page, _)| page.file_name() == path.file_name()).unwrap();
            assert_eq!(blocks.len(), expected_count, "page {number}");
            if number == 2 {
                assert!(blocks.iter().any(|block| block.text.trim_matches(|c: char| !c.is_ascii_alphabetic()).eq_ignore_ascii_case("EH")));
            }
            let phrases: &[&str] = match number {
                16 => &["LUCAS", "LABYRINTH", "FOR MAGIC", "SIX MONTHS"],
                21 => &["SHE WIELDS", "FOOLISH", "DANGER", "HMPH"],
                _ => &[],
            };
            let positions: Vec<_> = phrases.iter().map(|phrase| {
                let found: Vec<_> = blocks.iter().enumerate()
                    .filter(|(_, block)| block.text.to_ascii_uppercase().contains(phrase)).collect();
                assert_eq!(found.len(), 1, "page {number}: {phrase}");
                found[0].0
            }).collect();
            assert!(positions.windows(2).all(|pair| pair[0] < pair[1]), "page {number}: {positions:?}");
        }
    }

    #[test]
    #[ignore = "requires Raw.rar pages, MangaOCR, Comic Text Segmenter and the Windows runtime"]
    fn gui_segmenter_keeps_manga_regions_and_recovers_page_two_text() {
        let folder = PathBuf::from(std::env::var_os("LASDA_SEGMENTER_AUDIT").unwrap());
        let models = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let mut app = App {
            config: OcrProfile {
                engine: Engine::MangaOcr,
                order: profile::ReadingOrder::Manga,
                ..OcrProfile::default()
            },
            manga_dir: models.join("manga-ocr"),
            ..App::default()
        };
        app.config.settings.insert(detector::DETECTOR_ENGINE.into(), detector::ENGINE_SEGMENTER.into());
        app.config.settings.insert(profile::READ_FURIGANA.into(), "False".into());
        app.add((1..=12).map(|page| folder.join(format!("{page:03}.jpg"))).collect());
        app.start_ocr(&egui::Context::default(), false);
        let receiver = app.receiver.take().unwrap_or_else(|| panic!("{}", app.status));
        let pages = loop {
            if let Event::Done(result, checkpoint_error, ..) = receiver.recv_timeout(Duration::from_secs(120)).unwrap() {
                assert!(checkpoint_error.is_none());
                break result.unwrap();
            }
        };
        assert_eq!(pages.len(), 12);
        let region = |page: usize, x: std::ops::Range<f32>, y: std::ops::Range<f32>| {
            pages[page - 1].1.iter().filter(|block| block.area.is_some_and(|[l, t, r, b]| {
                x.contains(&((l + r) / 2.0)) && y.contains(&((t + b) / 2.0))
            })).collect::<Vec<_>>()
        };
        for (page, x, y, expected) in [
            (1, 0.10..0.35, 0.54..0.69, 1),
            (2, 0.10..0.38, 0.32..0.46, 1),
            (2, 0.63..0.90, 0.32..0.46, 1),
            (3, 0.16..0.40, 0.57..0.70, 1),
            (4, 0.60..0.91, 0.03..0.29, 2),
            (8, 0.08..0.31, 0.34..0.48, 1),
            (8, 0.63..0.82, 0.50..0.64, 1),
        ] {
            assert_eq!(region(page, x.clone(), y.clone()).len(), expected, "page {page}, {x:?}, {y:?}");
        }
        let recovered = region(2, 0.41..0.54, 0.82..0.98);
        assert_eq!(recovered.len(), 1);
        assert!(recovered[0].text.contains("お金"), "The recovered crop should read the missing text");
        app.complete_ocr(pages, None);
        assert!(app.review.is_some());
    }

    #[test]
    fn review_opens_and_defers_save_until_after_editing() {
        let path = std::env::temp_dir().join(format!("lasda-review-{}.txt", std::process::id()));
        let mut app = App {
            pending_output: Some(path.clone()),
            review_after_ocr: true,
            ..App::default()
        };
        app.finish_ocr("OCR draft".into());
        assert!(app.review_open);
        assert!(!path.exists());
        let ctx = egui::Context::default();
        let output = ctx.run(frame_input(), |ctx| app.render_review(ctx));
        assert!(!output.shapes.is_empty());
        app.text = "OCR reviewed".into();
        app.finish_review(true);
        let saved = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(saved, "OCR reviewed");
    }

    #[test]
    fn main_output_is_published_from_finished_review() {
        let path = PathBuf::from("chapter/001.jpg");
        let ctx = egui::Context::default();
        let mut app = App { review_after_ocr: true, ..App::default() };
        app.complete_ocr(vec![(path.clone(), vec![review::Block::new(None, "Draft".into())])], None);
        assert!(app.text.is_empty());
        app.review = Some(review::Review::new(
            vec![(path, vec![review::Block::new(None, "Corrected".into())])],
            false,
            Engine::MangaOcr,
        ));
        app.finish_review(true);
        let output = ctx.run(frame_input(), |ctx| original_ui::render(&mut app, ctx));
        assert!(output.shapes.iter().any(|shape| {
            matches!(&shape.shape, egui::Shape::Text(text) if text.galley.text().contains("Corrected"))
        }));
        assert_eq!(app.text, "001.jpg:\nCorrected\n");
    }

    #[test]
    fn native_review_close_keeps_edits_without_saving() {
        let dir = tempfile::tempdir().unwrap();
        let output_path = dir.path().join("output.txt");
        let mut app = App {
            review_open: true,
            pending_output: Some(output_path.clone()),
            review: Some(review::Review::new(
                vec![(
                    PathBuf::from("page.jpg"),
                    vec![review::Block::new(None, "Edited OCR".into())],
                )],
                false,
                Engine::MangaOcr,
            )),
            ..App::default()
        };
        let ctx = egui::Context::default();
        ctx.set_embed_viewports(false);
        egui::Context::set_immediate_viewport_renderer(|ctx, mut viewport| {
            assert_eq!(viewport.ids.parent, egui::ViewportId::ROOT);
            assert_ne!(viewport.ids.this, egui::ViewportId::ROOT);
            assert_eq!(viewport.builder.resizable, Some(true));
            assert_eq!(viewport.builder.minimize_button, Some(true));
            assert_eq!(viewport.builder.maximize_button, Some(true));
            assert_eq!(viewport.builder.close_button, Some(true));
            let mut input = frame_input();
            input.viewport_id = viewport.ids.this;
            input
                .viewports
                .entry(viewport.ids.this)
                .or_default()
                .events
                .push(egui::ViewportEvent::Close);
            let _ = ctx.run(input, |child| (viewport.viewport_ui_cb)(child));
        });
        let output = ctx.run(frame_input(), |ctx| app.render_review(ctx));
        assert!(!app.review_open);
        assert!(app.review.as_ref().unwrap().output().contains("Edited OCR"));
        assert!(app.pending_output.is_some());
        assert!(!app.review_finished);
        assert!(!output_path.exists());
        assert!(
            !output.viewport_output[&egui::ViewportId::ROOT]
                .commands
                .contains(&egui::ViewportCommand::Close)
        );
    }
}
