use zeroize::Zeroize;
use crate::*;
use egui::{Align2, Color32, FontId, Rect, Stroke, Vec2};

pub struct LayoutState {
    pub csv: bool,
    pub save: bool,
    pub ocr_output: String,
    section: usize,
    mode: usize,
    pub output: String,
    pub review: bool,
    pub preview: bool,
    confirm_discard_review: bool,
}
impl Default for LayoutState {
    fn default() -> Self {
        Self {
            csv: false,
            save: false,
            ocr_output: ocr_file_name(false).into(),
            section: 0,
            mode: 0,
            output: ".".into(),
            review: true,
            preview: false,
            confirm_discard_review: false,
        }
    }
}

impl LayoutState {
    pub fn cleaning_target(&self) -> Option<PathBuf> {
        let parent = self.output.trim();
        (!parent.is_empty()).then(|| PathBuf::from(parent).join("cleaned"))
    }

    fn set_csv(&mut self, csv: bool) {
        if csv != self.csv && self.ocr_output == ocr_file_name(self.csv) {
            self.ocr_output = ocr_file_name(csv).into();
        }
        self.csv = csv;
    }
}

fn ocr_file_name(csv: bool) -> &'static str {
    if csv { "detected_text.csv" } else { "detected_text.txt" }
}

use crate::locale::tr;

pub fn configure(ctx: &egui::Context) {
    #[cfg(windows)]
    ctx.set_fonts(windows_fonts());
    set_theme(ctx, true);
}

#[cfg(windows)]
fn windows_fonts() -> egui::FontDefinitions {
    let directory = std::env::var_os("WINDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("C:/Windows"))
        .join("Fonts");
    let mut fonts = egui::FontDefinitions::default();
    if let Ok(bytes) = std::fs::read(directory.join("segoeui.ttf")) {
        fonts
            .font_data
            .insert("windows".into(), egui::FontData::from_owned(bytes).into());
        fonts
            .families
            .get_mut(&egui::FontFamily::Proportional)
            .unwrap()
            .insert(0, "windows".into());
    }
    for (name, candidates) in [
        ("japanese", &["msgothic.ttc"][..]),
        ("korean", &["malgun.ttf", "gulim.ttc", "batang.ttc"][..]),
    ] {
        if let Some(bytes) = candidates.iter().find_map(|file| std::fs::read(directory.join(file)).ok()) {
            fonts
                .font_data
                .insert(name.into(), egui::FontData::from_owned(bytes).into());
            for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                fonts
                    .families
                    .entry(family)
                    .or_default()
                    .push(name.into());
            }
        }
    }
    fonts
}
fn set_theme(ctx: &egui::Context, dark: bool) {
    let mut visuals = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    if dark {
        visuals.panel_fill = Color32::from_gray(30);
        visuals.extreme_bg_color = Color32::from_gray(43);
        visuals.faint_bg_color = Color32::from_gray(58);
        visuals.widgets.inactive.weak_bg_fill = Color32::from_gray(43);
        visuals.selection.bg_fill = Color32::from_rgb(39, 92, 120);
    }
    ctx.set_visuals(visuals);
    ctx.style_mut(|s| {
        for size in s.text_styles.values_mut() {
            size.size = 12.0;
        }
        s.spacing.item_spacing = Vec2::new(6.0, 6.0);
        s.spacing.button_padding = Vec2::new(6.0, 2.0);
        s.spacing.interact_size.y = 22.0;
    });
}
fn group<R>(ui: &mut egui::Ui, title: &str, body: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::new()
        .stroke(Stroke::new(
            1.0_f32,
            ui.visuals().widgets.noninteractive.bg_stroke.color,
        ))
        .corner_radius(4)
        .inner_margin(8)
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.label(title);
                ui.add_space(4.0);
                body(ui)
            })
            .inner
        })
        .inner
}
fn add_images(app: &mut App, ctx: &egui::Context) {
    if !app.can_edit_pages() {
        return;
    }
    if let Some(files) = rfd::FileDialog::new()
        .add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp", "tiff"])
        .pick_files()
    {
        app.import_images(files, ctx);
    }
}
pub fn engine_picker(ui: &mut egui::Ui, engine: &mut Engine, id: &str, available: &[Engine]) {
    egui::ComboBox::from_id_salt(id)
        .selected_text(if available.contains(engine) {
            engine.label().to_owned()
        } else {
            format!("{} (unavailable)", engine.label())
        })
        .show_ui(ui, |ui| {
            for &option in available {
                ui.selectable_value(engine, option, option.label());
            }
        });
}

fn edit_profile_field(ui: &mut egui::Ui, config: &mut OcrProfile, field: &profile::Field) {
    let current = config.setting(&field.label);
    let edited = match field.label.as_str() {
        profile::FURIGANA_FORMAT => {
            let mut value = current.to_owned();
            egui::ComboBox::from_id_salt("furigana_format")
                .selected_text(tr(current))
                .show_ui(ui, |ui| {
                    for format in ["Parentheses", "Inline"] {
                        ui.selectable_value(&mut value, format.into(), tr(format));
                    }
                });
            (value != current).then_some(value)
        }
        "Preferred File Type" | "Preferred Mask File Type" => {
            let mut value = current.to_owned();
            egui::ComboBox::from_id_salt("format")
                .selected_text(if value.is_empty() {
                    tr("Same as image")
                } else {
                    &value
                })
                .show_ui(ui, |ui| {
                    if field.label == "Preferred File Type" {
                        ui.selectable_value(&mut value, String::new(), tr("Same as image"));
                    }
                    for format in [".png", ".webp", ".jpg", ".tiff", ".bmp"] {
                        if field.label == "Preferred File Type"
                            || ![".jpg", ".bmp"].contains(&format)
                        {
                            ui.selectable_value(&mut value, format.into(), tr(format));
                        }
                    }
                });
            (value != current).then_some(value)
        }
        "Model Path" => {
            let mut value = current.to_owned();
            ui.add(
                egui::TextEdit::singleline(&mut value)
                    .hint_text(tr("Bundled CTD"))
                    .desired_width(150.0),
            );
            if ui.button(tr("Browse…")).clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter(tr("CTD model"), &["onnx"])
                    .pick_file()
            {
                value = path.to_string_lossy().into_owned();
            }
            (value != current).then_some(value)
        }
        detector::DETECTOR_ENGINE => {
            let initial = if current.eq_ignore_ascii_case(detector::ENGINE_HYBRID) {
                detector::ENGINE_HYBRID
            } else if detector::uses_segmenter(config) {
                detector::ENGINE_SEGMENTER
            } else {
                detector::ENGINE_CTD
            };
            let mut value = initial;
            egui::ComboBox::from_id_salt("detector_engine")
                .selected_text(value)
                .show_ui(ui, |ui| {
                    for engine in [detector::ENGINE_CTD, detector::ENGINE_SEGMENTER, detector::ENGINE_HYBRID] {
                        ui.selectable_value(&mut value, engine, engine);
                    }
                });
            (value != initial).then(|| value.to_owned())
        }
        detector::SEGMENTER_PATH => {
            let mut value = current.to_owned();
            ui.add(
                egui::TextEdit::singleline(&mut value)
                    .hint_text(detector::SEGMENTER_FILE)
                    .desired_width(150.0),
            );
            if ui.button(tr("Browse…")).clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter(tr("Comic Text Segmenter model"), &["onnx"])
                    .pick_file()
            {
                value = path.to_string_lossy().into_owned();
            }
            (value != current).then_some(value)
        }
        "Detector Tiles" => {
            let initial = match current.trim().to_ascii_lowercase().as_str() {
                "on" | "true" | "1" | "yes" => "On",
                "off" | "false" | "0" | "no" => "Off",
                _ => "Auto",
            };
            let mut value = initial;
            egui::ComboBox::from_id_salt("detector_tiles")
                .selected_text(tr(value))
                .show_ui(ui, |ui| {
                    for mode in ["Auto", "On", "Off"] {
                        ui.selectable_value(&mut value, mode, tr(mode));
                    }
                });
            (value != initial).then(|| value.to_owned())
        }
        _ if matches!(field.value.as_str(), "True" | "False") => {
            let mut value = current.eq_ignore_ascii_case("true");
            ui.checkbox(&mut value, "")
                .changed()
                .then(|| value.to_string())
        }
        _ if let Ok(default) = field.value.parse::<i64>() => {
            let mut value = current.parse::<i64>().unwrap_or(default);
            ui.add(egui::DragValue::new(&mut value).range(field.integer_range()))
                .changed()
                .then(|| value.to_string())
        }
        _ if let Ok(default) = field.value.parse::<f64>() => {
            let mut value = current
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .unwrap_or(default);
            let max = if field.label == "Box Overlap Threshold" {
                100.0
            } else {
                10000.0
            };
            ui.add(
                egui::DragValue::new(&mut value)
                    .range(0.0..=max)
                    .speed(0.05)
                    .max_decimals(4),
            )
            .changed()
            .then(|| value.to_string())
        }
        _ => {
            let mut value = current.to_owned();
            ui.add(egui::TextEdit::singleline(&mut value).desired_width(160.0))
                .changed()
                .then_some(value)
        }
    };
    if let Some(value) = edited {
        config.settings.insert(field.label.clone(), value);
    }
}

pub fn render(app: &mut App, ctx: &egui::Context) {
    let can_edit_pages = app.can_edit_pages();
    if can_edit_pages
        && app.selected.is_some()
        && ctx.memory(|memory| memory.focused().is_none())
        && ctx.input(|input| input.key_pressed(egui::Key::Delete))
    {
        app.remove_selected_page();
    }
    egui::TopBottomPanel::top("menu")
        .frame(egui::Frame::new().fill(ctx.style().visuals.panel_fill).inner_margin(6))
        .show(ctx, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button(tr("File"), |ui| {
                    if ui.add_enabled(app.can_edit_pages(),egui::Button::new(tr("Resume OCR checkpoint…"))).clicked() {
                        if let Some(path)=rfd::FileDialog::new().add_filter("OCR checkpoint", &["json"]).pick_file() {
                            match batch::OcrJob::load(&path) {
                                Ok(job)=>{
                                    app.restore_checkpoint(job, path);
                                }
                                Err(error)=>app.status=error,
                            }
                        }
                        ui.close();
                    }
                    if ui.add_enabled(can_edit_pages, egui::Button::new(tr("Add Images…"))).clicked() {
                        add_images(app, ctx);
                        ui.close();
                    }
                    if ui.add_enabled(can_edit_pages, egui::Button::new(tr("Add Folder…"))).clicked() {
                        if let Some(path) = rfd::FileDialog::new().pick_folder() {
                            app.import_images(vec![path], ctx);
                        }
                        ui.close();
                    }
                    if ui.add_enabled(can_edit_pages && app.selected.is_some(), egui::Button::new(tr("Remove Selected Image"))).clicked() {
                        app.remove_selected_page();
                        ui.close();
                    }
                    if ui.add_enabled(can_edit_pages && !app.pages.is_empty(), egui::Button::new(tr("Clear Image List"))).clicked() {
                        app.clear_pages();
                        ui.close();
                    }
                    if ui
                        .add_enabled(
                            app.selected.is_some() && app.can_edit_pages(),
                            egui::Button::new(tr("Detect Text Locally…")),
                        )
                        .clicked()
                    {
                        app.detect_local(ctx);
                        ui.close();
                    }
                    if ui.add_enabled(app.review_finished && app.receiver.is_none() && !app.review_open, egui::Button::new(tr("Save OCR Text…"))).clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .set_file_name(ocr_file_name(app.batch_csv))
                            .save_file()
                        {
                            app.pending_output = Some(p);
                            app.save_pending_output();
                        }
                        ui.close();
                    }
                });
                ui.menu_button(tr("Profile"), |ui| {
                    if ui.button(tr("New Profile…")).clicked() {
                        app.new_profile = Some(String::new());
                        app.new_profile_error.clear();
                        ui.close();
                    }
                });
                ui.menu_button(tr("Settings"), |ui| {
                    ui.menu_button(tr("Language"), |ui| {
                        let current = crate::locale::current();
                        for (value, label) in crate::locale::Language::OPTIONS {
                            if ui.selectable_label(current == value, label).clicked() {
                                crate::locale::select(value);
                                ui.close();
                            }
                        }
                    });
                    #[cfg(windows)]
                    if ui.button(tr("GPU Support…")).clicked() {
                        app.gpu_support.open = true;
                        ui.close();
                    }
                    if ui.button(tr("Configure OCR…")).clicked() {
                        app.settings_engine = app.config.engine;
                        app.settings = true;
                        ui.close();
                    }
                    ui.menu_button(tr("Theme"), |ui| {
                        if ui.button(tr("Light")).clicked() {
                            set_theme(ctx, false);
                        }
                        if ui.button(tr("Dark")).clicked() {
                            set_theme(ctx, true);
                        }
                    });
                });
                ui.menu_button(tr("Help"), |ui| {
                    ui.label(tr("Local text recognition and uniform-background cleaning are available. LaMa reconstruction is pending."));
                });
            });
        });
    egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(tr("Open log")).clicked() { app.log_window.open = true; }
            if let Some(elapsed) = app.ocr_elapsed_at(std::time::Instant::now()) {
                ui.label(egui::RichText::new(ocr_timer_label(elapsed)).monospace());
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(crate::locale::status(&app.status)).wrap());
            });
        });
    });
    let width = ctx.content_rect().width();
    egui::SidePanel::left("original_profile").default_width(width*0.272).width_range(260.0..=600.0).resizable(true).show(ctx,|ui|{
        group(ui,tr("Profile"),|ui|{
            ui.horizontal_wrapped(|ui| {
                let previous = app.profiles.selected.clone();
                egui::ComboBox::from_id_salt("profile_name").width(85.0)
                    .selected_text(&app.profiles.selected).show_ui(ui, |ui| {
                        for name in app.profiles.items.keys() {
                            ui.selectable_value(&mut app.profiles.selected, name.clone(), name);
                        }
                    });
                if app.profiles.selected != previous {
                    app.config = app.profiles.items[&app.profiles.selected].clone();
                    app.status = format!("Active profile: {}", app.profiles.selected);
                    log::info(format!("Profile loaded: {}", app.profiles.selected));
                }
                if ui.button(tr("▣ Save")).clicked() { app.save_profile(); }
                if ui.button(tr("Reset All")).clicked() { app.config = OcrProfile::default(); }
            });
            let sections = profile::sections();
            let height = (ui.available_height() - sections.len() as f32 * 30.0 - 24.0).max(120.0);
            for (index, section) in sections.iter().enumerate() {
                if ui.add_sized([ui.available_width(), 24.0], egui::Button::new(tr(&section.name)).fill(ui.visuals().faint_bg_color)).clicked() {
                    app.layout.section = index;
                }
                if app.layout.section != index { continue; }
                egui::ScrollArea::vertical().id_salt(index).max_height(height).min_scrolled_height(height).show(ui, |ui| {
                    ui.set_min_height(height);
                    if index == 0 {
                        ui.label(tr("About this profile:"));
                        ui.add(egui::TextEdit::multiline(&mut app.config.notes).desired_rows(4).desired_width(ui.available_width()));
                    }
                    if section.fields.iter().all(|field| !field.applies()) {
                        ui.weak(tr("These settings are saved for future use."));
                    }
                    for field in &section.fields {
                        ui.push_id(&field.label, |ui| {
                            ui.add_space(10.0);
                            let help = crate::locale::profile_help(field);
                            if !help.is_empty() { ui.label(help); }
                            ui.horizontal_wrapped(|ui| {
                                ui.label(tr(&field.label));
                                match field.label.as_str() {
                                    "Ocr Engine" => {
                                        let available = app.selectable_engines();
                                        engine_picker(ui, &mut app.config.engine, "profile_engine", &available);
                                    }
                                    "Secondary OCR" => {
                                        let selected = app.config.secondary_engine().map_or(tr("Off"), Engine::label);
                                        let available = app.available_engines();
                                        let primary = app.config.engine;
                                        ui.add_enabled_ui(primary.provider().is_some(), |ui| {
                                            egui::ComboBox::from_id_salt("secondary_ocr")
                                                .selected_text(selected)
                                                .show_ui(ui, |ui| {
                                                    ui.selectable_value(&mut app.config.secondary_ocr, None, tr("Off"));
                                                    for engine in available.into_iter().filter(|&engine| engine != primary) {
                                                        ui.selectable_value(&mut app.config.secondary_ocr, Some(engine), engine.label());
                                                    }
                                                });
                                        });
                                    }
                                    crate::readernet::SETTING => {
                                        use crate::readernet::{LEGACY, READERNET};
                                        let current = if app.config.setting(&field.label) == READERNET {
                                            READERNET
                                        } else {
                                            LEGACY
                                        };
                                        egui::ComboBox::from_id_salt("bubble_sorter")
                                            .selected_text(current)
                                            .show_ui(ui, |ui| {
                                                for sorter in [LEGACY, READERNET] {
                                                    if ui.selectable_label(current == sorter, sorter).clicked() {
                                                        app.config.settings.insert(field.label.clone(), sorter.into());
                                                    }
                                                }
                                            });
                                    }
                                    "Reading Order" => {
                                        use crate::profile::ReadingOrder;
                                        egui::ComboBox::from_id_salt("reading_order")
                                            .selected_text(tr(&format!("{:?}", app.config.order)))
                                            .show_ui(ui, |ui| {
                                                for order in ReadingOrder::OPTIONS {
                                                    ui.selectable_value(&mut app.config.order, order, tr(&format!("{order:?}")));
                                                }
                                            });
                                    }
                                    detector::DETECTOR_DEVICE => {
                                        let current = app.config.setting(&field.label).to_owned();
                                        #[cfg(windows)]
                                        let adapters = crate::directml::adapters();
                                        let mut label = match current.as_str() {
                                            "GPU" => "GPU (preferred adapter)",
                                            saved if saved.starts_with("GPU:") => "Saved GPU unavailable",
                                            _ => current.as_str(),
                                        };
                                        #[cfg(windows)]
                                        if let Some(adapter) = adapters.unwrap_or_default().iter().find(|entry| entry.key == current) {
                                            label = &adapter.label;
                                        } else if adapters.is_none() && current.starts_with("GPU:") {
                                            label = "Checking saved GPU…";
                                        }
                                        egui::ComboBox::from_id_salt("detector_device")
                                            .selected_text(tr(label))
                                            .show_ui(ui, |ui| {
                                                for device in ["Auto", "CPU"] {
                                                    if ui.selectable_label(device == current, tr(device)).clicked() {
                                                        app.config.settings.insert(field.label.clone(), device.into());
                                                    }
                                                }
                                                #[cfg(windows)]
                                                for adapter in adapters.unwrap_or_default() {
                                                    if ui.selectable_label(adapter.key == current, &adapter.label).clicked() {
                                                        app.config.settings.insert(field.label.clone(), adapter.key.clone());
                                                    }
                                                }
                                                #[cfg(windows)]
                                                if adapters.is_none() {
                                                    ui.weak(tr("Detecting graphics adapters…"));
                                                }
                                            });
                                    }
                                    profile::MANGAOCR_WORKERS => {
                                        let workers = app.config.manga_workers();
                                        let requested = app.config.manga_workers_requested();
                                        let label = match requested {
                                            None => format!("{} ({workers})", tr("Auto")),
                                            Some(count) if count == workers => count.to_string(),
                                            Some(count) => format!("{count} {} · {workers} {}", tr("requested"), tr("used")),
                                        };
                                        egui::ComboBox::from_id_salt("manga_workers")
                                            .selected_text(label)
                                            .show_ui(ui, |ui| {
                                                if ui.selectable_label(requested.is_none(), tr("Auto")).clicked() {
                                                    app.config.settings.remove(profile::MANGAOCR_WORKERS);
                                                }
                                                for count in 1..=profile::manga_worker_limit() {
                                                    if ui.selectable_label(requested == Some(count), count.to_string()).clicked() {
                                                        app.config.settings.insert(profile::MANGAOCR_WORKERS.into(), count.to_string());
                                                    }
                                                }
                                            });
                                        ui.weak(format!("{}: {} · {}: {}", tr("Available CPU threads"), profile::cpu_threads(), tr("Worker limit"), profile::manga_worker_limit()));
                                    }
                                    crate::cloudflare_inpaint::TOKEN => {
                                        ui.add(egui::TextEdit::singleline(&mut *app.cloudflare_token_draft)
                                            .password(true).desired_width(155.0));
                                        if ui.add_enabled(!app.cloudflare_token_draft.trim().is_empty(),
                                            egui::Button::new(tr("Save encrypted key"))).clicked()
                                        {
                                            let result = crate::credentials::CloudflareToken::save(&app.cloudflare_token_draft);
                                            app.cloudflare_token_draft.zeroize();
                                            app.status = match result {
                                                Ok(()) => tr("Cloudflare token saved.").into(),
                                                Err(error) => format!("Could not save Cloudflare token: {error}"),
                                            };
                                        }
                                        if ui.button(tr("Remove saved key")).clicked() {
                                            app.cloudflare_token_draft.zeroize();
                                            match crate::credentials::CloudflareToken::path()
                                                .and_then(|path| crate::credentials::ProtectedKey::remove(&path))
                                            {
                                                Ok(()) => app.status = tr("Cloudflare token removed.").into(),
                                                Err(error) => app.status = format!("Could not remove Cloudflare token: {error}"),
                                            }
                                        }
                                    }
                                    _ => edit_profile_field(ui, &mut app.config, field),
                                }
                                if !field.applies() && section.fields.iter().any(profile::Field::applies) {
                                    ui.weak(tr("Saved only")).on_hover_text(tr("This setting is saved and has no effect yet."));
                                }
                            });
                            ui.add_space(12.0);
                        });
                    }
                });
            }
        });
    });
    egui::SidePanel::right("original_output")
        .default_width(width * 0.357)
        .width_range(390.0..=750.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal_top(|ui| {
                group(ui, tr("Process"), |ui| {
                    let button_width = (width * 0.09).clamp(110.0, 155.0);
                    ui.set_width(button_width);
                    if let Some(device) = &app.detector_device {
                        ui.weak(format!("Detector: {device}"));
                    }
                    ui.radio_value(&mut app.layout.mode, 0, tr("Cleaning"));
                    ui.radio_value(&mut app.layout.mode, 1, "OCR");
                    if app.receiver.is_some() && ui.button(tr("Abort")).clicked() {
                        app.cancel.store(true,Ordering::Relaxed);
                        app.status="Cancelling after the current inference step or request…".into();
                    }
                    if app.review_paused() && !app.list_locked() {
                        if ui.button(tr("Continue review")).clicked() { app.review_open = true; }
                        if ui.button(tr("Discard review")).on_hover_text(tr("Throw away the paused review (unsaved edits are lost) so another list can be processed")).clicked() {
                            app.layout.confirm_discard_review = true;
                        }
                    }
                    ui.add_space(20.0);
                    if app.layout.mode==1 && !app.reviewing_existing_output && app.retry_pending
                        && ui.add_enabled(app.can_retry_ocr(),egui::Button::new(tr("Retry pending pages"))).clicked()
                    { app.retry_ocr(ctx); }
                    if ui.add_enabled(app.layout.mode == 1 && app.can_edit_pages(),
                        egui::Button::new(tr("Edit Existing Output")).min_size(Vec2::new(button_width, 22.0))).clicked()
                        && let Some(path) = rfd::FileDialog::new().add_filter("OCR output", &["txt", "csv"]).pick_file()
                    {
                            match std::fs::read_to_string(&path) {
                                Ok(text) => app.open_existing_output(&path, &text),
                                Err(error) => { log::error(format!("read OCR output {}: FAILED - {error}", log::name(&path))); app.status = format!("Could not open {}: {error}", path.display()); },
                            }
                    }
                    let enabled = !app.list_locked() && !app.pages.is_empty() && (app.layout.mode == 1 || !app.review_paused());
                    if ui
                        .add_enabled(enabled, egui::Button::new(tr("▶ Start")).min_size(Vec2::new(button_width, 22.0)))
                        .on_hover_text(if enabled {
                            if app.layout.mode == 0 { "Clean images locally using CTD masks" } else { "OCR all loaded images using the selected local or API engine" }
                        } else {
                            "Select OCR and add images to start."
                        })
                        .clicked()
                    {
                        if app.layout.mode == 0 { app.start_cleaning(ctx); } else { app.start(ctx); }
                    }
                });
                group(ui, tr("Output"), |ui| {
                    ui.set_min_width((ui.available_width() - 16.0).max(180.0));
                    if app.layout.mode == 0 {
                        ui.checkbox(&mut app.config.cleaning_output.cleaned_image, tr("Cleaned Image"));
                        ui.checkbox(&mut app.config.cleaning_output.mask, tr("Mask"));
                        ui.checkbox(&mut app.config.cleaning_output.isolated_text, tr("Isolated Text"));
                        ui.weak(tr("Local cleaning of uniform backgrounds. Review skipped regions in the report."));
                    } else {
                        let mut csv = app.layout.csv;
                        ui.radio_value(&mut csv, false, tr("Plain Text"));
                        ui.radio_value(&mut csv, true, tr("CSV Spreadsheet"));
                        app.layout.set_csv(csv);
                        ui.checkbox(&mut app.layout.save,tr("Save Output")).on_hover_text(tr("Save to this path after Finish. When unchecked, the finished text is available in the output panel and can be exported from File > Save OCR Text."));
                    }
                    if app.layout.mode == 1 { let mut required = true; ui.add_enabled(false, egui::Checkbox::new(&mut required, tr("Review Output"))).on_hover_text("Press Finish in Review before exporting TXT/CSV."); } else { ui.checkbox(&mut app.layout.review, tr("Review Output")); }
                    ui.label(if app.layout.mode == 0 {
                        tr("Parent Directory:")
                    } else {
                        tr("Output File:")
                    });
                    if app.layout.mode==1 {
                        ui.text_edit_singleline(&mut app.layout.ocr_output);
                        if ui.button(tr("Browse…")).clicked() && let Some(p)=rfd::FileDialog::new().set_file_name(ocr_file_name(app.layout.csv)).save_file(){app.layout.ocr_output=p.to_string_lossy().into();}
                    } else {
                        ui.text_edit_singleline(&mut app.layout.output);
                        if ui.button(tr("Browse…")).clicked()
                            && let Some(parent) = rfd::FileDialog::new().pick_folder()
                        { app.layout.output = parent.to_string_lossy().into_owned(); }
                        if let Some(target) = app.layout.cleaning_target() {
                            ui.weak(format!("{}: {}", tr("Cleaning output"), target.display()));
                        }
                    }
                });
            });
            ui.add_space(6.0);
            if let Some(job)=&app.ocr_job
                && !job.failed.is_empty()
            {
                egui::CollapsingHeader::new(format!("{} ({})", tr("Failed OCR pages"), job.failed.len())).show(ui,|ui| {
                    egui::ScrollArea::vertical().max_height(150.0).show(ui,|ui| {
                        for (path,error) in &job.failed {ui.label(format!("{}: {error}",path.display()));}
                    });
                });
            }
            egui::Frame::new()
                .fill(ui.visuals().extreme_bg_color)
                .stroke(Stroke::new(1.0_f32, Color32::GRAY))
                .inner_margin(4)
                .show(ui, |ui| {
                    if app.review_open {
                        output_text(ui, &mut app.text.as_str());
                    } else {
                        output_text(ui, &mut app.text);
                    }
                });
        });
    egui::CentralPanel::default().show(ctx, |ui| {
        if app.pages.is_empty() {
            let r = ui.available_rect_before_wrap();
            let c = r.center();
            ui.painter().text(
                c - Vec2::new(0.0, 55.0),
                egui::Align2::CENTER_CENTER,
                "Drag and Drop Images or Folders Here",
                egui::FontId::proportional(18.0),
                ui.visuals().text_color(),
            );
            let stroke = Stroke::new(6.0_f32, ui.visuals().text_color());
            for (a, b) in [
                ((-10., -22.), (-10., -40.)),
                ((-10., -40.), (10., -40.)),
                ((10., -40.), (10., -22.)),
                ((-25., -15.), (0., 10.)),
                ((0., 10.), (25., -15.)),
                ((-32., 15.), (-32., 26.)),
                ((-32., 26.), (32., 26.)),
                ((32., 26.), (32., 15.)),
            ] {
                ui.painter().line_segment(
                    [
                        c + Vec2::new(a.0, a.1) + Vec2::new(0., 35.),
                        c + Vec2::new(b.0, b.1) + Vec2::new(0., 35.),
                    ],
                    stroke,
                );
            }
            if can_edit_pages && ui
                .interact(r, ui.id().with("drop"), egui::Sense::click())
                .double_clicked()
            {
                add_images(app, ctx);
            }
        } else {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut app.layout.preview, false, tr("Images"));
                if app.selected.is_some() {
                    ui.selectable_value(&mut app.layout.preview, true, tr("Preview"));
                }
            });
            ui.separator();
            if app.layout.preview {
                if let Some(preview) = &mut app.preview {
                    preview.show(ui, ("main_preview", app.selected));
                } else if app.preview_load.is_some() {
                    ui.spinner();
                }
            } else {
                file_table(app, ctx, ui);
            }
        }
    });

    if app.layout.confirm_discard_review {
        if app.list_locked() || !app.review_paused() {
            app.layout.confirm_discard_review = false;
            return;
        }
        let dialog = egui::Modal::new(egui::Id::new("confirm_discard_review")).show(ctx, |ui| {
            ui.set_max_width(340.0);
            ui.heading(tr("Discard review?"));
            ui.label(tr("The paused review and its unsaved edits will be lost."));
            ui.add_space(6.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let discard = ui
                    .button(egui::RichText::new(tr("Discard review")).color(ui.visuals().error_fg_color))
                    .clicked();
                let cancel = ui.button(tr("Cancel")).clicked();
                (discard, cancel)
            })
            .inner
        });
        let (discard, cancel) = dialog.inner;
        if discard {
            app.discard_review();
        }
        if discard || cancel || dialog.should_close() {
            app.layout.confirm_discard_review = false;
        }
    }
}

fn ocr_timer_label(elapsed: std::time::Duration) -> String {
    let seconds = elapsed.as_secs();
    format!("OCR {:02}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60)
}

fn output_text(ui: &mut egui::Ui, text: &mut dyn egui::TextBuffer) -> egui::scroll_area::ScrollAreaOutput<()> {
    let height = ui.available_height().max(0.0);
    egui::ScrollArea::vertical()
        .id_salt("main_output_text")
        .max_height(height)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.add(egui::TextEdit::multiline(text)
                .frame(false)
                .desired_width(f32::INFINITY)
                .desired_rows(1)
                .min_size(Vec2::new(0.0, height)));
        })
}

fn file_table(app: &mut App, ctx: &egui::Context, ui: &mut egui::Ui) {
    let can_edit_pages = app.can_edit_pages();
    const ROW_HEIGHT: f32 = 68.0;
    const COLUMNS: [(&str, f32); 7] = [
        ("", 16.0),
        ("File", 200.0),
        ("Size", 100.0),
        ("Processing Size", 100.0),
        ("File Size", 100.0),
        ("Color Mode", 110.0),
        ("Analytics", 100.0),
    ];
    let width: f32 = COLUMNS.iter().map(|(_, w)| w).sum();
    let body = ui.visuals().extreme_bg_color;
    let header = ui.visuals().faint_bg_color;
    let text = ui.visuals().text_color();
    let line = Stroke::new(1.0_f32, ui.visuals().panel_fill);
    let font = FontId::proportional(12.0);
    let mut clicked = None;
    let mut menu_action: Option<Option<usize>> = None;
    egui::Frame::new()
        .fill(body)
        .corner_radius(3)
        .show(ui, |ui| {
            ui.set_min_size(ui.available_size());
            ui.spacing_mut().item_spacing.y = 0.0;
            egui::ScrollArea::horizontal()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    {
                        let height = 24.0;
                        let (rect, _) =
                            ui.allocate_exact_size(Vec2::new(width, height), egui::Sense::hover());
                        let painter = ui.painter();
                        {
                            painter.rect_filled(rect, 0.0, header);
                            let mut x = rect.left();
                            for (label, width) in COLUMNS {
                                painter.text(
                                    egui::pos2(x + width / 2.0, rect.center().y),
                                    Align2::CENTER_CENTER,
                                    tr(label),
                                    font.clone(),
                                    text,
                                );
                                x += width;
                                painter.vline(x, rect.y_range(), line);
                            }
                        }
                    }
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show_rows(ui, ROW_HEIGHT, app.pages.len(), |ui, rows| {
                            for index in rows {
                                let row = index + 1;
                                let height = ROW_HEIGHT;
                                let (rect, response) = ui.allocate_exact_size(
                                    Vec2::new(width, height),
                                    egui::Sense::click(),
                                );
                                let painter = ui.painter();
                                let page = &mut app.pages[index];
                                page.load_thumbnail(ctx);
                                if app.selected == Some(index) {
                                    painter.rect_filled(rect, 0.0, ui.visuals().selection.bg_fill);
                                } else if response.hovered() {
                                    painter.rect_filled(
                                        rect,
                                        0.0,
                                        ui.visuals().widgets.hovered.weak_bg_fill,
                                    );
                                }
                                painter.rect_filled(
                                    Rect::from_min_size(rect.min, Vec2::new(COLUMNS[0].1, height)),
                                    0.0,
                                    header,
                                );
                                let name =
                                    page.path.file_name().unwrap_or_default().to_string_lossy();
                                let values = [
                                    row.to_string(),
                                    name.into_owned(),
                                    format!("{} × {}", page.width, page.height),
                                    "100%".into(),
                                    format!("{:.2} KiB", page.bytes as f64 / 1024.),
                                    page.color_mode.into(),
                                    String::new(),
                                ];
                                let mut x = rect.left();
                                for (col, ((_, width), value)) in
                                    COLUMNS.iter().zip(values).enumerate()
                                {
                                    let cell = Rect::from_min_size(
                                        egui::pos2(x, rect.top()),
                                        Vec2::new(*width, height),
                                    );
                                    let clip = painter.with_clip_rect(cell.shrink(2.0));
                                    if col == 1 {
                                        if let Some(thumb) = &page.thumbnail {
                                            let size = thumb.size_vec2();
                                            let area = Rect::from_center_size(
                                                egui::pos2(x + 34.0, rect.center().y),
                                                size,
                                            );
                                            clip.image(
                                                thumb.id(),
                                                area,
                                                Rect::from_min_max(
                                                    egui::Pos2::ZERO,
                                                    egui::pos2(1.0, 1.0),
                                                ),
                                                Color32::WHITE,
                                            );
                                        }
                                        clip.text(
                                            egui::pos2(x + 70.0, rect.center().y),
                                            Align2::LEFT_CENTER,
                                            value,
                                            font.clone(),
                                            text,
                                        );
                                    } else {
                                        clip.text(
                                            cell.center(),
                                            Align2::CENTER_CENTER,
                                            value,
                                            font.clone(),
                                            text,
                                        );
                                    }
                                    x += width;
                                    painter.vline(x, rect.y_range(), line);
                                }
                                painter.hline(rect.x_range(), rect.bottom(), line);
                                if response.clicked() || response.double_clicked() {
                                    clicked = Some((index, response.double_clicked()));
                                }
                                if response.secondary_clicked() {
                                    clicked = Some((index, false));
                                }
                                response.context_menu(|ui| {
                                    if ui.add_enabled(can_edit_pages, egui::Button::new(tr("Remove this image"))).clicked() {
                                        menu_action = Some(Some(index));
                                        ui.close();
                                    }
                                    if ui.add_enabled(can_edit_pages, egui::Button::new(tr("Clear all images"))).clicked() {
                                        menu_action = Some(None);
                                        ui.close();
                                    }
                                });
                            }
                        });
                });
        });
    if let Some((index, open_preview)) = clicked {
        app.select(index);
        if open_preview && app.selected == Some(index) {
            app.layout.preview = true;
        }
    }
    match menu_action {
        Some(Some(index)) => app.remove_page(index),
        Some(None) => app.clear_pages(),
        None => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_ocr_format_updates_only_the_default_file_name() {
        let mut layout = LayoutState::default();
        layout.set_csv(true);
        assert_eq!(layout.ocr_output, "detected_text.csv");
        layout.set_csv(false);
        assert_eq!(layout.ocr_output, "detected_text.txt");
        layout.ocr_output = "my_chapter.txt".into();
        layout.set_csv(true);
        assert_eq!(layout.ocr_output, "my_chapter.txt");
    }

    #[cfg(windows)]
    #[test]
    fn korean_ocr_glyphs_are_available_in_both_font_families() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            ctx.fonts_mut(|fonts| {
                for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                    let font = FontId::new(12.0, family);
                    assert!(fonts.has_glyphs(&font, "한글 테스트 한!"), "{font:?}");
                }
            });
        });
    }

    #[test]
    fn ocr_timer_displays_hours_minutes_and_seconds() {
        assert_eq!(ocr_timer_label(std::time::Duration::from_secs(3661)), "OCR 01:01:01");
    }

    #[test]
    fn main_output_scrolls_with_the_mouse_wheel() {
        let ctx = egui::Context::default();
        let text = "OCR output\n".repeat(100);
        let mut offset = 0.0;
        for scroll in [false, true, false] {
            let mut input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(400.0, 200.0))),
                events: vec![egui::Event::PointerMoved(egui::pos2(150.0, 80.0))],
                ..Default::default()
            };
            if scroll {
                input.events.push(egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: Vec2::new(0.0, -160.0),
                    modifiers: egui::Modifiers::NONE,
                });
            }
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let area = output_text(ui, &mut text.as_str());
                    assert!(area.content_size.y > area.inner_rect.height());
                    offset = area.state.offset.y;
                });
            });
        }
        assert!(offset > 0.0, "wheel movement should scroll the text");
    }
}


#[test]
fn cleaning_always_targets_a_cleaned_subdirectory() {
    let mut layout = LayoutState::default();
    assert_eq!(layout.cleaning_target(), Some(PathBuf::from(".").join("cleaned")));
    layout.output = "Downloads ".into();
    assert_eq!(layout.cleaning_target(), Some(PathBuf::from("Downloads").join("cleaned")));
    layout.output = " ".into();
    assert_eq!(layout.cleaning_target(), None);
}
