use crate::locale::tr;
use crate::{
    batch,
    detector::Detector,
    profile::{Engine, OcrProfile, ReadingOrder},
};
use anyhow::{Result, ensure};
use eframe::egui::{self, Color32, Rect, Vec2};
use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Block {
    pub area: Option<[f32; 4]>, // Coordinates normalized to the full page.
    pub text: String,
    #[serde(default)]
    removed: bool,
}

impl Block {
    pub fn new(area: Option<[f32; 4]>, text: String) -> Self {
        Self {
            area,
            text,
            removed: false,
        }
    }
}

pub type Pages = Vec<(PathBuf, Vec<Block>)>;

pub fn local_blocks(
    path: &Path,
    detector: &Detector,
    reader: &dyn crate::reader::CropReader,
    profile: &OcrProfile,
    cancel: &AtomicBool,
) -> Result<Vec<Block>> {
    let image = crate::input_image::open(path)?.into_rgb8();
    let (w, h) = image.dimensions();
    let (detections, [sx, sy]) = detector.profile_boxes(&image, profile)?;
    let boxes: Vec<_> = detections.into_iter().map(|b| b.xyxy).collect();
    let order = crate::detector::strip_order(profile.order, w, h);
    let layout = detector.balloon_layout(&image, &boxes, profile);
    let mut boxes = reader.refine_layout(&image, boxes, order, cancel)?;
    layout.protect(&mut boxes);
    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
    let boxes = crate::readernet::order(detector, &image, boxes, profile, |b| *b);
    let read_furigana = profile.read_furigana();
    if boxes.is_empty() && w.max(h) <= 512 {
        return Ok(vec![Block::new(
            None,
            crate::manga::text_or_empty(reader.read(&image, read_furigana, cancel))?,
        )]);
    }
    let pad = profile.number("Box Padding Initial") as f32;
    let right_pad = profile.number("Box Right Padding Initial") as f32;
    crate::reader::map_crops(reader.crop_pool(), reader.crop_window(), boxes, |[x1, y1, x2, y2]| {
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let left = (x1 - pad * sx).floor().max(0.0) as u32;
        let top = (y1 - pad * sy).floor().max(0.0) as u32;
        let right = ((x2 + (pad + right_pad) * sx).ceil() as u32).min(w);
        let bottom = ((y2 + pad * sy).ceil() as u32).min(h);
        let mut crop =
            image::imageops::crop_imm(&image, left, top, right - left, bottom - top).to_image();
        layout.isolate([x1, y1, x2, y2], left, top, &mut crop);
        Ok(Block::new(
            Some([x1 / w as f32, y1 / h as f32, x2 / w as f32, y2 / h as f32]),
            crate::manga::text_or_empty(reader.read(&crop, read_furigana, cancel))?,
        ))
    })
}


// A white gutter bounded by ink on both sides is stronger evidence of panel
// order than the relative heights of two balloons.
#[cfg(test)]
fn order_manga_panels(image: &image::RgbImage, boxes: Vec<[f32; 4]>) -> Vec<[f32; 4]> {
    order_manga_panels_by(image, boxes, |b| *b)
}

pub(crate) fn order_manga_panels_by<T>(
    image: &image::RgbImage, boxes: Vec<T>, area: fn(&T) -> [f32; 4],
) -> Vec<T> {
    if boxes.len() < 2 {
        return boxes;
    }
    for axis in [1, 0] {
        let across = 1 - axis;
        let limit = [image.width(), image.height()];
        let extent = |coordinate: usize, end: bool| {
            let values = boxes.iter().map(area).map(|b| b[coordinate + if end { 2 } else { 0 }] as u32);
            if end { values.max().unwrap_or(0) } else { values.min().unwrap_or(0) }
                .min(limit[coordinate])
        };
        let start = extent(across, false);
        let end = extent(across, true);
        if end.saturating_sub(start) < 40 {
            continue;
        }
        let coverage = |position: u32, dark: bool| {
            (start..end).filter(|&other| {
                let (x, y) = if axis == 0 { (position, other) } else { (other, position) };
                let pixel = image.get_pixel(x, y).0;
                if dark { pixel.iter().all(|&v| v < 160) } else { pixel.iter().all(|&v| v >= 235) }
            }).count() * 100 / (end - start) as usize
        };
        let reach = (limit[axis] / 30).max(5);
        for cut in extent(axis, false)..extent(axis, true).saturating_sub(2) {
            if boxes.iter().map(area).any(|b| b[axis] <= (cut + 2) as f32 && b[axis + 2] >= cut as f32)
                || !(cut..cut + 3).all(|p| coverage(p, false) >= 98)
                || !(cut.saturating_sub(reach)..cut).any(|p| coverage(p, true) >= 55)
                || !(cut + 3..(cut + 3 + reach).min(limit[axis])).any(|p| coverage(p, true) >= 55)
            {
                continue;
            }
            let (first, second): (Vec<_>, Vec<_>) = boxes.into_iter().partition(|b| area(b)[axis] < cut as f32);
            if first.is_empty() || second.is_empty() {
                return first.into_iter().chain(second).collect();
            }
            let (first, second) = if axis == 0 { (second, first) } else { (first, second) };
            return order_manga_panels_by(image, first, area).into_iter()
                .chain(order_manga_panels_by(image, second, area)).collect();
        }
    }
    boxes
}

#[cfg(test)]
pub(crate) fn sort_boxes(boxes: &mut [[f32; 4]], order: ReadingOrder) {
    sort_by_area(boxes, order, |area| *area);
}

pub(crate) fn sort_by_area<T>(boxes: &mut [T], order: ReadingOrder, area: impl Fn(&T) -> [f32; 4]) {
    boxes.sort_by(|a, b| {
        let (a, b) = (area(a), area(b));
        a[1].total_cmp(&b[1]).then(a[0].total_cmp(&b[0]))
    });
    if order == ReadingOrder::Manhwa {
        return;
    }
    let mut first = 0;
    while first < boxes.len() {
        let anchor = area(&boxes[first]);
        let mut end = first + 1;
        while end < boxes.len() {
            let next = area(&boxes[end]);
            let boundary = anchor[1] + 0.5 * (anchor[3] - anchor[1]).min(next[3] - next[1]);
            if next[1].partial_cmp(&boundary).is_none_or(|order| order.is_gt()) {
                break;
            }
            end += 1;
        }
        boxes[first..end].sort_by(|a, b| {
            let (a, b) = (area(a), area(b));
            if order == ReadingOrder::Comic {
                a[0].total_cmp(&b[0])
            } else {
                b[2].total_cmp(&a[2])
            }
        });
        first = end;
    }
}

pub struct Review {
    pages: Pages,
    csv: bool,
    page: usize,
    block: usize,
    zoom: f32,
    icon_size: f32,
    scroll_to_page: bool,
    preview: Option<(usize, Option<crate::preview::ImagePreview>)>,
    engine: Option<Engine>,
    drawing: bool,
    drag_origin: Option<egui::Pos2>,
    request: Option<CropRequest>,
    pending: Option<CropJob>,
    pub message: String,
}

pub struct CropRequest {
    pub engine: Engine,
    page: usize,
    block: usize,
}

struct CropJob {
    target: CropRequest,
    receiver: mpsc::Receiver<Result<String, String>>,
}

impl Review {
    pub fn into_pages(self) -> Pages {
        self.pages
    }
    pub fn snapshot(&self) -> Pages {
        self.pages.clone()
    }
    pub fn new(pages: Pages, csv: bool, engine: Engine) -> Self {
        Self {
            pages,
            csv,
            page: 0,
            block: 0,
            zoom: 1.0,
            icon_size: 80.0,
            scroll_to_page: true,
            preview: None,
            engine: Some(engine),
            drawing: false,
            drag_origin: None,
            request: None,
            pending: None,
            message: String::new(),
        }
    }
    pub fn output(&self) -> String {
        let rows = self
            .pages
            .iter()
            .map(|(path, blocks)| {
                (
                    path.clone(),
                    blocks
                        .iter()
                        .filter(|b| !b.removed && !b.text.trim().is_empty())
                        .map(|b| b.text.as_str())
                        .collect::<Vec<_>>()
                        .join("\n\n"),
                )
            })
            .collect::<Vec<_>>();
        batch::format(&rows, self.csv)
    }

    pub fn busy(&self) -> bool {
        self.request.is_some() || self.pending.is_some()
    }

    pub fn take_request(&mut self) -> Option<CropRequest> {
        self.request.take()
    }

    pub fn launch_ocr(
        &mut self,
        ctx: &egui::Context,
        target: CropRequest,
        recognize: impl FnOnce(image::RgbImage, (u32, u32)) -> Result<String, String> + Send + 'static,
    ) {
        let (path, blocks) = &self.pages[target.page];
        let Some(area) = blocks[target.block].area else {
            return;
        };
        let path = path.clone();
        let ctx = ctx.clone();
        let (sender, receiver) = mpsc::channel();
        self.message = format!(
            "Recognizing box {} with {}…",
            target.block + 1,
            target.engine.label()
        );
        crate::log::info(format!("Box OCR started: {}; box {}; engine {}", crate::log::name(&path), target.block + 1, target.engine.label()));
        self.pending = Some(CropJob { target, receiver });
        std::thread::spawn(move || {
            let result = crop_box(&path, area)
                .map_err(|e| format!("{e:#}"))
                .and_then(|(crop, size)| recognize(crop, size));
            let _ = sender.send(result);
            ctx.request_repaint();
        });
    }

    pub fn poll_ocr(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.pending else {
            return;
        };
        let result = match job.receiver.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(200));
                return;
            }
            Err(mpsc::TryRecvError::Disconnected) => Err("OCR worker stopped unexpectedly.".into()),
        };
        let target = &job.target;
        match result {
            Ok(text) if text.trim().is_empty() => {
                crate::log::info(format!("Box OCR found no text: {}; box {}", crate::log::name(&self.pages[target.page].0), target.block + 1));
                self.message = format!("No text recognized in box {}. Existing text kept.", target.block + 1);
            }
            Ok(text) => {
                crate::log::info(format!("Box OCR completed: {}; box {}", crate::log::name(&self.pages[target.page].0), target.block + 1));
                self.pages[target.page].1[target.block].text = text;
                self.message = format!("Box {} recognized.", target.block + 1);
            }
            Err(error) => {
                crate::log::error(format!("Box OCR failed: {}; box {}: {error}", crate::log::name(&self.pages[target.page].0), target.block + 1));
                self.message = format!("Could not recognize box {}: {error}", target.block + 1)
            }
        }
        self.pending = None;
    }

    fn insert_box(&mut self, area: [f32; 4]) {
        let blocks = &mut self.pages[self.page].1;
        self.block = blocks.len();
        blocks.push(Block::new(Some(area), String::new()));
        self.queue_selected();
    }

    fn queue_selected(&mut self) {
        if let Some(engine) = self.engine {
            self.request = Some(CropRequest {
                engine,
                page: self.page,
                block: self.block,
            });
        } else {
            self.message = "Box ready for manual transcription.".into();
        }
    }

    fn set_removed(&mut self, removed: bool) {
        if let Some(block) = self.pages[self.page].1.get_mut(self.block) {
            block.removed = removed;
        }
    }

    pub(crate) fn move_selected(&mut self, down: bool) {
        if self.busy() {
            return;
        }
        let blocks = &mut self.pages[self.page].1;
        if blocks.get(self.block).is_none_or(|block| block.removed) {
            return;
        }
        let target = if down {
            (self.block + 1..blocks.len()).find(|&i| !blocks[i].removed)
        } else {
            (0..self.block).rev().find(|&i| !blocks[i].removed)
        };
        if let Some(target) = target {
            blocks.swap(self.block, target);
            self.block = target;
        }
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        images: &mut [crate::Page],
        height: f32,
        available: &[Engine],
    ) {
        if self.pages.is_empty() {
            ui.label(tr("No completed pages to review. Retry pending pages first."));
            return;
        }
        let previous_page = self.page;
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("{} image(s)", self.pages.len()));
            ui.add(egui::Slider::new(&mut self.icon_size, 64.0..=160.0).text("Icon Size"));
            if ui
                .add_enabled(self.page > 0, egui::Button::new("‹"))
                .clicked()
            {
                self.page -= 1;
                self.scroll_to_page = true;
            }
            if ui
                .add_enabled(self.page + 1 < self.pages.len(), egui::Button::new("›"))
                .clicked()
            {
                self.page += 1;
                self.scroll_to_page = true;
            }
            if ui.button("−").clicked() {
                self.zoom = (self.zoom / 1.25).max(1.0);
            }
            if ui.button("+").clicked() {
                self.zoom = (self.zoom * 1.25).min(4.0);
            }
            if ui.button(tr("Fit")).clicked() {
                self.zoom = 1.0;
            }
            ui.separator();
            let busy = self.busy();
            if ui
                .add_enabled(!busy, egui::Button::selectable(self.drawing, tr("+ Box")))
                .clicked()
            {
                self.drawing = !self.drawing;
                self.drag_origin = None;
            }
            let selected = self.pages[self.page].1.get(self.block);
            let active = selected.is_some_and(|block| !block.removed);
            let removed = selected.is_some_and(|block| block.removed);
            let can_read = active
                && selected.is_some_and(|block| block.area.is_some())
                && self
                    .engine
                    .is_some_and(|engine| available.contains(&engine));
            let can_up = active
                && self.pages[self.page].1[..self.block]
                    .iter()
                    .any(|b| !b.removed);
            let can_down = active
                && self.pages[self.page]
                    .1
                    .iter()
                    .skip(self.block + 1)
                    .any(|b| !b.removed);
            if ui
                .add_enabled(!busy && can_up, egui::Button::new(tr("↑ Move up")))
                .clicked()
            {
                self.move_selected(false);
            }
            if ui
                .add_enabled(!busy && can_down, egui::Button::new(tr("↓ Move down")))
                .clicked()
            {
                self.move_selected(true);
            }
            if ui
                .add_enabled(!busy && active, egui::Button::new(tr("Delete box")))
                .clicked()
            {
                self.set_removed(true);
            }
            if ui
                .add_enabled(!busy && removed, egui::Button::new(tr("Restore box")))
                .clicked()
            {
                self.set_removed(false);
            }
            if ui
                .add_enabled(!busy && can_read, egui::Button::new(tr("OCR box")))
                .clicked()
            {
                self.queue_selected();
            }
            ui.label(tr("OCR new boxes:"));
            egui::ComboBox::from_id_salt("review_box_engine")
                .selected_text(self.engine.map_or("No OCR", Engine::label))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.engine, None, tr("No OCR"));
                    for &engine in available {
                        ui.selectable_value(&mut self.engine, Some(engine), engine.label());
                    }
                });
        });
        if self.drawing {
            ui.label(tr("Drag over the text to draw a box. The selected engine reads that region."));
        }
        if self.engine.and_then(Engine::provider).is_some() {
            ui.label(tr("Box OCR sends the selected crop to the remote provider."));
        }
        if !self.message.is_empty() {
            ui.label(&self.message);
        }
        ui.separator();
        let height = height.min(ui.available_height()).max(60.0);
        let mut new_area = None;
        ui.allocate_ui_with_layout(Vec2::new(ui.available_width(), height), egui::Layout::top_down(egui::Align::Min), |ui| {
            let gap = ui.spacing().item_spacing.x;
            let width = ui.available_width();
            let sidebar = (width * 0.22).clamp(160.0, 240.0).min(width / 3.0);
            let remaining = ((width - sidebar - gap * 2.0) / 2.0).max(0.0);
            let (area, _) = ui.allocate_exact_size(Vec2::new(width, height), egui::Sense::hover());
            let origin = area.min;
            let mut cols = [
                ui.new_child(egui::UiBuilder::new().id_salt("review_pages_column").max_rect(Rect::from_min_size(origin, Vec2::new(sidebar, height)))),
                ui.new_child(egui::UiBuilder::new().id_salt("review_preview_column").max_rect(Rect::from_min_size(origin + Vec2::new(sidebar + gap, 0.0), Vec2::new(remaining, height)))),
                ui.new_child(egui::UiBuilder::new().id_salt("review_text_column").max_rect(Rect::from_min_size(origin + Vec2::new(sidebar + remaining + gap * 2.0, 0.0), Vec2::new(remaining, height)))),
            ];
            let row_height = self.icon_size + 8.0;
            let mut scroll = egui::ScrollArea::vertical().id_salt("review_pages").max_height(height)
                .scroll_source(egui::scroll_area::ScrollSource { drag: false, ..egui::scroll_area::ScrollSource::ALL });
            if self.scroll_to_page {
                let stride = row_height + cols[0].spacing().item_spacing.y;
                scroll = scroll.vertical_scroll_offset((self.page as f32 * stride - height / 2.0 + row_height / 2.0).max(0.0));
            }
            self.scroll_to_page = false;
            scroll.show_rows(&mut cols[0], row_height, self.pages.len(), |ui, rows| {
                let mut frames = Vec::new();
                let mut clicked = None;
                for i in rows {
                    let path = &self.pages[i].0;
                    // Reserve the paint slot before text/images, then fill only the final selection.
                    let background = ui.painter().add(egui::Shape::Noop);
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), row_height), egui::Sense::hover());
                    let inner = rect.shrink(4.0);
                    let mut row_ui = ui.new_child(egui::UiBuilder::new().id_salt(("thumbnail_row", i)).max_rect(inner));
                    let clip = ui.clip_rect().intersect(inner);
                    row_ui.set_clip_rect(clip);
                    let name_height = row_ui.text_style_height(&egui::TextStyle::Body).max(row_ui.spacing().interact_size.y).min(inner.height());
                    let thumb_height = inner.height().min(self.icon_size);
                    let thumb_width = thumb_height * 0.75;
                    if let Some(page) = images.iter_mut().find(|p| p.path == *path) {
                        page.load_thumbnail(ui.ctx());
                        if let Some(thumb) = &page.thumbnail {
                            let size = thumb.size_vec2() * (thumb_height / thumb.size_vec2().y).min(thumb_width / thumb.size_vec2().x);
                            let image_rect = Rect::from_min_size(inner.min, size);
                            if row_ui.place(image_rect, egui::Image::new(thumb).fit_to_exact_size(size).sense(egui::Sense::click())).clicked() {
                                clicked = Some(i);
                            }
                        }
                    }
                    let name_left = (inner.left() + thumb_width + row_ui.spacing().item_spacing.x).min(inner.right());
                    let name_rect = Rect::from_min_size(egui::pos2(name_left, inner.center().y - name_height / 2.0), Vec2::new((inner.right() - name_left).max(0.0), name_height));
                    row_ui.set_clip_rect(clip.intersect(name_rect));
                    if row_ui.place(name_rect, egui::Label::new(path.file_name().unwrap_or_default().to_string_lossy()).truncate().selectable(false).sense(egui::Sense::click())).clicked() {
                        clicked = Some(i);
                    }
                    if ui.interact(rect, ui.id().with(("thumbnail_page", i)), egui::Sense::click()).clicked() { clicked = Some(i); }
                    frames.push((i, background, rect, ui.rect_contains_pointer(rect)));
                }
                if let Some(page) = clicked { self.page = page; }
                for (page, background, rect, hovered) in frames {
                    if page == self.page {
                        let mut shapes = vec![egui::Shape::rect_filled(rect, 4, Color32::from_white_alpha(16))];
                        if !ui.visuals().dark_mode {
                            shapes.push(egui::Shape::rect_stroke(rect, 4, egui::Stroke::new(4.0_f32, Color32::BLACK), egui::StrokeKind::Inside));
                        }
                        shapes.push(egui::Shape::rect_stroke(rect.shrink(1.0), 4, egui::Stroke::new(2.0_f32, Color32::WHITE), egui::StrokeKind::Inside));
                        ui.painter().set(background, egui::Shape::Vec(shapes));
                    } else if hovered {
                        let fill = if ui.visuals().dark_mode { Color32::from_white_alpha(8) } else { Color32::from_black_alpha(8) };
                        ui.painter().set(background, egui::Shape::rect_filled(rect, 4, fill));
                    }
                }
            });
            if previous_page != self.page {
                self.block = 0;
                self.drag_origin = None;
            }
            let (path, blocks) = &mut self.pages[self.page];
            if self
                .preview
                .as_ref()
                .is_none_or(|(page, _)| *page != self.page)
            {
                let texture = crate::input_image::open(path).ok().map(|image| {
                    crate::preview::ImagePreview::new(cols[1].ctx(), image, 1600)
                });
                self.preview = Some((self.page, texture));
            }
            if let Some((_, Some(preview))) = &mut self.preview {
                let size = preview.display_size(Vec2::new(cols[1].available_width(), height), self.zoom);
                egui::ScrollArea::both()
                    .id_salt(("review_preview", self.page))
                    .scroll_source(egui::scroll_area::ScrollSource {
                        drag: !self.drawing,
                        ..egui::scroll_area::ScrollSource::ALL
                    })
                    .max_height(height)
                    .show(&mut cols[1], |ui| {
                        let (page_rect, slot) =
                            ui.allocate_exact_size(size, egui::Sense::hover());
                        preview.paint(ui, page_rect);
                        let sense = if self.drawing {
                            egui::Sense::drag()
                        } else {
                            egui::Sense::click()
                        };
                        let response = ui.interact(page_rect, slot.id.with("page_canvas"), sense);
                        for (i, block) in blocks.iter().enumerate() {
                            if block.removed {
                                continue;
                            }
                            let Some([x1, y1, x2, y2]) = block.area else {
                                continue;
                            };
                            let point = |x, y| {
                                page_rect.min
                                    + Vec2::new(x * page_rect.width(), y * page_rect.height())
                            };
                            let rect = Rect::from_min_max(point(x1, y1), point(x2, y2));
                            if response.clicked()
                                && response
                                    .interact_pointer_pos()
                                    .is_some_and(|p| rect.contains(p))
                            {
                                self.block = i;
                            }
                            let color = if i == self.block {
                                Color32::LIGHT_BLUE
                            } else {
                                Color32::from_rgb(75, 175, 95)
                            };
                            ui.painter().rect(
                                rect,
                                1.0,
                                color.gamma_multiply(0.25),
                                egui::Stroke::new(1.0_f32, color),
                                egui::StrokeKind::Inside,
                            );
                            ui.painter().text(
                                rect.left_top(),
                                egui::Align2::LEFT_BOTTOM,
                                i + 1,
                                egui::FontId::proportional(13.0),
                                color,
                            );
                        }
                        if self.drawing {
                            if response.drag_started_by(egui::PointerButton::Primary) {
                                self.drag_origin = ui.input(|i| i.pointer.press_origin());
                            }
                            let stopped = response.drag_stopped_by(egui::PointerButton::Primary);
                            if let Some(origin) = self.drag_origin
                                && let Some(end) = ui.input(|i| i.pointer.latest_pos())
                            {
                                let rect = Rect::from_two_pos(origin, end).intersect(page_rect);
                                ui.painter().rect_stroke(
                                    rect,
                                    0.0,
                                    egui::Stroke::new(1.5_f32, Color32::GOLD),
                                    egui::StrokeKind::Inside,
                                );
                                if stopped {
                                    new_area = normalized_box(page_rect, origin, end);
                                    if new_area.is_some() {
                                        self.drawing = false;
                                    }
                                }
                            }
                            if stopped {
                                self.drag_origin = None;
                            }
                        }
                    });
            } else {
                cols[1].label("Page preview unavailable.");
            }
            cols[2].label("Box     Text");
            cols[2].separator();
            egui::ScrollArea::vertical()
                .id_salt("review_blocks")
                .max_height(height - 28.0)
                .show(&mut cols[2], |ui| {
                    if blocks.is_empty() {
                        ui.label(tr("No text detected. Use + Box to mark a region."));
                    }
                    for (i, block) in blocks.iter_mut().enumerate() {
                        let pending = self.pending.as_ref().is_some_and(|job| {
                            job.target.page == self.page && job.target.block == i
                        });
                        ui.horizontal(|ui| {
                            let label = if block.area.is_some() {
                                (i + 1).to_string()
                            } else {
                                "Page".into()
                            };
                            let label = if block.removed {
                                egui::RichText::new(label).strikethrough()
                            } else {
                                egui::RichText::new(label)
                            };
                            if ui.selectable_label(self.block == i, label).clicked() {
                                self.block = i;
                            }
                            if ui
                                .add_enabled(
                                    !block.removed && !pending,
                                    egui::TextEdit::multiline(&mut block.text)
                                        .desired_width(ui.available_width())
                                        .desired_rows(1),
                                )
                                .has_focus()
                            {
                                self.block = i;
                            }
                        });
                    }
                });
        });
        if let Some(area) = new_area {
            self.insert_box(area);
        }
    }
}

fn normalized_box(page: Rect, start: egui::Pos2, end: egui::Pos2) -> Option<[f32; 4]> {
    let rect = Rect::from_two_pos(start, end).intersect(page);
    (rect.width() >= 3.0 && rect.height() >= 3.0).then(|| {
        [
            (rect.left() - page.left()) / page.width(),
            (rect.top() - page.top()) / page.height(),
            (rect.right() - page.left()) / page.width(),
            (rect.bottom() - page.top()) / page.height(),
        ]
    })
}

fn crop_box(path: &Path, [x1, y1, x2, y2]: [f32; 4]) -> Result<(image::RgbImage, (u32, u32))> {
    let page = crate::input_image::open(path)?.into_rgb8();
    let (w, h) = page.dimensions();
    let left = (x1 * w as f32).round() as u32;
    let top = (y1 * h as f32).round() as u32;
    let right = ((x2 * w as f32).round() as u32).min(w);
    let bottom = ((y2 * h as f32).round() as u32).min(h);
    ensure!(right > left && bottom > top, "Box is too small");
    Ok((image::imageops::crop_imm(&page, left, top, right - left, bottom - top).to_image(), (w, h)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manga::MangaOcr;
    fn white_highlights(output: &egui::FullOutput) -> Vec<Rect> {
        fn visit(shape: &egui::Shape, out: &mut Vec<Rect>) {
            match shape {
                egui::Shape::Vec(shapes) => for shape in shapes { visit(shape, out); },
                egui::Shape::Rect(rect) if rect.stroke.color == Color32::WHITE && rect.stroke.width == 2.0 => out.push(rect.rect),
                _ => {},
            }
        }
        let mut out = Vec::new();
        for shape in &output.shapes { visit(&shape.shape, &mut out); }
        out
    }

    fn text_position(output: &egui::FullOutput, expected: &str) -> egui::Pos2 {
        fn find(shape: &egui::Shape, expected: &str) -> Option<egui::Pos2> {
            match shape {
                egui::Shape::Vec(shapes) => shapes.iter().find_map(|s| find(s, expected)),
                egui::Shape::Text(text) if text.galley.text() == expected => Some(text.pos + text.galley.size() / 2.0),
                _ => None,
            }
        }
        output.shapes.iter().find_map(|s| find(&s.shape, expected)).unwrap()
    }

    fn review_frame(ctx: &egui::Context, review: &mut Review, images: &mut [crate::Page], events: Vec<egui::Event>) -> egui::FullOutput {
        ctx.run(egui::RawInput {
            screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(1280.0, 720.0))),
            events,
            ..Default::default()
        }, |ctx| { egui::CentralPanel::default().show(ctx, |ui| review.show(ui, images, 300.0, &[Engine::MangaOcr])); })
    }

    fn click_review(ctx: &egui::Context, review: &mut Review, images: &mut [crate::Page], pos: egui::Pos2) -> egui::FullOutput {
        let button = |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
        let _ = review_frame(ctx, review, images, vec![egui::Event::PointerMoved(pos), button(true)]);
        review_frame(ctx, review, images, vec![egui::Event::PointerMoved(pos), button(false)])
    }

    #[test]
    fn current_page_highlight_tracks_navigation_and_virtualized_scrolling() {
        let dir = tempfile::tempdir().unwrap();
        let image = image::RgbImage::from_pixel(16, 24, image::Rgb([140; 3]));
        let paths: Vec<_> = (0..30).map(|i| { let path = dir.path().join(format!("page-{i}.png")); image.save(&path).unwrap(); path }).collect();
        for dark in [true, false] {
            let ctx = egui::Context::default();
            ctx.set_visuals(if dark { egui::Visuals::dark() } else { egui::Visuals::light() });
            let mut app = crate::App::default();
            app.add(paths.clone());
            let mut review = Review::new(paths.iter().map(|p| (p.clone(), vec![])).collect(), false, Engine::MangaOcr);
            let _ = review_frame(&ctx, &mut review, &mut app.pages, vec![]);
            let first = review_frame(&ctx, &mut review, &mut app.pages, vec![]);
            let first_rects = white_highlights(&first);
            assert_eq!(first_rects.len(), 1);
            assert!(first_rects[0].contains(text_position(&first, "page-0.png")));
            // Filename click: update the border on this very frame, not the next one.
            let pos = text_position(&first, "page-1.png");
            let second = click_review(&ctx, &mut review, &mut app.pages, pos);
            assert_eq!(review.page, 1);
            let rects = white_highlights(&second);
            assert_eq!(rects.len(), 1);
            assert_ne!(rects[0], first_rects[0]);
            let stride = review.icon_size + 8.0 + ctx.style().spacing.item_spacing.y;
            assert!((rects[0].top() - first_rects[0].top() - stride).abs() < 0.1, "filename click scrolled the list");
            assert!(rects[0].contains(text_position(&second, "page-1.png")));
            // Thumbnail click and then the next-page toolbar button.
            let thumbnail = first_rects[0].min + Vec2::new(8.0, 8.0);
            let previous = click_review(&ctx, &mut review, &mut app.pages, thumbnail);
            assert_eq!(review.page, 0);
            assert_eq!(white_highlights(&previous), first_rects);
            let next = text_position(&previous, "›");
            let next_frame = click_review(&ctx, &mut review, &mut app.pages, next);
            assert_eq!(review.page, 1);
            assert_eq!(white_highlights(&next_frame).len(), 1);
            // An off-screen navigation target must be rendered without decoding the intervening pages.
            review.page = 25;
            review.scroll_to_page = true;
            let far = review_frame(&ctx, &mut review, &mut app.pages, vec![]);
            fn visible_border(shape: &egui::Shape, clip: Rect) -> bool {
                match shape {
                    egui::Shape::Vec(shapes) => shapes.iter().any(|s| visible_border(s, clip)),
                    egui::Shape::Rect(rect) if rect.stroke.color == Color32::WHITE && rect.stroke.width == 2.0 => clip.contains_rect(rect.rect),
                    _ => false,
                }
            }
            assert!(far.shapes.iter().any(|s| visible_border(&s.shape, s.clip_rect)));
            let rects = white_highlights(&far);
            assert_eq!(rects.len(), 1);
            assert!(rects[0].contains(text_position(&far, "page-25.png")));
            let clip = far.shapes.iter().find(|s| match &s.shape {
                egui::Shape::Vec(shapes) => shapes.iter().any(|shape| matches!(shape, egui::Shape::Rect(r) if r.stroke.color == Color32::WHITE && r.stroke.width == 2.0)),
                _ => false,
            }).unwrap().clip_rect;
            assert!((rects[0].center().y - clip.center().y).abs() < 4.0, "selected row was not centered");
            assert!(app.pages.iter().filter(|p| p.thumbnail.is_some()).count() < 12);
            if !dark {
                fn dark_outline(shape: &egui::Shape) -> bool {
                    match shape {
                        egui::Shape::Vec(shapes) => shapes.iter().any(dark_outline),
                        egui::Shape::Rect(rect) => rect.stroke.color == Color32::BLACK && rect.stroke.width == 4.0,
                        _ => false,
                    }
                }
                assert!(far.shapes.iter().any(|s| dark_outline(&s.shape)));
            }
        }
    }


    #[test]
    fn thumbnail_rows_are_compact_with_filenames_beside_images() {
        let ctx = egui::Context::default();
        let mut review = Review::new((0..6).map(|i| (PathBuf::from(format!("page-{i}.png")), vec![])).collect(), false, Engine::MangaOcr);
        let _ = review_frame(&ctx, &mut review, &mut [], vec![]);
        let output = review_frame(&ctx, &mut review, &mut [], vec![]);
        let selected = white_highlights(&output)[0];
        assert!(selected.width() <= 240.0);
        assert!(selected.height() <= 88.0);
        let name = text_position(&output, "page-0.png");
        assert!(name.x > selected.left() + 60.0);
        assert!((name.y - selected.center().y).abs() < 2.0);
        assert!(text_position(&output, "page-2.png").y < 400.0);
    }

    #[test]
    fn thumbnail_rows_hover_and_clip_tall_cjk_names_to_one_line() {
        let ctx = egui::Context::default();
        crate::original_ui::configure(&ctx);
        ctx.style_mut(|style| { style.text_styles.get_mut(&egui::TextStyle::Body).unwrap().size = 30.0; });
        let name = "日本語の長いファイル名".repeat(25);
        let pages = (0..4).map(|i| (PathBuf::from(format!("{name}-{i}.png")), vec![])).collect();
        let mut review = Review::new(pages, false, Engine::MangaOcr);
        review.icon_size = 64.0;
        let _ = review_frame(&ctx, &mut review, &mut [], vec![]);
        let first = review_frame(&ctx, &mut review, &mut [], vec![]);
        let selected = white_highlights(&first);
        assert_eq!(selected.len(), 1);
        let row_height = review.icon_size + 8.0;
        assert!((selected[0].height() + 2.0 - row_height).abs() < 0.1);
        let hover = selected[0].center() + Vec2::new(0.0, row_height + ctx.style().spacing.item_spacing.y);
        let output = review_frame(&ctx, &mut review, &mut [], vec![egui::Event::PointerMoved(hover)]);
        assert_eq!(white_highlights(&output), selected);
        assert!(output.shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Rect(rect) if rect.fill == Color32::from_white_alpha(8) && rect.rect.contains(hover))));
        let mut names = 0;
        for shape in &output.shapes {
            if let egui::Shape::Text(text) = &shape.shape
                && text.galley.text().contains("日本語")
            {
                names += 1;
                assert_eq!(text.galley.rows.len(), 1);
                assert!(shape.clip_rect.height() <= row_height);
            }
        }
        assert!(names > 0);
    }

    #[test]
    fn retry_updates_the_checkpoint_and_review_uses_the_successful_secondary_engine() {
        let first = PathBuf::from("first.png");
        let retry = PathBuf::from("retry.png");
        let mut app = crate::App {
            config: OcrProfile { engine: Engine::Gemini, secondary_ocr: Some(Engine::Hayai), ..Default::default() },
            batch_engine: Engine::Gemini,
            review_after_ocr: true,
            ocr_job: Some(batch::OcrJob {
                paths: vec![first.clone(), retry.clone()],
                completed: vec![(first, vec![Block::new(None, "edited".into())])],
                failed: vec![(retry.clone(), "quota".into())],
            }),
            ..Default::default()
        };
        app.record_page(&retry, &Ok(vec![Block::new(None, "recovered".into())]), Engine::Hayai);
        let job = app.ocr_job.as_ref().unwrap();
        assert!(job.pending().is_empty() && job.failed.is_empty());
        let pages = job.pages();
        app.config.engine = Engine::Zai;
        app.retry_pending = true;
        app.complete_ocr(pages, None);
        assert!(!app.retry_pending);
        let review = app.review.unwrap();
        assert_eq!(review.engine, Some(Engine::Hayai));
        assert_eq!(review.output(), "first.png:\nedited\n\nretry.png:\nrecovered\n");
        assert_eq!(app.config.engine, Engine::Zai);
    }

    #[test]
    fn legacy_block_defaults_to_not_removed() {
        let block: Block = serde_json::from_str(r#"{"area":null,"text":"Legacy OCR"}"#).unwrap();
        assert!(!block.removed);
        assert_eq!(block.text, "Legacy OCR");
    }


    #[test]
    fn reordered_edited_added_and_deleted_boxes_export_only_on_finish() {
        for csv in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join(if csv { "final.csv" } else { "final.txt" });
            let image = PathBuf::from("page_1.png");
            let area = [0.1, 0.2, 0.3, 0.4];
            let mut review = Review::new(
                vec![(
                    image.clone(),
                    vec![
                        Block::new(Some(area), "First".into()),
                        Block::new(None, "Deleted text".into()),
                        Block::new(None, "Unedited OCR".into()),
                    ],
                )],
                csv,
                Engine::MangaOcr,
            );
            review.engine = None;
            review.block = 1;
            review.set_removed(true);
            review.pages[0].1[2].text = "Edited, \"text\"\nwith newline".into();
            review.insert_box([0.4, 0.4, 0.5, 0.5]);
            review.pages[0].1[review.block].text = "Added box".into();
            review.move_selected(false);
            review.move_selected(false); // Skips the deleted row, crosses the first live box.
            assert_eq!(review.block, 0);
            review.move_selected(true);
            let expected = batch::format(
                &[(
                    image,
                    "First\n\nAdded box\n\nEdited, \"text\"\nwith newline".into(),
                )],
                csv,
            );
            assert_eq!(review.output(), expected);
            assert_eq!(review.pages[0].1[0].area, Some(area));
            let mut app = crate::App {
                review: Some(review),
                batch_csv: csv,
                pending_output: Some(path.clone()),
                ..Default::default()
            };
            app.finish_ocr("Unreviewed draft".into());
            assert!(!path.exists());
            app.finish_review(false);
            assert!(!path.exists());
            assert!(!app.review_finished);
            assert!(app.review.is_some());
            app.review_open = true;
            app.finish_review(true);
            assert!(app.review_finished);
            assert_eq!(std::fs::read(path).unwrap(), batch::file_bytes(&expected, csv).unwrap());
        }
    }

    #[test]
    fn empty_review_is_safe_and_unavailable_engine_is_preserved() {
        let ctx = egui::Context::default();
        let mut review = Review::new(vec![], false, Engine::PaddleOcr);
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                review.show(ui, &mut [], 300.0, &[Engine::MangaOcr])
            });
        });
        assert_eq!(review.engine, Some(Engine::PaddleOcr));
        let mut engine = Engine::Gemini;
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                crate::original_ui::engine_picker(
                    ui,
                    &mut engine,
                    "missing-key",
                    &[Engine::MangaOcr],
                )
            });
        });
        assert_eq!(engine, Engine::Gemini);
    }
    #[test]
    fn review_loads_only_visible_thumbnails() {
        let dir = tempfile::tempdir().unwrap();
        let image = image::RgbImage::from_pixel(20, 30, image::Rgb([255; 3]));
        let mut app = crate::App::default();
        let mut pages = Vec::new();
        for index in 0..30 {
            let path = dir.path().join(format!("{index}.png"));
            image.save(&path).unwrap();
            pages.push(path);
        }
        app.add(pages);
        let mut review = Review::new(
            app.pages
                .iter()
                .map(|page| (page.path.clone(), vec![]))
                .collect(),
            false,
            Engine::MangaOcr,
        );
        let ctx = egui::Context::default();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    egui::Pos2::ZERO,
                    Vec2::new(1280.0, 720.0),
                )),
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    review.show(ui, &mut app.pages, 300.0, &[Engine::MangaOcr])
                });
            });
            if app.pages.iter().any(|page| page.thumbnail.is_some())
                && app.pages.iter().all(|page| page.thumbnail_load.is_none())
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let loaded = app
            .pages
            .iter()
            .filter(|page| page.thumbnail.is_some())
            .count();
        assert!(loaded > 0 && loaded < 6, "decoded {loaded} thumbnails");
    }

    #[test]
    fn drawing_then_deleting_and_restoring_preserves_edited_text() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("page.png");
        image::RgbImage::from_pixel(120, 180, image::Rgb([255; 3]))
            .save(&path)
            .unwrap();
        let mut review = Review::new(
            vec![(
                path,
                vec![Block::new(
                    Some([0.0, 0.0, 0.2, 0.2]),
                    "Existing text".into(),
                )],
            )],
            false,
            Engine::MangaOcr,
        );
        review.engine = None;
        review.drawing = true;
        let ctx = egui::Context::default();
        let mut frame = |events| {
            ctx.run(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(
                        egui::Pos2::ZERO,
                        Vec2::new(1280.0, 720.0),
                    )),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        review.show(ui, &mut [], 440.0, &[Engine::MangaOcr])
                    });
                },
            )
        };
        let _ = frame(vec![]);
        let output = frame(vec![]);
        // The preview is the only image in this headless review.
        let rect = ctx
            .tessellate(output.shapes, output.pixels_per_point)
            .into_iter()
            .find_map(|p| {
                if let egui::epaint::Primitive::Mesh(mesh) = p.primitive
                    && mesh.texture_id != egui::TextureId::default()
                {
                    Some(mesh.calc_bounds())
                } else {
                    None
                }
            })
            .unwrap();
        let start = rect.left_top() + rect.size() * 0.25;
        let end = rect.left_top() + rect.size() * 0.50;
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let _ = frame(vec![egui::Event::PointerMoved(start)]);
        let _ = frame(vec![button(start, true)]);
        let _ = frame(vec![egui::Event::PointerMoved(end)]);
        let _ = frame(vec![button(end, false)]);
        assert_eq!(review.pages[0].1.len(), 2);
        assert_eq!(review.block, 1);
        assert!(!review.busy());
        for (actual, expected) in review.pages[0].1[1]
            .area
            .unwrap()
            .into_iter()
            .zip([0.25, 0.25, 0.50, 0.50])
        {
            assert!(
                (actual - expected).abs() < 0.01,
                "{actual} vs {expected}, preview {rect:?}, area {:?}",
                review.pages[0].1[1].area
            );
        }
        review.pages[0].1[1].text = "Edited text".into();
        review.set_removed(true);
        assert!(!review.output().contains("Edited text"));
        assert!(review.output().contains("Existing text"));
        review.set_removed(false);
        assert!(review.output().contains("Existing text\n\nEdited text"));
    }

    #[test]
    fn manual_ocr_keeps_the_original_page_size_for_auto_order() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("strip.png");
        image::RgbImage::new(100, 400).save(&path).unwrap();
        let (crop, size) = crop_box(&path, [0., 0.25, 1., 0.5]).unwrap();
        assert_eq!(crop.dimensions(), (100, 100));
        assert_eq!(size, (100, 400));
    }

    #[test]
    fn paused_review_checkpoints_a_box_that_completes_in_the_background() {
        let dir = tempfile::tempdir().unwrap();
        let checkpoint = dir.path().join("checkpoint.json");
        let path = PathBuf::from("page.png");
        let pages = vec![(path.clone(), vec![Block::new(Some([0., 0., 1., 1.]), "old".into())])];
        let mut review = Review::new(pages.clone(), false, Engine::MangaOcr);
        let (sender, receiver) = mpsc::channel();
        review.pending = Some(CropJob {
            target: CropRequest { engine: Engine::MangaOcr, page: 0, block: 0 }, receiver,
        });
        let mut app = crate::App {
            review: Some(review),
            review_open: true,
            ocr_job: Some(batch::OcrJob { paths: vec![path], completed: pages, failed: vec![] }),
            checkpoint_path: Some(checkpoint.clone()),
            ..Default::default()
        };
        app.finish_review(false);
        assert!(!app.can_retry_ocr());
        sender.send(Ok("new".into())).unwrap();
        app.render_review(&egui::Context::default());
        assert!(app.review_paused());
        assert!(!app.review.as_ref().unwrap().busy());
        assert!(app.can_retry_ocr());
        assert_eq!(app.ocr_job.as_ref().unwrap().pages()[0].1[0].text, "new");
        assert_eq!(batch::OcrJob::load(&checkpoint).unwrap().pages()[0].1[0].text, "new");
    }

    #[test]
    fn blank_box_ocr_keeps_the_reviewers_text() {
        let mut review = Review::new(
            vec![(PathBuf::from("chapter.png"), vec![Block::new(Some([0.1, 0.1, 0.5, 0.5]), "Edited text".into())])],
            false, Engine::MangaOcr,
        );
        let ctx = egui::Context::default();
        for (result, expected) in [(" \n", "Edited text"), ("New text", "New text")] {
            let (sender, receiver) = mpsc::channel();
            review.pending = Some(CropJob {
                target: CropRequest { engine: Engine::Gemini, page: 0, block: 0 },
                receiver,
            });
            sender.send(Ok(result.into())).unwrap();
            review.poll_ocr(&ctx);
            assert_eq!(review.pages[0].1[0].text, expected);
            assert!(!review.busy());
        }
    }

    #[test]
    #[ignore = "requires pag_002.jpg and local ONNX weights"]
    fn manual_furigana_box_uses_the_selected_ocr() {
        let path = PathBuf::from(std::env::var_os("LASDA_UI_SAMPLE").unwrap());
        let dir = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let (w, h) = image::image_dimensions(&path).unwrap();
        let mut review = Review::new(vec![(path, vec![])], false, Engine::MangaOcr);
        review.insert_box([
            994.0 / w as f32,
            715.0 / h as f32,
            1012.0 / w as f32,
            779.0 / h as f32,
        ]);
        let mut app = crate::App {
            review: Some(review),
            manga_dir: dir.join("manga-ocr"),
            ..Default::default()
        };
        let ctx = egui::Context::default();
        app.start_box_ocr(&ctx);
        let review = app.review.as_mut().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while review.busy() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
            review.poll_ocr(&ctx);
        }
        assert!(!review.busy());
        assert_eq!(review.pages[0].1[0].text, "なまえ", "{}", review.message);
        println!("{}", review.output());
    }

    #[test]
    fn manga_reverses_rows_but_manhwa_keeps_vertical_order() {
        let left = [10.0, 12.0, 40.0, 52.0];
        let right = [80.0, 16.0, 110.0, 56.0];
        let next = [85.0, 75.0, 115.0, 115.0];
        for (order, expected) in [
            (ReadingOrder::Manga, [right, left, next]),
            (ReadingOrder::Manhwa, [left, right, next]),
            (ReadingOrder::Comic, [left, right, next]),
        ] {
            let mut boxes = [next, right, left];
            sort_boxes(&mut boxes, order);
            assert_eq!(boxes, expected);
        }
    }

    #[test]
    #[ignore = "requires a real sample and local ONNX weights"]
    fn local_page_ocr_renders_the_review() {
        let path = PathBuf::from(std::env::var_os("LASDA_UI_SAMPLE").unwrap());
        let dir = PathBuf::from(std::env::var_os("LASDA_MODELS").unwrap());
        let detector = Detector::load(&dir.join("comictextdetector.pt.onnx")).unwrap();
        let reader = MangaOcr::load(&dir.join("manga-ocr")).unwrap();
        let blocks = local_blocks(
            &path,
            &detector,
            &reader,
            &OcrProfile {
                order: ReadingOrder::Manga,
                ..Default::default()
            },
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(
            blocks
                .iter()
                .all(|block| block.area.is_some() && !block.text.trim().is_empty())
        );
        let mut app = crate::App::default();
        app.add(vec![path.clone()]);
        let review = Review::new(
            vec![(app.pages[0].path.clone(), blocks)],
            false,
            Engine::MangaOcr,
        );
        let output = review.output();
        println!("{output}");
        app.review = Some(review);
        app.review_after_ocr = true;
        app.finish_ocr(output);
        let ctx = egui::Context::default();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    egui::Pos2::ZERO,
                    Vec2::new(1280.0, 720.0),
                )),
                ..Default::default()
            };
            let rendered = ctx.run(input, |ctx| app.render_review(ctx));
            assert!(!rendered.shapes.is_empty());
        }
        assert!(
            app.review
                .as_ref()
                .unwrap()
                .preview
                .as_ref()
                .unwrap()
                .1
                .is_some()
        );
    }
}

#[test]
fn manga_panel_gutter_takes_priority_over_balloon_height() {
    let mut page = image::RgbImage::from_pixel(200, 200, image::Rgb([255; 3]));
    for y in 0..200 {
        for x in [94, 105] { page.put_pixel(x, y, image::Rgb([0; 3])); }
    }
    let left = [30., 20., 80., 60.];
    let right = [115., 100., 150., 140.];
    assert_eq!(order_manga_panels(&page, vec![left, right]), [right, left]);
    let plain = image::RgbImage::from_pixel(200, 200, image::Rgb([255; 3]));
    assert_eq!(order_manga_panels(&plain, vec![left, right]), [left, right]);
    // Even when the two boxes span less than 40 pixels horizontally, check the vertical gutter.
    let narrow = vec![([86., 20., 93., 60.], 1), ([106., 100., 114., 140.], 2)];
    let sorted = order_manga_panels_by(&page, narrow.clone(), |entry| entry.0);
    assert_eq!(sorted, [narrow[1], narrow[0]]);
}

#[test]
#[ignore = "requires local chapter audit images"]
fn chapter_japanese_layout_regression() {
    let base = PathBuf::from(std::env::var_os("AUDIT_CHAPTER").unwrap());
    let rows: Pages = serde_json::from_slice(&std::fs::read(base.join("audit.json")).unwrap()).unwrap();
    let (path, blocks) = &rows[3];
    let image = crate::input_image::open(path).unwrap().into_rgb8();
    let scale = |a: [f32; 4], image: &image::RgbImage| [
        a[0] * image.width() as f32, a[1] * image.height() as f32,
        a[2] * image.width() as f32, a[3] * image.height() as f32,
    ];
    let areas: Vec<_> = blocks.iter().map(|b| scale(b.area.unwrap(), &image)).collect();
    let sorted = order_manga_panels(&image, areas.clone());
    assert_eq!(sorted[0], areas[1], "{sorted:?}");
    let (path, blocks) = &rows[9];
    let image = crate::input_image::open(path).unwrap().into_rgb8();
    let bbox = scale(blocks[1].area.unwrap(), &image);
    let parts = crate::detector::split_offset_vertical_text(&image, &crate::detector::BoxDetection {
        xyxy: bbox, score: 1., class: 1,
    }).expect("staggered vertical groups should separate");
    eprintln!("{:?} {:?}", parts[0].xyxy, parts[1].xyxy);
}
