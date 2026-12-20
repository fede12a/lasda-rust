use eframe::egui::{self, Rect, Ui, Vec2};
use image::{DynamicImage, RgbaImage};
use std::collections::HashMap;

/// Keep long strips at their original resolution and upload only visible tiles.
pub struct ImagePreview {
    pixels: RgbaImage,
    strip: bool,
    side: u32,
    tiles: HashMap<(u32, u32), egui::TextureHandle>,
}

impl ImagePreview {
    pub fn new(ctx: &egui::Context, image: DynamicImage, thumbnail_limit: u32) -> Self {
        Self::prepare(image, thumbnail_limit, Self::texture_side(ctx))
    }

    pub fn texture_side(ctx: &egui::Context) -> u32 {
        ctx.input(|input| input.max_texture_side.clamp(1, 1024)) as u32
    }

    pub fn prepare(image: DynamicImage, thumbnail_limit: u32, side: u32) -> Self {
        let strip = image.height() >= image.width().saturating_mul(3);
        let pixels = if !strip && image.width().max(image.height()) > thumbnail_limit {
            image.thumbnail(thumbnail_limit, thumbnail_limit).into_rgba8()
        } else {
            image.into_rgba8()
        };
        Self {
            pixels,
            strip,
            side,
            tiles: HashMap::new(),
        }
    }

    pub fn display_size(&self, available: Vec2, zoom: f32) -> Vec2 {
        let size = egui::vec2(self.pixels.width() as f32, self.pixels.height() as f32);
        let fit_width = available.x / size.x;
        let fit = if self.strip {
            fit_width.min(1.0)
        } else {
            fit_width.min(available.y / size.y).min(1.0)
        };
        size * fit * zoom
    }

    pub fn show(&mut self, ui: &mut Ui, id: impl std::hash::Hash) {
        let size = self.display_size(ui.available_size(), 1.0);
        egui::ScrollArea::both().id_salt(id).show(ui, |ui| {
            let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
            self.paint(ui, rect);
        });
    }

    pub fn paint(&mut self, ui: &Ui, rect: Rect) {
        let visible = rect.intersect(ui.clip_rect());
        if !visible.is_positive() {
            return;
        }
        let scale = rect.width() / self.pixels.width() as f32;
        let side = self.side;
        let span = |min: f32, max: f32, origin: f32, extent: u32| {
            let first = ((min - origin) / scale).floor() as u32 / side;
            let end = (((max - origin) / scale).ceil() as u32).min(extent);
            first..end.div_ceil(side)
        };
        let xs = span(visible.min.x, visible.max.x, rect.min.x, self.pixels.width());
        let ys = span(visible.min.y, visible.max.y, rect.min.y, self.pixels.height());
        self.tiles.retain(|(x, y), _| xs.contains(x) && ys.contains(y));
        let mut new_tiles = 0;
        for row in ys {
            for column in xs.clone() {
                let (x, y) = (column * side, row * side);
                let w = side.min(self.pixels.width() - x);
                let h = side.min(self.pixels.height() - y);
                let entry = self.tiles.entry((column, row));
                if matches!(&entry, std::collections::hash_map::Entry::Vacant(_)) && new_tiles >= 2 {
                    ui.ctx().request_repaint();
                    continue;
                }
                let tile = entry.or_insert_with(|| {
                    new_tiles += 1;
                    let pixels = image::imageops::crop_imm(&self.pixels, x, y, w, h).to_image();
                    ui.ctx().load_texture(
                        "page preview tile",
                        egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], pixels.as_raw()),
                        egui::TextureOptions::LINEAR,
                    )
                });
                let min = rect.min + egui::vec2(x as f32, y as f32) * scale;
                let max = rect.min + egui::vec2((x + w) as f32, (y + h) as f32) * scale;
                egui::Image::new(&*tile).paint_at(ui, Rect::from_min_max(min, max));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_preview_preserves_pixels_and_loads_only_visible_tiles() {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(780.0, 450.0))),
            max_texture_side: Some(1024),
            ..Default::default()
        };
        let _ = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let mut image = RgbaImage::new(690, 14400);
                image.put_pixel(355, 11112, image::Rgba([79, 18, 55, 255]));
                let mut preview = ImagePreview::new(ctx, DynamicImage::ImageRgba8(image), 1600);
                assert_eq!(preview.pixels.dimensions(), (690, 14400));
                assert_eq!(preview.pixels.get_pixel(355, 11112).0, [79, 18, 55, 255]);
                let size = preview.display_size(egui::vec2(345.0, 420.0), 1.0);
                assert_eq!(size, egui::vec2(345.0, 7200.0));
                let start = ui.min_rect().min;
                preview.paint(ui, Rect::from_min_size(start, size));
                assert!(preview.tiles.contains_key(&(0, 0)));
                assert!(preview.tiles.len() <= 2);
                let visible_tile = preview.tiles[&(0, 0)].id();
                preview.paint(ui, Rect::from_min_size(start - egui::vec2(0.0, 20000.0), size));
                assert_eq!(preview.tiles[&(0, 0)].id(), visible_tile);
                preview.paint(ui, Rect::from_min_size(start - egui::vec2(0.0, 5500.0), size));
                assert!(!preview.tiles.contains_key(&(0, 0)));
                assert!(preview.tiles.contains_key(&(0, 10)));
                assert!(preview.tiles.values().all(|tile| tile.size().iter().all(|&n| n <= 1024)));
            });
        });
    }
}
