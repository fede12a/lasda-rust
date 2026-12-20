//! Recover printed vertical ruby using independent OCR and geometric alignment.
use anyhow::Result;
use image::RgbImage;

#[derive(Clone, Copy, Debug)]
struct Column {
    x: u32,
    right: u32,
    top: u32,
    bottom: u32,
}
impl Column {
    fn width(self) -> u32 {
        self.right - self.x
    }
}
fn ink(image: &RgbImage, x: u32, y: u32) -> bool {
    image
        .get_pixel(x, y)
        .0
        .iter()
        .map(|v| u32::from(*v))
        .sum::<u32>()
        < 450
}
fn columns(image: &RgbImage, min_ink: usize) -> Vec<Column> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for x in 0..image.width() {
        if (0..image.height()).filter(|&y| ink(image, x, y)).take(min_ink).count() < min_ink {
            continue;
        }
        if let Some(last) = runs.last_mut()
            && last.1 == x
        {
            last.1 = x + 1;
        } else {
            runs.push((x, x + 1));
        }
    }
    let max = runs.iter().map(|(a, b)| b - a).max().unwrap_or(0);
    let mut merged: Vec<(u32, u32)> = Vec::new();
    for (a, b) in runs {
        if let Some(last) = merged.last_mut()
            && a - last.1 <= 2
            && (b - last.0) * 100 < max * 65
        {
            last.1 = b;
        } else {
            merged.push((a, b));
        }
    }
    merged
        .into_iter()
        .filter_map(|(x, right)| {
            let ys: Vec<_> = (0..image.height())
                .filter(|&y| (x..right).any(|xx| ink(image, xx, y)))
                .collect();
            Some(Column {
                x,
                right,
                top: *ys.first()?,
                bottom: ys.last()? + 1,
            })
        })
        .collect()
}
fn crop(image: &RgbImage, c: Column, pad: u32) -> RgbImage {
    // White padding avoids including neighboring glyphs.
    let mut out = RgbImage::from_pixel(
        c.width() + 2 * pad,
        c.bottom - c.top + 2 * pad,
        image::Rgb([255; 3]),
    );
    image::imageops::replace(
        &mut out,
        &image::imageops::crop_imm(image, c.x, c.top, c.width(), c.bottom - c.top).to_image(),
        pad.into(),
        pad.into(),
    );
    out
}
fn kanji(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x9fff | 0xf900..=0xfaff | 0x20000..=0x3134f)
}
fn kana(c: char) -> bool {
    matches!(c as u32, 0x3041..=0x3096 | 0x30a1..=0x30fa) || c == 'ー'
}

pub fn inline(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut chars = text.chars();
    let mut follows_kanji = false;
    while let Some(ch) = chars.next() {
        if follows_kanji && matches!(ch, '(' | '（') {
            let closing = if ch == '(' { ')' } else { '）' };
            let mut tail = chars.clone();
            let mut bytes = 0;
            let mut matched = false;
            while let Some(c) = tail.next() {
                if kana(c) {
                    bytes += c.len_utf8();
                    continue;
                }
                if c == closing && bytes > 0 {
                    output.push_str(&chars.as_str()[..bytes]);
                    chars = tail.clone();
                    matched = true;
                }
                break;
            }
            if !matched {
                output.push(ch);
            }
        } else {
            output.push(ch);
        }
        follows_kanji = kanji(ch) || ch == '々';
    }
    output
}

// Find character boundaries near horizontal ink valleys; dakuten are not separate characters.
fn punctuation(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(
            c,
            '…' | '⋯'
                | '！'
                | '？'
                | '。'
                | '、'
                | '・'
                | '「'
                | '」'
                | '『'
                | '』'
                | '（'
                | '）'
        )
}

fn ruby_groups(image: &RgbImage, column: Column) -> Vec<Column> {
    let gap = (column.width() * 5 / 4).max(5);
    let mut groups: Vec<Column> = Vec::new();
    for y in column.top..column.bottom {
        if !(column.x..column.right).any(|x| ink(image, x, y)) {
            continue;
        }
        if let Some(group) = groups.last_mut()
            && y - group.bottom < gap
        {
            group.bottom = y + 1;
        } else {
            groups.push(Column {
                top: y,
                bottom: y + 1,
                ..column
            });
        }
    }
    groups
}

fn boundaries(image: &RgbImage, col: Column, count: usize) -> Vec<f32> {
    let height = (col.bottom - col.top) as f32;
    let pitch = height / count as f32;
    let mut result = vec![col.top as f32];
    for i in 1..count {
        let target = col.top as f32 + pitch * i as f32;
        let low = (target - pitch * 0.24).max(col.top as f32) as u32;
        let high = (target + pitch * 0.24).min(col.bottom as f32) as u32;
        let best = (low..high)
            .min_by(|&a, &b| {
                let score = |y| {
                    (col.x..col.right).filter(|&x| ink(image, x, y)).count() as f32
                        + (y as f32 - target).abs() * 0.04
                };
                score(a).total_cmp(&score(b))
            })
            .unwrap_or(target as u32);
        result.push(best as f32);
    }
    result.push(col.bottom as f32);
    result
}
fn annotate(
    image: &RgbImage,
    main: Column,
    text: &str,
    ruby: Column,
    reading: &str,
) -> Option<Vec<String>> {
    let chars: Vec<_> = text.chars().filter(|c| !c.is_whitespace()).collect();
    if chars.is_empty() {
        return None;
    }
    // A vertical run such as "!!!" can occupy the space of one glyph.
    let mut slots = Vec::new();
    for (i, &c) in chars.iter().enumerate() {
        if i == 0 || c != chars[i - 1] || !punctuation(c) {
            slots.push(i);
        }
    }
    let main_edges = boundaries(image, main, slots.len());
    let ruby_chars: Vec<_> = reading.chars().collect();
    let ruby_edges = boundaries(image, ruby, ruby_chars.len());
    let mut readings = vec![String::new(); chars.len()];
    let mut previous = None;
    for (i, c) in ruby_chars.into_iter().enumerate() {
        let center = (ruby_edges[i] + ruby_edges[i + 1]) / 2.0;
        // A prolonged sound mark belongs to its preceding kana even when it crosses a slot boundary.
        let index = if c == 'ー' {
            previous?
        } else {
            slots[(0..slots.len())
                .find(|&j| center >= main_edges[j] && center < main_edges[j + 1])?]
        };
        if !kanji(chars[index]) && !matches!(chars[index], '×' | 'X' | 'x') {
            return None;
        }
        readings[index].push(c);
        previous = Some(index);
    }
    Some(readings)
}

fn significant(text: &str) -> impl Iterator<Item = char> + '_ {
    text.chars()
        .filter(|c| !c.is_whitespace() && !punctuation(*c))
        .map(|c| match c {
            '×' => 'x',
            other => other.to_ascii_lowercase(),
        })
}

/// Geometry stage of [`extract`]: the main text columns (in reading order) and, for each, the printed
/// ruby column next to it. `None` when the crop has no usable ruby layout.
fn plan(image: &RgbImage) -> Option<(Vec<Column>, Vec<Option<Column>>)> {
    plan_columns(columns(image, 3)).or_else(|| plan_columns(columns(image, 2)))
}

fn plan_columns(cols: Vec<Column>) -> Option<(Vec<Column>, Vec<Option<Column>>)> {
    let max = cols.iter().map(|c| c.width()).max().unwrap_or(0);
    if max < 12 {
        return None;
    }
    let mut main: Vec<_> = cols
        .iter()
        .copied()
        .filter(|c| c.width() * 100 >= max * 65)
        .collect();
    main.reverse();
    let pairs: Vec<_> = main
        .iter()
        .map(|m| {
            cols.iter().copied().find(|r| {
                r.x >= m.right
                    && r.x - m.right <= max / 2
                    && r.width() * 100 < max * 65
                    && r.width() >= 4
                    && r.top < m.bottom
                    && r.bottom > m.top
            })
        })
        .collect();
    pairs.iter().any(Option::is_some).then_some((main, pairs))
}
/// When a crop includes the speech balloon or panel rules, their long strokes can connect
/// otherwise separate columns in the projection. Work on a copy used only for layout.
fn column_ink(image: &RgbImage) -> RgbImage {
    let (w, h) = image.dimensions();
    let (width, height) = (w as usize, h as usize);
    let mut map: Vec<_> = image.pixels().map(|p| {
        let [r, g, b] = p.0.map(u16::from);
        u8::from(r + g + b < 390)
    }).collect();
    let mut clean = RgbImage::from_pixel(w, h, image::Rgb([255; 3]));
    let mut component = Vec::new();
    for start in 0..map.len() {
        if map[start] == 0 { continue; }
        map[start] = 0;
        component.clear();
        component.push(start);
        let (mut left, mut right, mut top, mut bottom) = (width, 0, height, 0);
        let mut next = 0;
        while let Some(&i) = component.get(next) {
            next += 1;
            let (x, y) = (i % width, i / width);
            left = left.min(x);
            right = right.max(x);
            top = top.min(y);
            bottom = bottom.max(y);
            for (x, y) in [
                (x.wrapping_sub(1), y), (x + 1, y),
                (x, y.wrapping_sub(1)), (x, y + 1),
            ] {
                if x < width && y < height {
                    let n = y * width + x;
                    if std::mem::take(&mut map[n]) != 0 {
                        component.push(n);
                    }
                }
            }
        }
        let (cw, ch) = (right - left + 1, bottom - top + 1);
        let touches_side = left == 0 || right + 1 == width;
        if ch > (height / 3).max(16)
            || (touches_side && ch > height / 5)
            || cw > (width * 2 / 3).max(16)
            || component.len() < (width.min(height) / 28).clamp(2, 10)
        {
            continue;
        }
        for &i in &component {
            clean.put_pixel((i % width) as u32, (i / width) as u32, image::Rgb([0; 3]));
        }
    }
    clean
}

/// Return isolated columns only when the main text and its ruby have separate ink bands.
pub(crate) fn remote_vertical_crops(image: &RgbImage, read_ruby: bool) -> Option<Vec<RgbImage>> {
    let plan = remote_column_plan(image, read_ruby).or_else(|| {
        if u64::from(image.width()) * u64::from(image.height()) > 2_000_000 { return None; }
        let clean = column_ink(image);
        remote_column_plan(&clean, read_ruby).or_else(|| projected_columns(&clean, read_ruby))
    }).or_else(|| upper_band_columns(image, read_ruby))?;
    Some(plan.into_iter().map(|column| crop(image, column, 3)).collect())
}

// For tall text over artwork, the lower half may be full of lines from the drawing.
// Use the shared upper band of the two columns to find the separator.
fn upper_band_columns(image: &RgbImage, read_ruby: bool) -> Option<Vec<Column>> {
    let (w, h) = image.dimensions();
    if w < 36 || h < 2 * w {
        return None;
    }
    let top = h / 24;
    let bottom = h * 2 / 5;
    let ink_count = |x| (top..bottom).filter(|&y| ink(image, x, y)).count();
    let counts: Vec<_> = (0..w).map(ink_count).collect();
    let mut bands: Vec<(u32, u32)> = Vec::new();
    for x in 2..w - 2 {
        let count: usize = counts[(x - 2) as usize..=(x + 2) as usize].iter().sum();
        if count * 100 < 90 * (bottom - top) as usize {
            continue;
        }
        if let Some(last) = bands.last_mut() && x - last.1 <= (w / 30).max(2) {
            last.1 = x + 1;
        } else {
            bands.push((x, x + 1));
        }
    }
    let main: Vec<_> = bands.into_iter().filter(|&(l, r)| {
        r < w - w / 16 && r - l >= w / 6 && r - l <= w * 2 / 5
    }).collect();
    let [(l, mid), (right, end)] = *main.as_slice() else { return None; };
    if right - mid < w / 10 || (mid - l).abs_diff(end - right) > w / 8 {
        return None;
    }
    let padding = if read_ruby { (mid - l) / 2 } else { 0 };
    Some(vec![
        Column { x: right - 2, right: (end + 3).min(w), top: 0, bottom: h },
        Column { x: l - 2, right: (mid + padding + 3).min(right - 3), top: 0, bottom: h },
    ])
}

pub(crate) struct RemoteRuby {
    main: Column,
    guides: Vec<Column>,
}

impl RemoteRuby {
    pub(crate) fn find(image: &RgbImage) -> Option<Self> {
        let (main, pairs) = plan(image)?;
        let [main] = *main.as_slice() else { return None; };
        if main.bottom - main.top < 2 * main.width() || glyph_spans(image, main) < 2 {
            return None;
        }
        let groups = ruby_groups(image, pairs[0]?);
        (!groups.is_empty()).then_some(Self { main, guides: groups })
    }

    pub(crate) fn guide_count(&self) -> usize {
        self.guides.len()
    }

    pub(crate) fn main_image(&self, image: &RgbImage) -> RgbImage {
        crop(image, self.main, 3)
    }

    pub(crate) fn guide_images(&self, image: &RgbImage) -> std::vec::IntoIter<RgbImage> {
        self.guides.iter().map(|&guide| crop(image, guide, 4)).collect::<Vec<_>>().into_iter()
    }

    pub(crate) fn annotate(&self, image: &RgbImage, text: &str, readings: &[String]) -> String {
        let chars: Vec<_> = text.chars().filter(|c| !c.is_whitespace()).collect();
        if chars.is_empty() {
            return text.to_owned();
        }
        let edges = boundaries(image, self.main, chars.len());
        let mut insertions = vec![String::new(); chars.len()];
        for (guide, reading) in self.guides.iter().zip(readings) {
            let reading = reading.trim();
            if reading.is_empty() || !reading.chars().all(kana) {
                continue;
            }
            let last = (0..chars.len()).rfind(|&index| {
                let overlap = edges[index + 1].min(guide.bottom as f32)
                    - edges[index].max(guide.top as f32);
                kanji(chars[index]) && overlap >= (edges[index + 1] - edges[index]) * 0.3
            });
            if let Some(index) = last {
                insertions[index].push_str(reading);
            }
        }
        let mut output = String::new();
        let mut insertions = insertions.iter();
        for c in text.chars() {
            output.push(c);
            if !c.is_whitespace() && let Some(reading) = insertions.next() && !reading.is_empty() {
                output.push('(');
                output.push_str(reading);
                output.push(')');
            }
        }
        output
    }
}

fn projected_columns(image: &RgbImage, read_ruby: bool) -> Option<Vec<Column>> {
    let (w, h) = image.dimensions();
    let base = (h / 70).clamp(3, 5) as usize;
    [base, base * 2, base * 3].into_iter().filter_map(|minimum| {
        let mut cols = columns(image, minimum);
        // A strong band reaching an edge may be the balloon outline or artwork.
        cols.retain(|c| c.x > 0 && c.right < w && c.width() >= 2);
        let width = cols.iter().map(|c| c.width()).max()?;
        if width < 8 {
            return None;
        }
        let full_width = |c: Column| c.width() * 100 >= width * 65;
        merge_column_fragments(&mut cols, width);
        let mut main: Vec<_> = cols.into_iter().filter(|&c| {
            full_width(c) && (c.bottom - c.top) * 2 >= c.width() * 3
                && glyph_spans(image, c) >= 2
        }).collect();
        if main.len() < 2 || main.len() > 8
            || main.windows(2).any(|pair| pair[1].x - pair[0].right < width / 10)
        {
            return None;
        }
        if read_ruby {
            // Guides can be too thin to survive the stronger projection. Keep the
            // space just to the right, up to the next main column.
            for i in 0..main.len() {
                let limit = main.get(i + 1).map_or(w, |next| next.x.saturating_sub(2));
                let guide_width = main[i].width() * 2 / 3;
                main[i].right = (main[i].right + guide_width).min(limit.max(main[i].right));
            }
        }
        main.reverse();
        Some((minimum, main))
    }).max_by_key(|(minimum, columns)| (columns.len(), std::cmp::Reverse(*minimum)))
        .map(|(_, columns)| columns)
}

fn glyph_spans(image: &RgbImage, c: Column) -> usize {
    let mut spans = 0;
    let mut height = 0;
    for y in c.top..=c.bottom {
        if y < c.bottom && (c.x..c.right).any(|x| ink(image, x, y)) {
            height += 1;
        } else {
            spans += usize::from(height * 2 >= c.width());
            height = 0;
        }
    }
    spans
}

fn merge_column_fragments(cols: &mut Vec<Column>, width: u32) {
    let mut index = 1;
    while index < cols.len() {
        let (left, right) = (cols[index - 1], cols[index]);
        if left.width() * 100 < width * 65 && right.width() * 100 < width * 65
            && right.x - left.right <= 2 && (right.right - left.x) <= width
            && left.top < right.bottom && right.top < left.bottom
        {
            cols[index - 1] = Column { right: right.right, top: left.top.min(right.top),
                bottom: left.bottom.max(right.bottom), ..left };
            cols.remove(index);
        } else {
            index += 1;
        }
    }
}

fn remote_column_plan(image: &RgbImage, read_ruby: bool) -> Option<Vec<Column>> {
    let mut cols = columns(image, (image.height() as usize / 36).clamp(2, 5));
    let edge_margin = (image.height() / 16).max(1);
    if cols.iter().any(|c| (c.x == 0 || c.right == image.width())
        && c.top < edge_margin && c.bottom > image.height() - edge_margin)
    {
        return None;
    }
    let width = cols.iter().map(|c| c.width()).max()?;
    if width < 8 {
        return None;
    }
    let is_main = |c: Column| c.width() * 100 >= width * 65;
    merge_column_fragments(&mut cols, width);
    let main: Vec<_> = cols.iter().copied().filter(|&c| is_main(c)).collect();
    if main.is_empty() || main.iter().any(|c| (c.bottom - c.top) * 2 < c.width() * 3)
        || !main.iter().any(|&c| glyph_spans(image, c) >= 2)
    {
        return None;
    }
    let mut texts = Vec::with_capacity(main.len());
    let mut used = vec![false; cols.len()];
    for (index, &column) in main.iter().enumerate().rev() {
        let next_main = main.get(index + 1).map_or(image.width(), |c| c.x);
        let mut region = column;
        for (i, ruby) in cols.iter().enumerate() {
            if ruby.x >= column.right && ruby.right <= next_main
                && ruby.x - column.right <= width / 2
                && !is_main(*ruby) && ruby.width() >= 2
                && ruby.top < column.bottom && ruby.bottom > column.top
            {
                used[i] = true;
                if read_ruby {
                    region.right = region.right.max(ruby.right);
                    region.top = region.top.min(ruby.top);
                    region.bottom = region.bottom.max(ruby.bottom);
                }
            }
        }
        texts.push(region);
    }
    if (texts.len() == 1 && !used.iter().any(|&ruby| ruby))
        || cols.iter().zip(used).any(|(&c, ruby)| !ruby && !is_main(c))
    {
        return None;
    }
    Some(texts)
}

pub fn extract(
    image: &RgbImage,
    mut original: String,
    mut recognize: impl FnMut(&RgbImage) -> Result<String>,
) -> Result<String> {
    if !original.chars().any(kanji) || image.height() < 24 {
        return Ok(original);
    }
    let size = format!("{}x{}", image.width(), image.height());
    let Some((main, pairs)) = plan(image) else {
        crate::log::info(format!(
            "Furigana: skipped; no ruby layout found; crop {size}"
        ));
        return Ok(original);
    };
    let mut texts = Vec::new();
    for m in &main {
        texts.push(recognize(&crop(image, *m, 3))?);
    }
    // Align complete columns against the full transcription at either end. Ignore the
    // mismatching middle and preserve the original wording and punctuation.
    let mut full: Vec<_> = significant(&original).collect();
    let separate: Vec<_> = texts.iter().flat_map(|text| significant(text)).collect();
    if full.len() == separate.len()
        && full.iter().zip(&separate).filter(|(a, b)| a != b).take(2).count() == 1
    {
        // A small change to the framing can resolve a single glyph. Use the second
        // reading only if it agrees with independently recognized columns.
        let region = Column { x: 0, right: image.width(), top: 0, bottom: image.height() };
        let framed = recognize(&crop(image, region, 1))?;
        if significant(&framed).eq(separate.iter().copied()) {
            original = framed;
            full.clone_from(&separate);
        }
    }
    let prefix = full.iter().zip(&separate).take_while(|(a, b)| a == b).count();
    let suffix = full.iter().rev().zip(separate.iter().rev())
        .take_while(|(a, b)| a == b).count();
    let exact = prefix == full.len() && prefix == separate.len();
    if !exact && prefix + suffix > full.len().min(separate.len()) {
        return Ok(original);
    }
    let mut annotations = vec![String::new(); full.len()];
    let mut annotated_columns = 0;
    let mut offset = 0;
    for ((m, text), ruby) in main.into_iter().zip(texts).zip(pairs) {
        let start = offset;
        offset += significant(&text).count();
        let position = if offset <= prefix {
            start
        } else if start >= separate.len() - suffix {
            full.len() - (separate.len() - start)
        } else {
            continue;
        };
        let Some(ruby) = ruby else { continue };
        let mut readings = vec![String::new(); text.chars().filter(|c| !c.is_whitespace()).count()];
        // A strip can contain several readings separated by one or more unannotated glyphs.
        for group in ruby_groups(image, ruby) {
            let height = group.bottom - group.top;
            let single = height * 4 <= group.width() * 5;
            let tiny = single && height.max(group.width()) <= 8;
            let pad = if tiny {
                // Keep tiny isolated kana from filling the model's resized input.
                9
            } else if single {
                (group.width() * 3 / 5).max(3)
            } else {
                3
            };
            let reading = recognize(&crop(image, group, pad))?;
            if tiny
                && reading.chars().count() == 1
                && reading.starts_with(|c| matches!(c, 'ァ'..='ヺ'))
                && recognize(&crop(image, group, pad + 2))? != reading
            {
                continue;
            }
            if !reading.is_empty()
                && (!single || reading.chars().count() == 1)
                && reading.chars().all(kana)
                && let Some(found) = annotate(image, m, &text, group, &reading)
            {
                for (dest, part) in readings.iter_mut().zip(found) {
                    dest.push_str(&part);
                }
            }
        }
        annotated_columns += usize::from(readings.iter().any(|r| !r.is_empty()));
        for (dest, reading) in annotations[position..].iter_mut().zip(
            text.chars()
                .filter(|c| !c.is_whitespace())
                .zip(readings)
                .filter_map(|(c, reading)| (!punctuation(c)).then_some(reading)),
        ) {
            *dest = reading;
        }
    }
    let mut output = String::new();
    let mut readings = annotations.into_iter();
    for c in original.chars() {
        output.push(c);
        if !c.is_whitespace()
            && !punctuation(c)
            && let Some(reading) = readings.next().filter(|r| !r.is_empty())
        {
            output.push('(');
            output.push_str(&reading);
            output.push(')');
        }
    }
    crate::log::info(format!(
        "Furigana: crop {size}; annotated {annotated_columns} columns; all column readings match: {exact}"
    ));
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upper_band_keeps_short_right_column_above_artwork() {
        let mut image = RgbImage::from_pixel(150, 350, image::Rgb([255; 3]));
        for (xs, ys, value) in [
            (19..58, 20..52, 25), (19..58, 62..93, 25), (19..58, 106..134, 25),
            (19..58, 158..190, 25), (19..58, 207..235, 25),
            (88..126, 18..47, 45), (88..126, 62..91, 45), (88..126, 108..135, 45),
            (59..150, 170..350, 0),
        ] {
            for y in ys {
                for x in xs.clone() {
                    image.put_pixel(x, y, image::Rgb([value; 3]));
                }
            }
        }
        let columns = upper_band_columns(&image, false).unwrap();
        assert_eq!(columns.len(), 2);
        assert!(columns[0].x > columns[1].right);
        assert!(columns[0].x <= 88 && columns[0].right >= 126);
        assert_eq!(columns[1].bottom, image.height());
    }

    #[test]
    fn remote_ruby_is_aligned_to_the_kanji_and_never_becomes_dialogue() {
        let mut image = RgbImage::from_pixel(45, 120, image::Rgb([255; 3]));
        for y in 2..116 {
            if y % 24 < 20 {
                for x in 4..24 {
                    image.put_pixel(x, y, image::Rgb([0; 3]));
                }
            }
        }
        let plan = RemoteRuby {
            main: Column { x: 4, right: 24, top: 0, bottom: 120 },
            guides: vec![
                Column { x: 28, right: 36, top: 1, bottom: 44 },
                Column { x: 28, right: 36, top: 74, bottom: 119 },
            ],
        };
        assert_eq!(plan.annotate(&image, "一瞬の油断", &["いっしゅん".into(), "ゆだん".into()]),
            "一瞬(いっしゅん)の油断(ゆだん)");
        assert_eq!(plan.annotate(&image, "一瞬の油断", &["余計".into(), "".into()]), "一瞬の油断");
    }

    #[test]
    fn ignores_balloon_edges_and_orders_disconnected_kana_fragments() {
        let mut image = RgbImage::from_pixel(120, 120, image::Rgb([255; 3]));
        for (xs, ys, value) in [
            (0..15, 0..120, 0), (105..120, 0..120, 0),
            (26..36, 15..26, 10), (26..36, 33..45, 10),
            (38..45, 16..27, 10), (38..45, 34..46, 10),
            (69..91, 14..30, 40), (69..91, 43..59, 40), (69..91, 70..86, 40),
        ] {
            for y in ys {
                for x in xs.clone() {
                    image.put_pixel(x, y, image::Rgb([value; 3]));
                }
            }
        }
        let crops = remote_vertical_crops(&image, false).unwrap();
        assert_eq!(crops.len(), 2);
        assert!(crops[0].pixels().any(|pixel| pixel.0 == [40; 3]));
        assert!(crops[1].pixels().any(|pixel| pixel.0 == [10; 3]));
        assert!(crops.iter().flat_map(RgbImage::pixels).all(|pixel| pixel.0 != [0; 3]));
    }

    #[test]
    fn prolonged_sound_mark_stays_with_the_preceding_kana() {
        let im = RgbImage::from_pixel(45, 40, image::Rgb([255; 3]));
        let main = Column { x: 0, right: 24, top: 0, bottom: 40 };
        let ruby = Column { x: 30, right: 42, top: 0, bottom: 40 };
        assert_eq!(
            annotate(&im, main, "X坂", ruby, "スラーさ").unwrap(),
            ["スラー", "さ"]
        );
        assert!(significant("X坂").eq(significant("×坂")));
    }

    #[test]
    fn separated_readings_keep_their_positions_and_original_punctuation() {
        let mut image = RgbImage::from_pixel(60, 160, image::Rgb([255; 3]));
        for (x, y, w, h) in [
            (5, 5, 25, 25),
            (5, 35, 25, 25),
            (5, 65, 25, 25),
            (5, 95, 25, 25),
            (5, 125, 25, 25),
            (38, 10, 10, 12),
            (38, 75, 10, 12),
        ] {
            for xx in x..x + w {
                for yy in y..y + h {
                    image.put_pixel(xx, yy, image::Rgb([0; 3]));
                }
            }
        }
        let mut responses = ["気が早い！！！", "き", "はや"].into_iter();
        let output = extract(&image, "気が早い!!!".into(), |_| {
            Ok(responses.next().unwrap().into())
        })
        .unwrap();
        // The single-glyph guard rejects a two-kana guess on the second mark.
        assert_eq!(output, "気(き)が早い!!!");
        assert!(responses.next().is_none());
    }

    #[test]
    fn aligns_printed_readings_to_individual_kanji() {
        let mut im = RgbImage::from_pixel(60, 100, image::Rgb([255; 3]));
        for (x, y, w, h) in [
            (5, 2, 25, 38),
            (5, 52, 25, 38),
            (38, 2, 10, 15),
            (38, 24, 10, 15),
            (38, 52, 10, 15),
            (38, 74, 10, 15),
        ] {
            for xx in x..x + w {
                for yy in y..y + h {
                    im.put_pixel(xx, yy, image::Rgb([0; 3]));
                }
            }
        }
        let main = Column {
            x: 5,
            right: 30,
            top: 2,
            bottom: 90,
        };
        let ruby = Column {
            x: 38,
            right: 48,
            top: 2,
            bottom: 89,
        };
        assert_eq!(
            annotate(&im, main, "学校", ruby, "がっこう").unwrap(),
            ["がっ", "こう"]
        );
        assert!(annotate(&im, main, "学で", ruby, "がっこう").is_none());
    }
    #[test]
    fn no_ruby_keeps_primary_text_and_does_not_run_extra_ocr() {
        let im = RgbImage::from_pixel(60, 100, image::Rgb([255; 3]));
        assert_eq!(
            extract(&im, "学校".into(), |_| panic!("unexpected OCR")).unwrap(),
            "学校"
        );
    }
    #[test]
    fn valid_columns_use_printed_kana_and_invalid_readings_preserve_text() {
        let mut im = RgbImage::from_pixel(60, 100, image::Rgb([255; 3]));
        for (a, b) in [(5, 30), (38, 48)] {
            for x in a..b {
                for y in 5..85 {
                    im.put_pixel(x, y, image::Rgb([0; 3]));
                }
            }
        }
        let mut responses = ["学", "がく"].into_iter();
        assert_eq!(
            extract(&im, "学".into(), |_| Ok(responses.next().unwrap().into())).unwrap(),
            "学(がく)"
        );
        let mut responses = ["学", "漢字"].into_iter();
        assert_eq!(
            extract(&im, "学".into(), |_| Ok(responses.next().unwrap().into())).unwrap(),
            "学"
        );
        assert!(
            extract(&im, "学".into(), |_| anyhow::bail!("Cancelled"))
                .unwrap_err()
                .to_string()
                .contains("Cancelled")
        );
    }
    #[test]
    fn sparse_ruby_strokes_are_detected_when_the_default_pass_misses_them() {
        let mut im = RgbImage::from_pixel(40, 32, image::Rgb([255; 3]));
        for (xs, ys) in [(5..24, 4..24), (27..34, 10..12)] {
            for x in xs {
                for y in ys.clone() {
                    im.put_pixel(x, y, image::Rgb([0; 3]));
                }
            }
        }
        assert!(plan_columns(columns(&im, 3)).is_none());
        let (_, pairs) = plan(&im).unwrap();
        assert_eq!(pairs[0].map(Column::width), Some(7));
    }

    #[test]
    fn tiny_isolated_ruby_gets_extra_white_space() {
        let mut im = RgbImage::from_pixel(40, 32, image::Rgb([255; 3]));
        for (xs, ys) in [(5..24, 4..24), (27..34, 10..17)] {
            for x in xs {
                for y in ys.clone() {
                    im.put_pixel(x, y, image::Rgb([0; 3]));
                }
            }
        }
        let mut calls = 0;
        let result = extract(&im, "海".into(), |input| {
            calls += 1;
            match calls {
                1 => Ok("海".into()),
                2 => {
                    assert_eq!(input.dimensions(), (25, 25));
                    assert_eq!(input.get_pixel(0, 0).0, [255; 3]);
                    Ok("み".into())
                }
                _ => panic!("extra OCR call"),
            }
        }).unwrap();
        assert_eq!(result, "海(み)");
    }
    #[test]
    fn unstable_tiny_katakana_is_not_attached() {
        let mut im = RgbImage::from_pixel(40, 32, image::Rgb([255; 3]));
        for (xs, ys) in [(5..24, 4..24), (27..34, 10..17)] {
            for x in xs {
                for y in ys.clone() {
                    im.put_pixel(x, y, image::Rgb([0; 3]));
                }
            }
        }
        let mut reads = ["着", "ワ", "?"].into_iter();
        assert_eq!(extract(&im, "着".into(), |_| Ok(reads.next().unwrap().into())).unwrap(), "着");
        assert!(reads.next().is_none());
    }
    #[test]
    fn conflicting_columns_keep_original_transcription() {
        let mut im = RgbImage::from_pixel(60, 100, image::Rgb([255; 3]));
        for (a, b) in [(5, 30), (38, 48)] {
            for x in a..b {
                for y in 5..85 {
                    im.put_pixel(x, y, image::Rgb([0; 3]));
                }
            }
        }
        assert_eq!(
            extract(&im, "学校".into(), |_| Ok("別".into())).unwrap(),
            "学校"
        );
    }
    #[test]
    fn a_mismatched_column_does_not_discard_matching_ruby() {
        let mut im = RgbImage::from_pixel(96, 40, image::Rgb([255; 3]));
        for (xs, ys) in [(8..28, 4..32), (33..43, 10..22), (55..75, 4..32), (80..90, 10..22)] {
            for x in xs {
                for y in ys.clone() {
                    im.put_pixel(x, y, image::Rgb([0; 3]));
                }
            }
        }
        for (readings, expected) in [
            (["海", "別", "違う", "み"], "海(み)だ"),
            (["別", "海", "違う", "み"], "だ海(み)"),
        ] {
            let mut inputs = readings.into_iter();
            let original = if expected.starts_with('海') { "海だ" } else { "だ海" };
            assert_eq!(
                extract(&im, original.into(), |_| Ok(inputs.next().unwrap().into())).unwrap(),
                expected
            );
            assert!(inputs.next().is_none());
        }
    }

    #[test]
    fn framed_reading_can_correct_one_glyph_when_the_columns_agree() {
        let mut im = RgbImage::from_pixel(40, 32, image::Rgb([255; 3]));
        for (xs, ys) in [(5..24, 4..24), (27..34, 10..17)] {
            for x in xs {
                for y in ys.clone() {
                    im.put_pixel(x, y, image::Rgb([0; 3]));
                }
            }
        }
        let mut reads = ["海", "海", "み"].into_iter();
        assert_eq!(extract(&im, "瀬".into(), |_| Ok(reads.next().unwrap().into())).unwrap(), "海(み)");
        assert!(reads.next().is_none());
    }
    #[test]
    #[ignore = "diagnosis: set LASDA_CTD and LASDA_PAGE; prints the ruby geometry per detected box and padding"]
    fn diagnose_ruby_geometry_by_padding() {
        let detector = crate::detector::Detector::load(std::path::Path::new(
            &std::env::var("LASDA_CTD").unwrap(),
        ))
        .unwrap();
        let page = image::open(std::env::var("LASDA_PAGE").unwrap())
            .unwrap()
            .to_rgb8();
        let (w, h) = page.dimensions();
        let mut boxes: Vec<_> = detector
            .boxes(&page)
            .unwrap()
            .into_iter()
            .map(|b| b.xyxy)
            .collect();
        crate::review::sort_boxes(&mut boxes, crate::profile::ReadingOrder::Manga);
        for [x1, y1, x2, y2] in boxes {
            println!("box {:?}", [x1, y1, x2, y2].map(|v| v as i32));
            for pad in [2.0f32, 6.0, 12.0, 20.0] {
                let right_pad = if pad == 2.0 { 3.0 } else { pad };
                let (l, t) = (
                    (x1 - pad).floor().max(0.0) as u32,
                    (y1 - pad).floor().max(0.0) as u32,
                );
                let (r, b) = (
                    ((x2 + pad + right_pad).ceil() as u32).min(w),
                    ((y2 + pad).ceil() as u32).min(h),
                );
                let crop = image::imageops::crop_imm(&page, l, t, r - l, b - t).to_image();
                let cols = columns(&crop, 3);
                let widths: Vec<_> = cols.iter().map(|c| c.width()).collect();
                match plan(&crop) {
                    Some((main, pairs)) => println!(
                        "  pad {pad:>4}: cols={widths:?} main={} ruby={}",
                        main.len(),
                        pairs.iter().flatten().count()
                    ),
                    None => println!("  pad {pad:>4}: cols={widths:?} NO ruby layout"),
                }
            }
        }
    }
}
