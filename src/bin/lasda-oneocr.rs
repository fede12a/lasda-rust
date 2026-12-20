#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    use std::io::{self, Read, Write};
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut send = |value: Result<String, String>| -> anyhow::Result<()> {
        serde_json::to_writer(&mut output, &value)?;
        output.write_all(b"\n")?;
        output.flush()?;
        Ok(())
    };
    let engine = match oneocr_rs::OcrEngine::new_with_options(oneocr_rs::OcrOptions { include_word_level_details: true, ..Default::default() }) {
        Ok(engine) => engine,
        Err(error) => {
            send(Err(error.to_string()))?;
            return Ok(());
        }
    };
    send(Ok("lasda-oneocr/2".into()))?;
    loop {
        let mut size = [0; 8];
        match input.read_exact(&mut size) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(error) => return Err(error.into()),
        }
        let width_and_options = u32::from_le_bytes(size[..4].try_into()?);
        let read_furigana = width_and_options & (1 << 31) != 0;
        let width = width_and_options & !(1 << 31);
        let height = u32::from_le_bytes(size[4..].try_into()?);
        let len = u64::from(width) * u64::from(height);
        anyhow::ensure!((1..=40_000_000).contains(&len), "Unsupported image size");
        let mut pixels = vec![0; len as usize * 3];
        input.read_exact(&mut pixels)?;
        let image = image::RgbImage::from_raw(width, height, pixels).unwrap();
        send(engine.run(image::DynamicImage::ImageRgb8(image).into())
            .map(|result| assemble(result.lines.iter().map(Line::from).collect(), read_furigana))
            .map_err(|error| error.to_string()))?;
    }
}

#[cfg(not(windows))]
fn main() {}

#[cfg(windows)]
struct Line<'a> {
    text: &'a str,
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    words: Vec<Line<'a>>,
}

#[cfg(windows)]
impl<'a> From<&'a oneocr_rs::OcrLine> for Line<'a> {
    fn from(line: &'a oneocr_rs::OcrLine) -> Self {
        let words = line.words.iter().flatten().map(|word| {
            let b = word.bounding_box;
            Self::from_points(word.text.trim(), [(b.top_left.x, b.top_left.y), (b.top_right.x, b.top_right.y),
                (b.bottom_left.x, b.bottom_left.y), (b.bottom_right.x, b.bottom_right.y)])
        }).collect();
        let b = line.bounding_box;
        let mut result = Self::from_points(line.text.trim(), [(b.top_left.x, b.top_left.y), (b.top_right.x, b.top_right.y),
            (b.bottom_left.x, b.bottom_left.y), (b.bottom_right.x, b.bottom_right.y)]);
        result.words = words;
        result
    }
}

#[cfg(windows)]
impl<'a> Line<'a> {
    fn from_points(text: &'a str, points: [(f32, f32); 4]) -> Self {
        Self {
            text,
            left: points.iter().map(|p| p.0).fold(f32::INFINITY, f32::min),
            top: points.iter().map(|p| p.1).fold(f32::INFINITY, f32::min),
            right: points.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max),
            bottom: points.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max),
            words: Vec::new(),
        }
    }
}

#[cfg(windows)]
impl Line<'_> {
    fn width(&self) -> f32 { self.right - self.left }

    fn vertical(&self) -> bool { self.bottom - self.top > 1.35 * self.width() }

    fn is_ruby_of(&self, main: &Self) -> bool {
        let width = main.width();
        self.width() <= 0.65 * width
            && self.left >= main.right - 0.25 * width
            && self.left <= main.right + 0.45 * width
            && self.bottom.min(main.bottom) - self.top.max(main.top)
                >= 0.6 * (self.bottom - self.top)
    }
}

#[cfg(windows)]
fn assemble(mut lines: Vec<Line<'_>>, read_furigana: bool) -> String {
    lines.retain(|line| !line.text.is_empty());
    let vertical_japanese = lines.iter().filter(|line| line.vertical()).count() > lines.len() / 2
        && lines.iter().any(|line| line.text.chars().any(|c| matches!(c, 'ぁ'..='ヺ' | '㐀'..='鿿')));
    if !vertical_japanese {
        return lines.iter().map(|line| line.text).collect::<Vec<_>>().join(" ");
    }

    lines.sort_by(|a, b| b.right.total_cmp(&a.right).then_with(|| a.top.total_cmp(&b.top)));
    let separate_ruby = |line: &Line<'_>| {
        lines.iter().any(|candidate| candidate.vertical() && line.is_ruby_of(candidate))
    };
    let mut main = String::new();
    for line in lines.iter().filter(|line| !separate_ruby(line)) {
        let is_embedded_ruby = |word: &Line<'_>| {
            line.words.iter().chain(lines.iter()).any(|candidate| word.is_ruby_of(candidate))
        };
        let words: Vec<_> = line.words.iter().filter(|word| !is_embedded_ruby(word)).collect();
        let embedded_ruby = words.len() != line.words.len();
        if read_furigana {
            let mut readings: Vec<_> = line.words.iter().filter(|word| is_embedded_ruby(word)).collect();
            readings.extend(lines.iter().filter(|ruby| ruby.is_ruby_of(line)));
            if !readings.is_empty() {
                let words = if words.is_empty() { vec![line] } else { words };
                main.push_str(&annotate(&words, readings));
                continue;
            }
        }
        if embedded_ruby {
            for word in words { main.push_str(word.text); }
        } else {
            main.push_str(line.text);
        }
    }
    main
}

#[cfg(windows)]
fn annotate(words: &[&Line<'_>], mut readings: Vec<&Line<'_>>) -> String {
    let glyphs: Vec<_> = words.iter().flat_map(|word| {
        let step = (word.bottom - word.top) / word.text.chars().count().max(1) as f32;
        word.text.chars().enumerate().map(move |(index, ch)| {
            let top = word.top + index as f32 * step;
            (ch, top, top + step)
        })
    }).collect();
    let mut annotations = vec![String::new(); glyphs.len()];
    readings.sort_by(|a, b| a.top.total_cmp(&b.top));
    for reading in readings {
        let kana: String = reading.text.chars().filter(|ch| !ch.is_whitespace()).collect();
        if kana.is_empty() || !kana.chars().all(|ch| matches!(ch, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー')) {
            continue;
        }
        let mut best = None;
        let mut overlap = 0.0;
        let mut offset = 0;
        for run in glyphs.chunk_by(|a, b| is_kanji(a.0) == is_kanji(b.0)) {
            let start = offset;
            offset += run.len();
            if !is_kanji(run[0].0) { continue; }
            let mut amount = 0.0;
            let mut end = start;
            for (index, &(_, top, bottom)) in run.iter().enumerate() {
                let shared = reading.bottom.min(bottom) - reading.top.max(top);
                if shared >= (bottom - top) * 0.25 && shared > 0.0 {
                    amount += shared;
                    end = start + index;
                }
            }
            if amount > overlap {
                best = Some(end);
                overlap = amount;
            }
        }
        if let Some(index) = best { annotations[index].push_str(&kana); }
    }
    let mut text = String::new();
    for ((ch, _, _), ruby) in glyphs.into_iter().zip(annotations) {
        text.push(ch);
        if !ruby.is_empty() {
            text.push('(');
            text.push_str(&ruby);
            text.push(')');
        }
    }
    text
}

#[cfg(windows)]
fn is_kanji(ch: char) -> bool {
    matches!(ch as u32, 0x3400..=0x9fff | 0xf900..=0xfaff | 0x20000..=0x3134f)
}
#[cfg(all(test, windows))]
mod tests {
    use super::*;

    fn line(text: &str, left: f32, top: f32, width: f32, height: f32) -> Line<'_> {
        Line { text, left, top, right: left + width, bottom: top + height, words: Vec::new() }
    }

    #[test]
    fn vertical_japanese_sorts_columns_and_filters_ruby_by_position() {
        let lines = || vec![
            line("大きいね", 4., 4., 23., 120.),
            line("協会のビルは", 34., 2., 22., 120.),
            line("何度来ても", 62., 3., 23., 100.),
            line("なん上き", 83., 4., 11., 56.),
        ];
        assert_eq!(assemble(lines(), false), "何度来ても協会のビルは大きいね");
        assert_eq!(assemble(lines(), true), "何度来ても協会のビルは大きいね");
    }

    #[test]
    fn furigana_is_placed_after_its_kanji_instead_of_the_column() {
        let lines = || {
            let mut column = line("学校へ行く", 10., 0., 20., 100.);
            column.words = vec![line("学校へ行く", 10., 0., 20., 100.)];
            vec![column, line("がっこう", 31., 1., 8., 35.), line("い", 31., 62., 8., 12.)]
        };
        assert_eq!(assemble(lines(), true), "学校(がっこう)へ行(い)く");
        assert_eq!(assemble(lines(), false), "学校へ行く");
    }

    #[test]
    fn horizontal_text_preserves_engine_order_and_spaces() {
        let lines = vec![line("This is", 1., 3., 55., 9.), line("a test.", 30., 20., 40., 9.)];
        assert_eq!(assemble(lines, false), "This is a test.");
    }
}
