use crate::locale::tr;
use std::{collections::VecDeque, fmt::Display, path::Path, sync::{Mutex, OnceLock}, time::{SystemTime, UNIX_EPOCH}};
use eframe::egui;

const LIMIT: usize = 5000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level { Info, Warn, Error }

#[derive(Clone, Debug)]
pub struct Entry {
    pub timestamp: SystemTime,
    pub level: Level,
    pub message: String,
}

struct Buffer { entries: VecDeque<Entry>, limit: usize }
impl Buffer {
    fn push(&mut self, level: Level, message: String) {
        if self.limit == 0 { return; }
        while self.entries.len() >= self.limit { self.entries.pop_front(); }
        self.entries.push_back(Entry { timestamp: SystemTime::now(), level, message: message.replace(['\r', '\n'], " ").chars().take(8192).collect() });
    }
}

fn buffer() -> &'static Mutex<Buffer> {
    static LOG: OnceLock<Mutex<Buffer>> = OnceLock::new();
    LOG.get_or_init(|| Mutex::new(Buffer { entries: VecDeque::new(), limit: LIMIT }))
}

fn append(level: Level, message: impl Into<String>) {
    buffer().lock().unwrap_or_else(|e| e.into_inner()).push(level, message.into());
}
pub fn info(message: impl Into<String>) { append(Level::Info, message); }
pub fn warn(message: impl Into<String>) { append(Level::Warn, message); }
pub fn error(message: impl Into<String>) { append(Level::Error, message); }
pub fn snapshot() -> Vec<Entry> { buffer().lock().unwrap_or_else(|e| e.into_inner()).entries.iter().cloned().collect() }
pub fn ocr_box(engine: &str, width: u32, height: u32, empty: Option<bool>) {
    let message = format!("OCR box: engine={engine}; size={width}x{height}; empty={}", empty.map_or("unknown (failed)", |empty| if empty { "true" } else { "false" }));
    match empty { Some(false) => info(message), Some(true) => warn(message), None => error(message) }
}

pub fn name(path: &Path) -> String { path.file_name().unwrap_or_default().to_string_lossy().into_owned() }

pub fn result<T, E: Display>(action: &str, result: Result<T, E>) -> Result<T, E> {
    match &result {
        Ok(_) => info(format!("{action}: ok")),
        Err(e) => error(format!("{action}: FAILED - {e}")),
    }
    result
}

fn line_with_offset(entry: &Entry, offset_seconds: i32) -> String {
    let millis = match entry.timestamp.duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_millis() as i128,
        Err(error) => -(error.duration().as_millis() as i128),
    };
    let local = (millis + i128::from(offset_seconds) * 1000).rem_euclid(86_400_000);
    format!("{:02}:{:02}:{:02}.{:03} | {:?} | {}", local / 3_600_000, local / 60_000 % 60, local / 1000 % 60, local % 1000, entry.level, entry.message)
}

#[cfg(windows)]
fn local_offset(timestamp: SystemTime) -> i32 {
    use windows_sys::Win32::{Foundation::{FILETIME, SYSTEMTIME}, System::Time::{FileTimeToSystemTime, SystemTimeToFileTime, SystemTimeToTzSpecificLocalTimeEx}};
    let Ok(duration) = timestamp.duration_since(UNIX_EPOCH) else { return 0; };
    let ticks = duration.as_millis() * 10_000 + 116_444_736_000_000_000;
    let Ok(ticks) = u64::try_from(ticks) else { return 0; };
    let utc_file = FILETIME { dwLowDateTime: ticks as u32, dwHighDateTime: (ticks >> 32) as u32 };
    let mut utc: SYSTEMTIME = unsafe { std::mem::zeroed() };
    let mut local: SYSTEMTIME = unsafe { std::mem::zeroed() };
    let mut local_file: FILETIME = unsafe { std::mem::zeroed() };
    // Convert this entry's instant with Windows' local timezone rules, not the current clock.
    if unsafe { FileTimeToSystemTime(&utc_file, &mut utc) } == 0
        || unsafe { SystemTimeToTzSpecificLocalTimeEx(std::ptr::null(), &utc, &mut local) } == 0
        || unsafe { SystemTimeToFileTime(&local, &mut local_file) } == 0 { return 0; }
    let local_ticks = (u64::from(local_file.dwHighDateTime) << 32) | u64::from(local_file.dwLowDateTime);
    ((i128::from(local_ticks) - i128::from(ticks)) / 10_000_000) as i32
}

#[cfg(not(windows))]
fn local_offset(_: SystemTime) -> i32 { 0 }

pub(crate) fn line(entry: &Entry) -> String { line_with_offset(entry, local_offset(entry.timestamp)) }

#[derive(Default)]
pub struct Window { pub open: bool }
impl Window {
    pub fn show(&mut self, ctx: &egui::Context) {
        if !self.open { return; }
        let entries = snapshot();
        egui::Window::new(tr("Session log")).open(&mut self.open).default_size([780.0, 520.0]).resizable(true).show(ctx, |ui| {
            if ui.button("Copy to Clipboard").clicked() {
                ui.ctx().copy_text(entries.iter().map(line).collect::<Vec<_>>().join("\n"));
            }
            ui.separator();
            let height = ui.text_style_height(&egui::TextStyle::Monospace);
            egui::ScrollArea::both().id_salt("session_log_entries").stick_to_bottom(true).show_rows(ui, height, entries.len(), |ui, rows| {
                for index in rows {
                    let entry = &entries[index];
                    let color = match entry.level { Level::Info => ui.visuals().text_color(), Level::Warn => egui::Color32::YELLOW, Level::Error => egui::Color32::LIGHT_RED };
                    ui.add(egui::Label::new(egui::RichText::new(line(entry)).monospace().color(color)).wrap_mode(egui::TextWrapMode::Extend));
                }
            });
        });
        ctx.request_repaint_after(std::time::Duration::from_millis(250));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_box_metadata_is_a_warning_without_transcribed_content() {
        ocr_box("empty-metadata-test", 29, 100, Some(true));
        let entries = snapshot();
        let entry = entries.iter().find(|e| e.message.contains("empty-metadata-test")).unwrap();
        assert_eq!(entry.level, Level::Warn);
        assert!(entry.message.contains("29x100"));
        assert!(entry.message.contains("empty=true"));
    }
    #[test]
    fn fixed_offset_formatting_keeps_milliseconds_and_wraps_days() {
        let entry = Entry { timestamp: UNIX_EPOCH + std::time::Duration::from_millis(3_723_456), level: Level::Warn, message: "test message".into() };
        assert_eq!(line_with_offset(&entry, -7 * 3600), "18:02:03.456 | Warn | test message");
        assert_eq!(line_with_offset(&entry, 0), "01:02:03.456 | Warn | test message");
        assert_eq!(line_with_offset(&entry, 5 * 3600 + 1800), "06:32:03.456 | Warn | test message");
    }
    #[test]
    fn result_logs_neutral_actions_with_unambiguous_levels() {
        assert!(result::<(), _>("log-result-failure-test", Err("Permission denied")).is_err());
        result::<_, &str>("log-result-success-test", Ok(())).unwrap();
        let entries = snapshot();
        let failure = entries.iter().find(|e| e.message.starts_with("log-result-failure-test")).unwrap();
        assert_eq!(failure.level, Level::Error);
        assert_eq!(failure.message, "log-result-failure-test: FAILED - Permission denied");
        let success = entries.iter().find(|e| e.message.starts_with("log-result-success-test")).unwrap();
        assert_eq!(success.level, Level::Info);
        assert_eq!(success.message, "log-result-success-test: ok");
        assert!(!success.message.contains("FAILED"));
    }

    #[test]
    fn buffer_is_bounded_and_keeps_insertion_order() {
        let mut buffer = Buffer { entries: VecDeque::new(), limit: 3 };
        for i in 0..6 { buffer.push(Level::Info, i.to_string()); }
        assert_eq!(buffer.entries.iter().map(|e| e.message.as_str()).collect::<Vec<_>>(), ["3", "4", "5"]);
        assert!(buffer.entries.iter().all(|e| e.level == Level::Info));
    }
    #[test]
    fn logging_from_multiple_threads_is_safe() {
        let threads: Vec<_> = (0..8).map(|thread| std::thread::spawn(move || {
            for i in 0..40 { info(format!("logger-thread-test:{thread}:{i}")); }
        })).collect();
        for thread in threads { thread.join().unwrap(); }
        let entries = snapshot();
        for thread in 0..8 {
            let prefix = format!("logger-thread-test:{thread}:");
            let messages: Vec<_> = entries.iter().filter(|e| e.message.starts_with(&prefix)).map(|e| e.message.as_str()).collect();
            let expected: Vec<_> = (0..40).map(|i| format!("{prefix}{i}")).collect();
            assert_eq!(messages, expected);
        }
    }
    #[test]
    fn log_window_can_close_and_reopen() {
        let ctx = egui::Context::default();
        let mut window = Window { open: true };
        let _ = ctx.run(egui::RawInput::default(), |ctx| window.show(ctx));
        window.open = false;
        let _ = ctx.run(egui::RawInput::default(), |ctx| window.show(ctx));
        window.open = true;
        let output = ctx.run(egui::RawInput::default(), |ctx| window.show(ctx));
        assert!(!output.shapes.is_empty());
    }
}
