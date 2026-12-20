use std::{
    collections::{BTreeSet, HashSet},
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

pub fn discover(inputs: Vec<PathBuf>) -> Result<Vec<PathBuf>, String> {
    let mut pending = inputs;
    let mut seen = BTreeSet::new();
    let mut files = BTreeSet::new();
    while let Some(path) = pending.pop() {
        let path = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if !seen.insert(path.clone()) {
            continue;
        }
        if path.is_dir() {
            for entry in path.read_dir().map_err(|e| e.to_string())? {
                let entry = entry.map_err(|e| e.to_string())?;
                // Do not follow directory links/junctions back into other trees.
                if !entry.file_type().map_err(|e| e.to_string())?.is_symlink() {
                    pending.push(entry.path());
                }
            }
        } else if path.extension().and_then(|s| s.to_str()).is_some_and(|s| {
            ["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"]
                .contains(&s.to_ascii_lowercase().as_str())
        }) {
            files.insert(path);
        }
    }
    let mut files: Vec<_> = files.into_iter().collect();
    files
        .sort_by(|a, b| natord::compare(&a.to_string_lossy(), &b.to_string_lossy()).then(a.cmp(b)));
    Ok(files)
}
pub struct Outcome<T> {
    pub rows: Vec<(PathBuf, T)>,
    pub failures: Vec<(PathBuf, String)>,
    pub cancelled: bool,
}

pub fn run<T>(
    paths: &[PathBuf],
    cancel: &AtomicBool,
    mut extract: impl FnMut(&Path) -> Result<T, String>,
    mut progress: impl FnMut(usize, usize),
) -> Outcome<T> {
    let mut rows = Vec::new();
    let mut failures = Vec::new();
    for (index, path) in paths.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Outcome {
                rows,
                failures,
                cancelled: true,
            };
        }
        match extract(path) {
            Ok(text) => rows.push((path.clone(), text)),
            Err(error) => failures.push((path.clone(), error)),
        }
        progress(index + 1, paths.len());
    }
    Outcome {
        rows,
        failures,
        cancelled: cancel.load(Ordering::Relaxed),
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct OcrJob {
    pub paths: Vec<PathBuf>,
    pub completed: crate::review::Pages,
    pub failed: Vec<(PathBuf, String)>,
}

const MAX_CHECKPOINT_BYTES: u64 = 64 * 1024 * 1024;

impl OcrJob {
    pub fn pending(&self) -> Vec<PathBuf> {
        self.paths
            .iter()
            .filter(|path| !self.completed.iter().any(|(done, _)| done == *path))
            .cloned()
            .collect()
    }
    pub fn pages(&self) -> crate::review::Pages {
        self.paths
            .iter()
            .filter_map(|path| {
                self.completed
                    .iter()
                    .find(|(done, _)| done == path)
                    .cloned()
            })
            .collect()
    }
    pub fn record(&mut self, path: &Path, result: &Result<Vec<crate::review::Block>, String>) {
        self.failed.retain(|(failed, _)| failed != path);
        match result {
            Ok(blocks) => {
                self.completed.retain(|(done, _)| done != path);
                self.completed.push((path.to_path_buf(), blocks.clone()));
            }
            Err(error) if error.starts_with("Cancelled") => {},
            Err(error) => {
                self.failed.push((path.to_path_buf(), error.clone()));
            }
        }
    }
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let result = self.save_inner(path);
        if let Err(error) = &result {
            crate::log::error(format!("save checkpoint {}: FAILED - {error}", crate::log::name(path)));
        }
        result
    }
    fn save_inner(&self, path: &Path) -> Result<(), String> {
        let dir = path.parent().ok_or("Invalid checkpoint path")?;
        let mut file = tempfile::NamedTempFile::new_in(dir).map_err(|e| e.to_string())?;
        serde_json::to_writer(file.as_file_mut(), self).map_err(|e| e.to_string())?;
        check_checkpoint_size(file.as_file().metadata().map_err(|e| e.to_string())?.len())?;
        file.as_file().sync_all().map_err(|e| e.to_string())?;
        file.persist(path).map_err(|e| e.error.to_string())?;
        Ok(())
    }
    pub fn create_checkpoint(&self) -> Result<PathBuf, String> {
        let root = crate::profile::Profiles::path()
            .map_err(|e| e.to_string())?
            .with_file_name("ocr-jobs");
        std::fs::create_dir_all(&root).map_err(|e| e.to_string())?;
        let dir = tempfile::Builder::new()
            .prefix("batch-")
            .tempdir_in(root)
            .map_err(|e| e.to_string())?;
        let path = dir.path().join("checkpoint.json");
        self.save(&path)?;
        let _ = dir.keep();
        crate::log::info(format!("Checkpoint created: {} pages", self.paths.len()));
        Ok(path)
    }
    pub fn load(path: &Path) -> Result<Self, String> {
        crate::log::result(&format!("load checkpoint {}", crate::log::name(path)), Self::load_inner(path))
    }
    fn load_inner(path: &Path) -> Result<Self, String> {
        let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        check_checkpoint_size(file.metadata().map_err(|e| e.to_string())?.len())?;
        let mut bytes = Vec::new();
        file.take(MAX_CHECKPOINT_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        check_checkpoint_size(bytes.len() as u64)?;
        let job: Self = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let paths: HashSet<&Path> = job.paths.iter().map(PathBuf::as_path).collect();
        if paths.is_empty() || job.completed.iter().any(|(done, _)| !paths.contains(done.as_path()))
        {
            return Err("Invalid OCR checkpoint".into());
        }
        Ok(job)
    }
}
fn check_checkpoint_size(bytes: u64) -> Result<(), String> {
    if bytes > MAX_CHECKPOINT_BYTES {
        return Err("OCR checkpoint exceeds the 64 MiB limit.".into());
    }
    Ok(())
}

pub fn file_bytes(text: &str, csv: bool) -> std::io::Result<Vec<u8>> {
    if !csv {
        return Ok(text.as_bytes().to_vec());
    }
    let text = strip_bom(text);
    let mut output = String::with_capacity(3 + text.len());
    output.push('\u{feff}');
    // Keep the standard header and re-encode the fields, including text edited in the output panel.
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .from_reader(text.as_bytes());
    for (index, row) in reader.records().enumerate() {
        let row = row.map_err(std::io::Error::other)?;
        if index == 0 && row.iter().eq(["File", "Text"]) {
            output.push_str("File,Text\r\n");
            continue;
        }
        for (column, field) in row.iter().enumerate() {
            if column > 0 {
                output.push(',');
            }
            output.push_str(&quote_csv(field));
        }
        output.push_str("\r\n");
    }
    Ok(output.into_bytes())
}

pub fn strip_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

fn output_name(path: &Path) -> std::borrow::Cow<'_, str> {
    path.file_name().unwrap_or_default().to_string_lossy()
}

fn quote_csv(field: &str) -> String {
    let first = field.trim_start_matches(|c: char| c.is_whitespace() || c.is_control() || c == '\u{feff}');
    // Use a visible literal prefix that is neither a formula operator nor a CSV escape.
    let prefix = if field.starts_with(['\t', '\r', '\n'])
        || first.starts_with(['=', '+', '-', '@', '＝', '＋', '－', '＠'])
    {
        "’"
    } else {
        ""
    };
    format!("\"{prefix}{}\"", field.replace('"', "\"\""))
}

pub fn format(rows: &[(PathBuf, String)], csv: bool) -> String {
    if csv {
        let mut out = String::from("File,Text\r\n");
        for (path, text) in rows {
            out.push_str(&format!(
                "{},{}\r\n",
                quote_csv(&output_name(path)),
                quote_csv(text)
            ));
        }
        out
    } else {
        rows.iter()
            .map(|(path, text)| format!("{}:\n{}\n", output_name(path), text))
            .collect::<Vec<_>>()
            .join("\n")
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ocr_output_uses_only_the_filename() {
        let rows = [(PathBuf::from("private/chapters/001.jpg"), "Edited".into())];
        assert_eq!(format(&rows, false), "001.jpg:\nEdited\n");
        assert_eq!(format(&rows, true), "File,Text\r\n\"001.jpg\",\"Edited\"\r\n");
    }

    #[test]
    fn recording_and_saving_review_pages_do_not_log_page_events() {
        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..3).map(|i| PathBuf::from(format!("silent-record-test-{i}.png"))).collect();
        let mut job = OcrJob { paths: paths.clone(), completed: vec![], failed: vec![] };
        let count = || crate::log::snapshot().iter().filter(|e| e.message.contains("silent-record-test")).count();
        let before = count();
        job.record(&paths[0], &Ok(vec![]));
        job.record(&paths[1], &Err("inference failed".into()));
        job.record(&paths[2], &Err("Cancelled".into()));
        job.record(&paths[0], &Ok(vec![]));
        job.save(&dir.path().join("silent-record-test.json")).unwrap();
        assert_eq!(count(), before);
    }
    #[test]
    fn checkpoint_save_failures_are_still_logged() {
        let dir = tempfile::tempdir().unwrap();
        let job = OcrJob { paths: vec![], completed: vec![], failed: vec![] };
        let path = dir.path().join("missing").join("checkpoint-error-log-test.json");
        assert!(job.save(&path).is_err());
        let entries = crate::log::snapshot();
        assert!(entries.iter().any(|e| e.level == crate::log::Level::Error && e.message.contains("checkpoint-error-log-test.json") && e.message.contains("FAILED")));
    }


    #[test]
    fn file_bom_is_csv_only_and_never_doubled() {
        let text = "File,Text\r\n\"a.png\",\"日本語\"\r\n";
        let csv = file_bytes(text, true).unwrap();
        assert_eq!(&csv[..3], &[0xEF, 0xBB, 0xBF]);
        assert_eq!(&csv[3..], text.as_bytes());
        assert_eq!(file_bytes(text, false).unwrap(), text.as_bytes());
        let prefixed = format!("\u{feff}{text}");
        assert_eq!(file_bytes(&prefixed, true).unwrap(), csv);
        assert_eq!(strip_bom(&prefixed), text);
        assert_eq!(strip_bom(text), text);
        assert_eq!(strip_bom("a\u{feff}b"), "a\u{feff}b");
    }


    #[test]
    fn no_boxes_complete_a_page_and_only_csv_has_bom() {
        let path = PathBuf::from("blank.png");
        let mut job = OcrJob { paths: vec![path.clone()], completed: vec![], failed: vec![] };
        job.record(&path, &Ok(vec![]));
        assert!(job.pending().is_empty());
        assert!(job.failed.is_empty());
        assert_eq!(job.pages().len(), 1);
        let rows = [(path, "日本語".into())];
        assert!(!format(&rows, true).starts_with('\u{feff}'));
        assert!(!format(&rows, false).starts_with('\u{feff}'));
    }

    #[test]
    fn cancelled_attempts_stay_pending_without_failure_entries() {
        let path = PathBuf::from("page.png");
        let mut job = OcrJob { paths: vec![path.clone()], completed: vec![], failed: vec![] };
        job.record(&path, &Err("HTTP 429".into()));
        assert_eq!(job.failed.len(), 1);
        for error in ["Cancelled", "Cancelled during retry wait"] {
            job.record(&path, &Err(error.into()));
            assert!(job.failed.is_empty());
            assert_eq!(job.pending().as_slice(), std::slice::from_ref(&path));
        }
        job.record(&path, &Err("Inference failed".into()));
        assert_eq!(job.failed[0].1, "Inference failed");
    }


    #[test]
    fn discovery_orders_page_numbers_naturally() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["11.png", "3.png", "1.png", "10.png", "2.png"] {
            std::fs::write(dir.path().join(name), []).unwrap();
        }
        let names = discover(vec![dir.path().to_path_buf()])
            .unwrap()
            .into_iter()
            .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert_eq!(names, ["1.png", "2.png", "3.png", "10.png", "11.png"]);
    }

    #[test]
    fn checkpoint_survives_a_failure_and_retries_only_pending_pages() {
        let paths = vec![
            PathBuf::from("1.png"),
            PathBuf::from("2.png"),
            PathBuf::from("3.png"),
        ];
        let mut job = OcrJob {
            paths: paths.clone(),
            completed: vec![],
            failed: vec![],
        };
        let outcome = run(
            &paths,
            &AtomicBool::new(false),
            |path| {
                let result = if path == Path::new("2.png") {
                    Err("quota".into())
                } else {
                    Ok(vec![crate::review::Block::new(None, "paid result".into())])
                };
                job.record(path, &result);
                result
            },
            |_, _| {},
        );
        assert_eq!(outcome.rows.len(), 2);
        assert_eq!(outcome.failures.len(), 1);
        let dir = tempfile::tempdir().unwrap();
        let checkpoint = dir.path().join("checkpoint.json");
        job.save(&checkpoint).unwrap();
        let mut restored = OcrJob::load(&checkpoint).unwrap();
        assert_eq!(restored.pending(), [PathBuf::from("2.png")]);
        let pending = restored.pending();
        let _ = run(
            &pending,
            &AtomicBool::new(false),
            |path| {
                assert_eq!(path, Path::new("2.png"));
                let result = Ok(vec![crate::review::Block::new(None, "retry result".into())]);
                restored.record(path, &result);
                result
            },
            |_, _| {},
        );
        assert!(restored.pending().is_empty());
        assert!(restored.failed.is_empty());
        assert_eq!(
            restored
                .pages()
                .iter()
                .map(|(path, _)| path.clone())
                .collect::<Vec<_>>(),
            paths
        );
    }
    #[test]
    fn csv_escapes_quotes_commas_and_newlines() {
        assert_eq!(
            format(
                &[(PathBuf::from("a,b.png"), "He said \"hi\"\nNext".into())],
                true
            ),
            "File,Text\r\n\"a,b.png\",\"He said \"\"hi\"\"\nNext\"\r\n"
        );
    }
    #[test]
    fn csv_prefixes_risky_cells_and_preserves_txt() {
        let rows = [(PathBuf::from("+cover.png"), " \u{feff}＠dialogue".into())];
        assert_eq!(format(&rows, true), "File,Text\r\n\"’+cover.png\",\"’ \u{feff}＠dialogue\"\r\n");
        assert_eq!(format(&rows, false), "+cover.png:\n \u{feff}＠dialogue\n");
    }

    #[test]
    fn saving_edited_csv_protects_cells_without_doubling_existing_prefixes() {
        let edited = "File,Text\r\n+cover.png,\" A line, with a comma\nand a newline\"\r\npage.png,@dialogue\r\n";
        let bytes = file_bytes(edited, true).unwrap();
        let exported = String::from_utf8(bytes.clone()).unwrap();
        assert_eq!(exported, "\u{feff}File,Text\r\n\"’+cover.png\",\" A line, with a comma\nand a newline\"\r\n\"page.png\",\"’@dialogue\"\r\n");
        assert_eq!(file_bytes(&exported, true).unwrap(), bytes);
    }

    #[test]
    fn rejects_oversized_checkpoint_before_parsing() {
        let checkpoint = tempfile::NamedTempFile::new().unwrap();
        checkpoint.as_file().set_len(MAX_CHECKPOINT_BYTES + 1).unwrap();
        assert!(OcrJob::load_inner(checkpoint.path()).err().unwrap().contains("64 MiB"));
    }

    #[test]
    fn records_failures_and_continues() {
        let cancel = AtomicBool::new(false);
        let mut calls = 0;
        let result = run(
            &["a".into(), "b".into()],
            &cancel,
            |_| {
                calls += 1;
                Err::<String, _>("bad key".into())
            },
            |_, _| {},
        );
        assert_eq!(result.failures.len(), 2);
        assert_eq!(calls, 2);
    }
    #[test]
    fn cancelled_job_sends_no_requests() {
        let cancel = AtomicBool::new(true);
        assert!(run::<String>(&["a".into()], &cancel, |_| panic!("request"), |_, _| {}).cancelled);
    }
    #[test]
    fn completes_in_input_order() {
        let cancel = AtomicBool::new(false);
        let rows = run(
            &["a".into(), "b".into()],
            &cancel,
            |p| Ok(p.to_string_lossy().into_owned()),
            |_, _| {},
        );
        assert_eq!(rows.rows[1].1, "b");
    }
}
