use anyhow::{Context, Result, ensure};
use std::{
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{OnceLock, Mutex, atomic::{AtomicBool, Ordering}},
};

const HELPER: &str = "lasda-oneocr.exe";
const FILES: [&str; 3] = ["oneocr.dll", "oneocr.onemodel", "onnxruntime.dll"];
static RUNTIME: OnceLock<Option<PathBuf>> = OnceLock::new();
pub const UNAVAILABLE: &str = "OneOCR requires lasda-oneocr.exe and either the oneocr-runtime folder or Windows 11 Snipping Tool.";

fn runtime_files_exist(folder: &Path) -> bool {
    FILES.iter().all(|file| folder.join(file).is_file())
}

fn helper_path() -> Option<PathBuf> {
    std::env::current_exe().ok().map(|exe| exe.with_file_name(HELPER))
        .filter(|path| path.is_file())
}

pub fn ready() -> bool {
    RUNTIME.get().is_some_and(Option::is_some) && helper_path().is_some()
}

pub fn detect_runtime() {
    RUNTIME.get_or_init(|| {
        std::env::current_exe().ok()
            .map(|exe| exe.with_file_name("oneocr-runtime"))
            .filter(|path| runtime_files_exist(path))
            .or_else(snipping_tool_runtime)
    });
}

#[cfg(windows)]
fn snipping_tool_runtime() -> Option<PathBuf> {
    let powershell = PathBuf::from(std::env::var_os("SystemRoot")?)
        .join("System32/WindowsPowerShell/v1.0/powershell.exe");
    let mut command = Command::new(powershell);
    let output = hidden(&mut command).args(["-NoProfile", "-NonInteractive", "-Command",
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); (Get-AppxPackage Microsoft.ScreenSketch).InstallLocation"])
        .output().ok()?;
    if !output.status.success() { return None; }
    String::from_utf8(output.stdout).ok()?.lines()
        .map(str::trim).filter(|line| !line.is_empty())
        .map(PathBuf::from).filter(|path| path.is_absolute())
        .flat_map(|path| [path.join("SnippingTool"), path])
        .find(|path| runtime_files_exist(path))
}

#[cfg(not(windows))]
fn snipping_tool_runtime() -> Option<PathBuf> { None }

fn hidden(command: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    command
}

pub struct OneOcr(Mutex<Session>);

struct Session {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    _folder: tempfile::TempDir,
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Session {
    fn response(&mut self) -> Result<String> {
        let mut line = String::new();
        ensure!(self.output.read_line(&mut line)? > 0, "OneOCR stopped unexpectedly");
        serde_json::from_str::<Result<String, String>>(&line)
            .context("Invalid OneOCR worker response")?.map_err(anyhow::Error::msg)
    }
}

impl OneOcr {
    pub fn load() -> Result<Self> {
        detect_runtime();
        let source = RUNTIME.get().and_then(Option::as_ref).context(UNAVAILABLE)?;
        let helper = helper_path().context(UNAVAILABLE)?;
        // oneocr-rs links Microsoft's DLL at process startup. A private child
        // keeps its ONNX Runtime separate from the application's GPU runtime.
        let folder = tempfile::tempdir().context("Could not create OneOCR runtime folder")?;
        for file in FILES {
            std::fs::copy(source.join(file), folder.path().join(file))
                .with_context(|| format!("Could not copy {file} from Snipping Tool"))?;
        }
        let crt = helper.with_file_name("vcruntime140.dll");
        if crt.is_file() {
            std::fs::copy(crt, folder.path().join("vcruntime140.dll"))
                .context("Could not prepare the OneOCR helper runtime")?;
        }
        let executable = folder.path().join(HELPER);
        std::fs::copy(helper, &executable).context("Could not prepare OneOCR helper")?;
        let mut command = Command::new(executable);
        let mut child = hidden(&mut command).current_dir(folder.path())
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null())
            .spawn().context("Could not start OneOCR helper")?;
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut session = Session { child, input, output, _folder: folder };
        let version = session.response().context("Could not initialize OneOCR")?;
        ensure!(version == "lasda-oneocr/2", "OneOCR helper version mismatch. Replace lasda-oneocr.exe alongside Lasda-Rust.exe.");
        Ok(Self(Mutex::new(session)))
    }
}

fn pad_small_crop(crop: &image::RgbImage) -> std::borrow::Cow<'_, image::RgbImage> {
    const MIN_EDGE: u32 = 96;
    let (width, height) = crop.dimensions();
    if width >= MIN_EDGE && height >= MIN_EDGE {
        return std::borrow::Cow::Borrowed(crop);
    }
    let mut padded = image::RgbImage::from_pixel(
        width.max(MIN_EDGE), height.max(MIN_EDGE), image::Rgb([255; 3]),
    );
    let x = i64::from((padded.width() - width) / 2);
    let y = i64::from((padded.height() - height) / 2);
    image::imageops::replace(&mut padded, crop, x, y);
    std::borrow::Cow::Owned(padded)
}

impl crate::reader::CropReader for OneOcr {
    fn read(&self, crop: &image::RgbImage, read_furigana: bool, cancel: &AtomicBool) -> Result<String> {
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let (w, h) = crop.dimensions();
        ensure!((1..=40_000_000).contains(&(u64::from(w) * u64::from(h))), "Unsupported image size");
        let crop = pad_small_crop(crop);
        let (w, h) = crop.dimensions();
        ensure!(u64::from(w) * u64::from(h) <= 40_000_000, "Unsupported image size");
        let mut session = self.0.lock().map_err(|_| anyhow::anyhow!("OneOCR worker unavailable"))?;
        // The upper bit of the width carries the furigana preference.
        let width_and_options = w | (u32::from(read_furigana) << 31);
        session.input.write_all(&width_and_options.to_le_bytes())?;
        session.input.write_all(&h.to_le_bytes())?;
        session.input.write_all(crop.as_raw())?;
        session.input.flush()?;
        let text = session.response()?;
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oneocr_pads_small_crops_without_stretching_glyphs() {
        let crop = image::RgbImage::from_pixel(57, 35, image::Rgb([12; 3]));
        let padded = pad_small_crop(&crop);
        assert_eq!(padded.dimensions(), (96, 96));
        assert_eq!(padded.get_pixel(0, 0).0, [255; 3]);
        assert_eq!(image::imageops::crop_imm(&*padded, 19, 30, 57, 35).to_image(), crop);
        assert!(matches!(pad_small_crop(&padded), std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn runtime_needs_all_three_snipping_tool_files() {
        let dir = tempfile::tempdir().unwrap();
        for file in FILES {
            assert!(!runtime_files_exist(dir.path()));
            std::fs::write(dir.path().join(file), []).unwrap();
        }
        assert!(runtime_files_exist(dir.path()));
    }
}
