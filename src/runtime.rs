use std::{ffi::OsString, io::Write, path::Path, time::SystemTime};

fn cli_mode(args: &[OsString]) -> bool {
    args.get(1).is_some_and(|arg| ["--paddle-ocr", "--manga-ocr", "--hayai-ocr", "--one-ocr", "--detect"].iter().any(|flag| arg == *flag))
}

pub fn attach_cli_console(args: &[OsString]) {
    if !cli_mode(args) { return; }
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Console::{AttachConsole, ATTACH_PARENT_PROCESS};
        // Failure is expected if Explorer is the parent, or a console is already attached.
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

fn crash_text(message: &str, file: &str, line: u32) -> String {
    format!("Panic at {}:{line}: {}", crate::log::name(Path::new(file)), message.replace(['\r', '\n'], " "))
}

pub fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        // Only the payload and source location; never inspect request/model/application state.
        let message = panic.payload().downcast_ref::<&str>().copied()
            .or_else(|| panic.payload().downcast_ref::<String>().map(String::as_str))
            .unwrap_or("non-string panic payload");
        let (file, line) = panic.location().map_or(("unknown", 0), |location| (location.file(), location.line()));
        let text = crash_text(message, file, line);
        crate::log::error(&text);
        if let Some(root) = std::env::var_os("LOCALAPPDATA") {
            let folder = std::path::PathBuf::from(root).join("LasdaCleanerRust");
            let entry = crate::log::Entry { timestamp: SystemTime::now(), level: crate::log::Level::Error, message: text };
            let _ = (|| -> std::io::Result<()> {
                std::fs::create_dir_all(&folder)?;
                let mut file = std::fs::OpenOptions::new().create(true).append(true).open(folder.join("crash.log"))?;
                writeln!(file, "{}", crate::log::line(&entry))
            })();
        }
        previous(panic);
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn panic_hook_child_fixture() {
        if std::env::var_os("LASDA_PANIC_HOOK_CHILD").is_none() { return; }
        install_panic_hook();
        panic!("diagnostic panic");
    }
    #[test]
    fn panic_hook_appends_local_crash_reports_in_a_child_process() {
        let dir = tempfile::tempdir().unwrap();
        for _ in 0..2 {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args(["--exact", "runtime::tests::panic_hook_child_fixture", "--nocapture"])
                .env("LASDA_PANIC_HOOK_CHILD", "1").env("LOCALAPPDATA", dir.path());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                command.creation_flags(0x08000000);
            }
            let output = command.output().unwrap();
            assert!(!output.status.success());
            assert!(String::from_utf8_lossy(&output.stderr).contains("diagnostic panic"));
        }
        let text = std::fs::read_to_string(dir.path().join("LasdaCleanerRust/crash.log")).unwrap();
        assert_eq!(text.lines().count(), 2);
        for line in text.lines() {
            assert!(line.contains("Panic at runtime.rs:"));
            assert!(line.ends_with("diagnostic panic"));
            assert!(!line.contains("UTC"));
        }
    }
    #[test]
    fn crash_formatting_contains_only_message_and_location() {
        assert_eq!(crash_text("model stopped\nretry", "src/manga.rs", 42), "Panic at manga.rs:42: model stopped retry");
    }
    #[test]
    fn only_supported_cli_flags_select_console_attachment() {
        for flag in ["--manga-ocr", "--paddle-ocr", "--hayai-ocr", "--one-ocr", "--detect"] {
            assert!(cli_mode(&["app.exe".into(), flag.into()]));
        }
        assert!(!cli_mode(&["app.exe".into()]));
        assert!(!cli_mode(&["app.exe".into(), "page.png".into()]));
    }
}
