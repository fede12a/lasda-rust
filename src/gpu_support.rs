use crate::locale::tr;
use crate::directml::{self, Adapter};
use anyhow::Result;
use eframe::egui;
use serde::{Deserialize, Serialize};
use std::{io::Write, path::{Path, PathBuf}, sync::{OnceLock, mpsc}};

const NVIDIA: u32 = 0x10de;
const AMD: u32 = 0x1002;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum Backend {
    Cpu,
    Cuda(PathBuf),
    DirectMl(String),
}

fn path() -> Result<PathBuf> {
    Ok(crate::profile::Profiles::path()?.with_file_name("gpu-support.json"))
}

pub fn active() -> Option<&'static Backend> {
    static STARTUP: OnceLock<Option<Backend>> = OnceLock::new();
    STARTUP.get_or_init(|| {
        let result = (|| -> Result<Option<Backend>> {
            let bytes = match std::fs::read(path()?) {
                Ok(bytes) => bytes,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(error) => return Err(error.into()),
            };
            Ok(Some(serde_json::from_slice(&bytes)?))
        })();
        match result {
            Ok(setting) => setting,
            Err(error) => {
                crate::log::warn(format!("Could not read GPU support setting: {error}"));
                None
            }
        }
    }).as_ref()
}

fn save(path: &Path, backend: &Backend) -> Result<()> {
    let parent = path.parent().ok_or_else(|| anyhow::anyhow!("Invalid GPU settings path"))?;
    std::fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    temp.write_all(&serde_json::to_vec(backend)?)?;
    temp.as_file().sync_all()?;
    temp.persist(path).map_err(|err| err.error)?;
    Ok(())
}

fn preferred_adapter(adapters: &[Adapter]) -> Option<&Adapter> {
    adapters.iter().find(|adapter| adapter.vendor == NVIDIA)
        .or_else(|| adapters.iter().find(|adapter| adapter.vendor == AMD))
        .or_else(|| adapters.first())
}

#[derive(Default)]
pub struct Window {
    pub open: bool,
    pending: Option<Backend>,
    runtime_folder: Option<PathBuf>,
    message: String,
    setup: Option<mpsc::Receiver<SetupEvent>>,
}

enum SetupEvent {
    Progress(String),
    Finished(Result<PathBuf, String>),
}

impl Window {
    pub fn show(&mut self, ctx: &egui::Context) {
        self.poll_setup();
        if !self.open {
            return;
        }
        let mut open = self.open;
        egui::Window::new(tr("GPU Support")).open(&mut open).show(ctx, |ui| {
            let startup = active();
            ui.label(tr("MangaOCR recognition"));
            let current = match startup {
                Some(Backend::Cuda(_)) => "CUDA",
                Some(Backend::DirectMl(_)) => "DirectML",
                Some(Backend::Cpu) => "CPU",
                None if crate::cuda::requested() => "CUDA companion runtime",
                None => "CPU",
            };
            ui.label(format!("Startup selection: {current}"));
            let Some(adapters) = directml::adapters() else {
                ui.label("Detecting graphics adapters…");
                return;
            };
            let Some(adapter) = preferred_adapter(adapters) else {
                ui.label(tr("No compatible graphics adapter detected."));
                return;
            };
            ui.label(&adapter.label);
            if adapter.vendor == NVIDIA {
                ui.label(tr("Recommended backend: CUDA"));
                if ui.button("Choose CUDA runtime folder…").clicked()
                    && let Some(folder) = rfd::FileDialog::new().pick_folder()
                {
                    self.runtime_folder = Some(folder);
                    self.message.clear();
                }
                let folder = self.runtime_folder.clone()
                    .or_else(|| match startup { Some(Backend::Cuda(dir)) => Some(dir.clone()), _ => None })
                    .or_else(crate::cuda::companion_dir)
                    .or_else(crate::cuda_setup::installed_folder);
                if let Some(folder) = folder.as_ref().filter(|dir| crate::cuda_setup::folder_ready(dir)) {
                    ui.label(tr("CUDA runtime files found."));
                    if ui.add_enabled(self.setup.is_none(), egui::Button::new(tr("Enable CUDA"))).clicked() {
                        self.select(Backend::Cuda(folder.clone()));
                    }
                } else {
                    ui.weak("Setup reuses installed DLLs and downloads missing files to this app's data directory (up to 2.3 GB).");
                    if ui.add_enabled(self.setup.is_none(), egui::Button::new(tr("Set up CUDA"))).clicked() {
                        self.start_setup(ctx, folder);
                    }
                }
            } else if adapter.vendor == AMD {
                ui.label(tr("Recommended backend: DirectML"));
                ui.weak("This Windows ONNX Runtime build has no ROCm provider.");
            } else {
                ui.label(tr("Recommended backend: DirectML"));
            }
            if ui.add_enabled(self.setup.is_none(), egui::Button::new(tr("Enable DirectML"))).clicked() {
                self.select(Backend::DirectMl(adapter.key.clone()));
            }
            if ui.add_enabled(self.setup.is_none(), egui::Button::new(tr("Use CPU for recognition"))).clicked() {
                self.select(Backend::Cpu);
            }
            if !self.message.is_empty() {
                ui.label(&self.message);
            }
        });
        self.open = open;
    }

    fn start_setup(&mut self, ctx: &egui::Context, folder: Option<PathBuf>) {
        let (sender, receiver) = mpsc::channel();
        self.setup = Some(receiver);
        self.message = "Checking installed CUDA runtime files…".into();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = crate::cuda_setup::prepare(folder.as_deref(), |message| {
                let _ = sender.send(SetupEvent::Progress(message));
                ctx.request_repaint();
            }).map_err(|error| format!("{error:#}"));
            let _ = sender.send(SetupEvent::Finished(result));
            ctx.request_repaint();
        });
    }

    fn poll_setup(&mut self) {
        while let Some(receiver) = &self.setup {
            match receiver.try_recv() {
                Ok(SetupEvent::Progress(message)) => self.message = message,
                Ok(SetupEvent::Finished(result)) => {
                    self.setup = None;
                    match result {
                        Ok(folder) => {
                            self.runtime_folder = Some(folder.clone());
                            self.select(Backend::Cuda(folder));
                        }
                        Err(error) => self.message = format!("CUDA setup failed: {error}"),
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.setup = None;
                    self.message = "CUDA setup stopped unexpectedly.".into();
                }
            }
        }
    }

    fn select(&mut self, backend: Backend) {
        if self.pending.as_ref() == Some(&backend) || (self.pending.is_none() && active() == Some(&backend)) {
            return;
        }
        match path().and_then(|file| save(&file, &backend)) {
            Ok(()) => {
                self.pending = Some(backend);
                self.message = "Saved. Restart Lasda to apply the selection.".into();
            }
            Err(error) => self.message = format!("Could not save GPU support settings: {error}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_setting_can_be_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("app").join("gpu-support.json");
        for backend in [Backend::Cuda(dir.path().into()), Backend::DirectMl("GPU:1002:test".into()), Backend::Cpu] {
            save(&file, &backend).unwrap();
            let restored = serde_json::from_slice::<Backend>(&std::fs::read(&file).unwrap()).unwrap();
            assert_eq!(restored, backend);
        }
    }
}
