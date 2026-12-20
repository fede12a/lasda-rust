use anyhow::{Context, Result, ensure};
use ort::{ep::CUDA, session::Session, value::TensorRef};
use std::{path::Path, sync::OnceLock};

pub fn requested() -> bool {
    runtime_dir().is_some()
}

fn runtime_dir() -> Option<std::path::PathBuf> {
    if let Some(setting) = crate::gpu_support::active() {
        return match setting {
            crate::gpu_support::Backend::Cuda(dir) => Some(dir.clone()),
            _ => None,
        };
    }
    companion_dir()
}

pub(crate) fn companion_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("LASDA_ORT_CUDA_DIR").map(Into::into).or_else(|| {
        let dir = std::env::current_exe().ok()?.with_file_name("cuda");
        dir.is_dir().then_some(dir)
    })
}

pub(crate) fn check_runtime_files(dir: &Path) -> Result<()> {
    ensure!(dir.is_absolute(), "Select an absolute path to the CUDA runtime.");
    for name in ["onnxruntime.dll", "onnxruntime_providers_shared.dll", "onnxruntime_providers_cuda.dll"] {
        ensure!(dir.join(name).is_file(), "Missing CUDA runtime file: {name}");
    }
    Ok(())
}

pub fn initialize() -> Result<bool> {
    static RUNTIME: OnceLock<Result<bool, String>> = OnceLock::new();
    RUNTIME.get_or_init(|| initialize_runtime().map_err(|err| format!("{err:#}")))
        .as_ref()
        .copied()
        .map_err(|err| anyhow::anyhow!("{err}"))
}

fn initialize_runtime() -> Result<bool> {
    if let Some(dir) = runtime_dir() {
        let initialize = || -> Result<()> {
            check_runtime_files(&dir)?;
            preload_provider(&dir)?;
            ort::init_from(dir.join("onnxruntime.dll"))?.commit();
            Ok(())
        };
        match initialize() {
            Ok(()) => return Ok(true),
            Err(error) => crate::log::warn(format!("CUDA runtime unavailable: {error:#}")),
        }
    }

    let ort = std::env::current_exe()?.with_file_name("onnxruntime.dll");
    ensure!(
        ort.is_file(),
        "ONNX Runtime is missing. Restart Lasda after copying onnxruntime.dll beside the EXE."
    );
    ort::init_from(ort)?.commit();
    Ok(false)
}

fn preload_provider(dir: &Path) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let dll = dir.join("onnxruntime_providers_cuda.dll");
    let mut path: Vec<_> = dll.as_os_str().encode_wide().collect();
    ensure!(!path.contains(&0), "Invalid CUDA runtime path");
    path.push(0);
    // Use the provider's directory for its companion DLLs. Keep the module
    // loaded because the ORT environment lasts for the entire process.
    let module = unsafe { LoadLibraryExW(path.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(std::io::Error::last_os_error()).context("Could not load the CUDA provider or its dependencies");
    }
    Ok(())
}

pub fn session(model: &Path, verified: Option<&[u8]>) -> Result<Session> {
    ensure!(initialize()?, "CUDA runtime unavailable");
    let provider = CUDA::default()
        .with_memory_limit(1024 * 1024 * 1024)
        .with_conv_max_workspace(false)
        .with_tf32(false)
        .build()
        .error_on_failure();
    let mut builder = Session::builder()?.with_execution_providers([provider])
        .map_err(|err| anyhow::anyhow!("{err}"))?;
    Ok(match verified {
        Some(bytes) => builder.commit_from_memory(bytes)?,
        None => builder.commit_from_file(model)?,
    })
}

pub struct MangaSessions {
    encoder: Session,
    decoder: Session,
}

impl MangaSessions {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_with(dir, |path| session(path, None))
    }

    pub(crate) fn load_with(dir: &Path, open: impl Fn(&Path) -> Result<Session>) -> Result<Self> {
        Ok(Self {
            encoder: open(&dir.join("encoder_model.onnx"))?,
            decoder: open(&dir.join("decoder_model.onnx"))?,
        })
    }

    pub fn recognize(
        &mut self,
        pixels: &[f32],
        decode: impl FnOnce(&mut dyn FnMut(&[i64]) -> Result<usize>) -> Result<String>,
        mut next_token: impl FnMut(&[i64], &[f32]) -> Result<usize>,
    ) -> Result<String> {
        let input = TensorRef::from_array_view(([1usize, 3, 224, 224], pixels))?;
        let hidden = self.encoder.run(ort::inputs![input])?;
        let hidden = hidden.values().next().context("Missing MangaOCR encoder output")?;
        ensure!(hidden.try_extract_tensor::<f32>()?.0.as_ref() == [1, 197, 192],
            "Unexpected MangaOCR ONNX encoder shape");
        decode(&mut |ids| {
            let length = ids.len();
            let tokens = TensorRef::from_array_view(([1usize, length], ids))?;
            let output = self.decoder.run(ort::inputs![tokens, &*hidden])?;
            let output = output.values().next().context("Missing MangaOCR decoder output")?;
            let (shape, logits) = output.try_extract_tensor::<f32>()?;
            ensure!(shape.len() == 3 && shape[0] == 1 && shape[1] == length as i64,
                "Unexpected MangaOCR ONNX decoder shape");
            let vocabulary = shape[2] as usize;
            next_token(ids, &logits[(length - 1) * vocabulary..length * vocabulary])
        })
    }
}
