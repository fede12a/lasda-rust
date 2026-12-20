//! Optional Windows GPU execution for the fixed-size comic text detector.
use anyhow::{Context, Result, ensure};
use ort::{ep::{CPU, DirectML}, session::Session, value::TensorRef};
use std::{path::Path, sync::OnceLock};
use tract_onnx::prelude::Tensor;
use windows::{
    Win32::Graphics::{
        Direct3D::D3D_FEATURE_LEVEL_11_0,
        Direct3D12::{
            D3D12_FEATURE_ARCHITECTURE1, D3D12_FEATURE_DATA_ARCHITECTURE1, D3D12CreateDevice,
            ID3D12Device,
        },
        Dxgi::{
            CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND, IDXGIAdapter1,
            IDXGIFactory1,
        },
    },
    core::Interface,
};

pub struct Adapter {
    pub key: String,
    pub label: String,
    pub vendor: u32,
    index: i32,
    integrated: bool,
}

static ADAPTERS: OnceLock<Vec<Adapter>> = OnceLock::new();

pub fn start_adapter_discovery(ctx: eframe::egui::Context) {
    std::thread::spawn(move || {
        ADAPTERS.get_or_init(|| {
            enumerate_adapters().unwrap_or_else(|error| {
                crate::log::warn(format!("GPU discovery failed: {error}"));
                Vec::new()
            })
        });
        ctx.request_repaint();
    });
}

pub fn adapters() -> Option<&'static [Adapter]> {
    ADAPTERS.get().map(Vec::as_slice)
}

fn enumerate_adapters() -> windows::core::Result<Vec<Adapter>> {
    let mut adapters = Vec::new();
    // DirectML device IDs use DXGI's EnumAdapters order. Keep the original index
    // when skipping software and non-D3D12 adapters.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1()?;
        for index in 0..i32::MAX {
            let adapter = match factory.EnumAdapters(index as u32) {
                Ok(adapter) => adapter,
                Err(err) if err.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(err) => return Err(err),
            };
            let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                continue;
            }
            let mut architecture = D3D12_FEATURE_DATA_ARCHITECTURE1::default();
            let integrated = device.is_some_and(|device| {
                device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_ARCHITECTURE1,
                        (&mut architecture as *mut D3D12_FEATURE_DATA_ARCHITECTURE1).cast(),
                        std::mem::size_of_val(&architecture) as u32,
                    )
                    .is_ok()
                    && architecture.UMA.as_bool()
            });
            let name_end = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..name_end]);
            let hardware = format!(
                "GPU:{:04x}:{:04x}:{:08x}:{:02x}:",
                desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision
            );
            let occurrence = adapters
                .iter()
                .filter(|adapter: &&Adapter| adapter.key.starts_with(&hardware))
                .count();
            let kind = if integrated { "iGPU" } else { "GPU" };
            let label = if occurrence == 0 {
                format!("{kind} · {name}")
            } else {
                format!("{kind} · {name} ({})", occurrence + 1)
            };
            adapters.push(Adapter {
                key: format!("{hardware}{occurrence}"),
                label,
                vendor: desc.VendorId,
                index,
                integrated,
            });
        }
    }
    Ok(adapters)
}

fn selected_adapter<'a>(available: &'a [Adapter], selection: &str) -> Option<&'a Adapter> {
    if matches!(selection, "GPU" | "Auto") {
        // "GPU" is the default-adapter choice stored by older profiles.
        available
            .iter()
            .find(|adapter| !adapter.integrated)
            .or_else(|| available.first())
    } else {
        available.iter().find(|adapter| adapter.key == selection)
    }
}

#[derive(Debug)]
pub struct AdapterUnavailable;

impl std::fmt::Display for AdapterUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("The selected hardware GPU is unavailable")
    }
}
impl std::error::Error for AdapterUnavailable {}

pub fn load(model: &Path, selection: &str) -> Result<(Session, String)> {
    load_model(model, selection, None, 1)
}

pub fn load_model(
    model: &Path,
    selection: &str,
    verified: Option<&[u8]>,
    cpu_threads: usize,
) -> Result<(Session, String)> {
    if crate::cuda::requested() && matches!(selection, "Auto" | "GPU") && crate::cuda::initialize()? {
        return Ok((crate::cuda::session(model, verified)?, "CUDA · NVIDIA device 0".into()));
    }
    let available = enumerate_adapters()?;
    let adapter = selected_adapter(&available, selection).ok_or(AdapterUnavailable)?;
    let dml = std::env::current_exe()?.with_file_name("DirectML.dll");
    ensure!(dml.is_file(), "DirectML runtime files are missing. Restart Lasda after copying the DLLs beside the EXE.");
    ort::util::preload_dylib(&dml).context("Could not load DirectML.dll")?;
    crate::cuda::initialize()?;

    let provider = DirectML::default()
        .with_device_id(adapter.index)
        .build()
        .error_on_failure();
    let mut builder = Session::builder()?
        .with_parallel_execution(false)
        .map_err(|error| anyhow::anyhow!("{error}"))?
        .with_memory_pattern(false)
        .map_err(|error| anyhow::anyhow!("{error}"))?
        .with_intra_threads(cpu_threads)
        .map_err(|error| anyhow::anyhow!("{error}"))?
        .with_execution_providers([provider])
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let session = match verified {
        Some(bytes) => builder.commit_from_memory(bytes)?,
        None => builder.commit_from_file(model)?,
    };
    Ok((session, adapter.label.clone()))
}

pub fn load_cpu_model(model: &[u8]) -> Result<Session> {
    crate::cuda::initialize()?;
    let mut builder = Session::builder()?
        .with_execution_providers([CPU::default().build().error_on_failure()])
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(builder.commit_from_memory(model)?)
}

pub fn run(session: &mut Session, input: &Tensor) -> Result<Vec<Tensor>> {
    let input = TensorRef::from_array_view((input.shape(), input.as_slice::<f32>()?))?;
    let outputs = session.run(ort::inputs![input])?;
    outputs
        .values()
        .map(|value| {
            let (shape, values) = value.try_extract_tensor::<f32>()?;
            let dimensions: Vec<usize> =
                shape.iter().map(|&dimension| dimension as usize).collect();
            Tensor::from_shape(&dimensions, values)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_gpu_does_not_depend_on_adapter_index() {
        let available = [
            Adapter {
                key: "GPU:dedicated".into(),
                label: "GPU".into(),
                vendor: 0x10de,
                index: 0,
                integrated: false,
            },
            Adapter {
                key: "GPU:integrated".into(),
                label: "iGPU".into(),
                vendor: 0x8086,
                index: 2,
                integrated: true,
            },
        ];
        assert_eq!(
            selected_adapter(&available, "GPU:integrated")
                .unwrap()
                .index,
            2
        );
        assert_eq!(selected_adapter(&available, "GPU").unwrap().index, 0);
        let hybrid = [&available[1], &available[0]].map(|adapter| Adapter {
            key: adapter.key.clone(),
            label: adapter.label.clone(),
            vendor: adapter.vendor,
            index: adapter.index,
            integrated: adapter.integrated,
        });
        assert_eq!(selected_adapter(&hybrid, "Auto").unwrap().index, 0);
        assert_eq!(selected_adapter(&hybrid[..1], "Auto").unwrap().index, 2);
        assert!(selected_adapter(&available, "GPU:disconnected").is_none());
    }
}
