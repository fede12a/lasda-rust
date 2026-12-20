use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use ring::digest;
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};

const ORT_BASE: &str = "https://api.nuget.org/v3-flatcontainer/";
const CUDA_BASE: &str = "https://developer.download.nvidia.com/compute/cuda/redist/";
const CUDNN_BASE: &str = "https://developer.download.nvidia.com/compute/cudnn/redist/";

struct Package {
    name: &'static str,
    base: &'static str,
    archive: &'static str,
    size: u64,
    hash: &'static str,
    required: &'static [&'static str],
    extra_prefix: &'static str,
}

const PACKAGES: &[Package] = &[
    Package {
        name: "ONNX Runtime GPU 1.24.1", base: ORT_BASE,
        archive: "microsoft.ml.onnxruntime.gpu.windows/1.24.1/microsoft.ml.onnxruntime.gpu.windows.1.24.1.nupkg",
        size: 172388439,
        hash: "VYc/cMQlttjmx/ctfUm2zdMJoKPyIwLWUAVAhAfooTXmL3VKIbua+pzbqkBsluNkanEt9f3v2W66j0zUMrWvOA==",
        required: &["onnxruntime.dll", "onnxruntime_providers_shared.dll", "onnxruntime_providers_cuda.dll"],
        extra_prefix: "",
    },
    Package {
        name: "CUDA runtime", base: CUDA_BASE,
        archive: "cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.8.90-archive.zip",
        size: 3037735, hash: "4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b",
        required: &["cudart64_12.dll"], extra_prefix: "",
    },
    Package {
        name: "cuBLAS", base: CUDA_BASE,
        archive: "libcublas/windows-x86_64/libcublas-windows-x86_64-12.8.4.1-archive.zip",
        size: 563660944, hash: "57a470112cec7e112c95253dde8b3c7184d795dbd92b0bde77a4cb7f8c94c8aa",
        required: &["cublas64_12.dll", "cublaslt64_12.dll"], extra_prefix: "",
    },
    Package {
        name: "cuFFT", base: CUDA_BASE,
        archive: "libcufft/windows-x86_64/libcufft-windows-x86_64-11.3.3.83-archive.zip",
        size: 190568498, hash: "cc6e0ba958cf23387b462017a24464c72bd901549046133f3d1ebcc3d7444c90",
        required: &["cufft64_11.dll"], extra_prefix: "",
    },
    Package {
        name: "cuRAND", base: CUDA_BASE,
        archive: "libcurand/windows-x86_64/libcurand-windows-x86_64-10.3.9.90-archive.zip",
        size: 61958747, hash: "46eba36c20748b21a5927b569b943337dd18485132119dfb39a5bcda4edb12e2",
        required: &["curand64_10.dll"], extra_prefix: "",
    },
    Package {
        name: "NVRTC", base: CUDA_BASE,
        archive: "cuda_nvrtc/windows-x86_64/cuda_nvrtc-windows-x86_64-12.8.93-archive.zip",
        size: 305588898, hash: "a63302a077f0248a743a1a7caa7dbd80d0fac56c6cfa9c41fa05fac9b7e5eda5",
        required: &["nvrtc64_120_0.dll"], extra_prefix: "nvrtc-builtins64_12",
    },
    Package {
        name: "nvJitLink", base: CUDA_BASE,
        archive: "libnvjitlink/windows-x86_64/libnvjitlink-windows-x86_64-12.8.93-archive.zip",
        size: 257345522, hash: "5680b0a42ddf20f11705ca9c365d002f032ab876d3fe44382eeba633b558ccc0",
        required: &["nvjitlink_120_0.dll"], extra_prefix: "",
    },
    Package {
        name: "cuDNN 9", base: CUDNN_BASE,
        archive: "cudnn/windows-x86_64/cudnn-windows-x86_64-9.8.0.87_cuda12-archive.zip",
        size: 675349654, hash: "d8a23705e3884b137b7e05449fb2b61bfa524e7cfc3fda80743d633f423c6ce4",
        required: &["cudnn64_9.dll", "cudnn_graph64_9.dll", "cudnn_ops64_9.dll",
            "cudnn_cnn64_9.dll", "cudnn_adv64_9.dll", "cudnn_heuristic64_9.dll",
            "cudnn_engines_runtime_compiled64_9.dll", "cudnn_engines_precompiled64_9.dll"],
        extra_prefix: "",
    },
];

impl Package {
    fn accepts(&self, name: &str) -> bool {
        self.required.contains(&name)
            || (!self.extra_prefix.is_empty() && name.starts_with(self.extra_prefix) && name.ends_with(".dll"))
    }

    fn present(&self, folder: &Path) -> bool {
        self.required.iter().all(|name| folder.join(name).is_file())
            && (self.extra_prefix.is_empty() || fs::read_dir(folder).is_ok_and(|files| {
                files.filter_map(Result::ok).any(|entry| {
                    let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                    name.starts_with(self.extra_prefix) && name.ends_with(".dll")
                })
            }))
    }
}

pub fn installed_folder() -> Option<PathBuf> {
    static INSTALLED: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    INSTALLED.get_or_init(|| search_folders(None).into_iter().find(|dir| folder_ready(dir))).clone()
}

pub fn folder_ready(folder: &Path) -> bool {
    PACKAGES.iter().all(|package| package.present(folder))
}

fn search_folders(selected: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs: Vec<_> = selected.into_iter().map(Path::to_path_buf).collect();
    dirs.extend(crate::cuda::companion_dir());
    if let Ok(root) = managed_root()
        && let Ok(entries) = fs::read_dir(root)
    {
        dirs.extend(entries.filter_map(Result::ok).map(|entry| entry.path()));
    }
    dirs.extend(std::env::var_os("PATH").iter().flat_map(std::env::split_paths));
    for variable in ["CUDA_PATH", "CUDA_PATH_V12_8", "CUDNN_PATH"] {
        if let Some(path) = std::env::var_os(variable).map(PathBuf::from) {
            dirs.push(path.join("bin"));
            dirs.push(path.join("bin").join("12.8"));
            dirs.push(path);
        }
    }
    if let Some(path) = std::env::var_os("VIRTUAL_ENV").map(PathBuf::from) {
        dirs.push(path.join("Lib/site-packages/torch/lib"));
    }
    if let Some(path) = std::env::var_os("CONDA_PREFIX").map(PathBuf::from) {
        dirs.push(path.join("Library/bin"));
        dirs.push(path.join("Lib/site-packages/torch/lib"));
    }
    dirs.retain(|dir| dir.is_absolute());
    dirs
}

fn managed_root() -> Result<PathBuf> {
    Ok(crate::profile::Profiles::path()?.with_file_name("cuda-runtime"))
}

pub fn prepare(selected: Option<&Path>, mut progress: impl FnMut(String)) -> Result<PathBuf> {
    let dirs = search_folders(selected);
    if let Some(complete) = dirs.iter().find(|dir| PACKAGES.iter().all(|p| p.present(dir))) {
        return Ok(complete.clone());
    }
    let root = managed_root()?;
    fs::create_dir_all(&root)?;
    let staging = tempfile::Builder::new().prefix("ort-1.24.1-").tempdir_in(&root)?;
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(20))
        .timeout(std::time::Duration::from_secs(1800))
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    for package in PACKAGES {
        if let Some(source) = dirs.iter().find(|dir| package.present(dir)) {
            progress(format!("Using installed {}…", package.name));
            for entry in fs::read_dir(source)? {
                let entry = entry?;
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if entry.file_type()?.is_file() && package.accepts(&name) {
                    fs::copy(entry.path(), staging.path().join(name))?;
                }
            }
        } else {
            download(&client, package, staging.path(), &mut progress)?;
        }
        ensure!(package.present(staging.path()), "Incomplete {} runtime", package.name);
    }
    Ok(staging.keep())
}

fn download(
    client: &reqwest::blocking::Client,
    package: &Package,
    destination: &Path,
    progress: &mut impl FnMut(String),
) -> Result<()> {
    let mut response = client.get(format!("{}{}", package.base, package.archive)).send()?.error_for_status()?;
    let mut archive = tempfile::tempfile_in(destination)?;
    let sha256 = package.hash.len() == 64;
    let mut hash = digest::Context::new(if sha256 { &digest::SHA256 } else { &digest::SHA512 });
    let mut bytes = 0u64;
    let mut reported = 0;
    let mut buffer = [0u8; 64 * 1024];
    progress(format!("Downloading {}…", package.name));
    loop {
        let n = response.read(&mut buffer)?;
        if n == 0 { break; }
        bytes += n as u64;
        ensure!(bytes <= package.size, "Unexpected {} archive size", package.name);
        hash.update(&buffer[..n]);
        archive.write_all(&buffer[..n])?;
        if bytes - reported >= 8 * 1024 * 1024 {
            reported = bytes;
            progress(format!("Downloading {}… {} / {} MB", package.name, bytes / 1_000_000, package.size / 1_000_000));
        }
    }
    let actual = hash.finish();
    let verified = if sha256 {
        actual.as_ref().iter().map(|byte| format!("{byte:02x}")).collect::<String>() == package.hash
    } else {
        STANDARD.encode(actual.as_ref()) == package.hash
    };
    ensure!(bytes == package.size && verified, "Archive verification failed for {}", package.name);
    progress(format!("Extracting {}…", package.name));
    extract(archive, package, destination)
}

fn extract(archive: File, package: &Package, destination: &Path) -> Result<()> {
    let mut zip = zip::ZipArchive::new(archive)?;
    for index in 0..zip.len() {
        let mut entry = zip.by_index(index)?;
        let path = entry.name();
        let Some((parent, name)) = path.rsplit_once('/') else { continue };
        let name = name.to_ascii_lowercase();
        let native = if package.base == ORT_BASE { parent == "runtimes/win-x64/native" } else { parent.ends_with("/bin") };
        if native && package.accepts(&name) && entry.is_file() {
            let mut output = File::create(destination.join(name))?;
            std::io::copy(&mut entry, &mut output)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_local_runtime_is_reused_without_downloading() {
        let dir = tempfile::tempdir().unwrap();
        for package in PACKAGES {
            for file in package.required {
                fs::write(dir.path().join(file), []).unwrap();
            }
            if !package.extra_prefix.is_empty() {
                fs::write(dir.path().join(format!("{}_test.dll", package.extra_prefix)), []).unwrap();
            }
        }
        let result = prepare(Some(dir.path()), |_| panic!("unexpected copy or download")).unwrap();
        assert_eq!(result, dir.path());
    }

    #[test]
    fn extracts_only_expected_runtime_dlls_for_windows_x64() {
        let dir = tempfile::tempdir().unwrap();
        let archive = tempfile::tempfile().unwrap();
        let mut zip = zip::ZipWriter::new(archive);
        for (name, contents) in [
            ("runtimes/win-x64/native/onnxruntime.dll", &b"x64"[..]),
            ("runtimes/win-x86/native/onnxruntime.dll", &b"x86"[..]),
            ("runtimes/win-x64/native/unrelated.dll", &b"unrelated"[..]),
        ] {
            zip.start_file(name, zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated)).unwrap();
            zip.write_all(contents).unwrap();
        }
        extract(zip.finish().unwrap(), &PACKAGES[0], dir.path()).unwrap();
        assert_eq!(fs::read(dir.path().join("onnxruntime.dll")).unwrap(), b"x64");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
