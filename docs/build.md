[← Lasda Cleaner](../README.md) · [User guide](guide.md)

# Build on Windows x64

## Requirements

- Stable Rust for MSVC. The project declares Rust 1.88 as its minimum and uses the 2024 edition.
- Visual Studio 2022 or Build Tools with **Desktop development with C++** and the Windows SDK.
- LLVM with `libclang.dll` and its headers for the PaddleOCR bindings.

Open **Developer PowerShell for Visual Studio** in the repository root. Adjust the first line if you installed LLVM elsewhere.

```powershell
$env:LIBCLANG_PATH = "$env:ProgramFiles\LLVM\bin"
$headers = & "$env:LIBCLANG_PATH\clang.exe" -print-resource-dir
$env:BINDGEN_EXTRA_CLANG_ARGS = "-isystem `"$headers/include`""
cargo build --release --locked --bins
```

Cargo writes `lasda-rust.exe` and `lasda-oneocr.exe` to `target\release`. The build script creates the white background and embeds the Windows icon at several sizes. Copy both executables into a folder with the models and runtime libraries from the Windows release.

### Optional checks

```powershell
cargo check --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --bin lasda-rust
```

Some inference tests require local models.

## Runtime files

The source tree excludes weights, DLLs and credentials. Keep the directory structure of the Windows package when updating it. For a manual setup, paths below are relative to the main executable.

| Component | Files or requirements |
| --- | --- |
| [CTD](https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx) | `models/comictextdetector.pt.onnx` |
| [Comic Text Segmenter](https://huggingface.co/Tinigon/comic-text-segmenter-onnx/blob/a4c985f/comic-text-segmenter.onnx) | 1024 px export at `models/comic-text-segmenter.onnx` |
| [YOLO11n](https://huggingface.co/NeuronCState/manga109-segmentation-bubble-onnx) | Rename `best.onnx` to `models/yolo11n-bubbles.onnx`. Keep Comic Text Segmenter installed too. |
| [MangaOCR](https://huggingface.co/l0wgear/manga-ocr-2025-onnx) | `models/manga-ocr/` with `encoder_model.onnx`, `decoder_model.onnx` and `tokenizer.json` |
| [PaddleOCR](https://github.com/zibo-chen/ocr-rs) | `models/paddle-ocr/` with `PP-OCRv5_mobile_det_fp16.mnn`, `PP-OCRv5_mobile_rec_fp16.mnn` and `ppocr_keys_v5.txt` |
| [Hayai OCR](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.5-nova) | `models/hayai-ocr/` with `config.json`, `model.safetensors` and `tokenizer.json` |
| [OneOCR](https://github.com/wangfu91/oneocr-rs) | `lasda-oneocr.exe` beside the main executable plus `oneocr-runtime/` or a compatible installation of Windows Snipping Tool |
| [ReaderNet](https://huggingface.co/Remidesbois/Poneglyph-ReaderNet) | Downloaded into `%LOCALAPPDATA%\LasdaCleanerRust\readernet` on first use |

Keep the ONNX Runtime DLLs from the package. YOLO11n runs on CPU. If it cannot load, Lasda logs the problem and retains the segmenter's text boxes. Check model hashes in [NOTICE.txt](../NOTICE.txt) and [YOLO11n.txt](../YOLO11n.txt).

PaddleOCR can refine the layout from the selected detector. If CTD is selected but unavailable, Paddle can use its own line detector.

For Gemini or Z.AI, open **Settings → Configure OCR**, select a vision model and save the provider key. Never commit credentials.

## GPU support

Open **Settings → GPU Support**, check the detected adapter and choose CUDA for supported NVIDIA cards or DirectML for AMD and Intel. Restart Lasda and check **Open log** for the active device.

For manual CUDA setup, use the `cuda` folder beside the executable or set `LASDA_ORT_CUDA_DIR` to an absolute path. Keep `onnxruntime.dll`, `onnxruntime_providers_shared.dll` and `onnxruntime_providers_cuda.dll` together. See the [ONNX Runtime compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).

Choosing a GPU for MangaOCR does not automatically accelerate Hayai, ReaderNet or YOLO11n. If an engine switches to CPU, check the session log for the reason.

## Command line

Place a test page named `page.png` beside the executable. These commands generate two previews without making remote OCR requests.

```powershell
$env:LASDA_DETECTOR_ENGINE = 'Comic Text Segmenter'
.\Lasda-Rust.exe --detect models/comic-text-segmenter.onnx page.png text.png

$env:LASDA_DETECTOR_ENGINE = 'Comic Text Segmenter + YOLO11n'
.\Lasda-Rust.exe --detect models/comic-text-segmenter.onnx page.png balloons.png
Remove-Item Env:LASDA_DETECTOR_ENGINE
```

To test a text crop, run the command for an installed engine.

```powershell
.\Lasda-Rust.exe --manga-ocr models/manga-ocr crop.png
.\Lasda-Rust.exe --paddle-ocr models/paddle-ocr crop.png
.\Lasda-Rust.exe --hayai-ocr models/hayai-ocr crop.png
.\Lasda-Rust.exe --one-ocr crop.png
```

## Model notes

MangaOCR uses Rec. 601 grayscale, three RGB channels and a 224 × 224 input. Greedy decoding may produce different readings from implementations that compare multiple candidate sequences.

Third-party model licenses are separate from the Lasda code license. Check the [original balloon model](https://huggingface.co/huyvux3005/manga109-segmentation-bubble) and the [ONNX export notice](../YOLO11n.txt) before redistribution or commercial use.
