# Lasda Cleaner credits

Lasda is based on [PanelCleaner](https://github.com/VoxelCubes/PanelCleaner) by **VoxelCubes and contributors**. The cleaning workflow, profile descriptions and parts of the original detector's preprocessing come from that project. Thank you for making that work available.

## Detection and reading order

| Project | Contribution |
| --- | --- |
| [Comic Text Detector](https://github.com/dmMaze/comic-text-detector) and [manga-image-translator](https://github.com/zyddnys/manga-image-translator) | The original detector and the ONNX model distribution used by Lasda. |
| [Comic Text Segmenter](https://huggingface.co/ogkalu/comic-text-segmenter-yolov8m) by ogkalu · [ONNX export](https://huggingface.co/Tinigon/comic-text-segmenter-onnx) by Tinigon | Text segmentation with YOLOv8m. |
| [Manga109](http://www.manga109.org/en/) · [huyvux3005](https://huggingface.co/huyvux3005/manga109-segmentation-bubble) · [NeuronCState](https://huggingface.co/NeuronCState/manga109-segmentation-bubble-onnx) | Reference dataset, balloon segmentation model and ONNX export. |
| [Ultralytics](https://github.com/ultralytics/ultralytics) | YOLOv8 and YOLO11 architectures. |
| [Poneglyph ReaderNet](https://huggingface.co/Remidesbois/Poneglyph-ReaderNet) by Remidesbois | Panel-based reading order. |

## Text recognition

- **MangaOCR** · [Manga OCR by kha-white](https://github.com/kha-white/manga-ocr), [l0wgear’s reference implementation](https://github.com/l0wgear/manga-ocr) and [ONNX weights](https://huggingface.co/l0wgear/manga-ocr-2025-onnx).
- **PaddleOCR** · [PaddlePaddle](https://github.com/PaddlePaddle/PaddleOCR), [ocr-rs](https://github.com/zibo-chen/ocr-rs) and [MNN prebuilds](https://github.com/zibo-chen/MNN-Prebuilds) by zibo-chen, using [Alibaba MNN](https://github.com/alibaba/MNN).
- **Hayai OCR** · [v2.5 Nova by JustANormalTinkerer](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.5-nova). The [Rust port](hayai-ocr) uses Hugging Face’s [Candle](https://github.com/huggingface/candle), [SafeTensors](https://github.com/huggingface/safetensors) and [Tokenizers](https://github.com/huggingface/tokenizers).
- **OneOCR** · Microsoft’s Windows OCR engine, integrated through [oneocr-rs by wangfu91](https://github.com/wangfu91/oneocr-rs).

## Interface, runtimes and services

- [Rust and Cargo](https://www.rust-lang.org/), [egui and eframe](https://github.com/emilk/egui), [image](https://github.com/image-rs/image) and [Rayon](https://github.com/rayon-rs/rayon).
- [Tract](https://github.com/sonos/tract), [ONNX Runtime](https://github.com/microsoft/onnxruntime), [ort](https://github.com/pykeio/ort), [DirectML](https://github.com/microsoft/DirectML), [CUDA](https://developer.nvidia.com/cuda-toolkit) and [cuDNN](https://developer.nvidia.com/cudnn).
- [LLVM and Clang](https://llvm.org/), [bindgen](https://github.com/rust-lang/rust-bindgen) and Visual Studio Build Tools.
- Optional remote OCR through [Google Gemini](https://ai.google.dev/gemini-api/docs) and [Z.AI](https://docs.z.ai/). Optional reconstruction through [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/models/flux-2-klein-4b/) and FLUX.2 Klein by [Black Forest Labs](https://blackforestlabs.ai/).

## Dependencies and licenses

The [Rust package inventory](docs/dependencies.md) lists direct and transitive dependencies from both lockfiles. Each project retains its own rights and terms.

Lasda is distributed under [GPL-3.0](LICENSE). See [NOTICE.txt](NOTICE.txt), the individual license files and the [YOLO11n notice](YOLO11n.txt). The source model and ONNX export list different licenses. Confirm permissions before redistributing weights or using them commercially.
