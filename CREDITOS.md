# Créditos de Lasda Cleaner

Lasda parte de [PanelCleaner](https://github.com/VoxelCubes/PanelCleaner), de **VoxelCubes y sus colaboradores**. El flujo de limpieza, los textos de los perfiles y parte del preprocesamiento del detector clásico vienen de ese trabajo. Gracias por compartirlo.

## Detección y orden de lectura

| Proyecto | Aporte |
| --- | --- |
| [Comic Text Detector](https://github.com/dmMaze/comic-text-detector) y [manga-image-translator](https://github.com/zyddnys/manga-image-translator) | Detector clásico y distribución del archivo ONNX usado por Lasda. |
| [Comic Text Segmenter](https://huggingface.co/ogkalu/comic-text-segmenter-yolov8m) de ogkalu · [versión ONNX](https://huggingface.co/Tinigon/comic-text-segmenter-onnx) de Tinigon | Segmentación de texto con YOLOv8m. |
| [Manga109](http://www.manga109.org/en/) · [modelo de huyvux3005](https://huggingface.co/huyvux3005/manga109-segmentation-bubble) · [exportación de NeuronCState](https://huggingface.co/NeuronCState/manga109-segmentation-bubble-onnx) | Conjunto de datos de referencia y modelo de contornos de globos utilizado por el separador. |
| [Ultralytics](https://github.com/ultralytics/ultralytics) | Arquitecturas YOLOv8 y YOLO11. |
| [Poneglyph ReaderNet](https://huggingface.co/Remidesbois/Poneglyph-ReaderNet) de Remidesbois | Orden de lectura basado en las viñetas. |

## Reconocimiento de texto

- **MangaOCR** · [Manga OCR de kha-white](https://github.com/kha-white/manga-ocr), [referencia de l0wgear](https://github.com/l0wgear/manga-ocr) y [pesos ONNX](https://huggingface.co/l0wgear/manga-ocr-2025-onnx).
- **PaddleOCR** · [PaddlePaddle](https://github.com/PaddlePaddle/PaddleOCR), [ocr-rs](https://github.com/zibo-chen/ocr-rs) y [binarios MNN](https://github.com/zibo-chen/MNN-Prebuilds) de zibo-chen, con [MNN de Alibaba](https://github.com/alibaba/MNN).
- **Hayai OCR** · [v2.5 Nova de JustANormalTinkerer](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.5-nova). El [port en Rust](hayai-ocr) usa [Candle](https://github.com/huggingface/candle), [SafeTensors](https://github.com/huggingface/safetensors) y [Tokenizers](https://github.com/huggingface/tokenizers) de Hugging Face.
- **OneOCR** · Motor de Microsoft para Windows integrado mediante [oneocr-rs de wangfu91](https://github.com/wangfu91/oneocr-rs).

## Interfaz, ejecución y servicios

- [Rust y Cargo](https://www.rust-lang.org/), [egui y eframe](https://github.com/emilk/egui), [image](https://github.com/image-rs/image) y [Rayon](https://github.com/rayon-rs/rayon).
- [Tract](https://github.com/sonos/tract), [ONNX Runtime](https://github.com/microsoft/onnxruntime), [ort](https://github.com/pykeio/ort), [DirectML](https://github.com/microsoft/DirectML), [CUDA](https://developer.nvidia.com/cuda-toolkit) y [cuDNN](https://developer.nvidia.com/cudnn).
- [LLVM y Clang](https://llvm.org/), [bindgen](https://github.com/rust-lang/rust-bindgen) y las herramientas de compilación de Visual Studio.
- OCR remoto opcional con [Google Gemini](https://ai.google.dev/gemini-api/docs) y [Z.AI](https://docs.z.ai/). Reconstrucción opcional con [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/models/flux-2-klein-4b/) y FLUX.2 Klein de [Black Forest Labs](https://blackforestlabs.ai/).

## Dependencias y licencias

El [inventario de paquetes Rust](docs/dependencias.md) incluye las dependencias directas y transitivas de los dos archivos de bloqueo. Cada proyecto conserva sus propios derechos y condiciones.

El código de Lasda se distribuye bajo [GPL-3.0](LICENSE). Consulta [NOTICE.txt](NOTICE.txt), los archivos de licencia incluidos con cada paquete y el [aviso sobre YOLO11n](YOLO11n.txt). La ficha del modelo original de globos y la de su exportación indican licencias distintas. Verifica los permisos antes de redistribuir los pesos o usarlos comercialmente.
