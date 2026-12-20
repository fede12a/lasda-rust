[← Lasda Cleaner](../README.md) · [Guía de uso](guia.md)

# Compilar en Windows x64

## Requisitos

- Rust estable para MSVC con edición 2024. El proyecto declara Rust 1.88 como mínimo.
- Visual Studio 2022 o Build Tools con **Desarrollo para el escritorio con C++** y Windows SDK.
- LLVM con `libclang.dll` y sus cabeceras para generar los enlaces de PaddleOCR. Si LLVM está en otra ubicación, define `LIBCLANG_PATH` con la carpeta que contiene la DLL.

Abre **Developer PowerShell para Visual Studio** en la raíz del repositorio. Si instalaste LLVM en otra carpeta, ajusta la primera línea.

```powershell
$env:LIBCLANG_PATH = "$env:ProgramFiles\LLVM\bin"
$headers = & "$env:LIBCLANG_PATH\clang.exe" -print-resource-dir
$env:BINDGEN_EXTRA_CLANG_ARGS = "-isystem `"$headers/include`""
cargo build --release --locked --bins
```

Cargo genera `target\release\lasda-rust.exe` y `target\release\lasda-oneocr.exe`. El archivo `build.rs` incorpora el ícono al ejecutable de Windows. Para probar la aplicación, copia ambos ejecutables a una carpeta con los modelos y las bibliotecas del paquete de Windows.

### Comprobaciones opcionales

```powershell
cargo check --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --bin lasda-rust
```

Algunas pruebas de inferencia requieren archivos de modelos locales.

## Archivos de ejecución

El repositorio no incluye modelos, DLL ni credenciales. Si tienes el paquete de Windows, conserva su estructura y copia los ejecutables recién compilados junto a sus bibliotecas. Para una instalación manual, coloca los archivos de los componentes que vayas a usar junto a `Lasda-Rust.exe`.

| Componente | Ruta relativa o requisito |
| --- | --- |
| [CTD](https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx) | `models/comictextdetector.pt.onnx` |
| [Comic Text Segmenter](https://huggingface.co/Tinigon/comic-text-segmenter-onnx/blob/a4c985f/comic-text-segmenter.onnx) | `models/comic-text-segmenter.onnx`, exportación de 1024 px |
| [YOLO11n](https://huggingface.co/NeuronCState/manga109-segmentation-bubble-onnx) | Renombra `best.onnx` a `models/yolo11n-bubbles.onnx`. Conserva también el segmentador anterior. |
| [MangaOCR](https://huggingface.co/l0wgear/manga-ocr-2025-onnx) | `models/manga-ocr/` con `encoder_model.onnx`, `decoder_model.onnx` y `tokenizer.json` |
| [PaddleOCR](https://github.com/zibo-chen/ocr-rs) | `models/paddle-ocr/` con `PP-OCRv5_mobile_det_fp16.mnn`, `PP-OCRv5_mobile_rec_fp16.mnn` y `ppocr_keys_v5.txt` |
| [Hayai OCR](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.5-nova) | `models/hayai-ocr/` con `config.json`, `model.safetensors` y `tokenizer.json` |
| [OneOCR](https://github.com/wangfu91/oneocr-rs) | `lasda-oneocr.exe` junto al ejecutable principal y `oneocr-runtime/` o una instalación compatible de Recortes de Windows |
| [ReaderNet](https://huggingface.co/Remidesbois/Poneglyph-ReaderNet) | Descarga automática en `%LOCALAPPDATA%\LasdaCleanerRust\readernet` al usarlo por primera vez |

Conserva las DLL de ONNX Runtime del paquete. El modo combinado ejecuta YOLO11n en CPU. Si falla su carga, Lasda registra el problema y conserva las cajas de Comic Text Segmenter. Consulta las huellas de los modelos en [NOTICE.txt](../NOTICE.txt) y [YOLO11n.txt](../YOLO11n.txt).

PaddleOCR puede refinar el diseño obtenido por el detector del perfil. Si falta CTD y está seleccionado el modo clásico, Paddle puede usar su propio detector de líneas.

Para Gemini o Z.AI, abre **Configuración → Configurar OCR**, elige un modelo con visión y guarda la clave. El selector de motores necesita un proveedor configurado. No incluyas credenciales en el repositorio.

## Aceleración

En **Configuración → Soporte de GPU**, comprueba el adaptador y elige CUDA para una NVIDIA compatible o DirectML para AMD e Intel. Reinicia Lasda después de configurar el entorno. En **Abrir registro** comprueba qué dispositivo se usó realmente.

Para una instalación manual de CUDA, revisa la carpeta `cuda` junto al ejecutable o define `LASDA_ORT_CUDA_DIR` con una ruta absoluta. Mantén juntas `onnxruntime.dll`, `onnxruntime_providers_shared.dll` y `onnxruntime_providers_cuda.dll`. Consulta los [requisitos de ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) para la versión instalada.

La selección de GPU de MangaOCR no acelera automáticamente Hayai, ReaderNet ni la etapa de YOLO11n. Si una GPU falla, consulta el motivo del cambio a CPU en el registro.

## Probar la detección desde PowerShell

Desde la carpeta del ejecutable, coloca una página de prueba llamada `entrada.png`. Los dos comandos siguientes producen vistas previas sin solicitar OCR remoto.

```powershell
$env:LASDA_DETECTOR_ENGINE = 'Comic Text Segmenter'
.\Lasda-Rust.exe --detect models/comic-text-segmenter.onnx entrada.png texto.png

$env:LASDA_DETECTOR_ENGINE = 'Comic Text Segmenter + YOLO11n'
.\Lasda-Rust.exe --detect models/comic-text-segmenter.onnx entrada.png globos.png
Remove-Item Env:LASDA_DETECTOR_ENGINE
```

Para probar el reconocimiento con un recorte de texto, elige el comando correspondiente a los modelos instalados.

```powershell
.\Lasda-Rust.exe --manga-ocr models/manga-ocr recorte.png
.\Lasda-Rust.exe --paddle-ocr models/paddle-ocr recorte.png
.\Lasda-Rust.exe --hayai-ocr models/hayai-ocr recorte.png
.\Lasda-Rust.exe --one-ocr recorte.png
```

## Notas del modelo

La ruta local de MangaOCR usa conversión a gris Rec. 601, tres canales RGB y entrada de 224 × 224. El decodificador selecciona el token más probable en cada paso. El resultado puede diferir de otras implementaciones que comparan varias secuencias candidatas.

El código de Lasda y los pesos de terceros tienen licencias independientes. Los metadatos del [modelo original de globos](https://huggingface.co/huyvux3005/manga109-segmentation-bubble) y de su exportación ONNX difieren. Revisa las condiciones antes de redistribuirlo o darle uso comercial.
