# Lasda Cleaner — Rust, OCR local

Port parcial de PanelCleaner. Mantiene la distribución de tres columnas; todavía no tiene paridad visual o funcional completa.

## Ejecutar
Abre Lasda-Rust.exe desde la carpeta del paquete para que encuentre los modelos y las DLL incluidas. La inferencia local funciona sin Python, Qt o claves API.

1. File > Add Images o Add Folder: cargar páginas o recortes.
2. Seleccionar OCR en Process y elegir el motor en **Profile > Text Detector**. El orden de lectura se configura en **Profile > Preprocessor**.
3. Con Review Output activado, se abre una ventana independiente de Windows. Puedes moverla, minimizarla, maximizarla, restaurarla o cambiar su tamaño. La revisión muestra miniaturas, la página y el texto editable. En el OCR local, la página muestra recuadros numerados que se pueden seleccionar. Si también está activado Save Output, el archivo se crea al pulsar Finish. El OCR siempre requiere terminar la revisión con Finish antes de exportar. Si Save Output está desactivado, Finish pregunta dónde guardar el resultado.
4. En Settings > Configure OCR, elegir Gemini o Z.AI, indicar el modelo y pulsar Save encrypted key tras pegar la clave. Los selectores de procesamiento y revisión solo muestran los proveedores con clave guardada y modelo configurado. Start transmite las imágenes al proveedor seleccionado. En Profile > Text Detector > Secondary OCR puedes elegir el motor que continuará el lote si Gemini o Z.AI agota sus reintentos. Si eliges otro proveedor remoto, las páginas pendientes se enviarán a ese proveedor al cambiar de motor.

Las claves se guardan con DPAPI de Windows en archivos separados dentro de %LOCALAPPDATA%/LasdaCleanerRust. Se restauran al abrir la aplicación con la misma cuenta de Windows. Remove saved key elimina la copia local y oculta el proveedor. Las claves no forman parte de los perfiles ni del paquete portable.

En **Perfil → Preprocesador → Intentos de OCR remoto** puedes elegir de 1 a 5 intentos por solicitud de Gemini o Z.AI. El valor predeterminado es 3 e incluye la primera solicitud.

Profile > New Profile copia la configuración OCR actual a un perfil con nombre. El selector de perfiles aplica la configuración inmediatamente. Save guarda las notas, los valores de los campos, el motor, el orden y los modelos en %LOCALAPPDATA%/LasdaCleanerRust/ocr-profiles.json. Los perfiles creados con versiones anteriores se cargan con los valores predeterminados para los campos nuevos. Reset All restaura los valores predeterminados del perfil en pantalla.

MangaOCR usa CTD para encontrar recuadros y reconocer cada recorte en japonés. Auto aplica el orden de manga en local. Manga y Comic ordenan por filas, con sentido horizontal inverso entre ambos. Manhwa sigue la posición vertical. La detección aún depende de las cajas CTD y puede omitir texto. Para un recorte pequeño sin cajas se intenta reconocer la imagen completa. En el OCR remoto se solicita al proveedor el orden elegido y se revisa la transcripción por página.

Abort cancela entre pasos de inferencia; una operación en ejecución debe terminar antes de liberar el trabajo.

Cerrar la revisión con X o Close without saving pausa la sesión sin generar TXT/CSV. Continue review la abre de nuevo con los recuadros y cambios conservados; un OCR de recuadro pendiente puede terminar en segundo plano. Los cambios se incluyen en el checkpoint interno cuando existe. Finish exporta el resultado final: usa la ruta de Save Output o pregunta dónde guardar. La exportación manual queda bloqueada hasta terminar la revisión.

El detector local usa la ruta del modelo, los objetivos de altura y el tamaño mínimo de recuadro del perfil. MangaOCR usa el margen inicial y el margen derecho al recortar. OCR Enabled controla el inicio del lote. Los campos marcados Saved only y los de etapas pendientes se pueden editar y guardar para su uso posterior. La limpieza usa los campos de crecimiento de máscara, uniformidad de borde y reducción de ruido conservadora que están activos en el perfil.

## Editar recuadros en Review
- Elegir MangaOCR, PaddleOCR / ocr-rs, Gemini, Z.AI o No OCR en OCR new boxes. Pulsar + Box y arrastrar sobre el texto en la página. El motor elegido procesa el recorte en segundo plano. Con No OCR, se crea un campo vacío para escribir.
- Seleccionar un recuadro y usar OCR box para volver a reconocer esa región. Con un motor remoto se envía solo ese recorte y se usa la clave configurada.
- Delete box excluye el recuadro de la vista y de la exportación. Para recuperarlo, seleccionar su fila tachada y pulsar Restore box. Se conservan el texto y la posición hasta terminar la revisión.
- MangaOCR detecta columnas verticales pequeñas de furigana y las reconoce por separado. Si coinciden las columnas principales y la posición de los kana, añade la lectura junto al kanji: 学(がっ)校(こう). Si no puede asociarla con seguridad, conserva el texto original. Para capturar una lectura omitida aparte, dibujar un recuadro solo alrededor de ella.

## Implementado
- Interfaz eframe/egui con tema oscuro por defecto, tabla con miniaturas, carga recursiva de carpetas, deduplicación y vista previa.
- MangaOCR japonés local: encoder y decoder ONNX ejecutados por tract, en Rust/CPU.
- Procesamiento en segundo plano, cancelación y exportación TXT/CSV.
- Detector CTD local: File > Detect Text Locally; cajas en Preview.
- OCR remoto opcional con Gemini o Z.AI y claves cifradas por Windows.
- Para Z.AI, abre **Settings → Configure OCR**, selecciona **Z.AI** y guarda la clave de tu cuenta. El modelo visual predeterminado es `glm-4.6v-flash`. La [tabla de precios de Z.AI](https://docs.z.ai/guides/overview/pricing) lo lista como gratuito, sujeto a los límites de la cuenta. Lasda usa el modelo que elijas en el perfil sin cambiarlo automáticamente.
- Fuente japonesa de Windows como respaldo para mostrar el texto reconocido.

## Detalles del OCR
Modelo: l0wgear/manga-ocr-2025-onnx, revisión e8b27bbd3f424fe3877e0bda704d6a920e4f0a33.
Preprocesamiento a gris Rec.601 y RGB 224x224, bilineal, normalización [-1,1]. Decodificación greedy, parada en el primer EOS y prohibición de trigramas repetidos. No implementa beam search de cuatro candidatos: no se promete equivalencia exacta con Transformers.

El decodificador empieza con 32 posiciones y prepara una variante de hasta 300 solo si la secuencia lo requiere. La máscara causal impide que el relleno posterior afecte a la posición actual. Se especializa en memoria Range(0, longitud, 1) para evitar una incompatibilidad I64/TDim de tract. Los archivos originales del modelo no se alteran. Esta adaptación admite el export BERT indicado, no modelos ONNX arbitrarios.

## Pendiente
Reconstrucción con LaMa para fondos complejos, paridad completa del refinamiento de máscaras y del denoiser originales, división/unión y composición de texto. Conexión de los campos guardados de las etapas pendientes y migración de sus diálogos. En revisión queda pendiente redimensionar recuadros existentes y ampliar el reconocimiento de furigana a diseños horizontales o sin separación clara entre columnas. Comparación visual completa con la aplicación original. Los controles de funciones pendientes siguen desactivados.

## Compilar y probar
cargo test --locked --bin lasda-rust
cargo build --release --locked --bins
cargo run --release --locked --bin lasda-rust

Consola:
Lasda-Rust.exe --manga-ocr models/manga-ocr recorte.png
Lasda-Rust.exe --detect models/comictextdetector.pt.onnx entrada.png cajas.png

El ejecutable local no descarga modelos ni llama a servicios externos automáticamente.


Las selecciones Cleaned Image, Mask e Isolated Text son independientes y se guardan con Save en el perfil. Los perfiles anteriores usan Cleaned Image y Mask activados e Isolated Text desactivado. Start ejecuta la limpieza local al seleccionar Cleaning.


## Limpieza local
1. Cargar imágenes, seleccionar Cleaning y elegir Cleaned Image, Mask y/o Isolated Text.
2. Elegir un directorio nuevo en Output Directory. Las carpetas existentes se conservan.
3. Pulsar Start. Una sola instancia CTD por lote calcula cajas y segmentación. Se buscan máscaras sobre fondos uniformes, se estima el color del borde y se aplica un relleno local. Las regiones con bordes demasiado variables se omiten y aparecen en cleaning-report.txt.
4. Con Review Output, comparar Original, Cleaned Image, Mask e Isolated Text en la ventana independiente y pulsar Save selected outputs. Discard o cerrar la revisión elimina el lote temporal. Sin revisión, el lote completo se publica al terminar.

Los originales se leen y se conservan. Abort o un error anterior a la publicación descarta el lote. Solo se publican las salidas seleccionadas y el informe. PNG conserva los píxeles fuera de la máscara; al elegir JPEG se aplica la compresión de ese formato. Las máscaras se exportan en PNG, WebP o TIFF con transparencia. Isolated Text usa PNG.

La limpieza clásica funciona sin claves API. Esta versión aplica selección de máscaras por uniformidad y un suavizado conservador del contorno. Para reconstruir fondos complejos, activa **Perfil → Reconstrucción → Activar reconstrucción** y guarda el ID de cuenta y el token de Cloudflare Workers AI. Lasda usa [FLUX.2 Klein 4B](https://developers.cloudflare.com/workers-ai/models/flux-2-klein-4b/) y envía el recorte y una guía visual. En Workers Free, usa la asignación de 10,000 neuronas diarias de la cuenta. Si Cloudflare devuelve HTTP 429, el resto del lote usa la limpieza local. Antes de componer el resultado, Lasda conserva el tamaño original y limita los cambios a los píxeles enmascarados.


## Lotes OCR recuperables
Las páginas se ordenan naturalmente (1, 2, 3, 10, 11). Cada resultado se guarda en un checkpoint JSON dentro de %LOCALAPPDATA%/LasdaCleanerRust/ocr-jobs. Si una página falla, las demás continúan y los resultados anteriores se conservan. Failed OCR pages muestra los errores. Retry pending pages procesa las páginas sin resultado, conservando las ya terminadas. File > Resume OCR checkpoint permite cargar el checkpoint tras reiniciar.

Los lotes parciales quedan guardados en el checkpoint y visibles en el panel de texto. El guardado automático del TXT/CSV final espera a que se complete el lote. Puedes exportar manualmente los resultados parciales. Los checkpoints incluyen las rutas y el texto reconocido; las claves API se guardan aparte con DPAPI.

El cliente HTTP se comparte entre solicitudes. El envío remoto conserva la proporción y limita el lado mayor a 2048 píxeles y el PNG a 4 MiB para Gemini y 3 MiB para Z.AI antes de base64. En **Perfil > Preprocesador > Intentos de OCR remoto** eliges de 1 a 5 intentos (3 por defecto), incluido el primero. Se reintentan los errores HTTP 408, 429 y 5xx, así como las interrupciones de conexión al enviar la solicitud o recibir la respuesta. Puedes cancelar la espera. Si el proveedor indica más de 180 segundos en Retry-After, Lasda deja de reintentar con ese proveedor. Los reintentos de transporte pueden repetir una solicitud si el proveedor la procesó antes del corte.

La revisión carga miniaturas solo para las filas visibles. El OCR de recuadros utiliza un hilo dedicado que mantiene MangaOCR en memoria para la misma carpeta de modelos y reinicia su caché si el modelo provoca un panic.

## OneOCR local

OneOCR aparece entre los motores de OCR si `lasda-oneocr.exe` está junto a Lasda y se encuentra la carpeta `oneocr-runtime` o una versión compatible de Snipping Tool instalada en Windows. Reinicia Lasda después de instalar o actualizar Snipping Tool. OneOCR usa Comic Text Detector en los lotes y también está disponible para recuadros manuales en Review. Las imágenes se procesan en el equipo con los archivos de la instalación local de Snipping Tool. Integración basada en [oneocr-rs](https://github.com/wangfu91/oneocr-rs).

## PaddleOCR local (ocr-rs 2.4.1)

Incluye PP-OCRv5 mobile FP16: detector, reconocedor chino/inglés/japonés y diccionario (~11 MB). Aparece en Profile > Text Detector y en Review > OCR new boxes cuando están presentes los tres archivos en models/paddle-ocr. Settings > Configure OCR permite seleccionar otra carpeta con esos mismos nombres; guardar el perfil conserva la ruta. Los perfiles antiguos siguen funcionando con MangaOCR.

El programa sigue escrito en Rust, pero este motor adicional usa MNN C++ enlazado estáticamente; no requiere Python, servidor, API ni instalar MNN. MangaOCR conserva su motor tract en Rust. No se descargan modelos ni se envían páginas a la red al usar OCR local.

PaddleOCR usa su propio detector de líneas, muestra sus cajas en Review y respeta el orden Manga/Manhwa/Comic al exportar. El modo de texto rotado se activa para detectar líneas verticales; no garantiza reconocer todo el texto o el furigana de una página. El detector CTD y los ajustes de recorte específicos de MangaOCR no se aplican a este motor. Se cargan modelos una vez por lote y se reutilizan en el hilo de OCR de recuadros. La cancelación espera a terminar la inferencia en curso.

Inferencia CPU, sin paralelizar páginas ni reconocimiento con un segundo pool: usa floor(70% de núcleos lógicos), mínimo uno. Es un presupuesto de hilos, no un límite exacto del uso total de CPU. Compilar ocr-rs en Windows requiere Visual C++ y libclang con sus cabeceras (LLVM); el usuario del ejecutable no los necesita. Modelos y hashes: models/paddle-ocr/SOURCES.json. Código de ocr-rs, MNN y PaddleOCR bajo Apache-2.0; ver licencias incluidas.

## Orden manual y exportación final

Seleccionar un globo en la imagen o su fila y usar ↑ Move up / ↓ Move down para cambiar su orden dentro de la página. Se conservan el texto y las coordenadas; los botones omiten los globos eliminados y se desactivan durante el OCR de un recuadro. Los números se actualizan con la posición de la fila.

Gemini y Z.AI unen los renglones impresos de cada globo en un solo párrafo antes de abrir la revisión. El texto se ajusta al ancho del panel. Los saltos de línea que agregues al editar se conservan al exportar.

TXT/CSV solo se crean al pulsar Finish. Se reconstruyen desde los globos de la revisión, respetando el orden manual, las correcciones de texto y los globos nuevos. Los globos eliminados quedan excluidos. Los checkpoints JSON internos permiten recuperar el trabajo sin publicar la transcripción. Las páginas mantienen su orden natural.

PaddleOCR detecta con un lado máximo de 2048 px para conservar mejor texto pequeño. La precisión puede variar frente a MangaOCR; hay que revisar el resultado, especialmente japonés vertical y furigana.

## Reliability fixes

- Checkpoints with zero completed pages offer Retry pending pages without constructing an empty review. The review renderer also handles empty input safely.
- Unavailable OCR engines stay selected in the profile and are marked unavailable. Configure their models or API credentials to use them; there is no automatic switch to MangaOCR.
- Finish saves through a temporary file in the destination directory and atomically replaces the destination. The save dialog's replacement confirmation is honored; configured existing paths ask for confirmation at Finish. Blank configured output paths are rejected before OCR starts. Failed writes keep the pending destination for retry.
- Mask formats are PNG, WebP or TIFF. Invalid formats in existing profiles are rejected before loading models or processing pages.
- Remote crops are never enlarged. Only images whose longest edge exceeds 2048 pixels are initially resized; the existing encoded-size cap still applies.
- Completed Gemini/Z.AI responses with an empty transcription count as successful pages. Truncated, blocked and malformed responses remain errors.
- MangaOCR no-text and token-limit results keep the affected box empty and editable, allowing the rest of the page to complete. The same handling applies to the small-image whole-page fallback. Cancellation, model-loading and inference errors still propagate as failures.

## Aceleración de MangaOCR en Windows

En **Settings > GPU Support**, Lasda detecta los adaptadores. Elige **Set up CUDA** en NVIDIA o **Enable DirectML** en AMD e Intel, y reinicia la aplicación. El asistente de CUDA reutiliza bibliotecas instaladas y descarga las que faltan a los datos locales de Lasda. Si ya hay un runtime completo disponible, basta con **Enable CUDA**. El proveedor ROCm fue retirado de la versión de ONNX Runtime que usa este port.

La aceleración CUDA opcional usa ONNX Runtime GPU para el encoder y el decoder de MangaOCR. Extrae los DLL x64 de [ONNX Runtime GPU 1.24.1](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.Gpu.Windows/1.24.1) a una carpeta `cuda` junto al ejecutable. Elige esa carpeta en **GPU Support** si está en otra ubicación. También puedes indicar una ruta absoluta con `LASDA_ORT_CUDA_DIR`. Mantén juntos `onnxruntime.dll`, `onnxruntime_providers_shared.dll` y `onnxruntime_providers_cuda.dll`.

El runtime de ese paquete requiere [CUDA 12.8 o posterior de la serie 12 y cuDNN 9](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements). Windows debe poder localizar sus DLL. Reinicia la aplicación después de configurar el runtime. En **Open log**, busca `MangaOCR recognition backend: CUDA`. Si falla la inicialización o la inferencia, la transcripción continúa en CPU y el log muestra el motivo.

Con el runtime CUDA activo, el ajuste **Auto** del detector intenta usar el primer dispositivo CUDA. Para volver al runtime DirectML incluido, retira la carpeta `cuda` y la variable de entorno antes de iniciar la aplicación.

## Orden de globos

En **Profile > Preprocessor > Bubble Sorter** puedes elegir **Legacy** o **ReaderNet**. Legacy es el valor predeterminado. ReaderNet detecta viñetas y reordena los recuadros que obtuvo el detector de texto del perfil. Se aplica a la detección local y al OCR en orden Manga o Automático para páginas de manga. Las páginas altas en Automático y los modos Manhwa y Cómic conservan su orden habitual.

ReaderNet usa ONNX Runtime en la CPU. En el primer uso, Lasda descarga los dos modelos de [Poneglyph ReaderNet](https://huggingface.co/Remidesbois/Poneglyph-ReaderNet) (AGPL-3.0), comprueba sus huellas SHA-256 y los guarda en `%LOCALAPPDATA%\LasdaCleanerRust\readernet`. La ordenación se ejecuta localmente. Si los modelos no se pueden cargar, Lasda usa Legacy durante ese lote, avisa en el registro y vuelve a intentar cargar ReaderNet en el siguiente lote. Tu perfil conserva la selección.

## Detector alternativo: Comic Text Segmenter

En Profile > Preprocessor, **Text Detector Engine** permite elegir entre CTD (predeterminado, sin cambios) y Comic Text Segmenter (YOLOv8m-seg de ogkalu). El motor elegido se usa en OCR local, Detect Text Locally y Cleaning. En OCR/detección aplica el dispositivo y los mosaicos configurados. Cleaning genera su máscara en la ruta de CPU actual, en una sola pasada de página.

El paquete de Windows incluye `models/comic-text-segmenter.onnx`. Para una instalación desde el código fuente, usa la [exportación ONNX a 1024 px](https://huggingface.co/Tinigon/comic-text-segmenter-onnx/blob/a4c985f/comic-text-segmenter.onnx) en esa carpeta o elige su ubicación en **Segmenter Model Path**. Lasda verifica el tamaño y SHA-256 de esa exportación antes de cargarla. Los perfiles anteriores usan CTD de forma predeterminada.

Las cajas del segmentador pueden agruparse distinto que las de CTD. Puedes comparar ambos con Detect Text Locally. En PowerShell, configura `$env:LASDA_DETECTOR_ENGINE = 'Comic Text Segmenter'` y ejecuta `.\Lasda-Rust.exe --detect models/comic-text-segmenter.onnx entrada.png cajas.png`.

El paquete verifica la huella del modelo incluido al generarse. Usa modelos ONNX de confianza si eliges una ruta manual. La inferencia se ejecuta dentro de Lasda, sin aislamiento de procesos. Comic Text Segmenter usa ONNX Runtime en CPU y recurre a Tract si ese motor falla o no está disponible. Tract 0.21.20 incluye las correcciones de [CVE-2026-55832](https://github.com/sonos/tract/security/advisories/GHSA-h668-6x6g-f8r5) y [su variante con enlaces simbólicos](https://github.com/sonos/tract/security/advisories/GHSA-7q44-75hx-2x3h).
