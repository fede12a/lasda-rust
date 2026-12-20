![Lasda Cleaner · Manga, manhwa y cómic](docs/lasda.svg)

<div align="center">

**Windows x64** · **Rust** · **4 motores locales** · **2 proveedores remotos** · **ES · EN · PT-BR**

[Descargas](https://github.com/fede12a/lasda-rust/releases) · [Primer lote](#primer-lote) · [Detectores](#detectores) · [Guía de uso](docs/guia.md) · [Compilación y modelos](docs/compilar.md) · [Créditos](CREDITOS.md)

</div>

# Lasda Cleaner

Lasda es un port parcial de [PanelCleaner](https://github.com/VoxelCubes/PanelCleaner), de VoxelCubes y sus colaboradores, para Windows en Rust.

Extrae los diálogos de un capítulo, corrige el orden de los globos y exporta la transcripción en TXT o CSV. Si vas a rotular las páginas, también puedes guardar la imagen limpia, el texto aislado y la máscara por separado.

Puedes trabajar en tu equipo sin claves de API con los modelos locales instalados.

> [!IMPORTANT]
> Para instalar Lasda, descarga el paquete **Windows x64** en [Releases](https://github.com/fede12a/lasda-rust/releases). Si ya tienes el paquete de Windows, descomprímelo completo y abre `Lasda-Rust.exe`. Si clonaste el repositorio, sigue la [guía de compilación y modelos](docs/compilar.md).

## Primer lote

1. En **Archivo → Agregar carpeta**, elige el capítulo. Las páginas se ordenan por número, incluso si se llaman `1.jpg`, `2.jpg` y `10.jpg`.
2. En **Perfil → Detector de texto**, elige el detector y el motor de OCR. Para empezar con manga japonés, prueba **MangaOCR**.
3. En **Perfil → Preprocesador**, selecciona el orden de lectura y decide si quieres incluir furigana. Guarda el perfil para reutilizarlo.
4. Selecciona **OCR** y pulsa **Iniciar**. En la revisión puedes corregir el texto, mover globos, agregar recuadros y eliminar duplicados.
5. Pulsa **Finalizar**. El panel principal muestra el texto revisado. Si activaste **Guardar resultado**, se abrirá el diálogo para elegir dónde guardar el archivo.

¿Solo quieres comprobar la detección? Usa **Archivo → Detectar texto localmente** antes de procesar todo el capítulo.

## Detectores

| Opción del perfil | Qué hace |
| --- | --- |
| **CTD** | Detector clásico y opción predeterminada. Localiza el texto y genera una máscara. |
| **Comic Text Segmenter** | Usa YOLOv8m para localizar y segmentar el texto. |
| **Comic Text Segmenter + YOLO11n** | Añade el contorno de los globos y busca divisiones entre dos o tres grupos de texto. |

En la vista previa del modo combinado, **rojo** indica los recuadros de texto y **azul** marca los contornos de los globos. La portada ilustra el orden de lectura de manga.

El separador necesita que el detector encuentre grupos de texto distintos. Si todo el diálogo llega en un único recuadro, puede quedar unido. [Cómo corregir un globo doble](docs/guia.md#corregir-un-globo-doble).

## Elige el motor de OCR

| Motor | Procesamiento | Qué necesitas |
| --- | --- | --- |
| MangaOCR | Local | Modelos de reconocimiento para japonés |
| PaddleOCR | Local | Modelos de detección y reconocimiento, más el diccionario |
| Hayai OCR v2.5 Nova | Local, CPU | Pesos y archivos de configuración de Hayai |
| OneOCR | Local, Windows | Aplicación auxiliar y runtime compatible de Windows |
| Gemini o Z.AI | Remoto | Una clave y un modelo con visión del proveedor elegido |

**El orden de las páginas, el de los globos y el del texto dentro de cada globo son independientes.** ReaderNet puede reordenar los recuadros de una página de manga. Si el OCR invierte dos columnas dentro del mismo recuadro, revisa la transcripción de ese globo.

## Limpieza

Elige una carpeta de destino y activa las salidas que necesites. Por ejemplo, si seleccionas Descargas y las tres opciones, Lasda genera esta estructura.

```text
Descargas/
└── cleaned/
    ├── clean/                Imágenes limpias
    ├── isolated/             Texto aislado en PNG
    ├── mask/                 Máscaras con transparencia
    └── cleaning-report.txt   Informe del lote
```

Solo se crean las subcarpetas seleccionadas. Los originales se conservan. [Revisar la limpieza y elegir formatos](docs/guia.md#limpieza).

## Si algo falla

- **Faltan páginas** · [Recupera el lote](docs/guia.md#recuperar-un-lote) sin repetir las páginas terminadas.
- **No aparece un motor** · [Comprueba sus archivos o configura la API](docs/compilar.md#archivos-de-ejecución).
- **El OCR tarda demasiado** · [Revisa la aceleración y el registro](docs/compilar.md#aceleración).
- **Quieres reportar un problema** · [Abre un informe](https://github.com/fede12a/lasda-rust/issues/new/choose) con el motor, el detector y los pasos para reproducirlo.

## Créditos y privacidad

Los motores remotos envían imágenes o recortes al proveedor configurado. La reconstrucción opcional con Cloudflare también envía recortes. Antes de compartir archivos, revisa [qué datos conserva Lasda](docs/guia.md#privacidad).

Gracias al equipo de [PanelCleaner](https://github.com/VoxelCubes/PanelCleaner) por el proyecto original y a quienes mantienen los [modelos, herramientas y bibliotecas que usa Lasda](CREDITOS.md).

Código bajo [GPL-3.0](LICENSE). Consulta los [créditos y avisos](NOTICE.txt) y las [condiciones del modelo YOLO11n](YOLO11n.txt) antes de redistribuir los pesos.
