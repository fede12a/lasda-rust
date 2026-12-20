[← Lasda Cleaner](../README.md) · [Compilación y modelos](compilar.md)

# Guía de uso

## Un perfil por tipo de lectura

En **Perfil → Nuevo perfil** puedes copiar la configuración actual. Dale un nombre, ajusta **Preprocesador** y pulsa **Guardar**. Así puedes alternar entre capítulos sin volver a configurar el programa.

| Tipo de página | Orden de lectura | Qué revisar |
| --- | --- | --- |
| Manga japonés | Manga | Globos de derecha a izquierda y columnas verticales de arriba abajo |
| Manga traducido | Manga si conserva la composición original | Orden de los globos, aunque el texto esté en inglés o español |
| Cómic occidental | Cómic | Globos de izquierda a derecha en cada fila |
| Manhwa de desplazamiento vertical | Manhwa | Secuencia de arriba abajo, especialmente entre viñetas |

En **Orden de globos**, empieza con **Legacy**. Prueba **ReaderNet** cuando una viñeta alta junto a varias pequeñas altere la secuencia de lectura. ReaderNet analiza las viñetas y ordena los recuadros en modo Manga y en Automático para páginas de manga. Cómic, Manhwa y las tiras largas en Automático conservan su orden habitual.

ReaderNet descarga dos modelos en el primer uso. Si la carga falla, Lasda usa Legacy durante ese lote y lo indica en **Abrir registro**. El perfil conserva tu elección.

### Furigana

En **Preprocesador → Leer furigana**, decide si quieres conservar las lecturas impresas junto a los kanji. En **Formato de furigana** puedes elegir los paréntesis, por ejemplo 学(がっ)校(こう). Revisa los nombres propios y los caracteres pequeños. Si el OCR incorpora una lectura al diálogo, puedes editar directamente la fila.

## Corregir un globo doble

Si dos diálogos quedaron en un recuadro, corrígelos sin repetir el capítulo.

1. Selecciona la fila combinada y pulsa **Eliminar recuadro**. Puedes recuperarla con **Restaurar recuadro**.
2. Elige el motor en **OCR de recuadros nuevos**. Con **Sin OCR** puedes transcribir a mano.
3. Pulsa **+ Recuadro** y arrastra sobre el primer grupo de texto. Repite con el segundo.
4. Comprueba el orden con **↑ Subir** y **↓ Bajar**. Si una lectura quedó mal, usa **Leer recuadro** o edita la fila.
5. Pulsa **Finalizar**. La salida incluye los recuadros nuevos y las correcciones en el orden revisado. Las filas eliminadas quedan fuera.

Si un solo diálogo quedó en varias filas, también puedes sustituirlas por un recuadro que cubra todo el texto. Para corregir únicamente las palabras, edita la fila sin cambiar el orden.

## Guardar o pausar

| Acción | Resultado |
| --- | --- |
| **Finalizar** con **Guardar resultado** activado | Elige dónde guardar el TXT o CSV. Si cancelas el diálogo, sigues en revisión. |
| **Finalizar** con **Guardar resultado** desactivado | El texto revisado queda en el panel principal. Para exportarlo después, usa **Archivo → Guardar texto del OCR**. |
| **Cerrar sin guardar** o cerrar la ventana de revisión OCR | Se pausa la revisión. Usa **Continuar revisión** para volver a ella. |

Gemini y Z.AI unen los renglones impresos de cada globo en un párrafo. Se respetan los saltos de línea que agregues en la revisión. Para abrir japonés en Excel, el CSV se guarda en UTF-8 con marca de orden de bytes.

## Recuperar un lote

Usa **Archivo → Reanudar OCR desde un punto de guardado** y luego **Reintentar páginas pendientes**. Si todavía no hay páginas terminadas, reintenta primero. Las páginas que fallaron siguen pendientes.

- **HTTP 429** indica que el proveedor está limitando las solicitudes. En **Preprocesador → Intentos de OCR remoto** puedes elegir de 1 a 5 intentos. El valor inicial de 3 incluye la primera solicitud.
- En **Detector de texto → OCR secundario** puedes elegir otro motor para continuar ante errores de servicio. Si eliges un proveedor remoto, recibirá las páginas que procese.
- Una página terminada sin texto puede quedar vacía. Si el proveedor bloquea o trunca la respuesta, revisa el registro antes de volver a intentarlo.

## Limpieza

Selecciona **Limpieza**, elige la carpeta de destino y marca las salidas que necesites. Para conservar los píxeles fuera de la máscara, usa PNG. JPEG vuelve a comprimir la imagen.

| Opción | Carpeta | Uso |
| --- | --- | --- |
| Imagen limpia | `cleaned/clean/` | Rotular sobre el fondo limpio |
| Texto aislado | `cleaned/isolated/` | Conservar el texto original en PNG |
| Máscara | `cleaned/mask/` | Ajustar la selección en un editor con PNG, WebP o TIFF |

Con **Revisar resultado**, compara las imágenes y pulsa **Guardar resultados seleccionados**. Cerrar la revisión de limpieza descarta el lote temporal. Consulta `cleaning-report.txt` para localizar zonas que el relleno local omitió.

Para fondos complejos, **Perfil → Reconstrucción** permite activar Cloudflare Workers AI. Requiere el ID de cuenta y un token. La limpieza local funciona sin esa configuración.

## Privacidad

Los motores locales realizan el reconocimiento en el equipo. ReaderNet y la instalación opcional de CUDA pueden descargar componentes. Gemini y Z.AI reciben las imágenes o recortes que se les envían. La reconstrucción de Cloudflare recibe recortes y una guía visual.

Lasda guarda datos en `%LOCALAPPDATA%\LasdaCleanerRust`. Los perfiles están en `ocr-profiles.json`. Los archivos de `ocr-jobs` incluyen rutas y texto reconocido. Las claves de API se guardan por separado con DPAPI de Windows.

Antes de reportar un error, revisa las capturas y comparte solo las líneas necesarias del registro. Evita adjuntar claves, puntos de guardado o capítulos completos.
