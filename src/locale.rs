use std::{fs, sync::atomic::{AtomicU8, Ordering}};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Language {
    English,
    Spanish,
    Portuguese,
}

impl Language {
    pub const OPTIONS: [(Self, &'static str); 3] = [
        (Self::English, "English"),
        (Self::Spanish, "Español (México)"),
        (Self::Portuguese, "Português (Brasil)"),
    ];

    fn code(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::Spanish => "es-MX",
            Self::Portuguese => "pt-BR",
        }
    }

    fn from_code(code: &str) -> Self {
        match code.trim() {
            "es" | "es-MX" => Self::Spanish,
            "pt-BR" => Self::Portuguese,
            _ => Self::English,
        }
    }

    fn translate(self, text: &str) -> &str {
        match self {
            Self::English => text,
            Self::Spanish => translate_spanish(text),
            Self::Portuguese => translate_portuguese(text),
        }
    }
}

static LANGUAGE: AtomicU8 = AtomicU8::new(Language::English as u8);

pub fn current() -> Language {
    match LANGUAGE.load(Ordering::Relaxed) {
        1 => Language::Spanish,
        2 => Language::Portuguese,
        _ => Language::English,
    }
}


fn preference_path() -> anyhow::Result<std::path::PathBuf> {
    Ok(crate::profile::Profiles::path()?.with_file_name("interface-language.txt"))
}

pub fn load() {
    let preference = preference_path().ok().and_then(|path| fs::read_to_string(path).ok());
    LANGUAGE.store(Language::from_code(preference.as_deref().unwrap_or_default()) as u8, Ordering::Relaxed);
}

pub fn select(language: Language) {
    LANGUAGE.store(language as u8, Ordering::Relaxed);
    let result = (|| -> anyhow::Result<()> {
        let path = preference_path()?;
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        fs::write(path, language.code())?;
        Ok(())
    })();
    if let Err(error) = result { crate::log::warn(format!("Could not save interface language: {error}")); }
}

pub fn tr(text: &str) -> &str {
    current().translate(text)
}

pub fn profile_help(field: &crate::profile::Field) -> &str {
    profile_help_in(current(), field)
}

fn profile_help_in(language: Language, field: &crate::profile::Field) -> &str {
    use std::{collections::BTreeMap, sync::OnceLock};
    static HELP: OnceLock<BTreeMap<String, [String; 2]>> = OnceLock::new();
    let english = match field.label.as_str() {
        "Reading Order" => "Manga reads right to left within a row. Manhwa follows the vertical scroll. Comic reads left to right within a row. Auto uses manga order for local Japanese OCR.",
        "Model Path" => "Choose a CTD ONNX model for local detection. Leave blank to use the bundled model for OCR.",
        _ => field.help.as_str(),
    };
    let index = match language {
        Language::English => return english,
        Language::Spanish => 0,
        Language::Portuguese => 1,
    };
    HELP.get_or_init(|| {
        serde_json::from_str(include_str!("../assets/profile_help.json"))
            .expect("invalid built-in profile translations")
    })
    .get(&field.label)
    .map_or(english, |pair| &pair[index])
}

fn translate_spanish(text: &str) -> &str {
    match text {
        "File" => "Archivo",
        "Profile" => "Perfil",
        "Settings" => "Configuración",
        "Help" => "Ayuda",
        "Language" => "Idioma",
        "Theme" => "Tema",
        "Light" => "Claro",
        "Dark" => "Oscuro",
        "GPU Support…" => "Soporte de GPU…",
        "Configure OCR…" => "Configurar OCR…",
        "OCR Configuration" => "Configuración de OCR",
        "Configure engine" => "Configurar motor",
        "Model for the current profile" => "Modelo para el perfil activo",
        "Save model" => "Guardar modelo",
        "Secondary OCR" => "OCR secundario",
        "Remote OCR Attempts" => "Intentos de OCR remoto",
        "Add OCR provider…" => "Agregar proveedor de OCR…",
        "OCR model saved for this profile." => "Se guardó el modelo de OCR en este perfil.",
        "Could not save OCR model." => "No se pudo guardar el modelo de OCR.",
        "OCR sends images to the selected provider." => "El OCR envía las imágenes al proveedor seleccionado.",
        "Resume OCR checkpoint…" => "Reanudar OCR desde un punto de guardado…",
        "Add Images…" => "Agregar imágenes…",
        "Add Folder…" => "Agregar carpeta…",
        "Remove Selected Image" => "Quitar imagen seleccionada",
        "Clear Image List" => "Vaciar lista de imágenes",
        "Detect Text Locally…" => "Detectar texto localmente…",
        "Save OCR Text…" => "Guardar texto del OCR…",
        "New Profile…" => "Nuevo perfil…",
        "New Profile" => "Nuevo perfil",
        "Copy the current OCR settings into a named profile." => "Copia la configuración de OCR actual en un perfil nuevo.",
        "Create" => "Crear",
        "Cancel" => "Cancelar",
        "Open log" => "Abrir registro",
        "▣ Save" => "▣ Guardar",
        "Reset All" => "Restablecer todo",
        "About this profile:" => "Acerca de este perfil",
        "Process" => "Proceso",
        "Output" => "Salida",
        "Cleaning" => "Limpieza",
        "Abort" => "Detener",
        "Continue review" => "Continuar revisión",
        "Discard review" => "Descartar revisión",
        "Discard review?" => "¿Descartar revisión?",
        "The paused review and its unsaved edits will be lost." => "Se perderán la revisión pausada y los cambios sin guardar.",
        "Retry pending pages" => "Reintentar páginas pendientes",
        "Edit Existing Output" => "Editar resultado existente",
        "▶ Start" => "▶ Iniciar",
        "Cleaned Image" => "Imagen limpia",
        "Mask" => "Máscara",
        "Isolated Text" => "Texto aislado",
        "Plain Text" => "Texto plano",
        "CSV Spreadsheet" => "Hoja de cálculo CSV",
        "Save Output" => "Guardar resultado",
        "Review Output" => "Revisar resultado",
        "Parent Directory:" => "Carpeta principal:",
        "Output File:" => "Archivo de salida:",
        "Browse…" => "Examinar…",
        "Images" => "Imágenes",
        "Preview" => "Vista previa",
        "Remove this image" => "Quitar esta imagen",
        "Clear all images" => "Quitar todas las imágenes",
        "Drag and Drop Images or Folders Here" => "Arrastra imágenes o carpetas aquí",
        "File Size" => "Tamaño del archivo",
        "Size" => "Tamaño",
        "Processing Size" => "Tamaño de procesamiento",
        "Color Mode" => "Modo de color",
        "Analytics" => "Análisis",
        "Review Cleaning — Lasda Cleaner" => "Revisión de limpieza — Lasda Cleaner",
        "Review Cleaning" => "Revisar limpieza",
        "Save selected outputs" => "Guardar resultados seleccionados",
        "Discard" => "Descartar",
        "Review OCR Output — Lasda Cleaner" => "Revisión de OCR — Lasda Cleaner",
        "Review OCR Output" => "Revisar resultado del OCR",
        "Review and edit the recognized text." => "Revisa y edita el texto reconocido.",
        "Finish" => "Finalizar",
        "Close without saving" => "Cerrar sin guardar",
        "Save reviewed OCR output" => "Guardar texto revisado del OCR",
        "CSV spreadsheet" => "Hoja de cálculo CSV",
        "Text file" => "Archivo de texto",
        "Fit" => "Ajustar",
        "Icon Size" => "Tamaño de miniaturas",
        "+ Box" => "+ Recuadro",
        "↑ Move up" => "↑ Subir",
        "↓ Move down" => "↓ Bajar",
        "Delete box" => "Eliminar recuadro",
        "Restore box" => "Restaurar recuadro",
        "OCR box" => "Leer recuadro",
        "OCR new boxes:" => "OCR de recuadros nuevos:",
        "No OCR" => "Sin OCR",
        "Box" => "Recuadro",
        "Text" => "Texto",
        "Page" => "Página",
        "Drag over the text to draw a box. The selected engine reads that region." => "Arrastra sobre el texto para dibujar un recuadro. El motor seleccionado leerá esa región.",
        "Box OCR sends the selected crop to the remote provider." => "El OCR de recuadros envía el recorte seleccionado al proveedor remoto.",
        "No text detected. Use + Box to mark a region." => "No se detectó texto. Usa + Recuadro para marcar una región.",
        "No completed pages to review. Retry pending pages first." => "No hay páginas terminadas para revisar. Reintenta las páginas pendientes.",
        "Text Detector" => "Detector de texto",
        "Detector device" => "Dispositivo del detector",
        "MangaOCR workers" => "Procesos de MangaOCR",
        "Preprocessor" => "Preprocesador",
        "Bubble Sorter" => "Orden de globos",
        "Masker" => "Máscaras",
        "Denoiser" => "Reducción de ruido",
        "Inpainter" => "Reconstrucción",
        "Model Path" => "Ruta del modelo",
        "Concurrent Models" => "Modelos simultáneos",
        "Preferred File Type" => "Formato de imagen preferido",
        "Preferred Mask File Type" => "Formato de máscara preferido",
        "Input Height Lower Target" => "Altura mínima de entrada",
        "Input Height Upper Target" => "Altura máxima de entrada",
        "Same as image" => "Igual que la imagen",
        "On" => "Activado",
        "Off" => "Desactivado",
        "Bundled CTD" => "CTD incluido",
        "CTD model" => "Modelo CTD",
        "Comic Text Segmenter model" => "Modelo Comic Text Segmenter",
        "GPU (preferred adapter)" => "GPU (adaptador preferido)",
        "Saved GPU unavailable" => "GPU guardada no disponible",
        "Checking saved GPU…" => "Comprobando la GPU guardada…",
        "requested" => "solicitados",
        "used" => "en uso",
        "Available CPU threads" => "Hilos de CPU disponibles",
        "Worker limit" => "Límite de procesos",
        "These settings are saved for future use." => "Estos ajustes se guardan para uso futuro.",
        "This setting is saved and has no effect yet." => "Este ajuste se guarda y aún no tiene efecto.",
        "Detector Tiles" => "Detección por mosaicos",
        "Text Detector Engine" => "Motor del detector de texto",
        "Segmenter Model Path" => "Ruta del modelo segmentador",
        "Box Min Size" => "Tamaño mínimo del recuadro",
        "Suspicious Box Min Size" => "Tamaño mínimo de recuadros dudosos",
        "Box Overlap Threshold" => "Umbral de superposición de recuadros",
        "Ocr Enabled" => "Activar OCR",
        "Ocr Engine" => "Motor de OCR",
        "Read Furigana" => "Leer furigana",
        "Furigana Format" => "Formato de furigana",
        "Parentheses" => "Paréntesis",
        "Inline" => "En línea",
        "Reading Order" => "Orden de lectura",
        "Auto" => "Automático",
        "Manga" => "Manga",
        "Manhwa" => "Manhwa",
        "Comic" => "Cómic",
        "Ocr Max Size" => "Tamaño máximo del OCR",
        "Ocr Blacklist Pattern" => "Patrón de exclusión del OCR",
        "Ocr Strict Language" => "Idioma estricto del OCR",
        "Box Padding Initial" => "Margen inicial del recuadro",
        "Box Right Padding Initial" => "Margen derecho inicial del recuadro",
        "Box Padding Extended" => "Margen ampliado del recuadro",
        "Box Right Padding Extended" => "Margen derecho ampliado del recuadro",
        "Box Reference Padding" => "Margen de referencia del recuadro",
        "Mask Growth Step Pixels" => "Píxeles de expansión por paso",
        "Mask Growth Steps" => "Pasos de expansión de la máscara",
        "Min Mask Thickness" => "Grosor mínimo de la máscara",
        "Off White Max Threshold" => "Umbral de blanco aproximado",
        "Mask Max Standard Deviation" => "Desviación estándar máxima de la máscara",
        "Mask Improvement Threshold" => "Umbral de mejora de la máscara",
        "Mask Selection Fast" => "Selección rápida de máscara",
        "Restore Screentones" => "Restaurar tramas",
        "Debug Mask Color" => "Color de máscara de diagnóstico",
        "Denoising Enabled" => "Activar reducción de ruido",
        "Noise Min Standard Deviation" => "Desviación estándar mínima del ruido",
        "Noise Outline Size" => "Tamaño del contorno de ruido",
        "Noise Fade Radius" => "Radio de difuminado del ruido",
        "Colored Images" => "Imágenes a color",
        "Filter Strength" => "Intensidad del filtro",
        "Color Filter Strength" => "Intensidad del filtro de color",
        "Template Window Size" => "Tamaño de ventana de plantilla",
        "Search Window Size" => "Tamaño de ventana de búsqueda",
        "Cloudflare Reconstruction Enabled" => "Activar reconstrucción",
        "Cloudflare Account ID" => "ID de cuenta de Cloudflare",
        "Cloudflare Workers AI Token" => "Token de Cloudflare Workers AI",
        "Cloudflare token saved." => "Token de Cloudflare guardado.",
        "Cloudflare token removed." => "Token de Cloudflare eliminado.",
        "Default Z.AI vision model: glm-4.6v-flash." => "Modelo visual predeterminado de Z.AI: glm-4.6v-flash.",
        "Inpainting Min Std Dev" => "Desviación estándar mínima de reconstrucción",
        "Inpainting Max Mask Radius" => "Radio máximo de máscara de reconstrucción",
        "Min Inpainting Radius" => "Radio mínimo de reconstrucción",
        "Inpainting Radius Multiplier" => "Multiplicador del radio de reconstrucción",
        "Max Inpainting Radius" => "Radio máximo de reconstrucción",
        "Inpainting Isolation Radius" => "Radio de aislamiento de reconstrucción",
        "Saved only" => "Solo se guarda",
        "Detecting graphics adapters…" => "Detectando adaptadores gráficos…",
        "Local cleaning of uniform backgrounds. Review skipped regions in the report." => "Limpieza local de fondos uniformes. Consulta el informe para ver las regiones omitidas.",
        "Press Finish in Review before exporting TXT/CSV." => "Haz clic en Finalizar en la revisión antes de exportar TXT o CSV.",
        "Ready" => "Listo",
        "Saved: " => "Guardado en ",
        "Images Processed: " => "Imágenes procesadas: ",
        "OCR batch running…" => "Procesando lote de OCR…",
        "Scanning for images…" => "Buscando imágenes…",
        "Cleaning images locally on CPU…" => "Limpiando imágenes localmente con la CPU…",
        "Add images first." => "Agrega imágenes primero.",
        "Choose a parent directory for cleaning output." => "Elige una carpeta principal para la limpieza.",
        "OCR complete. Review and press Finish to apply your edits." => "OCR terminado. Revisa el texto y haz clic en Finalizar para aplicar los cambios.",
        "OCR text available in the output panel." => "El texto del OCR está disponible en el panel de salida.",
        "Review paused. Continue review and press Finish to apply your edits." => "Revisión pausada. Reanúdala y haz clic en Finalizar para aplicar los cambios.",
        "Image list cleared." => "Se vació la lista de imágenes.",
        "Profile saved." => "Perfil guardado.",
        "Active profile: " => "Perfil activo: ",
        "Profile created: " => "Perfil creado: ",
        "Cleaning complete. Review before saving." => "Limpieza terminada. Revisa el resultado antes de guardar.",
        "Cleaning output saved: " => "Resultado de limpieza guardado en ",
        "Text available. Could not save " => "El texto está disponible. No se pudo guardar ",
        "Cleaning output" => "Resultado de limpieza",
        "Failed OCR pages" => "Páginas con errores de OCR",
        "Session log" => "Registro de la sesión",
        "Copy" => "Copiar",
        "GPU Support" => "Soporte de GPU",
        "MangaOCR recognition" => "Reconocimiento con MangaOCR",
        "No compatible graphics adapter detected." => "No se detectó un adaptador gráfico compatible.",
        "Recommended backend: CUDA" => "Motor recomendado: CUDA",
        "CUDA runtime files found." => "Se encontraron los archivos de CUDA.",
        "Enable CUDA" => "Activar CUDA",
        "Set up CUDA" => "Configurar CUDA",
        "Recommended backend: DirectML" => "Motor recomendado: DirectML",
        "Enable DirectML" => "Activar DirectML",
        "Use CPU for recognition" => "Usar la CPU para el reconocimiento",
        "Original" => "Original",
        "The reviewed text can be exported after pressing Finish." => "El texto revisado se puede exportar tras pulsar Finalizar.",
        "Save to this path after Finish. When unchecked, the finished text is available in the output panel and can be exported from File > Save OCR Text." => "Al pulsar Finalizar, elige dónde guardar el archivo. Si desactivas esta opción, el texto revisado aparece en el panel de salida.",
        "Throw away the paused review (unsaved edits are lost) so another list can be processed" => "Descarta la revisión pausada y sus cambios sin guardar para procesar otra lista.",
        "Local text recognition and uniform-background cleaning are available. LaMa reconstruction is pending." => "Puedes reconocer texto localmente y limpiar fondos uniformes. La reconstrucción con LaMa está pendiente.",
        _ => text,
    }
}

fn translate_portuguese(text: &str) -> &str {
    match text {
        "File" => "Arquivo",
        "Profile" => "Perfil",
        "Settings" => "Configurações",
        "Help" => "Ajuda",
        "Language" => "Idioma",
        "Theme" => "Tema",
        "Light" => "Claro",
        "Dark" => "Escuro",
        "GPU Support…" => "Suporte a GPU…",
        "Configure OCR…" => "Configurar OCR…",
        "OCR Configuration" => "Configuração de OCR",
        "Configure engine" => "Configurar mecanismo",
        "Model for the current profile" => "Modelo do perfil atual",
        "Save model" => "Salvar modelo",
        "Secondary OCR" => "OCR secundário",
        "Remote OCR Attempts" => "Tentativas de OCR remoto",
        "Add OCR provider…" => "Adicionar provedor de OCR…",
        "OCR model saved for this profile." => "Modelo de OCR salvo neste perfil.",
        "Could not save OCR model." => "Não foi possível salvar o modelo de OCR.",
        "OCR sends images to the selected provider." => "O OCR envia imagens ao provedor selecionado.",
        "Resume OCR checkpoint…" => "Retomar OCR de um ponto salvo…",
        "Add Images…" => "Adicionar imagens…",
        "Add Folder…" => "Adicionar pasta…",
        "Remove Selected Image" => "Remover imagem selecionada",
        "Clear Image List" => "Limpar lista de imagens",
        "Detect Text Locally…" => "Detectar texto localmente…",
        "Save OCR Text…" => "Salvar texto do OCR…",
        "New Profile…" => "Novo perfil…",
        "New Profile" => "Novo perfil",
        "Copy the current OCR settings into a named profile." => "Copie as configurações atuais de OCR para um novo perfil.",
        "Create" => "Criar",
        "Cancel" => "Cancelar",
        "Open log" => "Abrir registro",
        "▣ Save" => "▣ Salvar",
        "Reset All" => "Restaurar tudo",
        "About this profile:" => "Sobre este perfil",
        "General" => "Geral",
        "Process" => "Processo",
        "Output" => "Saída",
        "Cleaning" => "Limpeza",
        "Abort" => "Parar",
        "Continue review" => "Continuar revisão",
        "Discard review" => "Descartar revisão",
        "Discard review?" => "Descartar revisão?",
        "The paused review and its unsaved edits will be lost." => "A revisão pausada e as alterações não salvas serão perdidas.",
        "Retry pending pages" => "Tentar novamente as páginas pendentes",
        "Edit Existing Output" => "Editar resultado existente",
        "▶ Start" => "▶ Iniciar",
        "Cleaned Image" => "Imagem limpa",
        "Mask" => "Máscara",
        "Isolated Text" => "Texto isolado",
        "Plain Text" => "Texto simples",
        "CSV Spreadsheet" => "Planilha CSV",
        "Save Output" => "Salvar resultado",
        "Review Output" => "Revisar resultado",
        "Parent Directory:" => "Pasta principal:",
        "Output File:" => "Arquivo de saída:",
        "Browse…" => "Procurar…",
        "Images" => "Imagens",
        "Preview" => "Prévia",
        "Remove this image" => "Remover esta imagem",
        "Clear all images" => "Remover todas as imagens",
        "Drag and Drop Images or Folders Here" => "Arraste imagens ou pastas para cá",
        "File Size" => "Tamanho do arquivo",
        "Size" => "Tamanho",
        "Processing Size" => "Tamanho de processamento",
        "Color Mode" => "Modo de cor",
        "Analytics" => "Análise",
        "Review Cleaning — Lasda Cleaner" => "Revisão da limpeza — Lasda Cleaner",
        "Review Cleaning" => "Revisar limpeza",
        "Save selected outputs" => "Salvar resultados selecionados",
        "Discard" => "Descartar",
        "Review OCR Output — Lasda Cleaner" => "Revisão de OCR — Lasda Cleaner",
        "Review OCR Output" => "Revisar resultado do OCR",
        "Review and edit the recognized text." => "Revise e edite o texto reconhecido.",
        "Finish" => "Finalizar",
        "Close without saving" => "Fechar sem salvar",
        "Save reviewed OCR output" => "Salvar texto revisado do OCR",
        "CSV spreadsheet" => "Planilha CSV",
        "Text file" => "Arquivo de texto",
        "Fit" => "Ajustar",
        "Icon Size" => "Tamanho das miniaturas",
        "+ Box" => "+ Caixa",
        "↑ Move up" => "↑ Subir",
        "↓ Move down" => "↓ Descer",
        "Delete box" => "Excluir caixa",
        "Restore box" => "Restaurar caixa",
        "OCR box" => "Ler caixa",
        "OCR new boxes:" => "OCR nas novas caixas:",
        "No OCR" => "Sem OCR",
        "Box" => "Caixa",
        "Text" => "Texto",
        "Page" => "Página",
        "Drag over the text to draw a box. The selected engine reads that region." => "Arraste sobre o texto para desenhar uma caixa. O mecanismo selecionado lerá essa região.",
        "Box OCR sends the selected crop to the remote provider." => "O OCR de caixas envia o recorte selecionado ao provedor remoto.",
        "No text detected. Use + Box to mark a region." => "Nenhum texto detectado. Use + Caixa para marcar uma região.",
        "No completed pages to review. Retry pending pages first." => "Nenhuma página concluída para revisar. Tente novamente as páginas pendentes.",
        "Text Detector" => "Detector de texto",
        "Detector device" => "Dispositivo do detector",
        "MangaOCR workers" => "Processos do MangaOCR",
        "Preprocessor" => "Pré-processador",
        "Bubble Sorter" => "Ordenação dos balões",
        "Masker" => "Máscaras",
        "Denoiser" => "Redução de ruído",
        "Inpainter" => "Reconstrução",
        "Model Path" => "Caminho do modelo",
        "Concurrent Models" => "Modelos simultâneos",
        "Preferred File Type" => "Formato de imagem preferido",
        "Preferred Mask File Type" => "Formato de máscara preferido",
        "Input Height Lower Target" => "Altura mínima de entrada",
        "Input Height Upper Target" => "Altura máxima de entrada",
        "Same as image" => "Igual à imagem",
        "On" => "Ativado",
        "Off" => "Desativado",
        "Bundled CTD" => "CTD incluído",
        "CTD model" => "Modelo CTD",
        "Comic Text Segmenter model" => "Modelo Comic Text Segmenter",
        "GPU (preferred adapter)" => "GPU (adaptador preferido)",
        "Saved GPU unavailable" => "GPU salva indisponível",
        "Checking saved GPU…" => "Verificando a GPU salva…",
        "requested" => "solicitados",
        "used" => "em uso",
        "Available CPU threads" => "Threads de CPU disponíveis",
        "Worker limit" => "Limite de processos",
        "These settings are saved for future use." => "Essas configurações são salvas para uso futuro.",
        "This setting is saved and has no effect yet." => "Esta configuração é salva e ainda não tem efeito.",
        "Detector Tiles" => "Detecção por blocos",
        "Text Detector Engine" => "Motor do detector de texto",
        "Segmenter Model Path" => "Caminho do modelo segmentador",
        "Box Min Size" => "Tamanho mínimo da caixa",
        "Suspicious Box Min Size" => "Tamanho mínimo das caixas suspeitas",
        "Box Overlap Threshold" => "Limite de sobreposição das caixas",
        "Ocr Enabled" => "Ativar OCR",
        "Ocr Engine" => "Mecanismo de OCR",
        "Read Furigana" => "Ler furigana",
        "Furigana Format" => "Formato de furigana",
        "Parentheses" => "Parênteses",
        "Inline" => "Em linha",
        "Reading Order" => "Ordem de leitura",
        "Auto" => "Automático",
        "Manga" => "Mangá",
        "Manhwa" => "Manhwa",
        "Comic" => "Quadrinhos",
        "Ocr Max Size" => "Tamanho máximo do OCR",
        "Ocr Blacklist Pattern" => "Padrão de exclusão do OCR",
        "Ocr Strict Language" => "Idioma restrito do OCR",
        "Box Padding Initial" => "Margem inicial da caixa",
        "Box Right Padding Initial" => "Margem direita inicial da caixa",
        "Box Padding Extended" => "Margem estendida da caixa",
        "Box Right Padding Extended" => "Margem direita estendida da caixa",
        "Box Reference Padding" => "Margem de referência da caixa",
        "Mask Growth Step Pixels" => "Pixels de expansão por etapa",
        "Mask Growth Steps" => "Etapas de expansão da máscara",
        "Min Mask Thickness" => "Espessura mínima da máscara",
        "Off White Max Threshold" => "Limite de branco aproximado",
        "Mask Max Standard Deviation" => "Desvio padrão máximo da máscara",
        "Mask Improvement Threshold" => "Limite de melhoria da máscara",
        "Mask Selection Fast" => "Seleção rápida da máscara",
        "Restore Screentones" => "Restaurar retículas",
        "Debug Mask Color" => "Cor de diagnóstico da máscara",
        "Denoising Enabled" => "Ativar redução de ruído",
        "Noise Min Standard Deviation" => "Desvio padrão mínimo do ruído",
        "Noise Outline Size" => "Tamanho do contorno de ruído",
        "Noise Fade Radius" => "Raio de suavização do ruído",
        "Colored Images" => "Imagens coloridas",
        "Filter Strength" => "Intensidade do filtro",
        "Color Filter Strength" => "Intensidade do filtro de cor",
        "Template Window Size" => "Tamanho da janela do modelo",
        "Search Window Size" => "Tamanho da janela de busca",
        "Cloudflare Reconstruction Enabled" => "Ativar reconstrução",
        "Cloudflare Account ID" => "ID da conta do Cloudflare",
        "Cloudflare Workers AI Token" => "Token do Cloudflare Workers AI",
        "Cloudflare token saved." => "Token do Cloudflare salvo.",
        "Cloudflare token removed." => "Token do Cloudflare removido.",
        "Default Z.AI vision model: glm-4.6v-flash." => "Modelo visual padrão da Z.AI: glm-4.6v-flash.",
        "Inpainting Min Std Dev" => "Desvio padrão mínimo da reconstrução",
        "Inpainting Max Mask Radius" => "Raio máximo da máscara de reconstrução",
        "Min Inpainting Radius" => "Raio mínimo de reconstrução",
        "Inpainting Radius Multiplier" => "Multiplicador do raio de reconstrução",
        "Max Inpainting Radius" => "Raio máximo de reconstrução",
        "Inpainting Isolation Radius" => "Raio de isolamento da reconstrução",
        "Saved only" => "Apenas salvo",
        "Detecting graphics adapters…" => "Detectando adaptadores gráficos…",
        "Local cleaning of uniform backgrounds. Review skipped regions in the report." => "Limpeza local de fundos uniformes. Consulte o relatório para ver as regiões ignoradas.",
        "Press Finish in Review before exporting TXT/CSV." => "Clique em Finalizar na revisão antes de exportar TXT ou CSV.",
        "Ready" => "Pronto",
        "Saved: " => "Salvo em ",
        "Images Processed: " => "Imagens processadas: ",
        "OCR batch running…" => "Processando lote de OCR…",
        "Scanning for images…" => "Buscando imagens…",
        "Cleaning images locally on CPU…" => "Limpando imagens localmente com a CPU…",
        "Add images first." => "Adicione imagens primeiro.",
        "Choose a parent directory for cleaning output." => "Escolha uma pasta principal para a limpeza.",
        "OCR complete. Review and press Finish to apply your edits." => "OCR concluído. Revise o texto e clique em Finalizar para aplicar as alterações.",
        "OCR text available in the output panel." => "O texto do OCR está disponível no painel de saída.",
        "Review paused. Continue review and press Finish to apply your edits." => "Revisão pausada. Continue a revisão e clique em Finalizar para aplicar as alterações.",
        "Image list cleared." => "A lista de imagens foi limpa.",
        "Profile saved." => "Perfil salvo.",
        "Active profile: " => "Perfil ativo: ",
        "Profile created: " => "Perfil criado: ",
        "Cleaning complete. Review before saving." => "Limpeza concluída. Revise o resultado antes de salvar.",
        "Cleaning output saved: " => "Resultado da limpeza salvo em ",
        "Text available. Could not save " => "O texto está disponível. Não foi possível salvar ",
        "Cleaning output" => "Resultado da limpeza",
        "Failed OCR pages" => "Páginas com erros de OCR",
        "Session log" => "Registro da sessão",
        "Copy" => "Copiar",
        "GPU Support" => "Suporte a GPU",
        "MangaOCR recognition" => "Reconhecimento com MangaOCR",
        "No compatible graphics adapter detected." => "Nenhum adaptador gráfico compatível foi detectado.",
        "Recommended backend: CUDA" => "Mecanismo recomendado: CUDA",
        "CUDA runtime files found." => "Arquivos do CUDA encontrados.",
        "Enable CUDA" => "Ativar CUDA",
        "Set up CUDA" => "Configurar CUDA",
        "Recommended backend: DirectML" => "Mecanismo recomendado: DirectML",
        "Enable DirectML" => "Ativar DirectML",
        "Use CPU for recognition" => "Usar a CPU para reconhecimento",
        "Original" => "Original",
        "The reviewed text can be exported after pressing Finish." => "O texto revisado pode ser exportado após clicar em Finalizar.",
        "Save to this path after Finish. When unchecked, the finished text is available in the output panel and can be exported from File > Save OCR Text." => "Ao clicar em Finalizar, escolha onde salvar o arquivo. Com a opção desativada, o texto revisado aparece no painel de saída.",
        "Throw away the paused review (unsaved edits are lost) so another list can be processed" => "Descarte a revisão pausada e as alterações não salvas para processar outra lista.",
        "Local text recognition and uniform-background cleaning are available. LaMa reconstruction is pending." => "Você pode reconhecer texto localmente e limpar fundos uniformes. A reconstrução com LaMa está pendente.",
        _ => text,
    }
}

pub fn status(text: &str) -> std::borrow::Cow<'_, str> {
    let language = current();
    if language == Language::English { return text.into(); }
    for prefix in ["Saved: ", "Images Processed: ", "Active profile: ", "Profile created: ", "Cleaning output saved: ", "Text available. Could not save "] {
        if let Some(detail) = text.strip_prefix(prefix) {
            return format!("{}{}", language.translate(prefix), detail).into();
        }
    }
    language.translate(text).into()
}

#[test]
fn spanish_controls_have_distinct_translations() {
    assert_eq!(translate_spanish("Finish"), "Finalizar");
    assert_eq!(translate_spanish("Furigana Format"), "Formato de furigana");
    assert_eq!(translate_spanish("OneOCR"), "OneOCR");
}


#[test]
fn language_preferences_round_trip_and_preserve_legacy_spanish() {
    for (language, _) in Language::OPTIONS {
        assert_eq!(Language::from_code(language.code()), language);
    }
    assert_eq!(Language::from_code("es\n"), Language::Spanish);
    assert_eq!(Language::from_code("unknown"), Language::English);
    assert_eq!(Language::Portuguese.translate("Save Output"), "Salvar resultado");
    assert_eq!(Language::Portuguese.translate("Preprocessor"), "Pré-processador");
    assert_eq!(Language::Portuguese.translate("OneOCR"), "OneOCR");
}

#[test]
fn every_profile_help_is_available_in_spanish_and_portuguese() {
    for field in crate::profile::sections().iter().flat_map(|section| &section.fields) {
        let english = profile_help_in(Language::English, field);
        assert_ne!(Language::Spanish.translate(&field.label), field.label, "{}", field.label);
        assert_ne!(Language::Portuguese.translate(&field.label), field.label, "{}", field.label);
        if english.is_empty() {
            continue;
        }
        let spanish = profile_help_in(Language::Spanish, field);
        let portuguese = profile_help_in(Language::Portuguese, field);
        assert!(!spanish.is_empty() && spanish != english, "{}", field.label);
        assert!(!portuguese.is_empty() && portuguese != english, "{}", field.label);
    }
}
