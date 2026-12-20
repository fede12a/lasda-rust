[← Lasda Cleaner](../README.md) · [Build and models](build.md)

# User guide

## Set up a reading profile

Choose **Profile → New Profile** to copy your current settings. Give the profile a name, choose **Preprocessor**, and save your changes.

| Page layout | Reading Order | What to check |
| --- | --- | --- |
| Japanese manga | Manga | Rightmost balloon first, vertical columns read top to bottom |
| Translated manga | Manga if the original panels are intact | English dialogue can still follow a right-to-left panel layout |
| Western comics | Comic | Left to right within each row |
| Scrolling manhwa | Manhwa | Top to bottom across panel breaks |

Under **Bubble Sorter**, start with **Legacy**. Try **ReaderNet** when a tall panel beside several smaller panels throws off the sequence. ReaderNet orders text boxes by panel in Manga mode and on manga pages in Auto. Comic, Manhwa and long strips in Auto retain their usual order.

ReaderNet downloads two models on first use. If they fail to load, Lasda uses Legacy for that batch and records the reason in **Open log**. The profile keeps your selection.

### Furigana

Use **Read Furigana** to include small printed readings. Under **Furigana Format**, choose parentheses for results such as 学(がっ)校(こう). Check names and small kana closely. If a reading appears in the dialogue itself, edit the affected row.

## Fix a merged balloon

1. Select the combined row and click **Delete box**. You can undo this with **Restore box**.
2. Under **OCR new boxes**, choose an engine or **No OCR** for manual entry.
3. Click **+ Box** and drag over the first speech balloon. Repeat for the second.
4. Check the sequence with **Move up** and **Move down**. Click **OCR box** to retry a crop or edit its text directly.
5. Click **Finish**. The final output uses your edits and skips deleted boxes.

If a single speaker was split into several rows, replace those boxes with one that covers the entire dialogue.

## Save or pause

| Action | Result |
| --- | --- |
| **Finish** with **Save Output** on | Choose a TXT or CSV destination. Canceling the dialog keeps Review open. |
| **Finish** with **Save Output** off | Read the revised text in the main window. Use **File → Save OCR Text** to export later. |
| **Close without saving** in OCR Review | Resume the session with **Continue review**. |

Gemini and Z.AI join printed lines in a balloon into a paragraph. Line breaks you add while editing are preserved. CSV files include a UTF-8 byte order mark for Excel.

## Resume a batch

Choose **File → Resume OCR checkpoint**, then **Retry pending pages**. If no pages have finished yet, retry before opening Review. Previously completed pages are retained.

- **HTTP 429** means the provider is limiting requests. Under **Preprocessor**, choose 1 to 5 remote attempts. The default of 3 includes the initial request.
- **Text Detector → Secondary OCR** lets another engine take over after service errors. A remote secondary engine receives the pages it processes.
- A completed response with no text can represent a blank page. Check the log for blocked or truncated responses before retrying.

## Cleaning

Select **Cleaning**, choose a destination, and select the files you need. Use PNG to preserve pixels outside the mask. JPEG recompresses the page.

| Output | Folder | Purpose |
| --- | --- | --- |
| Cleaned Image | `cleaned/clean/` | Lettering over the cleaned page |
| Isolated Text | `cleaned/isolated/` | Keeping a PNG of the original text |
| Mask | `cleaned/mask/` | Editing the selection in PNG, WebP or TIFF format |

With **Review Output** enabled, compare the results and click **Save selected outputs**. Closing the cleaning review discards the temporary batch. Check `cleaning-report.txt` for areas skipped by local filling.

For complex backgrounds, enable Cloudflare Workers AI under **Profile → Reconstruction**. This requires an account ID and token. Local cleaning works without these credentials.

## Privacy

Local engines process images on your PC. ReaderNet and optional CUDA setup can download components. Gemini and Z.AI receive the images or crops submitted to them. Cloudflare reconstruction receives a crop and visual guidance.

Lasda stores profiles in `%LOCALAPPDATA%\LasdaCleanerRust\ocr-profiles.json`. The `ocr-jobs` folder contains checkpoints with paths and recognized text. Windows DPAPI protects API keys separately.

Before reporting a problem, check screenshots and share only relevant log lines. Leave out keys, checkpoints and private pages.
