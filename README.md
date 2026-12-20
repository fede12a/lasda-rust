![Lasda Cleaner · Manga, manhwa and comics](docs/lasda.svg)

<div align="center">

**Windows x64** · **Rust** · **English / Español / Português**

[Download](https://github.com/fede12a/lasda-rust/releases) · [User guide](docs/guide.md) · [Build from source](docs/build.md) · [Credits](CREDITS.md)

</div>

# Lasda Cleaner

Lasda is a partial Rust port of [PanelCleaner](https://github.com/VoxelCubes/PanelCleaner) by VoxelCubes and contributors. It extracts dialogue from comics, lets you edit the reading order, and prepares clean pages for lettering.

**New to Lasda?** Download the **Windows** ZIP from [Releases](https://github.com/fede12a/lasda-rust/releases), extract the entire folder, and run `Lasda-Rust.exe`. Keep the models and DLLs alongside the executable. Local OCR works without an API key.

## Your first chapter

1. Choose **File → Add Folder**. Pages are sorted numerically, so `2.jpg` comes before `10.jpg`.
2. Under **Profile → Text Detector**, pick a detector and an OCR engine. Try MangaOCR for Japanese manga.
3. Under **Profile → Preprocessor**, set the reading order and furigana options. Save the profile to reuse it.
4. Select **OCR** and click **Start**. In Review, correct the text, move boxes up or down, and remove duplicates.
5. Click **Finish** to put the revised text in the main window. Enable **Save Output** before starting if you want a TXT or CSV save dialog at the end.

To check one page before running the whole chapter, choose **File → Detect Text Locally**.

## Text detection

| Profile setting | What it does |
| --- | --- |
| **CTD** | Finds text boxes and generates a mask. This is the default. |
| **Comic Text Segmenter** | Uses YOLOv8m to locate and segment text. |
| **Comic Text Segmenter + YOLO11n** | Adds balloon outlines and separates two or three adjacent text groups when the shape supports a split. |

In the combined preview, **red** outlines mark text and **blue** outlines mark balloon regions. The splitter needs distinct text groups. If the detector returns one box for two speakers, [split the dialogue in Review](docs/guide.md#fix-a-merged-balloon).

## OCR engines

| Engine | Runs on | Requirements |
| --- | --- | --- |
| MangaOCR | Your PC | Japanese recognition models |
| PaddleOCR | Your PC | Detection and recognition models plus a character dictionary |
| Hayai OCR v2.5 Nova | CPU | Hayai weights, configuration and tokenizer |
| OneOCR | Windows | Companion executable and a compatible OneOCR runtime |
| Gemini or Z.AI | Provider servers | API key and a vision model |

ReaderNet can change the order of boxes across a manga page. If a line inside one box is reversed, correct that box in Review. Reordering boxes cannot change the text inside them.

## Cleaning

Select **Cleaning** and choose the outputs you need. Lasda keeps the original files and creates only the selected subfolders inside the destination.

```text
cleaned/
├── clean/                Pages ready for lettering
├── isolated/             Extracted text as PNG
├── mask/                 Masks with transparency
└── cleaning-report.txt   Processing report
```

## Help

- [Resume an interrupted batch](docs/guide.md#resume-a-batch)
- [Set up models and GPU support](docs/build.md#runtime-files)
- [Report a problem](https://github.com/fede12a/lasda-rust/issues/new/choose)

Remote OCR sends images or crops to the selected provider. Optional Cloudflare reconstruction also sends crops. Read the [privacy notes](docs/guide.md#privacy) before sharing logs or checkpoints.

## Acknowledgments

Thanks to the [PanelCleaner team](https://github.com/VoxelCubes/PanelCleaner) for the original project and to the [authors of the models, libraries and tools](CREDITS.md) behind Lasda.

Lasda is licensed under [GPL-3.0](LICENSE). Third-party components retain their own licenses. See [NOTICE.txt](NOTICE.txt) and the [YOLO11n model notice](YOLO11n.txt) before redistributing model weights.
