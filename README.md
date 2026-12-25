# Book Page Extractor & OCR

A single-file Python command-line tool that turns a video of turning book pages into clean, perspective-corrected page images, corrected right-to-left (RTL) OCR text, a combined `book.txt`, an editable `book.docx`, and a detailed `report.json`.

It was built for handheld videos of right-to-left books, including books with Latin technical terms such as `AT89C51`, `SFR`, `LCD`, or `IF/THEN/ELSE`. Everything runs locally and offline with OpenCV, NumPy, python-docx, and Tesseract OCR.

## Features

- **Automatic page capture** — samples the video, detects pauses where a page is held still, and picks the sharpest frame of each pause.
- **Perspective correction** — finds the page boundary in the frame and warps it into a flat rectangle.
- **Single pages and open spreads** — splits a two-page spread into separate page images using either visible page outlines, the book spine, or a width-based fallback.
- **Deskewing** — straightens slightly rotated pages before saving and OCR.
- **Duplicate filtering** — compares page signatures and moves repeated captures into `duplicates/` instead of the book.
- **Quality checks** — warns about blurry, dark, overexposed, blank, or poorly warped pages in `report.json`.
- **Automatic rotation for OCR** — uses Tesseract OSD, then tries 0°, 90°, 180°, and 270° when the result is missing or weak.
- **RTL + English OCR** — defaults to Tesseract `fas+eng`; RTL line ordering is applied automatically, while Latin word runs are kept in the correct left-to-right order.
- **Layout-aware output** — preserves source line breaks and paragraph spacing in `book.txt` and `book.docx`.
- **Detailed report** — records timings, sharpness, OCR confidence, duplicate similarity, warnings, errors, and possible missed pages.
- **Safe output handling** — refuses to write into a non-empty output folder, so previous results are never overwritten.

## How It Works

1. **Frame sampling** — frames are sampled at roughly 10 samples per second. Each sample is compared with the most recent stable anchor frame; the share of significantly changed pixels is the motion value.
2. **Stable segment detection** — samples below `--motion` keep a segment open. A segment closes after `--debounce` consecutive moving samples and is accepted only if it lasts at least `--stable` seconds.
3. **Sharpest-frame selection** — Laplacian variance is used to select the sharpest frame in each accepted segment.
4. **Page boundary detection** — the largest convex four-corner contour using Otsu thresholding and Canny edges is warped to a rectangle. If no boundary is found, the full frame is deskewed and marked `no_boundary`.
5. **Spread splitting** — for open two-page views, the tool first looks for individual page outlines, then for a vertical spine ridge plus brightness difference between the two halves, and finally falls back to a width split. With `--rtl`, the right-hand page is emitted first.
6. **Deskewing** — the ink mask's horizontal projection variance is maximized over coarse and fine angle search (up to 10°, or 25° for a frame without a detected boundary).
7. **Duplicate detection** — each page is converted to a normalized blurred binary signature. A page whose correlation with an earlier page exceeds `--dup` is saved under `duplicates/` and excluded from the book.
8. **OCR** — Tesseract reads the page in TSV mode with `--psm 3`. TSV word boxes are grouped back into lines and paragraphs, then rebuilt into text while respecting RTL/LTR direction.
9. **Book assembly** — page texts become `book.txt`; their reconstructed layouts become `book.docx`, where each source page is a separate Word section; and processing details are written to `report.json`.

## Requirements

- Python 3.9 or newer (tested with Python 3.14)
- [OpenCV](https://pypi.org/project/opencv-python/) (`opencv-python`)
- [NumPy](https://pypi.org/project/numpy/)
- [python-docx](https://pypi.org/project/python-docx/) for `book.docx`
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) 5.x with RTL (`fas`) and English (`eng`) language data (tested with Tesseract 5.4)
- Optional: `easyocr` is used only as a fallback when Tesseract is not installed

Tested dependency versions: OpenCV 5.1.0, NumPy 2.4.4, python-docx 1.2.0.

## Installation

```bash
git clone https://github.com/<your-username>/book-ocr-extractor.git
cd book-ocr-extractor

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Install Tesseract

**Windows:** install the UB Mannheim build from <https://github.com/UB-Mannheim/tesseract/wiki>. The script searches `PATH`, the `TESSERACT_CMD` environment variable, and the default install paths `C:\Program Files\Tesseract-OCR\tesseract.exe` and `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`. You can also pass `--tesseract-cmd`.

**Debian/Ubuntu:** `sudo apt install tesseract-ocr`

**macOS:** `brew install tesseract`

### Install OCR language data

The tool needs these Tesseract data files:

| File | Purpose |
| --- | --- |
| `fas.traineddata` | RTL (`fas`) OCR data |
| `eng.traineddata` | English/Latin OCR (used by the default `fas+eng`) |
| `osd.traineddata` | Orientation and script detection for automatic rotation |

Download `fas.traineddata` and `eng.traineddata` from the [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) repository (or `tessdata_fast` for lower memory use), and `osd.traineddata` from [tessdata](https://github.com/tesseract-ocr/tessdata). Put them in a `tessdata/` folder next to `extract_pages.py`:

```text
book-ocr-extractor/
├── extract_pages.py
└── tessdata/
    ├── fas.traineddata
    ├── eng.traineddata
    └── osd.traineddata
```

The script automatically uses a local `tessdata/` folder when `fas.traineddata` or `eng.traineddata` is present. You can also point to a data folder explicitly:

```bash
python extract_pages.py video.mp4 -o output/my_book --tessdata-dir "D:\tessdata"
```

The `TESSDATA_DIR` environment variable works as well. If no folder is given, Tesseract's default data directory is used.

## Quick Start

```bash
# RTL book with Latin technical terms, handheld video
python extract_pages.py book_video.mp4 -o output/my_book --rtl --ocr-lang fas+eng --motion 35
```

Other common cases:

```bash
# English-only book (LTR layout and OCR)
python extract_pages.py video.mp4 -o output/english_book --ocr-lang eng

# Default OCR language (fas+eng), automatic direction handling
python extract_pages.py video.mp4 -o output/my_book --rtl

# Extract page images only, without OCR
python extract_pages.py video.mp4 -o output/pages_only --no-ocr
```

The output folder must be new or empty. The script exits with an error if it already contains results, to protect previous output.

## Command-Line Options

| Option | Default | Description |
| --- | --- | --- |
| `video` | required | Path to the input video file. |
| `-o`, `--out` | `output` | Output folder. Must not already contain results. |
| `--motion` | `2.0` | Motion threshold: percentage of changed pixels at 480 px analysis width. Samples above this value count as moving. Raise it for handheld footage. |
| `--stable` | `0.6` | Minimum duration in seconds for a stable segment to become a page. |
| `--blur` | `60` | Sharpness threshold (Laplacian variance). Pages below it are kept but flagged `blurry`. |
| `--dup` | `0.90` | Duplicate similarity threshold (0–1). Pages more similar than this to an earlier page go to `duplicates/`. |
| `--debounce` | `2` | Number of consecutive moving samples required to end a stable segment (one sample is about 0.1 s). |
| `--rtl` | off | Right-to-left page order for open spreads: the right page is saved before the left page. |
| `--ocr`, `--no-ocr` | on | Enable or disable OCR. With `--no-ocr`, only images and `report.json` are produced. |
| `--ocr-lang` | `fas+eng` | Tesseract language string, for example `fas+eng`, `eng`, or `ara+eng`. RTL reconstruction applies when the language contains `fas`, `ara`, `fa`, or `ar`. |
| `--tessdata-dir` | auto | Folder containing Tesseract `.traineddata` files. |
| `--tesseract-cmd` | auto | Explicit path to `tesseract.exe` / `tesseract`. |
| `--font` | `B Nazanin` | Font name used in `book.docx`. |
| `--page-width` | `165` | Source page width in millimetres for `book.docx`; page height is scaled from the source aspect ratio. |

Examples of tuning thresholds:

```bash
# Handheld video where pauses are short
python extract_pages.py video.mp4 -o output/run1 --rtl --motion 35 --stable 0.45

# Lower duplicate threshold: treat more near-identical pages as duplicates
python extract_pages.py video.mp4 -o output/run2 --rtl --motion 35 --dup 0.85

# Use a custom Word font
python extract_pages.py video.mp4 -o output/run3 --rtl --motion 35 --font "Vazirmatn"
```

## Output

```text
output/
├── pages/
│   ├── 0001.jpg              # corrected page image
│   ├── 0001.txt              # OCR text for this page
│   ├── 0002.jpg
│   ├── 0002.txt
│   └── ...
├── duplicates/
│   ├── 0001_of_page_0001.jpg # optional duplicate image
│   └── 0001_of_page_0001.txt # optional duplicate OCR text
├── book.txt                  # all accepted pages concatenated in page order
├── book.docx                 # editable Word document (created when OCR layouts exist)
└── report.json               # full processing report
```

### `book.txt`

- UTF-8 text, one page after another in page order, separated by a single newline.
- No page-number or page-divider markers are added.
- Keeps source line breaks. A blank line is inserted where a new paragraph, heading, or list unit is detected:
  - the line starts with a structural keyword (`فصل`, `ضمیمه`, `بخش`, `مقدمه`, `پیوست`) among its first two tokens;
  - the vertical gap from the previous line is more than 1.45× the median line pitch;
  - the gap is more than 1.22× the median pitch and the previous line is a short line (less than 62% of the median line width).
- Bullet glyphs recognized by OCR are normalized to `◆`.

### `book.docx`

- Each accepted source page becomes its own Word section starting on a new page, using the page width from `--page-width` and the source aspect ratio.
- Margins, line spacing, paragraph spacing, first-line indents, alignment, and relative font sizes are estimated from the OCR layout.
- Source line breaks are kept inside each paragraph.
- RTL paragraphs use Word's right-to-left paragraph and run properties when OCR is RTL.
- The document font is controlled by `--font` (default `B Nazanin`); Word will substitute it if it is not installed on the viewing machine.

### `report.json`

Key fields:

| Field | Meaning |
| --- | --- |
| `video` | Input video path exactly as passed on the command line. |
| `pages` | Accepted pages in order. Each record includes `page`, `file`, `text_file`, `time_sec`, `stable` (start and end seconds), `sharpness`, `part` (`single`, `left`, or `right`), `flags`, and when available `ocr_confidence` and `best_match_similarity`. |
| `duplicates` | Duplicate captures. Each record includes `duplicate_of`, `similarity`, `file`, timing, sharpness, flags, and OCR fields if OCR was enabled. |
| `possible_missed` | Gaps between detected page events that are unusually long compared with the median gap; these may indicate pages that were skipped or not held still long enough. |
| `errors` | Exceptions raised while processing a page or segment, with the video timestamp. |
| `ocr` | `enabled`, `lang`, and the OCR `engine` that was used. |
| `needs_review` | Page numbers whose `flags` list is non-empty. |
| `needs_review_duplicates` | Duplicate files whose `flags` list is non-empty. |

Possible page flags: `no_boundary`, `warp_failed`, `blurry`, `dark`, `glare_or_overexposed`, `blank`, `ocr_failed`.

Flags are warnings; flagged pages are still saved and included in the book. Check `needs_review` and inspect those page images and texts.

## OCR Details

- **Engine priority:** Tesseract is used whenever it can be found. If Tesseract is unavailable, EasyOCR is tried as an optional fallback; this requires installing `easyocr` separately.
- **Preprocessing:** background illumination is removed by dividing the grayscale page by a Gaussian-blurred copy, then the page is upscaled to roughly 2400 px wide (between 1× and 3×) and sharpened with an unsharp mask.
- **Language:** the default is `fas+eng`, so RTL text and Latin terms are read in the same pass. Pass `--ocr-lang eng` for an English-only book, or install additional Tesseract language data and pass a language string such as `ara+eng`.
- **Word filtering:** TSV words with confidence below 15 are discarded, and words touching the left or right image edge with confidence below 70 are discarded as likely neighbour-page noise.
- **Line reconstruction:** words are grouped by Tesseract's block, paragraph, and line numbers. For RTL languages, words are ordered right to left; runs of ASCII words are reversed back so terms such as `AT89C51` and `IF/THEN/ELSE` read correctly.
- **Automatic rotation:** Tesseract OSD (`--psm 0`) proposes a rotation. If OCR produces no text, fewer than 8 characters, or confidence below 0.30, the tool tries all four 0°/90°/180°/270° rotations and keeps the result with the best text-length-plus-confidence score.
- **Confidence:** `ocr_confidence` is the mean Tesseract word confidence (0–1) for the words that passed filtering.
- **Paragraph text vs. Word layout:** `book.txt` applies the paragraph rules listed above; `book.docx` uses the geometric OCR layout and additionally detects alignment, headings, indents, and centered lines.

## Tips for Better Results

- **Film in good, even light.** Avoid shadows across the page and glossy glare.
- **Hold each page still for 2–3 seconds.** The tool selects the sharpest frame of each stationary segment.
- **Fill the frame with the book** and keep the camera roughly parallel to the page.
- **Use the highest resolution you can** (1080p minimum; 4K helps OCR on dense text).
- **Turn pages one at a time** and avoid motion blur during turns.
- **If the run finds zero pages**, increase `--motion` (for example `20`–`40`) so small handheld drift still counts as stable, and/or reduce `--stable` slightly (for example `0.4`–`0.5`).
- **If too many pages are marked as duplicates**, raise `--dup` (for example `0.95`); if the same page appears twice in the book, lower it slightly.
- **Always check `needs_review` first.** OCR accuracy is limited by the sharpness and geometry of the source video.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| `0 pages` in the output | The video may be too shaky for the default `--motion 2.0`. Try `--motion 35` (or `20`–`50`) and a slightly lower `--stable`. Check that pages are held still for at least `--stable` seconds. |
| Output folder error | The output folder already contains results. Choose a new folder; the tool never overwrites existing output. |
| OCR error about missing language data | Put `fas.traineddata`, `eng.traineddata`, and `osd.traineddata` in a `tessdata/` folder next to the script, or pass `--tessdata-dir`. |
| Tesseract not found | Install Tesseract, add it to `PATH`, set `TESSERACT_CMD`, or pass `--tesseract-cmd`. |
| No `book.docx` | `python-docx` is not installed, or OCR produced no layout. Install it with `pip install python-docx`. |
| RTL text looks reversed or joined incorrectly | Use `--ocr-lang fas+eng` or another language containing `fas`, `ara`, `fa`, or `ar`. The RTL logic is selected from the language string. |
| Many `blurry`, `dark`, or `glare_or_overexposed` flags | Improve lighting and focus, re-film more slowly, or review the flagged pages manually. |
| A page is split into left/right fragments | The spread was detected as two pages. Check the `part` field in `report.json`; re-film with clearer page edges or crop the video to a single page if needed. |

## Limitations

- OCR quality cannot exceed the quality of the source video. Motion blur, low resolution, strong perspective, curved pages, glare, and shadows will reduce accuracy.
- Text reconstruction is heuristic. Tables, formulas, footnotes, multi-column layouts, and heavily mixed RTL/Latin lines may need manual correction.
- Spread splitting assumes a standard single page or two-page open book. Unusual layouts may require manual review.
- The tool extracts text from page images; it does not verify historical or technical accuracy. Proofread the output before publishing or reusing it.
- Only use the tool on videos and books you have the right to process. This repository contains code only and does not include any book video, page images, or extracted book text.

## Project Structure

```text
book-ocr-extractor/
├── extract_pages.py   # complete CLI tool (extraction, OCR, DOCX, reporting)
├── requirements.txt   # Python dependencies
├── README.md
├── LICENSE
└── .gitignore
```

## License

MIT License. See [LICENSE](LICENSE).
