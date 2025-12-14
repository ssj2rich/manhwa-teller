# Instructions (human-friendly)

This project turns a chapter (images/PDF/CBZ) into:

- per-panel audio (`output/.../audio/*.wav`)
- chapter audio (`output/.../final/<chapter_id>.wav`)
- subtitles (`output/.../final/<chapter_id>.srt`)
- optional static video (`output/.../final/<chapter_id>.mp4`) — no pan/zoom

## 1) Requirements

- Windows + Python 3.11+ (you already have Python installed)
- FFmpeg on PATH (for MP4 rendering)
  - Verify: `ffmpeg -version`
- OCR: default uses Tesseract — needs the Tesseract binary on PATH (`tesseract --version`)
- One of these for analysis/script/tts (pick what you have):
  - **LM Studio** (recommended for local testing): start the local server (OpenAI-compatible)
  - OR **OpenAI** (cloud): set `OPENAI_API_KEY`
  - TTS (default):
    - **Edge TTS** (local-ish): fast, decent voices, no API key needed

## 2) Setup (once)

From `c:\projects\manhwaReader\private_manga_narrator`:

1. Create + install:
   - `.\.venv\Scripts\python -m venv .venv`
   - `.\.venv\Scripts\python -m ensurepip --upgrade`
   - `.\.venv\Scripts\python -m pip install -e ".[dev]"`
   - Default OCR extra: `.\.venv\Scripts\python -m pip install ".[tesseract]"` (installs `pytesseract`)

2. Quick self-check:
   - `.\.venv\Scripts\python -m pytest -q`
   - `.\.venv\Scripts\pmn --help`

## 3) Configure (`config.yaml`)

Edit `private_manga_narrator/config.yaml`:

- **TTS (default: Edge TTS)**
  - `tts.engine: "edge_tts"`
  - `tts.voice_id: "en-US-GuyNeural"` (any Edge voice name works)
  - Later you can switch to Piper/OpenAI/etc, but Edge is the easiest starter.

- **Vision + script LLM**
  - LM Studio (local):
    - In LM Studio: start the server in **OpenAI-compatible** mode
    - Set:
      - `vision_llm.provider: "openai"` and `text_llm.provider: "openai"`
      - `vision_llm.base_url: "http://localhost:1234/v1"`
      - `text_llm.base_url: "http://localhost:1234/v1"`
      - Use a *vision-capable* model for `vision_llm.model` (e.g. a VL/LLaVA/Qwen-VL style model). Your `text_llm.model` can be a normal text-only model.
    - No `OPENAI_API_KEY` is needed when using a local base URL.
    - If `analyze` is slow, reduce `vision_llm.max_tokens` (e.g. 800–1500).
  - OpenAI (cloud):
    - set both providers to `"openai"`
    - set env var: `setx OPENAI_API_KEY "YOUR_KEY_HERE"`

- **Static video**
  - Video is static by default (no motion). Nothing extra needed besides FFmpeg.
  - If you prefer the final MP4 to show full pages (instead of cropped panels), set `render.video_source: "pages"`.

- **Shots (panels vs pages)**
  - Default is `shots.unit: "panels"` (more granular, more LLM calls).
  - To narrate per full page instead: set `shots.unit: "pages"` and run with `--force` once to rebuild shots.
  - Optional script refinement: set `shots.second_pass: true` and tune `shots.second_pass_next_n` to rewrite each narration with both previous + next context for cohesion.
  - Optional personality mixing: set `shots.mix_mode: true` and pass a 4-number mix via `--mode` in order `[literal_reader, recap_storyteller, kid_friendly, funny]` (PowerShell: quote it, e.g. `--mode "[70,20,0,10]"`).

## 4) Run the pipeline (CLI)

You’ll run this from `private_manga_narrator\`:

### A) Ingest (register + normalize pages)

Folder of images:
- `.\.venv\Scripts\pmn ingest "MySeries" --volume 1 --chapter 1 C:\path\to\chapter_images`

PDF:
- `.\.venv\Scripts\pmn ingest "MySeries" --volume 1 --chapter 1 C:\path\to\chapter.pdf`
  - Needs optional dependency: `pip install ".[pdf]"`

CBZ/ZIP:
- `.\.venv\Scripts\pmn ingest "MySeries" --volume 1 --chapter 1 C:\path\to\chapter.cbz`

The command prints a `chapter_id=...` — copy it.

### B) Full run (does everything)

- `.\.venv\Scripts\pmn run-all <chapter_id>`

Optional script mode:
- `.\.venv\Scripts\pmn run-all <chapter_id> --mode literal_reader`
- `.\.venv\Scripts\pmn run-all <chapter_id> --mode recap_storyteller`
- `.\.venv\Scripts\pmn run-all <chapter_id> --mode kid_friendly`
- `.\.venv\Scripts\pmn run-all <chapter_id> --mode funny`

If you want subtitles burned into the MP4:
- `.\.venv\Scripts\pmn run-all <chapter_id> --burn-subs`

If you want to re-run and overwrite outputs:
- `.\.venv\Scripts\pmn run-all <chapter_id> --force`

### C) Run step-by-step (if you prefer)

- `.\.venv\Scripts\pmn segment-panels <chapter_id>`
- `.\.venv\Scripts\pmn detect-text <chapter_id>`
- `.\.venv\Scripts\pmn ocr <chapter_id>`
- `.\.venv\Scripts\pmn analyze <chapter_id>`
- `.\.venv\Scripts\pmn write-script <chapter_id> --mode recap_storyteller`
- `.\.venv\Scripts\pmn tts <chapter_id>`
- `.\.venv\Scripts\pmn render-audio <chapter_id>`
- `.\.venv\Scripts\pmn render-video <chapter_id>`

## 5) Where results go

Everything is under:

- `private_manga_narrator/output/<series>/vXX/chXXXX/`
  - `pages/` normalized pages
  - `panels/` cropped panels
  - `text_regions/` detected regions JSON
  - `ocr/` OCR JSON
  - `vision/` vision JSON
  - `script/` narration/script JSON
  - `audio/` per-panel wav files
  - `final/` final wav + srt + mp4

State is tracked in `private_manga_narrator/state.db`.

## 6) Edit narration (UI)

Start the local editor UI:

- `.\.venv\Scripts\python -m streamlit run src\private_manga_narrator\ui\app.py`

In the UI you can:
- edit narration in a table
- regenerate per-panel audio
- regenerate chapter WAV+SRT
- regenerate chapter MP4 (static)

To install the UI dependency:
- `.\.venv\Scripts\python -m pip install ".[ui]"`
