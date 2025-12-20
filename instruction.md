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
    - do not put API keys in `config.yaml`; this project reads `OPENAI_API_KEY` from the environment

- **Static video**
  - Video is static by default (no motion). Nothing extra needed besides FFmpeg.
  - If you prefer the final MP4 to show full pages (instead of cropped panels), set `render.video_source: "pages"`.

- **Shots (panels vs pages)**
  - Default is `shots.unit: "panels"` (more granular, more LLM calls).
  - To narrate per full page instead: set `shots.unit: "pages"` and run with `--force` once to rebuild shots.
  - Optional script refinement: set `shots.second_pass: true` and tune `shots.second_pass_next_n` to rewrite each narration with both previous + next context for cohesion.
  - Optional story refinement: set `shots.refine_story: true` to rewrite batches of script JSONs into a more engaging, cohesive story while keeping 1:1 page/panel ↔ narration mapping. Tune batch size with `shots.refine_story_batch_size`.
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
  - Optional character seeding (Anime-Planet): `--url https://www.anime-planet.com/manga/<slug>/characters`
  - Optional: limit seeded characters: `--character-limit 10`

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
  - Optional: seed characters first: `.\.venv\Scripts\pmn seed-characters <chapter_id> --url https://www.anime-planet.com/manga/<slug>/characters`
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

## 7) Video animation (optional, AI)

This repo also includes a separate Windows-only tool that turns one (or two) manga images into a subtly animated MP4:

- Tool folder: `tools\manga_animate\`
- Animator script: `tools\manga_animate\manga_animate.py` (repo-root shim: `manga_animate.py`)

### Setup (once)

From the repo root:

- `cd tools\manga_animate`
- `py -3.11 -m venv .venv`
- `.\.venv\Scripts\activate`
- `python -m pip install -U pip wheel setuptools`
- Install PyTorch CUDA 12.8 (cu128):
  - `python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision`
  - If that fails: `python -m pip install --index-url https://download.pytorch.org/whl/nightly/cu128 torch torchvision`
- Install remaining deps:
  - `python -m pip install -r requirements.txt`

### Examples (using your chapter pages)

Notes:
- Run from repo root using the commands below, or `cd tools\manga_animate` and drop the `.\tools\manga_animate\` prefix.
- Make sure the animator venv is active: `tools\manga_animate\.venv` (not the main project `.venv`).
- If you see `ModuleNotFoundError: No module named 'diffusers'`, you’re in the wrong env; activate `tools\manga_animate\.venv` or install `tools\manga_animate\requirements.txt` into the current env.

Input pages folder:
`C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages`

#### A) SVD-XT (single image → subtle motion, no prompt)

Reality check: SVD-XT doesn’t take a text prompt, and in practice it often “animates” by moving the camera (pan/zoom) rather than animating character details. If you want internal motion (blink/breathing/hair/clothes), CogVideoX is usually the better choice.

- `python .\tools\manga_animate\manga_animate.py --backend svd_xt --input "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0098.png" --output "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\final\page_0098_svd_xt.mp4" --motion-bucket-id 60 --noise-aug-strength 0.02 --fps 8 --num-frames 25`
- `python .\tools\manga_animate\manga_animate.py --backend svd_xt --input "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0109.png" --output "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\final\page_0109_svd_xt.mp4" --motion-bucket-id 60 --noise-aug-strength 0.02 --fps 8 --num-frames 25`
- `python .\tools\manga_animate\manga_animate.py --backend svd_xt --input "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0175.png" --output "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\final\page_0175_svd_xt.mp4" --motion-bucket-id 60 --noise-aug-strength 0.02 --fps 8 --num-frames 25`

#### B) CogVideoX I2V (single image → subtle motion, prompt optional)

If you don’t pass `--prompt`, the tool uses a conservative default prompt. For visible internal animation, it usually helps to give an explicit instruction (blink/breathing/hair/clothes) and to explicitly forbid camera movement.

Example prompt (PowerShell quoting): `--prompt "Subtle internal animation only: the character blinks and breathes gently; hair and clothing lightly flutter. Keep the camera locked and the composition identical. Preserve all text exactly. Black-and-white manga line art."`

Example negative: `--negative-prompt "camera motion, pan, zoom, tilt, rotation, crop, flicker, jitter, text changes, new objects"`

Tip: `--cpu-offload` is enabled by default to keep VRAM usage down (slower). The examples below use `--no-cpu-offload` for speed; if you hit VRAM limits, remove it (or try `--sequential-cpu-offload`, `--attention-slicing`, `--vae-slicing`).

- `python .\tools\manga_animate\manga_animate.py --backend cogvideox_i2v --input "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0098.png" --output "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\final\page_0098_cogvideox.mp4" --fps 10 --num-frames 49 --guidance-scale 5.0 --no-cpu-offload --prompt "Subtle internal animation only: the character blinks and breathes gently; hair and clothing lightly flutter. Keep the camera locked and the composition identical. Preserve all text exactly. Black-and-white manga line art." --negative-prompt "camera motion, pan, zoom, tilt, rotation, crop, flicker, jitter, text changes, new objects"`
- `python .\tools\manga_animate\manga_animate.py --backend cogvideox_i2v --input "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0109.png" --output "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\final\page_0109_cogvideox.mp4" --fps 10 --num-frames 49 --guidance-scale 5.0 --no-cpu-offload --prompt "Subtle internal animation only: the character blinks and breathes gently; hair and clothing lightly flutter. Keep the camera locked and the composition identical. Preserve all text exactly. Black-and-white manga line art." --negative-prompt "camera motion, pan, zoom, tilt, rotation, crop, flicker, jitter, text changes, new objects"`
- `python .\tools\manga_animate\manga_animate.py --backend cogvideox_i2v --input "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0175.png" --output "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\final\page_0175_cogvideox.mp4" --fps 10 --num-frames 49 --guidance-scale 5.0 --no-cpu-offload --prompt "Subtle internal animation only: the character blinks and breathes gently; hair and clothing lightly flutter. Keep the camera locked and the composition identical. Preserve all text exactly. Black-and-white manga line art." --negative-prompt "camera motion, pan, zoom, tilt, rotation, crop, flicker, jitter, text changes, new objects"`

#### C) Framepack FLF2V (two images: first+last → smooth transition)

For Framepack, the end image should be the *next* page:

Reality check: this backend is for *transitioning between two different images*. If your “end image” is the next page, the video is supposed to move toward that next page; it won’t behave like “animate inside a single panel”.

- `python .\tools\manga_animate\manga_animate.py --backend framepack_flf2v --input "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0098.png" --end-image "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0099.png" --output "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\final\page_0098_to_0099_framepack.mp4" --width 512 --height 512 --num-frames 49 --fps 12 --steps 30 --guidance-scale 6.0 --sampling-type inverted_anti_drifting`
- `python .\tools\manga_animate\manga_animate.py --backend framepack_flf2v --input "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0109.png" --end-image "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0110.png" --output "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\final\page_0109_to_0110_framepack.mp4" --width 512 --height 512 --num-frames 49 --fps 12 --steps 30 --guidance-scale 6.0 --sampling-type inverted_anti_drifting`
- `python .\tools\manga_animate\manga_animate.py --backend framepack_flf2v --input "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0175.png" --end-image "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\pages\page_0176.png" --output "C:\projects\private_manga_narrator\output\Cleric_of_Decay\v01\ch0001\final\page_0175_to_0176_framepack.mp4" --width 512 --height 512 --num-frames 49 --fps 12 --steps 30 --guidance-scale 6.0 --sampling-type inverted_anti_drifting`
