# manga_animate (Windows 11, Python 3.11)

Turns a single manga panel image into a short MP4 with subtle animation using Diffusers.

Backends:
- `svd_xt`: `stabilityai/stable-video-diffusion-img2vid-xt` (no text prompt)
- `cogvideox_i2v`: `CogVideoXImageToVideoPipeline` (prompt + negative prompt)
- `framepack_flf2v`: first+last-frame-to-video via `HunyuanVideoFramepackPipeline` (requires `--end-image`)

## Setup (PowerShell, Windows 11)

From this folder (`tools\manga_animate\`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install -U pip wheel setuptools
```

Install PyTorch CUDA 12.8 wheels (cu128) (no conda):

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
```

If that fails, try nightly cu128 wheels:

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/nightly/cu128 torch torchvision
```

Install the remaining deps:

```powershell
python -m pip install -r requirements.txt
```

FFmpeg (optional): the script uses `diffusers.utils.export_to_video` and `imageio[ffmpeg]` so it can work even if system FFmpeg isn’t on PATH, but having system FFmpeg helps diagnostics.

```powershell
winget install Gyan.FFmpeg
```

Hugging Face model downloads:
- Public models work without login.
- If any model is gated, set a token:
  - `setx HF_TOKEN "YOUR_TOKEN"`
  - or `setx HUGGINGFACE_HUB_TOKEN "YOUR_TOKEN"`

## Usage

Common:

```powershell
python manga_animate.py --input panel.png --output out.mp4 --backend svd_xt
```

SVD (subtle motion):

```powershell
python manga_animate.py --backend svd_xt --input panel.png --output out.mp4 --motion-bucket-id 60 --noise-aug-strength 0.02 --fps 8 --num-frames 25
```

CogVideoX with prompt:

```powershell
python manga_animate.py --backend cogvideox_i2v --input panel.png --output out.mp4 --prompt "..." --negative-prompt "..." --fps 16 --num-frames 49 --guidance-scale 5.0
```

Framepack (first+last frame):

```powershell
python manga_animate.py --backend framepack_flf2v --input panel_001.png --end-image panel_002.png --output out.mp4 --width 512 --height 512 --num-frames 49 --fps 12 --steps 30 --guidance-scale 6.0 --sampling-type inverted_anti_drifting
```

Self-test (downloads SVD-XT; still large):

```powershell
python manga_animate.py --self-test --output self_test.mp4
```

