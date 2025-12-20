from __future__ import annotations

import argparse
import base64
import logging
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image


Backend = Literal["svd_xt", "cogvideox_i2v", "framepack_flf2v"]
DeviceChoice = Literal["cuda", "cpu", "auto"]
DTypeChoice = Literal["fp16", "bf16", "fp32", "auto"]


MANGA_SAFE_PROMPT = (
    "Black-and-white manga panel style, clean ink line art, screentone shading. "
    "Preserve the original composition and character designs exactly. "
    "Minimal motion: subtle internal character motion only (blink/breathing/hair/clothes), keep the camera static. "
    "Keep line thickness consistent. Do not add new objects or change any text. Keep background stable."
)

MANGA_SAFE_NEGATIVE = (
    "photorealistic, CGI, 3D render, painterly, colored, watercolor, oil paint, heavy texture, "
    "extra limbs, deformed hands, warped face, inconsistent line art, changing outfit, changing background, "
    "new objects, text artifacts, subtitles, logos, flicker, jitter, blur, low quality, "
    "camera motion, camera movement, pan, panning, tilt, zoom, dolly, rotation, crop"
)


@dataclass(frozen=True)
class PreprocessMeta:
    original_size: tuple[int, int]
    target_size: tuple[int, int]
    scaled_size: tuple[int, int]
    pad: tuple[int, int, int, int]  # left, top, right, bottom
    scale: float


def _format_missing_dependency_message(package: str) -> str:
    tool_dir = Path(__file__).resolve().parent
    tool_venv = tool_dir / ".venv"
    prefix = Path(sys.prefix).resolve()

    lines = [
        f"Missing dependency: {package!r}",
        f"Python: {sys.executable}",
        "",
        "This animator tool is meant to run inside its own virtualenv: tools\\manga_animate\\.venv",
    ]

    if tool_venv.exists() and prefix != tool_venv.resolve():
        lines += [
            f"Detected tool venv at: {tool_venv}",
            f"But current sys.prefix is: {prefix}",
        ]

    lines += [
        "",
        "Fix (recommended):",
        "  cd tools\\manga_animate",
        "  .\\.venv\\Scripts\\activate",
        "  python -m pip install -r requirements.txt",
        "",
        "Fix (alternative, installs into your current env):",
        "  python -m pip install -r tools\\manga_animate\\requirements.txt",
        "",
        "Note: you also need PyTorch installed (see instruction.md → Video animation → Setup).",
    ]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    if args.self_test:
        return run_self_test(args)

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Input not found: {input_path}")
    output_path = Path(args.output)

    torch = _import_torch()
    device = resolve_device(torch, args.device)
    torch_dtype = resolve_dtype(torch, device, args.backend, args.dtype)
    print_runtime_info(torch, device)

    width, height = resolve_size(args.backend, args.width, args.height)
    width, height = enforce_divisibility(args.backend, width, height)

    first_img, _ = preprocess_image(input_path, target_w=width, target_h=height, mode="letterbox")

    last_img: Image.Image | None = None
    if args.backend == "framepack_flf2v":
        if not args.end_image:
            raise SystemExit("--end-image is required for backend=framepack_flf2v")
        end_path = Path(args.end_image)
        if not end_path.exists():
            raise SystemExit(f"End image not found: {end_path}")
        last_img, _ = preprocess_image(end_path, target_w=width, target_h=height, mode="letterbox")

    generator = torch.Generator(device=device).manual_seed(int(args.seed))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    try:
        frames = generate_frames(
            torch=torch,
            backend=args.backend,
            device=device,
            torch_dtype=torch_dtype,
            first_image=first_img,
            last_image=last_img,
            args=args,
            generator=generator,
        )
    except RuntimeError as e:
        _handle_torch_cuda_kernel_image_error(e)
        raise

    frames = list(frames)
    if not frames:
        raise SystemExit("No frames generated.")

    frames[0] = first_img
    if args.backend == "framepack_flf2v" and last_img is not None:
        frames[-1] = last_img

    if args.save_frames_dir:
        save_frames(frames, Path(args.save_frames_dir))

    export_video(frames, output_path, fps=int(args.fps))

    if device == "cuda":
        peak = int(torch.cuda.max_memory_allocated())
        logging.info("Peak VRAM allocated: %.2f GiB", peak / (1024**3))

    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="manga_animate.py",
        description="Generate a subtle animated MP4 from a manga panel image (Diffusers backends).",
    )

    p.add_argument("--input", help="Path to input image (png/jpg/webp).", required=False)
    p.add_argument("--end-image", default=None, help="Path to end image (required for framepack_flf2v).")
    p.add_argument("--output", help="Output MP4 path.", required=True)
    p.add_argument("--backend", choices=("svd_xt", "cogvideox_i2v", "framepack_flf2v"), required=True)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    p.add_argument("--dtype", choices=("fp16", "bf16", "fp32", "auto"), default="auto")
    p.add_argument("--steps", type=int, default=0, help="num_inference_steps (0 = backend default).")
    p.add_argument("--fps", type=int, default=0, help="Export fps (0 = backend default).")
    p.add_argument("--num-frames", type=int, default=0, help="Number of frames (0 = backend default).")
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--height", type=int, default=0)
    p.add_argument("--save-frames-dir", default=None, help="If set, dump frames as PNGs to this folder.")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--self-test", action="store_true", help="Runs a small self-test clip (still downloads a model).")

    # SVD-XT
    p.add_argument("--motion-bucket-id", type=int, default=60)
    p.add_argument("--noise-aug-strength", type=float, default=0.02)
    p.add_argument("--decode-chunk-size", type=int, default=8)
    p.add_argument("--cpu-offload", dest="cpu_offload", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--sequential-cpu-offload",
        dest="sequential_cpu_offload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use enable_sequential_cpu_offload() when available (lowest VRAM, slowest).",
    )
    p.add_argument(
        "--attention-slicing",
        dest="attention_slicing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable attention slicing if supported (lower VRAM, slower).",
    )
    p.add_argument(
        "--vae-slicing",
        dest="vae_slicing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable VAE slicing if supported (lower VRAM, slower).",
    )
    p.add_argument("--forward-chunking", dest="forward_chunking", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--compile-unet", dest="compile_unet", action=argparse.BooleanOptionalAction, default=False)

    # CogVideoX I2V
    p.add_argument("--model-id", default="THUDM/CogVideoX-5b-I2V")
    p.add_argument("--prompt", default=None)
    p.add_argument("--negative-prompt", default=None)
    p.add_argument("--guidance-scale", type=float, default=0.0)
    p.add_argument("--use-dynamic-cfg", dest="use_dynamic_cfg", action=argparse.BooleanOptionalAction, default=True)

    # Framepack (first-last-frame-to-video)
    p.add_argument("--framepack-transformer-id", default="lllyasviel/FramePackI2V_HY")
    p.add_argument("--framepack-base-id", default="hunyuanvideo-community/HunyuanVideo")
    p.add_argument("--sampling-type", choices=("inverted_anti_drifting", "vanilla"), default="inverted_anti_drifting")
    p.add_argument("--true-cfg-scale", type=float, default=1.0)
    p.add_argument("--vae-tiling", dest="vae_tiling", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--group-offload", dest="group_offload", action=argparse.BooleanOptionalAction, default=False)

    args = p.parse_args(argv)
    if not args.self_test and not args.input:
        p.error("--input is required unless --self-test is set")
    return args


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def _import_torch():
    try:
        import torch  # type: ignore
    except Exception as e:  # pragma: no cover
        raise SystemExit(
            "PyTorch is required. Install CUDA 12.8 wheels (cu128) as described in README.\n"
            f"Import error: {e}"
        )
    return torch


def resolve_device(torch: Any, device: DeviceChoice) -> str:
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(cuda_install_guidance("CUDA requested but torch.cuda.is_available() is False."))
        return "cuda"
    # auto
    if torch.cuda.is_available():
        return "cuda"
    raise SystemExit(cuda_install_guidance("CUDA is not available (torch.cuda.is_available() is False)."))


def resolve_dtype(torch: Any, device: str, backend: Backend, dtype: DTypeChoice):
    if dtype == "fp32" or device == "cpu":
        return torch.float32
    if dtype == "fp16":
        return torch.float16
    if dtype == "bf16":
        return torch.bfloat16

    # auto
    if backend == "svd_xt":
        return torch.float16
    if backend in ("cogvideox_i2v", "framepack_flf2v"):
        if device == "cuda" and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            return torch.bfloat16
        return torch.float16
    return torch.float16


def print_runtime_info(torch: Any, device: str) -> None:
    py = sys.version.split()[0]
    logging.info("Python: %s (%s)", py, platform.platform())
    logging.info("torch: %s", getattr(torch, "__version__", "unknown"))
    logging.info("CUDA available: %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        logging.info("GPU: %s", torch.cuda.get_device_name(idx))
        try:
            cc = torch.cuda.get_device_capability(idx)
            logging.info("Compute capability: sm_%d%d", cc[0], cc[1])
        except Exception:
            pass


def cuda_install_guidance(reason: str) -> str:
    return (
        reason
        + "\n\nThis tool is designed to run on NVIDIA CUDA when available.\n"
        "Install PyTorch CUDA 12.8 wheels (cu128):\n"
        "  python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision\n"
        "If that fails, try nightly cu128:\n"
        "  python -m pip install --index-url https://download.pytorch.org/whl/nightly/cu128 torch torchvision\n"
    )


def _handle_torch_cuda_kernel_image_error(e: RuntimeError) -> None:
    msg = str(e).lower()
    if "no kernel image is available" in msg or "sm_120" in msg:
        raise RuntimeError(
            "Your GPU likely requires a PyTorch build with CUDA 12.8 (cu128) and sm_120 support.\n"
            "Reinstall torch from https://download.pytorch.org/whl/cu128 (or nightly cu128).\n\n"
            f"Original error:\n{e}"
        ) from e


def hf_token() -> str | None:
    return os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HF_TOKEN")


def resolve_size(backend: Backend, width: int, height: int) -> tuple[int, int]:
    if width > 0 and height > 0:
        return int(width), int(height)
    if backend == "svd_xt":
        return (1024, 576)
    if backend == "cogvideox_i2v":
        return (720, 480)
    return (512, 512)


def enforce_divisibility(backend: Backend, width: int, height: int) -> tuple[int, int]:
    div = 64 if backend == "svd_xt" else 16
    w2 = (width // div) * div
    h2 = (height // div) * div
    if w2 != width or h2 != height:
        logging.warning("Adjusted size to be divisible by %d: %dx%d -> %dx%d", div, width, height, w2, h2)
    return max(div, w2), max(div, h2)


def preprocess_image(path: Path, *, target_w: int, target_h: int, mode: Literal["letterbox", "center_crop"]) -> tuple[Image.Image, PreprocessMeta]:
    img = Image.open(path)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgba = Image.alpha_composite(bg, rgba)
        img = rgba.convert("RGB")
    else:
        img = img.convert("RGB")

    ow, oh = img.size
    tw, th = int(target_w), int(target_h)
    if mode == "center_crop":
        scale = max(tw / ow, th / oh)
        nw, nh = int(round(ow * scale)), int(round(oh * scale))
        resized = img.resize((nw, nh), resample=Image.Resampling.LANCZOS)
        left = max(0, (nw - tw) // 2)
        top = max(0, (nh - th) // 2)
        out = resized.crop((left, top, left + tw, top + th))
        meta = PreprocessMeta((ow, oh), (tw, th), (nw, nh), (0, 0, 0, 0), scale)
        return out, meta

    # letterbox (default)
    scale = min(tw / ow, th / oh)
    nw, nh = int(round(ow * scale)), int(round(oh * scale))
    resized = img.resize((nw, nh), resample=Image.Resampling.LANCZOS)
    out = Image.new("RGB", (tw, th), (255, 255, 255))
    left = (tw - nw) // 2
    top = (th - nh) // 2
    out.paste(resized, (left, top))
    pad = (left, top, tw - nw - left, th - nh - top)
    meta = PreprocessMeta((ow, oh), (tw, th), (nw, nh), pad, scale)
    return out, meta


def generate_frames(
    *,
    torch: Any,
    backend: Backend,
    device: str,
    torch_dtype: Any,
    first_image: Image.Image,
    last_image: Image.Image | None,
    args: argparse.Namespace,
    generator: Any,
) -> list[Image.Image]:
    if backend == "svd_xt":
        return run_svd_xt(torch, device, torch_dtype, first_image, args, generator)
    if backend == "cogvideox_i2v":
        return run_cogvideox_i2v(torch, device, torch_dtype, first_image, args, generator)
    if backend == "framepack_flf2v":
        if last_image is None:
            raise SystemExit("--end-image is required for backend=framepack_flf2v")
        return run_framepack_flf2v(torch, device, torch_dtype, first_image, last_image, args, generator)
    raise ValueError(f"Unknown backend: {backend}")


def run_svd_xt(
    torch: Any,
    device: str,
    torch_dtype: Any,
    image: Image.Image,
    args: argparse.Namespace,
    generator: Any,
) -> list[Image.Image]:
    try:
        from diffusers import StableVideoDiffusionPipeline  # type: ignore
    except ModuleNotFoundError as e:
        raise SystemExit(_format_missing_dependency_message(e.name or "diffusers"))

    token = hf_token()
    try:
        pipe = StableVideoDiffusionPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt",
            dtype=torch_dtype,
            variant="fp16",
            token=token,
        )
    except TypeError:
        pipe = StableVideoDiffusionPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt",
            torch_dtype=torch_dtype,
            variant="fp16",
            token=token,
        )

    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

    if args.forward_chunking:
        try:
            pipe.unet.enable_forward_chunking()
        except Exception:
            logging.warning("unet.enable_forward_chunking() not available on this diffusers version.")

    if args.compile_unet:
        if hasattr(torch, "compile"):
            try:
                pipe.unet = torch.compile(pipe.unet)  # type: ignore[assignment]
            except Exception as e:
                logging.warning("torch.compile(unet) failed: %s", e)
        else:
            logging.warning("torch.compile is not available in this torch build.")

    steps = int(args.steps) if int(args.steps) > 0 else 30
    fps = int(args.fps) if int(args.fps) > 0 else 8
    num_frames = int(args.num_frames) if int(args.num_frames) > 0 else 25
    decode_chunk_size = int(args.decode_chunk_size)

    out = pipe(
        image=image,
        num_frames=num_frames,
        num_inference_steps=steps,
        decode_chunk_size=decode_chunk_size,
        generator=generator,
        motion_bucket_id=int(args.motion_bucket_id),
        noise_aug_strength=float(args.noise_aug_strength),
    )
    frames = out.frames[0]
    # lock the first frame exactly
    frames[0] = image
    return frames


def run_cogvideox_i2v(
    torch: Any,
    device: str,
    torch_dtype: Any,
    image: Image.Image,
    args: argparse.Namespace,
    generator: Any,
) -> list[Image.Image]:
    try:
        from diffusers import CogVideoXImageToVideoPipeline  # type: ignore
    except ModuleNotFoundError as e:
        raise SystemExit(_format_missing_dependency_message(e.name or "diffusers"))

    token = hf_token()
    try:
        pipe = CogVideoXImageToVideoPipeline.from_pretrained(
            str(args.model_id),
            dtype=torch_dtype,
            token=token,
        )
    except TypeError:
        pipe = CogVideoXImageToVideoPipeline.from_pretrained(
            str(args.model_id),
            torch_dtype=torch_dtype,
            token=token,
        )

    if bool(args.attention_slicing):
        try:
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()
        except Exception as e:
            logging.warning("enable_attention_slicing failed: %s", e)

    if bool(args.vae_slicing):
        try:
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
        except Exception as e:
            logging.warning("VAE slicing failed: %s", e)

    if bool(getattr(args, "vae_tiling", False)):
        try:
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
            elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
        except Exception as e:
            logging.warning("VAE tiling failed: %s", e)

    if bool(args.sequential_cpu_offload):
        try:
            pipe.enable_sequential_cpu_offload()
        except Exception as e:
            logging.warning("enable_sequential_cpu_offload failed: %s", e)
            pipe.enable_model_cpu_offload()
    elif args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

    steps = int(args.steps) if int(args.steps) > 0 else 30
    fps = int(args.fps) if int(args.fps) > 0 else 16
    num_frames = int(args.num_frames) if int(args.num_frames) > 0 else 49

    prompt = str(args.prompt) if args.prompt else MANGA_SAFE_PROMPT
    negative = str(args.negative_prompt) if args.negative_prompt else MANGA_SAFE_NEGATIVE

    out = pipe(
        image=image,
        prompt=prompt,
        negative_prompt=negative,
        guidance_scale=float(args.guidance_scale) if float(args.guidance_scale) > 0 else 5.0,
        num_inference_steps=steps,
        num_frames=num_frames,
        width=image.size[0],
        height=image.size[1],
        generator=generator,
        use_dynamic_cfg=bool(args.use_dynamic_cfg),
    )
    frames = out.frames[0]
    frames[0] = image
    return frames


def run_framepack_flf2v(
    torch: Any,
    device: str,
    torch_dtype: Any,
    first_image: Image.Image,
    last_image: Image.Image,
    args: argparse.Namespace,
    generator: Any,
) -> list[Image.Image]:
    try:
        from diffusers import (  # type: ignore
            HunyuanVideoFramepackPipeline,
            HunyuanVideoFramepackTransformer3DModel,
        )
        from transformers import SiglipImageProcessor, SiglipVisionModel  # type: ignore
    except Exception as e:  # pragma: no cover
        if isinstance(e, ModuleNotFoundError):
            raise SystemExit(_format_missing_dependency_message(e.name or "unknown"))
        raise SystemExit(
            "Framepack backend requires diffusers>=0.36.0 and recent transformers.\n"
            f"Import error: {e}"
        )

    token = hf_token()
    transformer = HunyuanVideoFramepackTransformer3DModel.from_pretrained(
        str(args.framepack_transformer_id),
        torch_dtype=torch_dtype,
        token=token,
    )
    feature_extractor = SiglipImageProcessor.from_pretrained(
        "lllyasviel/flux_redux_bfl",
        subfolder="feature_extractor",
        token=token,
    )
    image_encoder = SiglipVisionModel.from_pretrained(
        "lllyasviel/flux_redux_bfl",
        subfolder="image_encoder",
        torch_dtype=torch_dtype,
        token=token,
    )
    pipe = HunyuanVideoFramepackPipeline.from_pretrained(
        str(args.framepack_base_id),
        transformer=transformer,
        feature_extractor=feature_extractor,
        image_encoder=image_encoder,
        torch_dtype=torch_dtype,
        token=token,
    )

    if bool(args.vae_tiling):
        try:
            pipe.vae.enable_tiling()
        except Exception:
            logging.warning("VAE tiling not available on this diffusers version.")

    if bool(args.group_offload):
        try:
            from diffusers.hooks import apply_group_offloading  # type: ignore

            apply_group_offloading(pipe.text_encoder)
            if hasattr(pipe, "text_encoder_2") and pipe.text_encoder_2 is not None:
                apply_group_offloading(pipe.text_encoder_2)
            apply_group_offloading(pipe.transformer)
            pipe.image_encoder.to(device)
            pipe.vae.to(device)
        except Exception as e:
            raise SystemExit(f"Group offload requested but unavailable: {e}")
    else:
        if args.cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)

    steps = int(args.steps) if int(args.steps) > 0 else 30
    fps = int(args.fps) if int(args.fps) > 0 else 12
    num_frames = int(args.num_frames) if int(args.num_frames) > 0 else 49

    prompt = str(args.prompt) if args.prompt else MANGA_SAFE_PROMPT
    negative = str(args.negative_prompt) if args.negative_prompt else MANGA_SAFE_NEGATIVE

    true_cfg_scale = float(args.true_cfg_scale)
    if true_cfg_scale <= 1.0:
        true_cfg_scale = 1.0
    if true_cfg_scale > 1.0 and not args.negative_prompt:
        logging.warning("true_cfg_scale > 1.0 requested but negative prompt is empty; forcing true_cfg_scale=1.0.")
        true_cfg_scale = 1.0

    out = pipe(
        image=first_image,
        last_image=last_image,
        prompt=prompt,
        negative_prompt=negative,
        height=first_image.size[1],
        width=first_image.size[0],
        num_frames=num_frames,
        num_inference_steps=steps,
        guidance_scale=float(args.guidance_scale) if float(args.guidance_scale) > 0 else 6.0,
        true_cfg_scale=true_cfg_scale,
        generator=generator,
        sampling_type=str(args.sampling_type),
    )
    frames = out.frames[0]
    frames[0] = first_image
    frames[-1] = last_image
    return frames


def export_video(frames: list[Image.Image], output_path: Path, *, fps: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from diffusers.utils import export_to_video  # type: ignore

        export_to_video(frames, str(output_path), fps=int(fps))
        return
    except Exception as e:
        logging.warning("diffusers export_to_video failed; falling back to imageio. Error: %s", e)

    import imageio.v2 as imageio  # type: ignore

    with imageio.get_writer(str(output_path), fps=int(fps), codec="libx264") as writer:
        for fr in frames:
            writer.append_data(np.asarray(fr))


def save_frames(frames: list[Image.Image], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, fr in enumerate(frames):
        fr.save(out_dir / f"frame_{i:04d}.png", format="PNG", optimize=True)


_SELF_TEST_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAPAAAADwCAIAAACxR3l9AAABvklEQVR4nO3SQQ3CMBQF0TnR"
    "o8aQbKk2o7nXgF2mWwQh8NwZp9t7zv6mA0Zr+0mQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAB4jz4b8xj3k0p+Gm7l9p9v+1c7qv7o2J8zSgGZ0n5b2t+9wz4jS"
    "9r8n3b7m0V1l3b8b+Y2m9jz8p4k6m0k2bq3cXxw2mX0m7m7k8b7b8p9v+uHf9m2u0y6b7r+"
    "2vO8d1b3m7n7Xr7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7"
    "b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v"
    "7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v"
    "7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v"
    "7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8r7v7b8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAPgH4n0J0rYQm/cAAAAASUVORK5CYII="
)

# A guaranteed-valid tiny PNG for self-test (opaque white, 1x1).
_SELF_TEST_PNG_B64_TINY = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMBApX6jQAAAABJRU5ErkJggg=="


def run_self_test(args: argparse.Namespace) -> int:
    torch = _import_torch()
    device = resolve_device(torch, args.device)
    torch_dtype = resolve_dtype(torch, device, "svd_xt", args.dtype)
    print_runtime_info(torch, device)

    import tempfile

    tmp_dir = Path(tempfile.mkdtemp(prefix="manga_animate_selftest_"))
    in_path = tmp_dir / "self_test.png"
    in_path.write_bytes(base64.b64decode(_SELF_TEST_PNG_B64_TINY))

    width, height = enforce_divisibility("svd_xt", 1024, 576)
    img, _ = preprocess_image(in_path, target_w=width, target_h=height, mode="letterbox")

    generator = torch.Generator(device=device).manual_seed(int(args.seed))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    args.steps = int(args.steps) if int(args.steps) > 0 else 8
    args.num_frames = int(args.num_frames) if int(args.num_frames) > 0 else 16
    args.fps = int(args.fps) if int(args.fps) > 0 else 8
    args.motion_bucket_id = int(args.motion_bucket_id) if int(args.motion_bucket_id) > 0 else 40
    args.noise_aug_strength = float(args.noise_aug_strength) if float(args.noise_aug_strength) > 0 else 0.01

    frames = run_svd_xt(torch, device, torch_dtype, img, args, generator)
    export_video(frames, Path(args.output), fps=int(args.fps))

    if device == "cuda":
        peak = int(torch.cuda.max_memory_allocated())
        logging.info("Peak VRAM allocated: %.2f GiB", peak / (1024**3))

    logging.info("Self-test complete: %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
