from __future__ import annotations

import subprocess
from pathlib import Path

from private_manga_narrator.config import RenderConfig


def _ffconcat_path(p: Path) -> str:
    # Use absolute POSIX-style paths so ffmpeg concat resolves correctly regardless of cwd / concat file location.
    # (On Windows, ffmpeg accepts C:/... paths.)
    s = p.resolve().as_posix()
    return s.replace("'", "\\'")


def render_static_video_ffmpeg(
    *,
    image_paths: list[Path],
    durations_ms: list[int],
    audio_wav: Path,
    out_mp4: Path,
    render_cfg: RenderConfig,
    srt_path: Path | None = None,
    burn_subs: bool = False,
) -> None:
    if len(image_paths) != len(durations_ms):
        raise ValueError("image_paths and durations_ms must be same length.")
    if not image_paths:
        raise ValueError("No images provided.")
    if not audio_wav.exists():
        raise ValueError(f"Audio file not found: {audio_wav}")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_mp4.parent / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    concat_file = tmp_dir / f"{out_mp4.stem}_images.txt"
    tmp_video = tmp_dir / f"{out_mp4.stem}_video.mp4"

    lines: list[str] = []
    for img, dur in zip(image_paths, durations_ms, strict=False):
        dur_s = max(0.01, float(dur) / 1000.0)
        lines.append(f"file '{_ffconcat_path(img)}'")
        lines.append(f"duration {dur_s:.3f}")
    lines.append(f"file '{_ffconcat_path(image_paths[-1])}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    w, h = render_cfg.resolution
    vf = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
    if burn_subs and srt_path is not None and srt_path.exists():
        vf = vf + f",subtitles='{_ffconcat_path(srt_path)}'"

    cmd1 = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-r",
        str(render_cfg.fps),
        "-vf",
        vf,
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        str(tmp_video),
    ]
    _run(cmd1)

    cmd2 = [
        "ffmpeg",
        "-y",
        "-i",
        str(tmp_video),
        "-i",
        str(audio_wav),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(out_mp4),
    ]
    _run(cmd2)


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or f"Command failed: {' '.join(cmd)}")
