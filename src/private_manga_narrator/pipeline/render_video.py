from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from private_manga_narrator.config import AppConfig
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.render.video_ffmpeg import render_static_video_ffmpeg


def _latest_mtime(paths: Iterable[Path]) -> float:
    latest = 0.0
    for p in paths:
        try:
            latest = max(latest, float(p.stat().st_mtime))
        except Exception:
            continue
    return latest


def render_chapter_video(
    db: Database, cfg: AppConfig, *, chapter_id: str, force: bool, burn_subs: bool
) -> Path:
    shots = db.query_all(
        "SELECT shot_id, image_path, duration_ms, audio_path, extra_json FROM shots WHERE chapter_id=? ORDER BY shot_id ASC;",
        (chapter_id,),
    )
    if not shots:
        raise ValueError(f"No shots found for chapter_id={chapter_id}.")

    panels_dir = Path(shots[0]["image_path"]).parent
    output_root = panels_dir.parent
    final_dir = output_root / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    audio_wav = final_dir / f"{chapter_id}.wav"
    srt_path = final_dir / f"{chapter_id}.srt"
    out_mp4 = final_dir / f"{chapter_id}.mp4"
    if not audio_wav.exists():
        raise ValueError(f"Missing chapter wav: {audio_wav}. Run render-audio first.")

    if out_mp4.exists() and not force:
        deps = [audio_wav]
        if srt_path.exists():
            deps.append(srt_path)
        if float(out_mp4.stat().st_mtime) >= _latest_mtime(deps):
            get_console().print(f"[skip] render-video: {out_mp4.name}")
            return out_mp4

    def _page_index(extra_json: object) -> int | None:
        try:
            data = json.loads(str(extra_json or "") or "{}")
        except Exception:
            data = {}
        if isinstance(data, dict) and "page_index" in data:
            try:
                return int(data["page_index"])
            except Exception:
                return None
        return None

    images: list[Path] = []
    durations: list[int] = []

    if cfg.render.video_source == "pages":
        pages = db.query_all(
            "SELECT page_index, image_path FROM pages WHERE chapter_id=? ORDER BY page_index ASC;",
            (chapter_id,),
        )
        page_paths: dict[int, Path] = {int(p["page_index"]): Path(str(p["image_path"])) for p in pages}
        page_durations: dict[int, int] = {}
        fallback_img: dict[int, Path] = {}

        for s in shots:
            dur = int(s.get("duration_ms") or 0)
            if dur <= 0:
                continue
            pi = _page_index(s.get("extra_json"))
            if pi is None:
                continue
            page_durations[pi] = page_durations.get(pi, 0) + dur
            fallback_img.setdefault(pi, Path(str(s["image_path"])))

        for pi in sorted(page_durations.keys()):
            img = page_paths.get(pi) or fallback_img.get(pi)
            if not img or not img.exists():
                continue
            images.append(img)
            durations.append(int(page_durations[pi]))

    if not images:
        for s in shots:
            img = Path(str(s["image_path"]))
            dur = int(s.get("duration_ms") or 0)
            if not img.exists() or dur <= 0:
                continue
            images.append(img)
            durations.append(dur)

    if not images:
        raise ValueError("No valid (image, duration) pairs found. Run tts first.")

    render_static_video_ffmpeg(
        image_paths=images,
        durations_ms=durations,
        audio_wav=audio_wav,
        out_mp4=out_mp4,
        render_cfg=cfg.render,
        srt_path=srt_path if srt_path.exists() else None,
        burn_subs=burn_subs,
    )
    get_console().print(f"[ok] render-video: {out_mp4}")
    return out_mp4
