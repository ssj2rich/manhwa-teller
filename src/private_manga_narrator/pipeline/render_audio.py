from __future__ import annotations

from pathlib import Path
from typing import Iterable

from private_manga_narrator.config import AppConfig
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.render.audio_concat import concat_wav_files
from private_manga_narrator.render.subtitles import SubtitleLine, write_srt


def _latest_mtime(paths: Iterable[Path]) -> float:
    latest = 0.0
    for p in paths:
        try:
            latest = max(latest, float(p.stat().st_mtime))
        except Exception:
            continue
    return latest


def render_chapter_audio(db: Database, cfg: AppConfig, *, chapter_id: str, force: bool) -> Path:
    shots = db.query_all(
        "SELECT shot_id, image_path, narration, audio_path, duration_ms "
        "FROM shots WHERE chapter_id=? ORDER BY shot_id ASC;",
        (chapter_id,),
    )
    if not shots:
        raise ValueError(f"No shots found for chapter_id={chapter_id}.")

    panels_dir = Path(shots[0]["image_path"]).parent
    output_root = panels_dir.parent
    out_dir = output_root / "final"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_wav = out_dir / f"{chapter_id}.wav"
    out_srt = out_dir / f"{chapter_id}.srt"

    wavs: list[Path] = []
    subs: list[SubtitleLine] = []
    for shot in shots:
        raw_audio_path = shot.get("audio_path")
        if not raw_audio_path:
            continue
        audio_path = Path(str(raw_audio_path))
        if not audio_path.is_file():
            continue
        wavs.append(audio_path)
        subs.append(SubtitleLine(text=str(shot.get("narration") or ""), duration_ms=int(shot.get("duration_ms") or 0)))

    if not wavs:
        raise ValueError("No per-panel audio found. Run tts first.")

    if out_wav.exists() and out_srt.exists() and not force:
        src_mtime = _latest_mtime(wavs)
        out_mtime = min(float(out_wav.stat().st_mtime), float(out_srt.stat().st_mtime))
        if out_mtime >= src_mtime:
            get_console().print(f"[skip] render-audio: {out_wav.name}")
            return out_wav

    concat_wav_files(wavs, out_wav)
    write_srt(subs, out_srt, pause_ms=cfg.render.pause_ms)
    get_console().print(f"[ok] render-audio: {out_wav} + {out_srt}")
    return out_wav
