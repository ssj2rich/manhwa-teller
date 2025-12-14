from __future__ import annotations

from pathlib import Path

from private_manga_narrator.config import AppConfig
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.tts.tts_engine import synthesize_cached


def tts_chapter(db: Database, cfg: AppConfig, *, chapter_id: str, force: bool) -> int:
    shots = db.query_all(
        "SELECT shot_id, image_path, narration, audio_path FROM shots WHERE chapter_id=? ORDER BY shot_id ASC;",
        (chapter_id,),
    )
    if not shots:
        raise ValueError(f"No shots found for chapter_id={chapter_id}. Run segment-panels first.")

    panels_dir = Path(shots[0]["image_path"]).parent
    output_root = panels_dir.parent
    out_dir = output_root / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)

    n = 0
    for shot in shots:
        shot_id = str(shot["shot_id"])
        narration = str(shot.get("narration") or "").strip()
        if not narration:
            continue

        out_wav = out_dir / f"{shot_id}.wav"
        if out_wav.exists() and not force:
            n += 1
            continue

        res = synthesize_cached(
            text=narration,
            voice_id=cfg.tts.voice_id,
            cfg=cfg.tts,
            cache_dir=cfg.storage.cache_dir,
            out_wav=out_wav,
        )
        db.execute(
            "UPDATE shots SET audio_path=?, duration_ms=?, status=? WHERE shot_id=?;",
            (str(res.wav_path), int(res.duration_ms), "tts_done", shot_id),
        )
        n += 1

    get_console().print(f"[ok] tts: {n} panels -> {out_dir}")
    return n
