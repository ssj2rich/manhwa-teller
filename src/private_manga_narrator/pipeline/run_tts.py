from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from private_manga_narrator.config import AppConfig
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.tts.tts_engine import synthesize_cached


def _tts_sig(*, engine: str, voice_id: str, sample_rate_hz: int, text: str) -> str:
    h = hashlib.sha256()
    h.update(str(engine).encode("utf-8"))
    h.update(b"\0")
    h.update(str(voice_id).encode("utf-8"))
    h.update(b"\0")
    h.update(str(int(sample_rate_hz)).encode("utf-8"))
    h.update(b"\0")
    h.update(str(text or "").encode("utf-8"))
    return h.hexdigest()


def _load_extra_json(extra_json: object) -> dict[str, Any]:
    if not extra_json:
        return {}
    if isinstance(extra_json, dict):
        return dict(extra_json)
    try:
        data = json.loads(str(extra_json))
    except Exception:
        data = {}
    return data if isinstance(data, dict) else {}


def tts_chapter(db: Database, cfg: AppConfig, *, chapter_id: str, force: bool) -> int:
    shots = db.query_all(
        "SELECT shot_id, image_path, narration, audio_path, extra_json FROM shots WHERE chapter_id=? ORDER BY shot_id ASC;",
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
        sig = _tts_sig(
            engine=str(cfg.tts.engine),
            voice_id=str(cfg.tts.voice_id),
            sample_rate_hz=int(cfg.tts.sample_rate_hz),
            text=narration,
        )
        extra = _load_extra_json(shot.get("extra_json"))
        prior_sig = str(extra.get("tts_sig") or "").strip()
        if out_wav.exists() and (prior_sig == sig) and not force:
            n += 1
            continue

        res = synthesize_cached(
            text=narration,
            voice_id=cfg.tts.voice_id,
            cfg=cfg.tts,
            cache_dir=cfg.storage.cache_dir,
            out_wav=out_wav,
        )
        extra["tts_sig"] = sig
        db.execute(
            "UPDATE shots SET audio_path=?, duration_ms=?, status=?, extra_json=? WHERE shot_id=?;",
            (str(res.wav_path), int(res.duration_ms), "tts_done", json.dumps(extra, ensure_ascii=False), shot_id),
        )
        n += 1

    get_console().print(f"[ok] tts: {n} panels -> {out_dir}")
    return n
