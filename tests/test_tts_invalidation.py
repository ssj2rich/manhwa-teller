from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from private_manga_narrator.config import AppConfig
from private_manga_narrator.db import Database
from private_manga_narrator.pipeline.run_tts import tts_chapter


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


def test_tts_skips_when_sig_matches(tmp_path: Path, monkeypatch: Any) -> None:
    db = Database(tmp_path / "state.db")
    db.init()
    chapter_id = "c1"
    db.execute(
        "INSERT INTO chapters(chapter_id, series, volume, chapter, input_path, created_at) VALUES(?,?,?,?,?,?);",
        (chapter_id, "S", 1, 1, "in", "now"),
    )

    out_root = tmp_path / "out"
    panels_dir = out_root / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    (panels_dir / "x.png").write_text("x", encoding="utf-8")

    cfg = AppConfig()
    cfg.storage.cache_dir = tmp_path / ".cache"
    cfg.tts.engine = "edge_tts"
    cfg.tts.voice_id = "v"
    cfg.tts.sample_rate_hz = 48_000

    shot_id = "s1"
    narration = "hello"
    sig = _tts_sig(engine=cfg.tts.engine, voice_id=cfg.tts.voice_id, sample_rate_hz=cfg.tts.sample_rate_hz, text=narration)
    audio_dir = out_root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / f"{shot_id}.wav").write_bytes(b"fake")

    db.execute(
        "INSERT INTO shots(shot_id, chapter_id, image_path, narration, status, extra_json) VALUES(?,?,?,?,?,?);",
        (shot_id, chapter_id, str(panels_dir / "x.png"), narration, "tts_done", json.dumps({"tts_sig": sig})),
    )

    calls = {"n": 0}

    def _stub_synthesize_cached(**kwargs: Any) -> Any:
        calls["n"] += 1
        out_wav: Path = kwargs["out_wav"]
        out_wav.write_bytes(b"new")

        class _Res:
            wav_path = out_wav
            duration_ms = 123

        return _Res()

    monkeypatch.setattr("private_manga_narrator.pipeline.run_tts.synthesize_cached", _stub_synthesize_cached)
    n = tts_chapter(db, cfg, chapter_id=chapter_id, force=False)
    assert n == 1
    assert calls["n"] == 0


def test_tts_regenerates_when_sig_changes(tmp_path: Path, monkeypatch: Any) -> None:
    db = Database(tmp_path / "state.db")
    db.init()
    chapter_id = "c1"
    db.execute(
        "INSERT INTO chapters(chapter_id, series, volume, chapter, input_path, created_at) VALUES(?,?,?,?,?,?);",
        (chapter_id, "S", 1, 1, "in", "now"),
    )

    out_root = tmp_path / "out"
    panels_dir = out_root / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    (panels_dir / "x.png").write_text("x", encoding="utf-8")

    cfg = AppConfig()
    cfg.storage.cache_dir = tmp_path / ".cache"
    cfg.tts.engine = "edge_tts"
    cfg.tts.voice_id = "v"
    cfg.tts.sample_rate_hz = 48_000

    shot_id = "s1"
    audio_dir = out_root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / f"{shot_id}.wav").write_bytes(b"old")

    db.execute(
        "INSERT INTO shots(shot_id, chapter_id, image_path, narration, status, extra_json) VALUES(?,?,?,?,?,?);",
        (shot_id, chapter_id, str(panels_dir / "x.png"), "new text", "tts_done", json.dumps({"tts_sig": "old"})),
    )

    calls = {"n": 0}

    def _stub_synthesize_cached(**kwargs: Any) -> Any:
        calls["n"] += 1
        out_wav: Path = kwargs["out_wav"]
        out_wav.write_bytes(b"new")

        class _Res:
            wav_path = out_wav
            duration_ms = 123

        return _Res()

    monkeypatch.setattr("private_manga_narrator.pipeline.run_tts.synthesize_cached", _stub_synthesize_cached)
    n = tts_chapter(db, cfg, chapter_id=chapter_id, force=False)
    assert n == 1
    assert calls["n"] == 1

    row = db.query_one("SELECT extra_json, audio_path, duration_ms FROM shots WHERE shot_id=?;", (shot_id,))
    assert row is not None
    extra = json.loads(row["extra_json"])
    assert extra["tts_sig"] == _tts_sig(
        engine=cfg.tts.engine, voice_id=cfg.tts.voice_id, sample_rate_hz=cfg.tts.sample_rate_hz, text="new text"
    )
    assert Path(str(row["audio_path"])).name == f"{shot_id}.wav"
    assert int(row["duration_ms"]) == 123

