from __future__ import annotations

from pathlib import Path

from private_manga_narrator.config import load_config


def test_load_config_defaults(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("{}", encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg.storage.sqlite_path.name == "state.db"
    assert cfg.panel_segmentation.reading_direction in {"TTB", "LTR", "RTL"}
    assert cfg.shots.refine_story is False
    assert cfg.shots.refine_story_batch_size == 8
