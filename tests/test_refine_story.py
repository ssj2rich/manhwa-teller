from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from private_manga_narrator.config import AppConfig
from private_manga_narrator.db import Database
from private_manga_narrator.llm.story_refiner import STORY_REFINE_PROMPT_VERSION
from private_manga_narrator.pipeline.refine_story import refine_chapter_story


class _StubClient:
    def __init__(self) -> None:
        self.calls: int = 0

    def complete_json(self, req: Any) -> dict[str, Any]:
        self.calls += 1
        # Return something for each shot_id we see in INPUT_PAGES_JSON by parsing the prompt.
        marker = "INPUT_PAGES_JSON:\n"
        start = req.prompt.find(marker)
        assert start != -1
        start += len(marker)
        end = req.prompt.find("\n\nSERIES_MEMORY_JSON:", start)
        assert end != -1
        pages = json.loads(req.prompt[start:end])
        return {"pages": [{"shot_id": p["shot_id"], "narration": f"REFINED {p['shot_id']}"} for p in pages], "batch_notes": []}


def test_refine_story_reruns_on_prompt_version_change(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    db = Database(db_path)
    db.init()

    chapter_id = "c1"
    series = "S"
    db.execute(
        "INSERT INTO chapters(chapter_id, series, volume, chapter, input_path, created_at) VALUES(?,?,?,?,?,?);",
        (chapter_id, series, 1, 1, "in", "now"),
    )

    out_root = tmp_path / "output_root"
    panels_dir = out_root / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    img_path = panels_dir / "x.png"
    img_path.write_text("x", encoding="utf-8")

    shot_id = "s1"
    db.execute(
        "INSERT INTO shots(shot_id, chapter_id, image_path, ocr_text, narration, status) VALUES(?,?,?,?,?,?);",
        (shot_id, chapter_id, str(img_path), "OCR", "OLD", "scripted"),
    )

    script_dir = out_root / "script"
    script_dir.mkdir(parents=True, exist_ok=True)
    script_path = script_dir / f"{shot_id}.json"
    script_path.write_text(
        json.dumps(
            {
                "narration": "OLD",
                "_meta": {"story_refine": {"pass": 1, "prompt_version": STORY_REFINE_PROMPT_VERSION - 1}},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cfg = AppConfig()
    cfg.shots.refine_story_batch_size = 8

    stub = _StubClient()
    n = refine_chapter_story(db, cfg, chapter_id=chapter_id, force=False, client=stub)  # type: ignore[arg-type]
    assert n == 1
    assert stub.calls == 1

    updated = json.loads(script_path.read_text(encoding="utf-8"))
    assert updated["narration"] == f"REFINED {shot_id}"
    assert updated["_meta"]["story_refine"]["prompt_version"] == STORY_REFINE_PROMPT_VERSION
