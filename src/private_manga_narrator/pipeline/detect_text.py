from __future__ import annotations

import json
from pathlib import Path

from private_manga_narrator.config import AppConfig
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.text_detection.detect_text_regions import detect_text_regions


def detect_chapter_text_regions(db: Database, cfg: AppConfig, *, chapter_id: str, force: bool) -> int:
    shots = db.query_all(
        "SELECT shot_id, image_path, status FROM shots WHERE chapter_id=? ORDER BY shot_id ASC;",
        (chapter_id,),
    )
    if not shots:
        raise ValueError(f"No shots found for chapter_id={chapter_id}. Run segment-panels first.")

    panels_dir = Path(shots[0]["image_path"]).parent
    output_root = panels_dir.parent
    out_dir = output_root / "text_regions"
    out_dir.mkdir(parents=True, exist_ok=True)

    mode = cfg.text_detection.mode
    n = 0
    for shot in shots:
        shot_id = str(shot["shot_id"])
        panel_path = Path(shot["image_path"])
        out_path = out_dir / f"{shot_id}.json"
        if out_path.exists() and not force:
            n += 1
            continue

        regions = detect_text_regions(panel_path, mode)
        payload = {
            "panel_id": shot_id,
            "regions": [
                {"bbox": [x1, y1, x2, y2], "type": r.type, "confidence": r.confidence}
                for r in regions
                for (x1, y1, x2, y2) in [r.bbox]
            ],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        db.execute(
            "UPDATE shots SET status=?, extra_json=COALESCE(extra_json, '{}') WHERE shot_id=?;",
            ("text_detected", shot_id),
        )
        n += 1

    get_console().print(f"[ok] detect-text: {n} panels -> {out_dir}")
    return n
