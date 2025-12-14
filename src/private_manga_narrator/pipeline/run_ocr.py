from __future__ import annotations

import json
from pathlib import Path

from private_manga_narrator.config import AppConfig
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.ocr.ocr_runner import (
    load_text_regions_json,
    merge_region_text,
    ocr_panel_regions,
)


def ocr_chapter(db: Database, cfg: AppConfig, *, chapter_id: str, force: bool) -> int:
    shots = db.query_all(
        "SELECT shot_id, image_path, ocr_text FROM shots WHERE chapter_id=? ORDER BY shot_id ASC;",
        (chapter_id,),
    )
    if not shots:
        raise ValueError(f"No shots found for chapter_id={chapter_id}. Run segment-panels first.")

    panels_dir = Path(shots[0]["image_path"]).parent
    output_root = panels_dir.parent
    regions_dir = output_root / "text_regions"
    out_dir = output_root / "ocr"
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = cfg.ocr.engine
    languages = cfg.ocr.languages
    reading_direction = cfg.panel_segmentation.reading_direction

    n = 0
    for shot in shots:
        shot_id = str(shot["shot_id"])
        panel_path = Path(shot["image_path"])
        out_path = out_dir / f"{shot_id}.json"
        if out_path.exists() and not force and (shot.get("ocr_text") or ""):
            n += 1
            continue

        regions_path = regions_dir / f"{shot_id}.json"
        regions = load_text_regions_json(regions_path)
        if not regions:
            # if no detector output, treat entire panel as one region
            from PIL import Image

            with Image.open(panel_path) as im:
                w, h = im.size
            regions = [(0, 0, w, h)]

        results = ocr_panel_regions(panel_path, regions, engine=engine, languages=languages)
        merged, avg_conf = merge_region_text(results, reading_direction)
        low_conf = avg_conf < 0.5

        payload = {
            "panel_id": shot_id,
            "engine": engine,
            "languages": languages,
            "avg_confidence": avg_conf,
            "low_confidence": low_conf,
            "regions": [
                {"bbox": list(r.bbox), "text": r.text, "confidence": r.confidence} for r in results
            ],
            "ocr_text": merged,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        db.execute(
            "UPDATE shots SET ocr_text=?, status=? WHERE shot_id=?;",
            (merged, "ocred", shot_id),
        )
        n += 1

    get_console().print(f"[ok] ocr: {n} panels -> {out_dir}")
    return n
