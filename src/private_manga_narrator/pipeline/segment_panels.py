from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from private_manga_narrator.config import AppConfig
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.segmentation.panel_segmenter import PanelSegmenter


def segment_chapter_panels(db: Database, cfg: AppConfig, *, chapter_id: str, force: bool) -> int:
    pages = db.query_all(
        "SELECT page_index, image_path FROM pages WHERE chapter_id=? ORDER BY page_index ASC;",
        (chapter_id,),
    )
    if not pages:
        raise ValueError(f"No pages found for chapter_id={chapter_id}. Run ingest first.")

    existing = db.query_one("SELECT COUNT(1) AS n FROM shots WHERE chapter_id=?;", (chapter_id,))
    if existing and int(existing["n"]) > 0 and not force:
        rows = db.query_all("SELECT image_path, extra_json FROM shots WHERE chapter_id=? LIMIT 5;", (chapter_id,))
        desired_unit = cfg.shots.unit
        unit_ok = True
        for r in rows:
            try:
                extra = json.loads(str(r.get("extra_json") or "") or "{}")
            except Exception:
                extra = {}
            if (extra or {}).get("unit") != desired_unit:
                unit_ok = False
                break
        if unit_ok and rows and all(Path(r["image_path"]).exists() for r in rows):
            get_console().print(f"[skip] segment-panels: shots already exist ({chapter_id})")
            return int(existing["n"])
        raise ValueError(
            f"Shots already exist for chapter_id={chapter_id}, but config wants shots.unit={desired_unit!r}. "
            "Re-run with --force to rebuild shots."
        )

    if force:
        db.execute("DELETE FROM shots WHERE chapter_id=?;", (chapter_id,))

    pages_dir = Path(pages[0]["image_path"]).parent
    output_root = pages_dir.parent

    if cfg.shots.unit == "pages":
        count = 0
        for page in pages:
            page_index = int(page["page_index"])
            page_path = Path(page["image_path"])
            shot_id = f"{chapter_id}_p{page_index:04d}"
            with Image.open(page_path) as im:
                w, h = im.size
            db.execute(
                "INSERT INTO shots(shot_id, chapter_id, image_path, bbox_json, status, extra_json) "
                "VALUES(?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(shot_id) DO UPDATE SET "
                "  image_path=excluded.image_path, bbox_json=excluded.bbox_json, status=excluded.status, extra_json=excluded.extra_json;",
                (
                    shot_id,
                    chapter_id,
                    str(page_path),
                    json.dumps([0, 0, int(w), int(h)]),
                    "segmented",
                    json.dumps({"page_index": page_index, "confidence": 1.0, "unit": "pages"}),
                ),
            )
            count += 1

        get_console().print(f"[ok] segment-panels: {count} pages -> {pages_dir}")
        return count

    panels_dir = output_root / "panels"
    if force and panels_dir.exists():
        for p in panels_dir.glob("*.png"):
            p.unlink(missing_ok=True)
    panels_dir.mkdir(parents=True, exist_ok=True)

    segmenter = PanelSegmenter(cfg.panel_segmentation)
    reading_direction = cfg.panel_segmentation.reading_direction

    count = 0
    for page in pages:
        page_index = int(page["page_index"])
        page_path = Path(page["image_path"])
        with Image.open(page_path) as im:
            rgb = im.convert("RGB")
            arr = np.asarray(rgb)

        panels = segmenter.segment(arr, reading_direction)
        for pan in panels:
            x1, y1, x2, y2 = pan.bbox
            with Image.open(page_path) as im2:
                crop = im2.convert("RGB").crop((x1, y1, x2, y2))
            out_name = f"p{page_index:04d}_pan{pan.index+1:04d}.png"
            out_path = panels_dir / out_name
            crop.save(out_path, format="PNG", optimize=True)

            shot_id = f"{chapter_id}_p{page_index:04d}_pan{pan.index+1:04d}"
            db.execute(
                "INSERT INTO shots(shot_id, chapter_id, image_path, bbox_json, status, extra_json) "
                "VALUES(?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(shot_id) DO UPDATE SET "
                "  image_path=excluded.image_path, bbox_json=excluded.bbox_json, status=excluded.status, extra_json=excluded.extra_json;",
                (
                    shot_id,
                    chapter_id,
                    str(out_path),
                    json.dumps([x1, y1, x2, y2]),
                    "segmented",
                    json.dumps({"page_index": page_index, "confidence": pan.confidence, "unit": "panels"}),
                ),
            )
            count += 1

    get_console().print(f"[ok] segment-panels: {count} panels -> {panels_dir}")
    return count
