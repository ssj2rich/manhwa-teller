from __future__ import annotations

import json
from pathlib import Path

from private_manga_narrator.config import AppConfig
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.llm.vision_client import VisionClient, VisionRequest
from private_manga_narrator.memory.series_memory import load_memory


def analyze_chapter_vision(db: Database, cfg: AppConfig, *, chapter_id: str, force: bool) -> int:
    chapter = db.query_one("SELECT series FROM chapters WHERE chapter_id=?;", (chapter_id,))
    if not chapter:
        raise ValueError(f"Unknown chapter_id={chapter_id}")
    series = str(chapter["series"])
    memory = load_memory(db, series)

    shots = db.query_all(
        "SELECT shot_id, image_path, ocr_text FROM shots WHERE chapter_id=? ORDER BY shot_id ASC;",
        (chapter_id,),
    )
    if not shots:
        raise ValueError(f"No shots found for chapter_id={chapter_id}. Run segment-panels first.")

    panels_dir = Path(shots[0]["image_path"]).parent
    output_root = panels_dir.parent
    out_dir = output_root / "vision"
    out_dir.mkdir(parents=True, exist_ok=True)

    client = VisionClient(cfg.vision_llm)
    context: list[dict] = []
    context_n = 3
    console = get_console()

    n = 0
    for shot in shots:
        shot_id = str(shot["shot_id"])
        panel_path = Path(shot["image_path"])
        out_path = out_dir / f"{shot_id}.json"
        if out_path.exists() and not force:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            context.append(payload)
            context = context[-context_n:]
            n += 1
            continue

        req = VisionRequest(
            image_path=panel_path,
            context=context[-context_n:],
            series_memory=memory,
            ocr_text=str(shot.get("ocr_text") or ""),
        )
        payload = client.analyze(req)
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        db.execute("UPDATE shots SET status=? WHERE shot_id=?;", ("analyzed", shot_id))
        context.append(payload)
        context = context[-context_n:]
        n += 1

        if n % 10 == 0:
            console.print(f" analyze: {n}/{len(shots)}")

    console.print(f"[ok] analyze: {n} panels -> {out_dir}")
    return n
