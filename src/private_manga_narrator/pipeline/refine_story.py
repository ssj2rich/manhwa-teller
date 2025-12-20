from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from private_manga_narrator.config import AppConfig
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.llm.story_refiner import (
    STORY_REFINE_PROMPT_VERSION,
    StoryPageInput,
    StoryRefineBatchInput,
    refine_story_batch,
)
from private_manga_narrator.llm.text_client import TextClient
from private_manga_narrator.memory.series_memory import load_memory


def _truncate(text: str, max_chars: int) -> str:
    t = str(text or "")
    if len(t) <= max_chars:
        return t
    return t[: max(0, int(max_chars) - 1)].rstrip() + "…"


def refine_chapter_story(
    db: Database,
    cfg: AppConfig,
    *,
    chapter_id: str,
    force: bool,
    client: TextClient | None = None,
) -> int:
    """
    Post-process per-shot scripts into a more cohesive story, while keeping
    a 1:1 mapping between script JSON files and shot_id.
    """
    if client is None:
        client = TextClient(cfg.text_llm)

    chapter = db.query_one("SELECT series FROM chapters WHERE chapter_id=?;", (chapter_id,))
    if not chapter:
        raise ValueError(f"Unknown chapter_id={chapter_id}")
    series = str(chapter["series"])
    series_memory = load_memory(db, series)

    shots = db.query_all(
        "SELECT shot_id, image_path, ocr_text FROM shots WHERE chapter_id=? ORDER BY shot_id ASC;",
        (chapter_id,),
    )
    if not shots:
        raise ValueError(f"No shots found for chapter_id={chapter_id}. Run segment-panels first.")

    panels_dir = Path(shots[0]["image_path"]).parent
    output_root = panels_dir.parent
    out_dir = output_root / "script"
    if not out_dir.exists():
        raise ValueError(f"Missing script dir: {out_dir}. Run write-script first.")

    batch_size = max(1, int(getattr(cfg, "shots").refine_story_batch_size or 1))
    refined_tail_max = 2
    refined_tail: list[dict[str, str]] = []

    refined = 0
    batch: list[dict[str, Any]] = []

    def flush_batch() -> None:
        nonlocal refined, batch, refined_tail
        if not batch:
            return

        inp_pages: list[StoryPageInput] = []
        for item in batch:
            payload = item["payload"]
            inp_pages.append(
                StoryPageInput(
                    shot_id=item["shot_id"],
                    narration=str(payload.get("narration") or ""),
                    key_facts=list(payload.get("key_facts") or []) if isinstance(payload.get("key_facts"), list) else [],
                    characters_mentioned=list(payload.get("characters_mentioned") or [])
                    if isinstance(payload.get("characters_mentioned"), list)
                    else [],
                    ocr_text=_truncate(str(item.get("ocr_text") or ""), 1200),
                )
            )

        resp = refine_story_batch(
            client,
            StoryRefineBatchInput(
                pages=inp_pages,
                previous_context=refined_tail[-refined_tail_max:],
                series_memory=series_memory,
            ),
        )

        pages_out = resp.get("pages")
        if not isinstance(pages_out, list):
            pages_out = []

        out_map: dict[str, str] = {}
        for row in pages_out:
            if not isinstance(row, dict):
                continue
            sid = str(row.get("shot_id") or "").strip()
            narr = str(row.get("narration") or "").strip()
            if sid and narr:
                out_map[sid] = narr

        for item in batch:
            sid = item["shot_id"]
            out_path: Path = item["path"]
            payload: dict[str, Any] = item["payload"]

            new_narr = out_map.get(sid, "").strip()
            if not new_narr:
                # Keep the original narration if the model output is incomplete.
                new_narr = str(payload.get("narration") or "").strip()

            if "narration_original" not in payload:
                payload["narration_original"] = str(payload.get("narration") or "")
            payload["narration"] = new_narr

            meta = payload.get("_meta")
            if not isinstance(meta, dict):
                meta = {}
                payload["_meta"] = meta
            meta["story_refine"] = {
                "pass": 1,
                "prompt_version": STORY_REFINE_PROMPT_VERSION,
                "batch_size": batch_size,
                "provider": str(getattr(cfg, "text_llm").provider),
                "model": str(getattr(cfg, "text_llm").model),
            }

            out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            db.execute("UPDATE shots SET narration=?, status=? WHERE shot_id=?;", (new_narr, "scripted", sid))
            refined += 1
            if new_narr.strip():
                refined_tail.append({"shot_id": sid, "narration": new_narr.strip()})
                refined_tail = refined_tail[-refined_tail_max:]

        batch = []

    for shot in shots:
        sid = str(shot["shot_id"])
        script_path = out_dir / f"{sid}.json"
        if not script_path.exists():
            continue
        try:
            payload = json.loads(script_path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}

        already_refined = False
        meta = payload.get("_meta")
        if isinstance(meta, dict):
            sr = meta.get("story_refine")
            if isinstance(sr, dict):
                try:
                    already_refined = int(sr.get("pass") or 0) >= 1 and int(sr.get("prompt_version") or 0) >= int(
                        STORY_REFINE_PROMPT_VERSION
                    )
                except Exception:
                    already_refined = False

        if already_refined and not force:
            narration = str(payload.get("narration") or "").strip()
            if narration:
                refined_tail.append({"shot_id": sid, "narration": narration})
                refined_tail = refined_tail[-refined_tail_max:]
            continue

        batch.append(
            {
                "shot_id": sid,
                "path": script_path,
                "payload": payload,
                "ocr_text": str(shot.get("ocr_text") or ""),
            }
        )
        if len(batch) >= batch_size:
            flush_batch()

    flush_batch()

    get_console().print(f"[ok] refine-story: {refined} scripts refined -> {out_dir}")
    return refined
