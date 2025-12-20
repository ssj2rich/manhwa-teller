from __future__ import annotations

import json
from pathlib import Path

from private_manga_narrator.config import AppConfig
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.llm.script_writer import ScriptInput, write_panel_script
from private_manga_narrator.llm.text_client import TextClient
from private_manga_narrator.memory.series_memory import load_memory
from private_manga_narrator.modes import SCRIPT_MODES, ScriptMode as ScriptModeLiteral, choose_script_mode, parse_mix_mode
from private_manga_narrator.pipeline.refine_story import refine_chapter_story


def write_chapter_script(
    db: Database, cfg: AppConfig, *, chapter_id: str, mode: str, ssml: bool, force: bool
) -> int:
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
    vision_dir = output_root / "vision"
    out_dir = output_root / "script"
    out_dir.mkdir(parents=True, exist_ok=True)

    client = TextClient(cfg.text_llm)

    context_n = max(0, int(getattr(cfg, "shots").script_context_n))
    recent_narrations: list[str] = []

    mix_weights = parse_mix_mode(mode)
    if mix_weights is not None and not bool(getattr(cfg, "shots").mix_mode):
        raise ValueError("Config shots.mix_mode must be true to use a numeric mode mix.")
    fixed_mode: ScriptModeLiteral | None = None
    if mix_weights is None:
        if mode not in set(SCRIPT_MODES):
            raise ValueError(f"Unknown mode: {mode!r}")
        fixed_mode = mode  # type: ignore[assignment]

    n = 0
    for shot in shots:
        shot_id = str(shot["shot_id"])
        out_path = out_dir / f"{shot_id}.json"
        if out_path.exists() and not force:
            try:
                payload = json.loads(out_path.read_text(encoding="utf-8"))
                narration = str(payload.get("narration") or "").strip()
                # Keep the DB in sync with existing script files so TTS can run without --force.
                db.execute("UPDATE shots SET narration=?, status=? WHERE shot_id=?;", (narration, "scripted", shot_id))
                # If the file already had the desired narration, keep going without re-writing.
                n += 1
                if narration and context_n:
                    recent_narrations.append(narration)
                    recent_narrations = recent_narrations[-context_n:]
                continue
            except Exception:
                pass

        chosen_mode: ScriptModeLiteral
        if mix_weights is not None:
            chosen_mode = choose_script_mode(
                weights=mix_weights,
                chapter_id=chapter_id,
                shot_id=shot_id,
                seed=str(getattr(cfg, "shots").mix_seed or ""),
            )
        else:
            chosen_mode = fixed_mode or "recap_storyteller"

        vision_path = vision_dir / f"{shot_id}.json"
        vision_json = json.loads(vision_path.read_text(encoding="utf-8")) if vision_path.exists() else {}
        payload = write_panel_script(
            client,
            ScriptInput(
                ocr_text=str(shot.get("ocr_text") or ""),
                vision_json=vision_json,
                series_memory=memory,
                mode=chosen_mode,
                ssml=ssml,
                recent_narrations=recent_narrations[-context_n:] if context_n else [],
                next_narrations=[],
                refine=False,
                draft_json=None,
            ),
        )
        if not isinstance(payload, dict):
            payload = {}
        payload["_meta"] = {"pass": 1, "mode": chosen_mode, "mix_weights": mix_weights}
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        narration = str(payload.get("narration") or "")
        db.execute("UPDATE shots SET narration=?, status=? WHERE shot_id=?;", (narration, "scripted", shot_id))
        if narration.strip() and context_n:
            recent_narrations.append(narration.strip())
            recent_narrations = recent_narrations[-context_n:]
        n += 1

    get_console().print(f"[ok] write-script: {n} panels -> {out_dir}")

    if bool(getattr(cfg, "shots").second_pass) and int(getattr(cfg, "shots").second_pass_next_n or 0) > 0:
        next_n = max(0, int(getattr(cfg, "shots").second_pass_next_n))
        _refine_scripts_second_pass(
            db=db,
            cfg=cfg,
            client=client,
            chapter_id=chapter_id,
            mode=mode,
            ssml=ssml,
            force=force,
            out_dir=out_dir,
            vision_dir=vision_dir,
            memory=memory,
            prev_n=context_n,
            next_n=next_n,
        )

    if bool(getattr(cfg, "shots").refine_story):
        refine_chapter_story(db, cfg, chapter_id=chapter_id, force=force, client=client)

    return n


def _refine_scripts_second_pass(
    *,
    db: Database,
    cfg: AppConfig,
    client: TextClient,
    chapter_id: str,
    mode: str,
    ssml: bool,
    force: bool,
    out_dir: Path,
    vision_dir: Path,
    memory: dict,
    prev_n: int,
    next_n: int,
) -> int:
    # Use the first-pass scripts as stable context, then rewrite each shot with both previous + next narrations.
    shots = db.query_all(
        "SELECT shot_id, ocr_text FROM shots WHERE chapter_id=? ORDER BY shot_id ASC;",
        (chapter_id,),
    )
    shot_ids = [str(s["shot_id"]) for s in shots]

    drafts: dict[str, dict] = {}
    narrations: list[str] = []
    for sid in shot_ids:
        p = out_dir / f"{sid}.json"
        if not p.exists():
            drafts[sid] = {}
            narrations.append("")
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            d = {}
        drafts[sid] = d if isinstance(d, dict) else {}
        narrations.append(str((drafts[sid] or {}).get("narration") or "").strip())

    mix_weights = parse_mix_mode(mode)
    if mix_weights is not None and not bool(getattr(cfg, "shots").mix_mode):
        raise ValueError("Config shots.mix_mode must be true to use a numeric mode mix.")
    fixed_mode: ScriptModeLiteral | None = None
    if mix_weights is None:
        if mode not in set(SCRIPT_MODES):
            raise ValueError(f"Unknown mode: {mode!r}")
        fixed_mode = mode  # type: ignore[assignment]

    refined = 0
    for i, shot in enumerate(shots):
        sid = str(shot["shot_id"])
        out_path = out_dir / f"{sid}.json"
        if out_path.exists() and not force:
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
            if isinstance(existing, dict) and isinstance(existing.get("_meta"), dict):
                try:
                    if int(existing["_meta"].get("pass") or 0) >= 2:
                        continue
                except Exception:
                    pass

        prev_ctx = [t for t in narrations[max(0, i - prev_n) : i] if t]
        next_ctx = [t for t in narrations[i + 1 : i + 1 + next_n] if t]
        draft_json = drafts.get(sid) or {}

        meta = draft_json.get("_meta") if isinstance(draft_json, dict) else None
        meta_mode = meta.get("mode") if isinstance(meta, dict) else None
        chosen_mode: ScriptModeLiteral
        if isinstance(meta_mode, str) and meta_mode in set(SCRIPT_MODES):
            chosen_mode = meta_mode  # type: ignore[assignment]
        elif mix_weights is not None:
            chosen_mode = choose_script_mode(
                weights=mix_weights,
                chapter_id=chapter_id,
                shot_id=sid,
                seed=str(getattr(cfg, "shots").mix_seed or ""),
            )
        else:
            chosen_mode = fixed_mode or "recap_storyteller"

        vision_path = vision_dir / f"{sid}.json"
        vision_json = json.loads(vision_path.read_text(encoding="utf-8")) if vision_path.exists() else {}
        payload = write_panel_script(
            client,
            ScriptInput(
                ocr_text=str(shot.get("ocr_text") or ""),
                vision_json=vision_json,
                series_memory=memory,
                mode=chosen_mode,
                ssml=ssml,
                recent_narrations=prev_ctx,
                next_narrations=next_ctx,
                refine=True,
                draft_json=draft_json,
            ),
        )
        if not isinstance(payload, dict):
            payload = {}
        payload["_meta"] = {"pass": 2, "mode": chosen_mode, "mix_weights": mix_weights}
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        narration = str(payload.get("narration") or "")
        db.execute("UPDATE shots SET narration=?, status=? WHERE shot_id=?;", (narration, "scripted", sid))
        refined += 1

    get_console().print(f"[ok] write-script (2nd pass): {refined} shots -> {out_dir}")
    return refined
