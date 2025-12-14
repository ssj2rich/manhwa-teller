from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from private_manga_narrator.db import Database


def load_memory(db: Database, series: str) -> dict[str, Any]:
    row = db.query_one("SELECT json_blob FROM memory WHERE series=?;", (series,))
    if not row:
        mem: dict[str, Any] = {
            "characters": {},
            "relationships": [],
            "recurring_locations": [],
            "prior_chapter_summaries": [],
        }
        db.upsert_memory(series, mem)
        return mem
    blob = row["json_blob"]
    return json.loads(blob) if isinstance(blob, str) and blob else {}


def update_memory(db: Database, series: str, delta_json: dict[str, Any]) -> dict[str, Any]:
    mem = load_memory(db, series)
    merged = _deep_merge(mem, delta_json)
    db.upsert_memory(series, merged)
    return merged


def export_cast_csv(db: Database, series: str, path: Path) -> None:
    mem = load_memory(db, series)
    chars = mem.get("characters") or {}
    if not isinstance(chars, dict):
        chars = {}

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["canonical_name", "aliases", "voice_id", "notes"])
        w.writeheader()
        for canonical_name, data in sorted(chars.items(), key=lambda t: str(t[0]).casefold()):
            if not isinstance(data, dict):
                data = {}
            aliases = data.get("aliases") or []
            if isinstance(aliases, list):
                aliases_str = "|".join([str(a) for a in aliases if str(a).strip()])
            else:
                aliases_str = str(aliases)
            w.writerow(
                {
                    "canonical_name": canonical_name,
                    "aliases": aliases_str,
                    "voice_id": data.get("voice_id", "") or "",
                    "notes": data.get("notes", "") or "",
                }
            )


def import_cast_csv(db: Database, series: str, path: Path) -> dict[str, Any]:
    mem = load_memory(db, series)
    chars = mem.get("characters")
    if not isinstance(chars, dict):
        chars = {}

    with path.open("r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            canonical = (row.get("canonical_name") or "").strip()
            if not canonical:
                continue
            aliases = (row.get("aliases") or "").strip()
            alias_list = [a.strip() for a in aliases.split("|") if a.strip()] if aliases else []
            chars[canonical] = {
                "aliases": alias_list,
                "voice_id": (row.get("voice_id") or "").strip(),
                "notes": (row.get("notes") or "").strip(),
            }

    mem["characters"] = chars
    db.upsert_memory(series, mem)
    return mem


def _deep_merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        if (
            k in out
            and isinstance(out[k], dict)
            and isinstance(v, dict)
        ):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out

