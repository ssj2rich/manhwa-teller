from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = 1


def _dict_factory(cursor: sqlite3.Cursor, row: tuple[Any, ...]) -> dict[str, Any]:
    return {col[0]: row[idx] for idx, col in enumerate(cursor.description)}


@dataclass(frozen=True)
class Database:
    path: Path

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = _dict_factory
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS chapters ("
                "  chapter_id TEXT PRIMARY KEY,"
                "  series TEXT NOT NULL,"
                "  volume INTEGER,"
                "  chapter INTEGER,"
                "  input_path TEXT NOT NULL,"
                "  created_at TEXT NOT NULL"
                ");"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS shots ("
                "  shot_id TEXT PRIMARY KEY,"
                "  chapter_id TEXT NOT NULL,"
                "  image_path TEXT NOT NULL,"
                "  bbox_json TEXT,"
                "  ocr_text TEXT,"
                "  narration TEXT,"
                "  audio_path TEXT,"
                "  duration_ms INTEGER,"
                "  status TEXT NOT NULL DEFAULT 'new',"
                "  extra_json TEXT,"
                "  FOREIGN KEY(chapter_id) REFERENCES chapters(chapter_id) ON DELETE CASCADE"
                ");"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS pages ("
                "  page_id TEXT PRIMARY KEY,"
                "  chapter_id TEXT NOT NULL,"
                "  page_index INTEGER NOT NULL,"
                "  image_path TEXT NOT NULL,"
                "  sha256 TEXT NOT NULL,"
                "  width INTEGER,"
                "  height INTEGER,"
                "  FOREIGN KEY(chapter_id) REFERENCES chapters(chapter_id) ON DELETE CASCADE"
                ");"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS memory ("
                "  series TEXT PRIMARY KEY,"
                "  json_blob TEXT NOT NULL"
                ");"
            )
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES('schema_version', ?);",
                (str(SCHEMA_VERSION),),
            )

    def execute(self, sql: str, params: Iterable[Any] = ()) -> None:
        with self.connect() as conn:
            conn.execute(sql, tuple(params))
            conn.commit()

    def query_one(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        with self.connect() as conn:
            cur = conn.execute(sql, tuple(params))
            return cur.fetchone()

    def query_all(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self.connect() as conn:
            cur = conn.execute(sql, tuple(params))
            return list(cur.fetchall())

    def upsert_memory(self, series: str, json_blob: dict[str, Any]) -> None:
        self.execute(
            "INSERT INTO memory(series, json_blob) VALUES(?, ?) "
            "ON CONFLICT(series) DO UPDATE SET json_blob=excluded.json_blob;",
            (series, json.dumps(json_blob, ensure_ascii=False)),
        )

