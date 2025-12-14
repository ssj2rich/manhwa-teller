from __future__ import annotations

from pathlib import Path

from private_manga_narrator.db import Database


def test_db_init_creates_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    db = Database(db_path)
    db.init()
    row = db.query_one("SELECT value FROM meta WHERE key='schema_version';")
    assert row is not None


def test_db_shots_crud(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    db = Database(db_path)
    db.init()
    db.execute(
        "INSERT INTO chapters(chapter_id, series, volume, chapter, input_path, created_at) "
        "VALUES(?, ?, ?, ?, ?, ?);",
        ("ch1", "Series", 1, 1, "in", "now"),
    )
    db.execute(
        "INSERT INTO shots(shot_id, chapter_id, image_path, status) VALUES(?, ?, ?, ?);",
        ("s1", "ch1", "img.png", "new"),
    )
    shot = db.query_one("SELECT shot_id, chapter_id, image_path FROM shots WHERE shot_id=?;", ("s1",))
    assert shot == {"shot_id": "s1", "chapter_id": "ch1", "image_path": "img.png"}
    db.execute("UPDATE shots SET status='done' WHERE shot_id=?;", ("s1",))
    shot2 = db.query_one("SELECT status FROM shots WHERE shot_id=?;", ("s1",))
    assert shot2 == {"status": "done"}
    db.execute("DELETE FROM shots WHERE shot_id=?;", ("s1",))
    assert db.query_one("SELECT shot_id FROM shots WHERE shot_id=?;", ("s1",)) is None
