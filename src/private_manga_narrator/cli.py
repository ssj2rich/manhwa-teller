from __future__ import annotations

from pathlib import Path

import typer

from private_manga_narrator.config import load_config
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.io.ingest import ingest_chapter
from private_manga_narrator.pipeline.segment_panels import segment_chapter_panels
from private_manga_narrator.pipeline.detect_text import detect_chapter_text_regions
from private_manga_narrator.pipeline.run_ocr import ocr_chapter
from private_manga_narrator.memory.series_memory import export_cast_csv, import_cast_csv
from private_manga_narrator.pipeline.analyze_vision import analyze_chapter_vision
from private_manga_narrator.pipeline.seed_characters import seed_characters_from_anime_planet
from private_manga_narrator.pipeline.write_script import write_chapter_script
from private_manga_narrator.pipeline.refine_story import refine_chapter_story
from private_manga_narrator.pipeline.run_tts import tts_chapter
from private_manga_narrator.pipeline.render_audio import render_chapter_audio
from private_manga_narrator.pipeline.render_video import render_chapter_video
from private_manga_narrator.modes import SCRIPT_MODES, parse_mix_mode

app = typer.Typer(add_completion=False, help="Private/local manga narrator pipeline.")


def _init(config_path: Path) -> tuple[Database, object]:
    cfg = load_config(config_path)
    db = Database(cfg.storage.sqlite_path)
    db.init()
    return db, cfg


@app.callback()
def _global(
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    get_console().print(f"Using config: {config}")


@app.command()
def ingest(
    series: str,
    volume: int = 0,
    chapter: int = 0,
    input_path: Path = typer.Argument(..., exists=True),
    force: bool = False,
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    chapter_id = ingest_chapter(
        db,
        cfg,
        series=series,
        volume=volume,
        chapter=chapter,
        input_path=input_path,
        force=force,
    )
    get_console().print(f"chapter_id={chapter_id}")


@app.command("segment-panels")
def segment_panels(
    chapter_id: str,
    force: bool = False,
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    segment_chapter_panels(db, cfg, chapter_id=chapter_id, force=force)


@app.command("detect-text")
def detect_text(
    chapter_id: str,
    force: bool = False,
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    detect_chapter_text_regions(db, cfg, chapter_id=chapter_id, force=force)


@app.command()
def ocr(
    chapter_id: str,
    force: bool = False,
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    ocr_chapter(db, cfg, chapter_id=chapter_id, force=force)


@app.command()
def analyze(
    chapter_id: str,
    force: bool = False,
    character_url: str | None = typer.Option(None, "--character-url", "--url"),
    character_limit: int = typer.Option(0, "--character-limit", help="Optional: only seed first N characters (0 = all)."),
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    if character_url:
        out = seed_characters_from_anime_planet(
            db,
            cfg,
            chapter_id=chapter_id,
            url=character_url,
            force=force,
            limit=(None if int(character_limit) <= 0 else int(character_limit)),
        )
        get_console().print(f" seed-characters: {out}")
    analyze_chapter_vision(db, cfg, chapter_id=chapter_id, force=force)


@app.command("seed-characters")
def seed_characters(
    chapter_id: str,
    character_url: str = typer.Option(..., "--character-url", "--url"),
    limit: int = typer.Option(0, "--limit", help="Optional: only seed first N characters (0 = all)."),
    force: bool = False,
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    out = seed_characters_from_anime_planet(
        db,
        cfg,
        chapter_id=chapter_id,
        url=character_url,
        force=force,
        limit=(None if int(limit) <= 0 else int(limit)),
    )
    get_console().print(f"[ok] seeded characters -> {out}")


@app.command("export-cast")
def export_cast(
    series: str,
    out_csv: Path = typer.Argument(...),
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, _ = _init(config)
    export_cast_csv(db, series, out_csv)
    get_console().print(f"[ok] wrote {out_csv}")


@app.command("import-cast")
def import_cast(
    series: str,
    in_csv: Path = typer.Argument(..., exists=True),
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, _ = _init(config)
    import_cast_csv(db, series, in_csv)
    get_console().print(f"[ok] imported {in_csv}")


@app.command("write-script")
def write_script(
    chapter_id: str,
    mode: str = typer.Option("recap_storyteller", "--mode"),
    ssml: bool = False,
    force: bool = False,
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    allowed = set(SCRIPT_MODES)
    mix = parse_mix_mode(mode)
    if mode not in allowed and not (mix and bool(getattr(cfg, "shots").mix_mode)):
        raise typer.BadParameter(
            f"--mode must be one of: {', '.join(sorted(allowed))}"
            + (" (or a 4-number mix like \"[70,20,0,10]\" when shots.mix_mode=true)" if bool(getattr(cfg, "shots").mix_mode) else "")
        )
    write_chapter_script(db, cfg, chapter_id=chapter_id, mode=mode, ssml=ssml, force=force)


@app.command("refine-story")
def refine_story(
    chapter_id: str,
    force: bool = False,
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    refine_chapter_story(db, cfg, chapter_id=chapter_id, force=force)


@app.command()
def tts(
    chapter_id: str,
    force: bool = False,
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    tts_chapter(db, cfg, chapter_id=chapter_id, force=force)


@app.command("render-audio")
def render_audio(
    chapter_id: str,
    force: bool = False,
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    render_chapter_audio(db, cfg, chapter_id=chapter_id, force=force)


@app.command("render-video")
def render_video(
    chapter_id: str,
    burn_subs: bool = False,
    force: bool = False,
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    render_chapter_video(db, cfg, chapter_id=chapter_id, force=force, burn_subs=burn_subs)


@app.command("run-all")
def run_all(
    chapter_id: str,
    mode: str = typer.Option("recap_storyteller", "--mode"),
    ssml: bool = False,
    burn_subs: bool = False,
    character_url: str | None = typer.Option(None, "--character-url", "--url"),
    character_limit: int = typer.Option(0, "--character-limit", help="Optional: only seed first N characters (0 = all)."),
    force: bool = False,
    config: Path = typer.Option(Path("config.yaml"), "--config", exists=True),
) -> None:
    db, cfg = _init(config)
    allowed = set(SCRIPT_MODES)
    mix = parse_mix_mode(mode)
    if mode not in allowed and not (mix and bool(getattr(cfg, "shots").mix_mode)):
        raise typer.BadParameter(
            f"--mode must be one of: {', '.join(sorted(allowed))}"
            + (" (or a 4-number mix like \"[70,20,0,10]\" when shots.mix_mode=true)" if bool(getattr(cfg, "shots").mix_mode) else "")
        )
    if character_url:
        out = seed_characters_from_anime_planet(
            db,
            cfg,
            chapter_id=chapter_id,
            url=character_url,
            force=force,
            limit=(None if int(character_limit) <= 0 else int(character_limit)),
        )
        get_console().print(f" seed-characters: {out}")
    segment_chapter_panels(db, cfg, chapter_id=chapter_id, force=force)
    detect_chapter_text_regions(db, cfg, chapter_id=chapter_id, force=force)
    ocr_chapter(db, cfg, chapter_id=chapter_id, force=force)
    analyze_chapter_vision(db, cfg, chapter_id=chapter_id, force=force)
    write_chapter_script(db, cfg, chapter_id=chapter_id, mode=mode, ssml=ssml, force=force)
    tts_chapter(db, cfg, chapter_id=chapter_id, force=force)
    render_chapter_audio(db, cfg, chapter_id=chapter_id, force=force)
    render_chapter_video(db, cfg, chapter_id=chapter_id, force=force, burn_subs=burn_subs)
