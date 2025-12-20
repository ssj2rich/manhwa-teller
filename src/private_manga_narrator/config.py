from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


ReadingDirection = Literal["TTB", "LTR", "RTL"]
ShotUnit = Literal["panels", "pages"]


class IOConfig(BaseModel):
    input_formats: list[str] = Field(default_factory=lambda: ["images", "pdf", "cbz"])
    sorting_rules: str = "natural_numeric"
    deskew: bool = False
    denoise: bool = False
    contrast_stretch: bool = False
    max_dim_px: int = 0


class PanelSegmentationConfig(BaseModel):
    mode: Literal["manga_cv", "webtoon_whitespace", "yolo_detector"] = "manga_cv"
    reading_direction: ReadingDirection = "TTB"
    webtoon_stitch_max_height_px: int = 7000
    webtoon_stitch_scan_step_px: int = 10
    webtoon_stitch_sensitivity: float = 0.97
    webtoon_stitch_ignore_margin_px: int = 20
    yolo_model_path: Path | None = None
    yolo_conf_threshold: float = 0.25


class ShotsConfig(BaseModel):
    unit: ShotUnit = "panels"
    script_context_n: int = 3
    second_pass: bool = False
    second_pass_next_n: int = 0
    refine_story: bool = False
    refine_story_batch_size: int = 8
    mix_mode: bool = False
    mix_seed: str = ""


class TextDetectionConfig(BaseModel):
    mode: Literal["comic_text_detector", "paddleocr", "none"] = "none"


class OCRConfig(BaseModel):
    engine: Literal["paddleocr", "tesseract", "manga_ocr"] = "tesseract"
    languages: list[str] = Field(default_factory=lambda: ["eng"])


class LLMConfig(BaseModel):
    provider: Literal["ollama", "openai", "gemini"] = "ollama"
    model: str = "qwen2.5"
    max_tokens: int = 1024
    base_url: str = "http://localhost:11434"
    # For OpenAI reasoning-capable models (when supported by the API).
    # Examples: "minimal", "low", "medium", "high"
    reasoning_effort: str = ""


class TTSConfig(BaseModel):
    engine: Literal["edge_tts", "kokoro", "piper", "indextts2", "elevenlabs", "openai"] = "edge_tts"
    voice_id: str = "default"
    model: str = "gpt-4o-mini-tts"
    speed: float = 1.0
    sample_rate_hz: int = 48_000


class ZoomPanConfig(BaseModel):
    enabled: bool = False
    zoom_start: float = 1.0
    zoom_end: float = 1.0
    pan: bool = False


class RenderConfig(BaseModel):
    fps: int = 30
    resolution: tuple[int, int] = (1080, 1920)
    aspect_ratio: str = "9:16"
    transitions: str = "none"
    zoompan: ZoomPanConfig = Field(default_factory=ZoomPanConfig)
    pause_ms: int = 250
    video_source: Literal["shots", "pages"] = "shots"


class StorageConfig(BaseModel):
    output_dir: Path = Path("output")
    sqlite_path: Path = Path("state.db")
    cache_dir: Path = Path(".cache")


class AppConfig(BaseModel):
    io: IOConfig = Field(default_factory=IOConfig)
    panel_segmentation: PanelSegmentationConfig = Field(default_factory=PanelSegmentationConfig)
    shots: ShotsConfig = Field(default_factory=ShotsConfig)
    text_detection: TextDetectionConfig = Field(default_factory=TextDetectionConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    vision_llm: LLMConfig = Field(default_factory=LLMConfig)
    text_llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


def load_config(path: Path) -> AppConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw)
