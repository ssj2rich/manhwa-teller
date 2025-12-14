from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image


TextDetectionMode = Literal["comic_text_detector", "paddleocr", "none"]


@dataclass(frozen=True)
class TextRegion:
    bbox: tuple[int, int, int, int]
    type: str = "unknown"
    confidence: float = 1.0


def detect_text_regions(panel_path: Path, mode: TextDetectionMode) -> list[TextRegion]:
    if mode == "none":
        return _fallback_entire_panel(panel_path)
    if mode == "paddleocr":
        return _paddleocr_detect(panel_path)
    if mode == "comic_text_detector":
        return _comic_text_detector_detect(panel_path)
    raise ValueError(f"Unknown text detection mode: {mode}")


def _fallback_entire_panel(panel_path: Path) -> list[TextRegion]:
    with Image.open(panel_path) as im:
        w, h = im.size
    return [TextRegion(bbox=(0, 0, w, h), type="unknown", confidence=1.0)]


def _paddleocr_detect(panel_path: Path) -> list[TextRegion]:
    try:
        from paddleocr import PaddleOCR  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("paddleocr text detection requires the paddleocr package.") from e

    ocr = PaddleOCR(det=True, rec=False, use_angle_cls=False, show_log=False)
    # Result format: [ [ [ [x,y],...4 points], (text, conf) ] ... ] for rec; for det-only it can vary.
    # We defensively support common layouts.
    result = ocr.ocr(str(panel_path), det=True, rec=False, cls=False)
    boxes = []
    if result and isinstance(result, list):
        item = result[0] if len(result) == 1 else result
        if item and isinstance(item, list):
            for entry in item:
                if isinstance(entry, (list, tuple)) and entry and isinstance(entry[0], (list, tuple)):
                    pts = entry[0]
                else:
                    pts = entry
                if not pts or not isinstance(pts, (list, tuple)):
                    continue
                xs = [int(p[0]) for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2]
                ys = [int(p[1]) for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2]
                if xs and ys:
                    boxes.append((min(xs), min(ys), max(xs), max(ys)))

    if not boxes:
        return _fallback_entire_panel(panel_path)
    return [TextRegion(bbox=b, type="unknown", confidence=1.0) for b in boxes]


def _comic_text_detector_detect(panel_path: Path) -> list[TextRegion]:
    # The upstream comic-text-detector project is typically used via its own repo/script.
    # This adapter is intentionally conservative: if it's not installed, we fail fast.
    try:
        import comic_text_detector  # type: ignore  # noqa: F401
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "comic_text_detector backend requires installing comic-text-detector and exposing a Python API."
        ) from e

    raise NotImplementedError(
        "comic_text_detector backend wiring is not yet implemented; use text_detection.mode=none or paddleocr."
    )

