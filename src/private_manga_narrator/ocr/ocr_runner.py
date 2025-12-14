from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from private_manga_narrator.config import ReadingDirection


OCREngine = Literal["paddleocr", "tesseract", "manga_ocr"]


@dataclass(frozen=True)
class OCRRegionResult:
    bbox: tuple[int, int, int, int]
    text: str
    confidence: float


def ocr_panel_regions(
    panel_path: Path,
    regions: list[tuple[int, int, int, int]],
    *,
    engine: OCREngine,
    languages: list[str],
) -> list[OCRRegionResult]:
    if engine == "tesseract":
        return _ocr_tesseract(panel_path, regions, languages)
    if engine == "paddleocr":
        return _ocr_paddle(panel_path, regions, languages)
    if engine == "manga_ocr":
        return _ocr_manga(panel_path, regions)
    raise ValueError(f"Unknown OCR engine: {engine}")


def merge_region_text(
    results: list[OCRRegionResult], reading_direction: ReadingDirection
) -> tuple[str, float]:
    if not results:
        return "", 0.0

    def key(r: OCRRegionResult) -> tuple[float, float]:
        x1, y1, x2, y2 = r.bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        if reading_direction == "RTL":
            return (cy, -cx)
        return (cy, cx)

    ordered = sorted(results, key=key)
    merged = "\n".join([r.text.strip() for r in ordered if r.text.strip()])
    avg_conf = sum(r.confidence for r in ordered) / len(ordered)
    return merged, float(avg_conf)


def load_text_regions_json(path: Path) -> list[tuple[int, int, int, int]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    regions = []
    for r in payload.get("regions", []):
        b = r.get("bbox")
        if isinstance(b, list) and len(b) == 4:
            regions.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
    return regions


def _ocr_tesseract(
    panel_path: Path, regions: list[tuple[int, int, int, int]], languages: list[str]
) -> list[OCRRegionResult]:
    try:
        import pytesseract  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("tesseract OCR requires pytesseract + installed tesseract binary.") from e

    lang = "+".join(languages) if languages else "eng"
    out: list[OCRRegionResult] = []
    with Image.open(panel_path) as im:
        rgb = im.convert("RGB")
        for bbox in regions:
            crop = rgb.crop(bbox)
            text = pytesseract.image_to_string(crop, lang=lang) or ""
            out.append(OCRRegionResult(bbox=bbox, text=text.strip(), confidence=1.0))
    return out


def _ocr_paddle(
    panel_path: Path, regions: list[tuple[int, int, int, int]], languages: list[str]
) -> list[OCRRegionResult]:
    try:
        from paddleocr import PaddleOCR  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("paddleocr OCR requires the paddleocr package.") from e

    lang = (languages[0] if languages else "en").lower()
    ocr = PaddleOCR(det=False, rec=True, use_angle_cls=False, lang=lang, show_log=False)
    out: list[OCRRegionResult] = []
    with Image.open(panel_path) as im:
        rgb = im.convert("RGB")
        for bbox in regions:
            crop = rgb.crop(bbox)
            arr = np.asarray(crop)
            res = ocr.ocr(arr, det=False, rec=True, cls=False)
            text = ""
            conf = 0.0
            if res and isinstance(res, list):
                best = res[0] if len(res) == 1 else res
                if best and isinstance(best, list):
                    # common: [[text, conf], ...]
                    pieces = []
                    confs = []
                    for item in best:
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            pieces.append(str(item[0]))
                            confs.append(float(item[1]))
                    text = " ".join(pieces).strip()
                    conf = float(sum(confs) / len(confs)) if confs else 0.0
            out.append(OCRRegionResult(bbox=bbox, text=text, confidence=conf))
    return out


def _ocr_manga(panel_path: Path, regions: list[tuple[int, int, int, int]]) -> list[OCRRegionResult]:
    try:
        from manga_ocr import MangaOcr  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("manga_ocr requires the manga-ocr package.") from e

    ocr = MangaOcr()
    out: list[OCRRegionResult] = []
    with Image.open(panel_path) as im:
        rgb = im.convert("RGB")
        for bbox in regions:
            crop = rgb.crop(bbox)
            text = ocr(crop) or ""
            out.append(OCRRegionResult(bbox=bbox, text=text.strip(), confidence=1.0))
    return out

