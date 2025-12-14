from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from private_manga_narrator.config import PanelSegmentationConfig, ReadingDirection


@dataclass(frozen=True)
class Panel:
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    index: int


def _clip_bbox(b: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = b
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(1, min(w, x2))
    y2 = max(1, min(h, y2))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def sort_panels_reading_order(
    bboxes: list[tuple[int, int, int, int]], reading_direction: ReadingDirection
) -> list[tuple[int, int, int, int]]:
    if not bboxes:
        return []

    centers = [((x1 + x2) / 2.0, (y1 + y2) / 2.0, (y2 - y1)) for x1, y1, x2, y2 in bboxes]
    avg_h = sum(c[2] for c in centers) / len(centers)
    row_thresh = max(10.0, avg_h * 0.5)

    indexed = list(enumerate(bboxes))
    indexed.sort(key=lambda t: (centers[t[0]][1], centers[t[0]][0]))

    rows: list[list[tuple[int, tuple[int, int, int, int]]]] = []
    for i, bbox in indexed:
        cy = centers[i][1]
        if not rows:
            rows.append([(i, bbox)])
            continue
        row_cy = sum(centers[j][1] for j, _ in rows[-1]) / len(rows[-1])
        if abs(cy - row_cy) <= row_thresh:
            rows[-1].append((i, bbox))
        else:
            rows.append([(i, bbox)])

    out: list[tuple[int, int, int, int]] = []
    for row in rows:
        if reading_direction == "RTL":
            row.sort(key=lambda t: centers[t[0]][0], reverse=True)
        else:
            row.sort(key=lambda t: centers[t[0]][0])
        out.extend([b for _, b in row])

    if reading_direction == "TTB":
        out.sort(key=lambda b: ((b[1] + b[3]) / 2.0))
    return out


class PanelSegmenter:
    def __init__(self, cfg: PanelSegmentationConfig):
        self.cfg = cfg

    def segment(self, page_image: np.ndarray, reading_direction: ReadingDirection) -> list[Panel]:
        mode = self.cfg.mode
        if mode == "webtoon_whitespace":
            bboxes = self._segment_webtoon_whitespace(page_image)
        elif mode == "manga_cv":
            bboxes = self._segment_manga_cv(page_image)
        elif mode == "yolo_detector":
            bboxes = self._segment_yolo(page_image)
        else:
            raise ValueError(f"Unknown segmentation mode: {mode}")

        h, w = page_image.shape[:2]
        bboxes = [_clip_bbox(b, w, h) for b in bboxes]
        bboxes = sort_panels_reading_order(bboxes, reading_direction)
        return [Panel(bbox=b, confidence=1.0, index=i) for i, b in enumerate(bboxes)]

    def _segment_webtoon_whitespace(self, page_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = _to_gray(page_image)
        h, w = gray.shape
        ignore = max(0, int(self.cfg.webtoon_stitch_ignore_margin_px))
        x1 = min(w, ignore)
        x2 = max(0, w - ignore)
        if x2 <= x1:
            x1, x2 = 0, w

        white_threshold = int(255 * float(self.cfg.webtoon_stitch_sensitivity))
        row_is_white = (gray[:, x1:x2] >= white_threshold).mean(axis=1) >= float(
            self.cfg.webtoon_stitch_sensitivity
        )

        # Treat whitespace runs as separators and return only content segments.
        # This avoids generating "panels" that are pure whitespace (common at the top/between panels).
        content = ~row_is_white
        runs: list[tuple[int, int]] = []
        in_run = False
        start = 0
        for y in range(h):
            if content[y] and not in_run:
                in_run = True
                start = y
            elif not content[y] and in_run:
                in_run = False
                runs.append((start, y))
        if in_run:
            runs.append((start, h))

        min_h = 50
        pad = 4
        bboxes: list[tuple[int, int, int, int]] = []
        for y0, y1 in runs:
            if y1 - y0 < min_h:
                continue
            y0 = max(0, y0 - pad)
            y1 = min(h, y1 + pad)
            bboxes.append((0, y0, w, y1))

        if not bboxes:
            return [(0, 0, w, h)]
        return bboxes

    def _segment_manga_cv(self, page_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        try:
            import cv2  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError("manga_cv segmentation requires opencv-python.") from e

        bgr = _to_bgr(page_image)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 245, 255, cv2.THRESH_BINARY_INV)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        min_area = (h * w) * 0.01
        padding = 8
        bboxes: list[tuple[int, int, int, int]] = []
        for c in contours:
            x, y, ww, hh = cv2.boundingRect(c)
            if ww * hh < min_area:
                continue
            bboxes.append((x - padding, y - padding, x + ww + padding, y + hh + padding))

        if not bboxes:
            return [(0, 0, w, h)]
        return bboxes

    def _segment_yolo(self, page_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        model_path = self.cfg.yolo_model_path
        if model_path is None:
            raise RuntimeError("yolo_detector mode requires panel_segmentation.yolo_model_path")
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError("yolo_detector requires ultralytics.") from e

        bgr = _to_bgr(page_image)
        model = YOLO(str(Path(model_path)))
        res = model.predict(bgr, conf=float(self.cfg.yolo_conf_threshold), verbose=False)
        bboxes: list[tuple[int, int, int, int]] = []
        for r in res:
            if r.boxes is None:
                continue
            for box in r.boxes:
                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = map(int, xyxy)
                bboxes.append((x1, y1, x2, y2))
        return bboxes


def _to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    if img.shape[2] == 3:
        return img[:, :, ::-1].copy()
    if img.shape[2] == 4:
        return img[:, :, :3][:, :, ::-1].copy()
    raise ValueError(f"Unexpected image shape: {img.shape}")


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 3:
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        return (0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)
    if img.shape[2] == 4:
        rgb = img[:, :, :3]
        return _to_gray(rgb)
    raise ValueError(f"Unexpected image shape: {img.shape}")
