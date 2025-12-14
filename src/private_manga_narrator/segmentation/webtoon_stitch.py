from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class StitchParams:
    max_height_px: int = 7000
    scan_step_px: int = 10
    sensitivity: float = 0.97
    ignore_margin_px: int = 20
    band_height_px: int = 5


def _whitespace_score(
    gray: np.ndarray,
    *,
    y: int,
    band_height: int,
    ignore_margin: int,
    white_threshold: int,
) -> float:
    h, w = gray.shape
    y2 = min(h, y + band_height)
    x1 = min(w, max(0, ignore_margin))
    x2 = max(0, min(w, w - ignore_margin))
    if x2 <= x1 or y2 <= y:
        return 0.0
    band = gray[y:y2, x1:x2]
    return float(np.mean(band >= white_threshold))


def stitch_and_split(
    strip_paths: list[Path],
    *,
    out_dir: Path,
    params: StitchParams = StitchParams(),
    debug: bool = False,
) -> list[Path]:
    if not strip_paths:
        raise ValueError("No strip images provided.")

    out_dir.mkdir(parents=True, exist_ok=True)
    strips = [Image.open(p).convert("RGB") for p in strip_paths]
    try:
        max_w = max(im.width for im in strips)
        total_h = sum(im.height for im in strips)
        stitched = Image.new("RGB", (max_w, total_h), color=(255, 255, 255))
        y = 0
        for im in strips:
            stitched.paste(im, (0, y))
            y += im.height

        if stitched.height <= params.max_height_px:
            out = out_dir / "chunk_0001.png"
            stitched.save(out, format="PNG", optimize=True)
            return [out]

        gray = np.asarray(stitched.convert("L"))
        white_threshold = int(255 * params.sensitivity)
        cut_positions: list[int] = []

        y0 = 0
        chunk_idx = 1
        outputs: list[Path] = []
        while y0 < stitched.height:
            if y0 + params.max_height_px >= stitched.height:
                y1 = stitched.height
            else:
                target = y0 + params.max_height_px
                edge = 50
                search_lo = max(y0 + edge, target - int(params.max_height_px * 0.25))
                search_hi = min(stitched.height - 1, target + int(params.max_height_px * 0.25))
                best_y: int | None = None
                best_dist = 10**18
                for yc in range(search_lo, search_hi + 1, max(1, params.scan_step_px)):
                    score = _whitespace_score(
                        gray,
                        y=yc,
                        band_height=params.band_height_px,
                        ignore_margin=params.ignore_margin_px,
                        white_threshold=white_threshold,
                    )
                    if score >= params.sensitivity:
                        dist = abs(yc - target)
                        if dist < best_dist:
                            best_dist = dist
                            best_y = yc
                y1 = best_y if best_y is not None else target
                if stitched.height - y1 < 200:
                    y1 = stitched.height

            chunk = stitched.crop((0, y0, stitched.width, y1))
            out = out_dir / f"chunk_{chunk_idx:04d}.png"
            chunk.save(out, format="PNG", optimize=True)
            outputs.append(out)
            cut_positions.append(y1)
            chunk_idx += 1
            y0 = y1

        if debug:
            vis = stitched.copy()
            draw = ImageDraw.Draw(vis)
            for y in cut_positions[:-1]:
                draw.line([(0, y), (vis.width, y)], fill=(255, 0, 0), width=6)
            vis.save(out_dir / "debug_cutlines.png", format="PNG", optimize=True)

        return outputs
    finally:
        for im in strips:
            im.close()
