from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from private_manga_narrator.segmentation.webtoon_stitch import StitchParams, stitch_and_split


def test_webtoon_stitch_splits_on_white_gutters(tmp_path: Path) -> None:
    strips_dir = tmp_path / "strips"
    strips_dir.mkdir()

    strip = Image.new("RGB", (400, 3000), color=(255, 255, 255))
    draw = ImageDraw.Draw(strip)
    draw.rectangle([0, 0, 399, 1200], fill=(0, 0, 0))
    draw.rectangle([0, 1400, 399, 2600], fill=(0, 0, 0))
    strip_path = strips_dir / "strip_0001.png"
    strip.save(strip_path, format="PNG")

    out_dir = tmp_path / "out"
    chunks = stitch_and_split(
        [strip_path],
        out_dir=out_dir,
        params=StitchParams(max_height_px=1600, scan_step_px=5, sensitivity=0.97, ignore_margin_px=10),
        debug=False,
    )
    assert len(chunks) == 2
    assert all(p.exists() for p in chunks)

