from __future__ import annotations

import datetime as _dt
import re
import shutil
import zipfile
from pathlib import Path

from private_manga_narrator.config import AppConfig
from private_manga_narrator.console import get_console
from private_manga_narrator.db import Database
from private_manga_narrator.utils.hashing import sha256_file
from private_manga_narrator.utils.sorting import natural_sort_paths


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _slug(text: str) -> str:
    text = text.strip()
    text = re.sub(r"[^a-zA-Z0-9._-]+", "_", text)
    return text.strip("_") or "series"


def _list_images(folder: Path) -> list[Path]:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS]
    return natural_sort_paths(files)


def _ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _extract_zip_to_cache(zip_path: Path, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = sha256_file(zip_path)[:16]
    out = cache_dir / "extracted" / f"{zip_path.stem}_{key}"
    if out.exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out)
    return out


def _pdf_to_images(pdf_path: Path, out_dir: Path) -> list[Path]:
    try:
        import fitz  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("PDF input requires PyMuPDF (package name: pymupdf).") from e

    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    out_paths: list[Path] = []
    for idx in range(doc.page_count):
        page = doc.load_page(idx)
        pix = page.get_pixmap(alpha=False)
        img_path = out_dir / f"page_{idx+1:04d}.png"
        pix.save(str(img_path))
        out_paths.append(img_path)
    return out_paths


def _normalize_image(in_path: Path, out_path: Path, cfg: AppConfig) -> tuple[int, int]:
    from PIL import Image, ImageEnhance, ImageFilter

    with Image.open(in_path) as im:
        if cfg.io.deskew:
            try:
                import cv2  # type: ignore
            except Exception as e:  # pragma: no cover
                raise RuntimeError(
                    "Deskew requires OpenCV (package name: opencv-python)."
                ) from e
            import numpy as np

            bgr = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=200)
            angle_deg = 0.0
            if lines is not None and len(lines) > 0:
                angles = []
                for rho_theta in lines[: min(len(lines), 50)]:
                    _, theta = rho_theta[0]
                    deg = (theta * 180.0 / np.pi) - 90.0
                    if -45.0 <= deg <= 45.0:
                        angles.append(deg)
                if angles:
                    angles.sort()
                    angle_deg = angles[len(angles) // 2]
            if abs(angle_deg) >= 0.25:
                (h, w) = gray.shape[:2]
                center = (w / 2.0, h / 2.0)
                mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
                rotated = cv2.warpAffine(
                    bgr, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )
                im = Image.fromarray(cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB))

        im = im.convert("RGB")
        if cfg.io.max_dim_px and max(im.size) > cfg.io.max_dim_px:
            im.thumbnail((cfg.io.max_dim_px, cfg.io.max_dim_px), Image.Resampling.LANCZOS)
        if cfg.io.denoise:
            im = im.filter(ImageFilter.MedianFilter(size=3))
        if cfg.io.contrast_stretch:
            im = ImageEnhance.Contrast(im).enhance(1.25)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path, format="PNG", optimize=True)
        return im.size[0], im.size[1]


def ingest_chapter(
    db: Database,
    cfg: AppConfig,
    *,
    series: str,
    volume: int,
    chapter: int,
    input_path: Path,
    force: bool,
) -> str:
    series_slug = _slug(series)
    chapter_id = f"{series_slug}_v{volume}_ch{chapter}"

    output_root = cfg.storage.output_dir / series_slug / f"v{volume:02d}" / f"ch{chapter:04d}"
    pages_dir = output_root / "pages"
    cache_dir = cfg.storage.cache_dir

    existing = db.query_one("SELECT chapter_id FROM chapters WHERE chapter_id=?;", (chapter_id,))
    if existing and not force:
        existing_pages = db.query_all(
            "SELECT image_path FROM pages WHERE chapter_id=? ORDER BY page_index ASC;", (chapter_id,)
        )
        if existing_pages and all(Path(row["image_path"]).exists() for row in existing_pages):
            get_console().print(f"[skip] ingest: chapter already ingested ({chapter_id})")
            return chapter_id

    created_at = _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    db.execute(
        "INSERT INTO chapters(chapter_id, series, volume, chapter, input_path, created_at) "
        "VALUES(?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(chapter_id) DO UPDATE SET input_path=excluded.input_path;",
        (chapter_id, series, volume, chapter, str(input_path), created_at),
    )
    if force:
        db.execute("DELETE FROM pages WHERE chapter_id=?;", (chapter_id,))
        _ensure_empty_dir(pages_dir)
    else:
        pages_dir.mkdir(parents=True, exist_ok=True)

    if input_path.is_dir():
        source_images = _list_images(input_path)
    else:
        suffix = input_path.suffix.lower()
        if suffix == ".pdf":
            tmp_pdf_dir = cache_dir / "pdf_pages" / f"{input_path.stem}_{sha256_file(input_path)[:16]}"
            source_images = _pdf_to_images(input_path, tmp_pdf_dir)
        elif suffix in {".cbz", ".zip"}:
            extracted = _extract_zip_to_cache(input_path, cache_dir)
            source_images = _list_images(extracted)
        else:
            raise ValueError(f"Unsupported input: {input_path}")

    if not source_images:
        raise ValueError(f"No images found in input: {input_path}")

    for idx, src in enumerate(source_images, start=1):
        out_path = pages_dir / f"page_{idx:04d}.png"
        width, height = _normalize_image(src, out_path, cfg)
        page_hash = sha256_file(out_path)
        page_id = f"{chapter_id}_p{idx:04d}"
        db.execute(
            "INSERT INTO pages(page_id, chapter_id, page_index, image_path, sha256, width, height) "
            "VALUES(?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(page_id) DO UPDATE SET "
            "  image_path=excluded.image_path, sha256=excluded.sha256, width=excluded.width, height=excluded.height;",
            (page_id, chapter_id, idx, str(out_path), page_hash, width, height),
        )

    get_console().print(f"[ok] ingest: {len(source_images)} pages -> {pages_dir}")
    return chapter_id
