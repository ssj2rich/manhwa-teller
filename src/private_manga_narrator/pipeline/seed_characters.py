from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from private_manga_narrator.config import AppConfig
from private_manga_narrator.db import Database
from private_manga_narrator.memory.series_memory import update_memory


@dataclass(frozen=True)
class SeedCharacter:
    name: str
    image_url: str
    tags: list[str]


def seed_characters_from_anime_planet(
    db: Database,
    cfg: AppConfig,
    *,
    chapter_id: str,
    url: str,
    force: bool,
    limit: int | None = None,
) -> Path:
    """
    Fetch an Anime-Planet character list, extract character images, and use the configured vision LLM to create
    compact visual identity descriptors. Writes a JSON seed file to the chapter output folder and updates series memory.
    """
    chapter = db.query_one("SELECT series FROM chapters WHERE chapter_id=?;", (chapter_id,))
    if not chapter:
        raise ValueError(f"Unknown chapter_id={chapter_id}")
    series = str(chapter["series"])

    pages = db.query_all(
        "SELECT page_index, image_path FROM pages WHERE chapter_id=? ORDER BY page_index ASC;",
        (chapter_id,),
    )
    if not pages:
        raise ValueError(f"No pages found for chapter_id={chapter_id}. Run ingest first.")

    pages_dir = Path(str(pages[0]["image_path"])).parent
    output_root = pages_dir.parent
    out_path = output_root / "characters_seed.json"

    if out_path.exists() and not force:
        return out_path

    if cfg.vision_llm.provider != "openai":
        raise RuntimeError("Character seeding currently supports only vision_llm.provider=openai (OpenAI-compatible, e.g. LM Studio).")

    markdown = _fetch_markdown_anime_planet(url)
    characters = _extract_characters_from_markdown(markdown, limit=limit)
    if not characters:
        raise RuntimeError("No characters were found on the character list page.")

    seeds: list[dict[str, Any]] = []
    memory_delta: dict[str, Any] = {"characters": {}}

    for c in characters:
        data_url = _download_image_as_png_data_url(c.image_url)
        identity = _vision_character_identity(
            base_url=cfg.vision_llm.base_url,
            model=cfg.vision_llm.model,
            max_tokens=int(cfg.vision_llm.max_tokens),
            character_name=c.name,
            tags=c.tags,
            image_data_url=data_url,
        )
        visual_identity = identity.get("visual_identity") if isinstance(identity, dict) else None
        if not isinstance(visual_identity, dict):
            visual_identity = {}

        seeds.append(
            {
                "name": c.name,
                "tags": c.tags,
                "visual_identity": visual_identity,
            }
        )
        memory_delta["characters"][c.name] = {"tags": c.tags, "visual_identity": visual_identity}

    out = {
        "source_url": url,
        "fetched_via": "jina",
        "characters": seeds,
    }
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    update_memory(db, series, memory_delta)
    return out_path


def _fetch_markdown_anime_planet(url: str) -> str:
    # Anime-Planet is often Cloudflare-protected; use Jina AI proxy.
    proxied = f"https://r.jina.ai/{url}"
    resp = requests.get(
        proxied,
        headers={"User-Agent": "private_manga_narrator/0.1 (seed characters)"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.text


def _extract_characters_from_markdown(markdown: str, *, limit: int | None) -> list[SeedCharacter]:
    # The Jina proxy returns a Markdown-like page with repeated blocks:
    # [![Image: NAME](IMG_URL)](CHAR_URL)[NAME](CHAR_URL)
    # #### Tags
    # * [Tag](...)
    lines = (markdown or "").splitlines()
    chars: list[SeedCharacter] = []

    def _is_char_line(s: str) -> bool:
        return s.strip().startswith("[![Image") and "cdn.anime-planet.com/characters" in s

    i = 0
    while i < len(lines):
        if limit is not None and len(chars) >= int(limit):
            break
        line = lines[i].strip()
        if not _is_char_line(line):
            i += 1
            continue

        # Very small parser: grab first image URL and the visible name between the second [NAME].
        # Example:
        # [![Image 2: Carmen VALTAS](https://cdn...webp)](https://www.../carmen-valtas)[Carmen VALTAS](https://www.../carmen-valtas)
        try:
            name = line.split("](")[-2].split("[")[-1].split("]")[0].strip()
        except Exception:
            i += 1
            continue

        try:
            image_url = line.split("](")[1].split(")")[0].strip()
        except Exception:
            i += 1
            continue

        tags: list[str] = []
        j = i + 1
        while j < len(lines) and lines[j].strip() == "":
            j += 1
        if j < len(lines) and lines[j].strip().lower() == "#### tags":
            j += 1
            while j < len(lines):
                t = lines[j].strip()
                if not t:
                    break
                if _is_char_line(t) or t.startswith("###"):
                    break
                if t.startswith("*"):
                    # "*   [Cape](...)" -> "Cape"
                    try:
                        tag = t.split("[", 1)[1].split("]", 1)[0].strip()
                        if tag:
                            tags.append(tag)
                    except Exception:
                        pass
                j += 1

        chars.append(SeedCharacter(name=name, image_url=image_url, tags=tags))
        i += 1

    return chars


def _download_image_as_png_data_url(image_url: str) -> str:
    resp = requests.get(
        image_url,
        headers={"User-Agent": "private_manga_narrator/0.1 (seed characters)"},
        timeout=60,
    )
    resp.raise_for_status()
    img = Image.open(BytesIO(resp.content)).convert("RGB")
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _vision_character_identity(
    *,
    base_url: str,
    model: str,
    max_tokens: int,
    character_name: str,
    tags: list[str],
    image_data_url: str,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    schema: dict[str, Any] = {
        "name": "character_visual_identity",
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "name": {"type": "string"},
                "visual_identity": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "hair": {"type": "string"},
                        "clothing": {"type": "string"},
                        "accessories": {"type": "string"},
                        "distinctive_features": {"type": "array", "items": {"type": "string"}},
                        "color_palette": {"type": "array", "items": {"type": "string"}},
                        "silhouette": {"type": "string"},
                        "notes": {"type": "string"},
                    },
                    "required": [
                        "hair",
                        "clothing",
                        "accessories",
                        "distinctive_features",
                        "color_palette",
                        "silhouette",
                        "notes",
                    ],
                },
            },
            "required": ["name", "visual_identity"],
        },
    }

    prompt = (
        "Extract a re-usable visual identity for the CHARACTER in the image.\n"
        "Return ONLY valid JSON matching the provided schema.\n\n"
        "Rules:\n"
        "- Describe only what is clearly visible in THIS image.\n"
        "- Do NOT infer ethnicity, nationality, religion, or other sensitive attributes.\n"
        "- Avoid age/gender assumptions; focus on hairstyle/clothing/accessories.\n"
        "- Make it useful for later recognition (distinctive features, clothing details, colors).\n\n"
        f"CHARACTER_NAME: {character_name}\n"
        f"TAGS_FROM_SITE: {json.dumps(tags, ensure_ascii=False)}\n"
    )

    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return ONLY valid JSON."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            },
        ],
        "max_tokens": int(max_tokens),
        "response_format": {"type": "json_schema", "json_schema": schema},
    }

    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            resp = requests.post(url, json=body, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
            return json.loads(content)
        except Exception as e:
            last_err = e
            time.sleep(0.4 * attempt)
    raise RuntimeError(f"Vision LLM failed producing character identity JSON: {last_err}") from last_err
