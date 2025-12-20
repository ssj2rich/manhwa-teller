from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from private_manga_narrator.config import load_config


CHAR_LINE_RE = re.compile(
    r"""\[\!\[Image\s+\d+:\s*(?P<alt>[^\]]+)\]\((?P<img>https?://[^)]+)\)\]\((?P<link>https?://[^)]+)\)\[(?P<name>[^\]]+)\]\((?P<link2>https?://[^)]+)\)"""
)
TAG_LINE_RE = re.compile(r"""\*\s+\[(?P<tag>[^\]]+)\]\(""")


@dataclass(frozen=True)
class CharacterStub:
    name: str
    page_url: str
    image_url: str
    tags: list[str]


def _fetch_markdown(url: str, *, source: str, timeout_s: int = 30) -> str:
    if source == "file":
        return Path(url).read_text(encoding="utf-8")

    if source == "jina":
        url = f"https://r.jina.ai/{url}"

    resp = requests.get(
        url,
        headers={"User-Agent": "private_manga_narrator/0.1 (character seed script)"},
        timeout=timeout_s,
    )
    # Anime-Planet is often Cloudflare-protected and may return 403/503 for scripted requests.
    if resp.status_code >= 400:
        raise requests.HTTPError(f"{resp.status_code} for url: {url}", response=resp)
    return resp.text


def _maybe_cloudflare_blocked(html: str) -> bool:
    s = (html or "")[:2000].lower()
    return "just a moment" in s and "cloudflare" in s


def _looks_like_html(text: str) -> bool:
    s = (text or "").lstrip()[:200].lower()
    return s.startswith("<!doctype") or s.startswith("<html") or "<head" in s


def _extract_first_characters(markdown: str, *, limit: int) -> list[CharacterStub]:
    chars: list[CharacterStub] = []
    lines = (markdown or "").splitlines()
    i = 0
    while i < len(lines) and len(chars) < limit:
        line = lines[i].strip()
        m = CHAR_LINE_RE.search(line)
        if not m:
            i += 1
            continue
        page_url = m.group("link")
        if "/characters/" not in page_url:
            i += 1
            continue

        name = (m.group("name") or m.group("alt") or "").strip()
        image_url = m.group("img").strip()
        tags: list[str] = []

        # Parse subsequent "#### Tags" block (if present).
        j = i + 1
        while j < len(lines) and lines[j].strip() == "":
            j += 1
        if j < len(lines) and lines[j].strip().lower() == "#### tags":
            j += 1
            while j < len(lines):
                tline = lines[j].strip()
                if not tline:
                    break
                if CHAR_LINE_RE.search(tline) or tline.startswith("###"):
                    break
                tm = TAG_LINE_RE.search(tline)
                if tm:
                    tag = tm.group("tag").strip()
                    if tag:
                        tags.append(tag)
                j += 1

        chars.append(CharacterStub(name=name, page_url=page_url, image_url=image_url, tags=tags))
        i += 1

    return chars


def _download_image_as_png_data_url(image_url: str, *, timeout_s: int = 60) -> str:
    resp = requests.get(
        image_url,
        headers={"User-Agent": "private_manga_narrator/0.1 (character seed script)"},
        timeout=timeout_s,
    )
    resp.raise_for_status()
    from io import BytesIO

    img = Image.open(BytesIO(resp.content))
    img = img.convert("RGB")

    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _call_vision_llm(
    *,
    base_url: str,
    model: str,
    max_tokens: int,
    character: CharacterStub,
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
        f"CHARACTER_NAME: {character.name}\n"
        f"TAGS_FROM_ANIME_PLANET: {json.dumps(character.tags, ensure_ascii=False)}\n"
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
    raise RuntimeError(f"Vision LLM failed for {character.name}: {last_err}") from last_err


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Seed character visual identities from Anime-Planet character lists.")
    ap.add_argument(
        "--url",
        default="https://www.anime-planet.com/manga/cleric-of-decay/characters",
        help="Anime-Planet character list URL (or file path when --source=file).",
    )
    ap.add_argument(
        "--source",
        choices=("direct", "jina", "file"),
        default="jina",
        help="Fetch mode. direct is often blocked by Cloudflare; jina uses https://r.jina.ai/ as a read-only proxy.",
    )
    ap.add_argument("--limit", type=int, default=2, help="How many characters to extract.")
    ap.add_argument("--config", default="config.yaml", help="Path to config.yaml (for vision_llm settings).")
    ap.add_argument(
        "--out",
        default="output/character_seed_anime_planet.json",
        help="Output JSON path.",
    )
    ap.add_argument(
        "--verbose-json",
        action="store_true",
        help="Include source character URLs and raw model payloads in the output JSON.",
    )
    args = ap.parse_args(argv)

    cfg = load_config(Path(args.config))
    if cfg.vision_llm.provider != "openai":
        raise RuntimeError("This script currently expects vision_llm.provider=openai (OpenAI-compatible, e.g. LM Studio).")

    used_source = args.source
    try:
        text = _fetch_markdown(args.url, source=args.source)
    except requests.HTTPError as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if args.source == "direct" and status in (403, 429, 503):
            text = _fetch_markdown(args.url, source="jina")
            used_source = "jina"
        else:
            raise

    if args.source == "direct" and (_maybe_cloudflare_blocked(text) or _looks_like_html(text)):
        text = _fetch_markdown(args.url, source="jina")
        used_source = "jina"

    chars = _extract_first_characters(text, limit=int(args.limit))
    if not chars:
        raise RuntimeError("No characters found. Try --source jina, or save the page content and use --source file.")

    out: dict[str, Any] = {"source_url": args.url, "fetched_via": used_source, "characters": []}

    for c in chars:
        image_data_url = _download_image_as_png_data_url(c.image_url)
        identity = _call_vision_llm(
            base_url=cfg.vision_llm.base_url,
            model=cfg.vision_llm.model,
            max_tokens=cfg.vision_llm.max_tokens,
            character=c,
            image_data_url=image_data_url,
        )
        entry: dict[str, Any] = {
            "name": c.name,
            "tags": c.tags,
            "visual_identity": identity.get("visual_identity", {}),
        }
        if args.verbose_json:
            entry["page_url"] = c.page_url
            entry["image_url"] = c.image_url
            entry["raw_identity_json"] = identity
        out["characters"].append(entry)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
