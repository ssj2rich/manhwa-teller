from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from requests import Response

from private_manga_narrator.config import LLMConfig


@dataclass(frozen=True)
class VisionRequest:
    image_path: Path
    context: list[dict[str, Any]]
    series_memory: dict[str, Any]
    ocr_text: str | None = None


class VisionClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    def analyze(self, req: VisionRequest) -> dict[str, Any]:
        if self.cfg.provider == "ollama":
            return self._ollama(req)
        if self.cfg.provider == "openai":
            return self._openai(req)
        if self.cfg.provider == "gemini":
            return self._gemini(req)
        raise ValueError(f"Unknown provider: {self.cfg.provider}")

    def _ollama(self, req: VisionRequest) -> dict[str, Any]:
        prompt = _vision_prompt(req.series_memory, req.context, req.ocr_text)
        image_b64 = _b64_image(req.image_path)
        url = self.cfg.base_url.rstrip("/") + "/api/chat"
        body = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": "Return ONLY valid JSON."},
                {"role": "user", "content": prompt, "images": [image_b64]},
            ],
            "format": "json",
            "options": {"num_predict": int(self.cfg.max_tokens)},
            "stream": False,
        }
        resp = requests.post(url, json=body, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        content = (data.get("message") or {}).get("content") or ""
        return json.loads(content)

    def _openai(self, req: VisionRequest) -> dict[str, Any]:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key and not _is_local_base_url(self.cfg.base_url):
            raise RuntimeError("OPENAI_API_KEY is required for provider=openai (unless using a local base_url).")

        prompt = _vision_prompt(req.series_memory, req.context, req.ocr_text)
        image_url = _data_url(req.image_path)
        base = self.cfg.base_url.rstrip("/") if self.cfg.base_url else "https://api.openai.com/v1"
        url = base + "/chat/completions"
        response_format: dict[str, Any]
        if _is_local_base_url(base):
            # LM Studio (OpenAI-compatible) expects response_format.type to be "json_schema" or "text".
            response_format = {"type": "json_schema", "json_schema": _VISION_JSON_SCHEMA}
        else:
            response_format = {"type": "json_object"}
        body = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": "Return ONLY valid JSON."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
            "max_tokens": int(self.cfg.max_tokens),
            "response_format": response_format,
        }
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        last_err: Exception | None = None
        for attempt in range(1, 4):
            retry_body = body
            if attempt > 1:
                retry_body = dict(body)
                retry_body["messages"] = [
                    {"role": "system", "content": "Return ONLY valid JSON."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt + "\n\nIMPORTANT: Output MUST be valid JSON only."},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    },
                ]
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    json=retry_body,
                    timeout=120,
                )
                _raise_for_status_with_body(resp)
                data = resp.json()
                content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
                return _loads_json_relaxed(content)
            except (requests.RequestException, ValueError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(0.4 * attempt)

        raise RuntimeError(f"Vision LLM did not return valid JSON after retries: {last_err}") from last_err

    def _gemini(self, req: VisionRequest) -> dict[str, Any]:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for provider=gemini.")

        prompt = _vision_prompt(req.series_memory, req.context, req.ocr_text)
        img_b64 = _b64_image(req.image_path)
        base = self.cfg.base_url.rstrip("/") if self.cfg.base_url else "https://generativelanguage.googleapis.com"
        url = f"{base}/v1beta/models/{self.cfg.model}:generateContent?key={api_key}"
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                    ],
                }
            ],
            "generationConfig": {"maxOutputTokens": int(self.cfg.max_tokens)},
        }
        resp = requests.post(url, json=body, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        text = (
            (((data.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or [{}]
        )[0].get("text") or ""
        return json.loads(text)


def _b64_image(path: Path) -> str:
    raw = path.read_bytes()
    return base64.b64encode(raw).decode("ascii")


def _data_url(path: Path) -> str:
    # Most providers accept a data URL for inline images.
    b64 = _b64_image(path)
    return f"data:image/png;base64,{b64}"


def _is_local_base_url(base_url: str) -> bool:
    base_url = (base_url or "").lower()
    return base_url.startswith("http://localhost") or base_url.startswith("http://127.0.0.1")


def _raise_for_status_with_body(resp: Response) -> None:
    try:
        resp.raise_for_status()
    except requests.HTTPError as e:
        body = (resp.text or "").strip()
        msg = f"{e}"
        if body:
            msg += f"\nResponse body:\n{body}"
        raise RuntimeError(msg) from e


def _loads_json_relaxed(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to salvage the first JSON object in the response (common when a model adds pre/post-amble).
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise ValueError("Model did not return valid JSON.")


_VISION_JSON_SCHEMA: dict[str, Any] = {
    "name": "panel_vision_summary",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "characters_seen": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "visual_notes": {"type": "string"},
                    },
                    "required": ["name", "visual_notes"],
                },
            },
            "scene": {"type": "string"},
            "actions": {"type": "array", "items": {"type": "string"}},
            "emotions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "character": {"type": "string"},
                        "emotion": {"type": "string"},
                    },
                    "required": ["character", "emotion"],
                },
            },
            "important_visuals": {"type": "array", "items": {"type": "string"}},
            "dialogue_guess_if_no_ocr": {"type": "boolean"},
        },
        "required": [
            "characters_seen",
            "scene",
            "actions",
            "emotions",
            "important_visuals",
            "dialogue_guess_if_no_ocr",
        ],
    },
}


def _vision_prompt(
    series_memory: dict[str, Any], recent_summaries: list[dict[str, Any]], ocr_text: str | None
) -> str:
    schema = {
        "characters_seen": [{"name": "unknown_1", "visual_notes": "..."}],
        "scene": "1-2 sentence factual description",
        "actions": ["..."],
        "emotions": [{"character": "...", "emotion": "..."}],
        "important_visuals": ["weapons", "injury", "location"],
        "dialogue_guess_if_no_ocr": False,
    }
    return (
        "You are helping generate an accessible narration of a comic panel for a blind listener.\n"
        "Return ONLY valid JSON matching this schema:\n"
        f"{json.dumps(schema, ensure_ascii=False)}\n\n"
        "Rules:\n"
        "- Do not invent dialogue.\n"
        "- Be factual: describe what is clearly visible.\n"
        "- Keep scene <= 2 sentences.\n"
        "- If character identity is unknown, name as \"unknown_1\", \"unknown_2\".\n\n"
        f"SERIES_MEMORY_JSON:\n{json.dumps(series_memory, ensure_ascii=False)}\n\n"
        f"RECENT_PANEL_SUMMARIES_JSON:\n{json.dumps(recent_summaries, ensure_ascii=False)}\n\n"
        f"OCR_TEXT (may be empty):\n{ocr_text or ''}\n"
    )
