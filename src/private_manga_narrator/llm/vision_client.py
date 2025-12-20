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
        is_local = _is_local_base_url(base)
        url = (base + "/chat/completions") if is_local else (base + "/responses")
        response_format: dict[str, Any]
        # Prefer JSON Schema everywhere to reduce invalid JSON and enforce fields.
        response_format = {"type": "json_schema", "json_schema": _VISION_JSON_SCHEMA}
        if is_local:
            body: dict[str, Any] = {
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
        else:
            body = {
                "model": self.cfg.model,
                "input": [
                    {"role": "system", "content": "Return ONLY valid JSON."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "image_url": image_url},
                        ],
                    },
                ],
                "max_output_tokens": int(self.cfg.max_tokens),
                "text": {"format": _to_responses_text_format(response_format)},
            }
            if str(getattr(self.cfg, "reasoning_effort", "") or "").strip():
                body["reasoning"] = {"effort": str(self.cfg.reasoning_effort).strip()}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        last_err: Exception | None = None
        for attempt in range(1, 7):
            retry_body = body
            if attempt > 1:
                if is_local:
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
                else:
                    retry_body = dict(body)
                    retry_body["input"] = [
                        {"role": "system", "content": "Return ONLY valid JSON."},
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": prompt + "\n\nIMPORTANT: Output MUST be valid JSON only."},
                                {"type": "input_image", "image_url": image_url},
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
                if is_local:
                    content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
                else:
                    content = _responses_output_text(data)
                return _loads_json_relaxed(content)
            except _HTTPStatusError as e:
                last_err = e
                if _should_retry_status(e.status_code):
                    time.sleep(_retry_sleep_s(attempt, e.headers))
                    continue
                raise
            except (requests.RequestException, ValueError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(_retry_sleep_s(attempt, None))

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


class _HTTPStatusError(RuntimeError):
    def __init__(self, status_code: int, url: str, body: str, headers: dict[str, str]):
        self.status_code = int(status_code)
        self.url = str(url)
        self.body = str(body or "")
        self.headers = dict(headers or {})
        msg = f"{self.status_code} Server Error for url: {self.url}"
        if self.body.strip():
            msg += f"\nResponse body:\n{self.body.strip()}"
        super().__init__(msg)


def _raise_for_status_with_body(resp: Response) -> None:
    if 200 <= int(resp.status_code) < 300:
        return
    body = (resp.text or "").strip()
    headers = {k: v for k, v in (resp.headers or {}).items()}
    raise _HTTPStatusError(int(resp.status_code), str(resp.url), body, headers)


def _should_retry_status(status_code: int) -> bool:
    code = int(status_code)
    return code in (408, 409, 425, 429) or code >= 500


def _retry_sleep_s(attempt: int, headers: dict[str, str] | None) -> float:
    if headers:
        ra = headers.get("retry-after") or headers.get("Retry-After")
        if ra:
            try:
                return float(ra)
            except ValueError:
                pass
    # Exponential backoff (capped) with a small base delay.
    return min(30.0, 1.0 * (2 ** max(0, int(attempt) - 1)))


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


def _responses_output_text(payload: dict[str, Any]) -> str:
    direct = payload.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct

    out = payload.get("output")
    if isinstance(out, list):
        parts: list[str] = []
        for item in out:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for c in content:
                if not isinstance(c, dict):
                    continue
                if c.get("type") == "output_text" and isinstance(c.get("text"), str):
                    parts.append(c["text"])
        if parts:
            return "\n".join(parts)

    raise ValueError("Responses API did not contain output text.")


def _to_responses_text_format(response_format: dict[str, Any]) -> dict[str, Any]:
    """
    Convert Chat Completions-style response_format to Responses API text.format.
    """
    typ = str((response_format or {}).get("type") or "").strip()
    if typ == "json_schema":
        js = response_format.get("json_schema")
        if not isinstance(js, dict):
            raise ValueError("response_format.json_schema must be an object")
        name = js.get("name")
        schema = js.get("schema")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("response_format.json_schema.name must be a non-empty string")
        if not isinstance(schema, dict):
            raise ValueError("response_format.json_schema.schema must be an object")
        return {"type": "json_schema", "name": name, "schema": schema}
    if typ == "json_object":
        return {"type": "json_object"}
    if typ:
        return {"type": typ}
    return {"type": "text"}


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
                        "confidence": {"type": "number"},
                        "matched_seed": {"type": "boolean"},
                    },
                    "required": ["name", "visual_notes", "confidence", "matched_seed"],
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
        "characters_seen": [{"name": "unknown_1", "visual_notes": "...", "confidence": 0.0, "matched_seed": False}],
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
        "- If SERIES_MEMORY_JSON.characters includes known characters with visual_identity, try to match them.\n"
        "- Use the exact character name when confidence >= 0.70 and set matched_seed=true.\n"
        "- If identity is unknown or confidence < 0.70, name as \"unknown_1\", \"unknown_2\" and matched_seed=false.\n"
        "- confidence must be a number from 0.0 to 1.0.\n\n"
        f"SERIES_MEMORY_JSON:\n{json.dumps(series_memory, ensure_ascii=False)}\n\n"
        f"RECENT_PANEL_SUMMARIES_JSON:\n{json.dumps(recent_summaries, ensure_ascii=False)}\n\n"
        f"OCR_TEXT (may be empty):\n{ocr_text or ''}\n"
    )
