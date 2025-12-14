from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

import requests
from requests import Response

from private_manga_narrator.config import LLMConfig


@dataclass(frozen=True)
class TextRequest:
    prompt: str


class TextClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    def complete_json(self, req: TextRequest) -> dict[str, Any]:
        if self.cfg.provider == "ollama":
            return self._ollama(req)
        if self.cfg.provider == "openai":
            return self._openai(req)
        if self.cfg.provider == "gemini":
            return self._gemini(req)
        raise ValueError(f"Unknown provider: {self.cfg.provider}")

    def _ollama(self, req: TextRequest) -> dict[str, Any]:
        url = self.cfg.base_url.rstrip("/") + "/api/chat"
        body = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": "Return ONLY valid JSON."},
                {"role": "user", "content": req.prompt},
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

    def _openai(self, req: TextRequest) -> dict[str, Any]:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key and not _is_local_base_url(self.cfg.base_url):
            raise RuntimeError("OPENAI_API_KEY is required for provider=openai (unless using a local base_url).")
        base = self.cfg.base_url.rstrip("/") if self.cfg.base_url else "https://api.openai.com/v1"
        url = base + "/chat/completions"
        response_format: dict[str, Any]
        if _is_local_base_url(base):
            # LM Studio (OpenAI-compatible) expects response_format.type to be "json_schema" or "text".
            # Use a permissive schema to force valid JSON object output without over-constraining keys.
            response_format = {"type": "json_schema", "json_schema": _OPENAI_LOCAL_JSON_SCHEMA}
        else:
            response_format = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        last_err: Exception | None = None
        for attempt in range(1, 4):
            prompt = req.prompt
            if attempt > 1:
                prompt += (
                    "\n\nIMPORTANT: Output MUST be valid JSON only. "
                    "No trailing commas, no comments, no extra text, and do not include raw newlines inside JSON strings."
                )
            body = {
                "model": self.cfg.model,
                "messages": [
                    {"role": "system", "content": "Return ONLY valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": int(self.cfg.max_tokens),
                "response_format": response_format,
            }
            try:
                resp = requests.post(url, headers=headers, json=body, timeout=120)
                _raise_for_status_with_body(resp)
                data = resp.json()
                content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
                return _loads_json_relaxed(content)
            except (requests.RequestException, ValueError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(0.4 * attempt)

        raise RuntimeError(f"LLM did not return valid JSON after retries: {last_err}") from last_err

    def _gemini(self, req: TextRequest) -> dict[str, Any]:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for provider=gemini.")
        base = self.cfg.base_url.rstrip("/") if self.cfg.base_url else "https://generativelanguage.googleapis.com"
        url = f"{base}/v1beta/models/{self.cfg.model}:generateContent?key={api_key}"
        body = {
            "contents": [{"role": "user", "parts": [{"text": req.prompt}]}],
            "generationConfig": {"maxOutputTokens": int(self.cfg.max_tokens)},
        }
        resp = requests.post(url, json=body, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        text = (
            (((data.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or [{}]
        )[0].get("text") or ""
        return json.loads(text)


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

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise ValueError("Model did not return valid JSON.")


_OPENAI_LOCAL_JSON_SCHEMA: dict[str, Any] = {
    "name": "freeform_json_object",
    "schema": {
        "type": "object",
        "additionalProperties": True,
    },
}
