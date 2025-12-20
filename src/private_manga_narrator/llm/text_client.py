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
        is_local = _is_local_base_url(base)
        url = (base + "/chat/completions") if is_local else (base + "/responses")
        response_format: dict[str, Any]
        if is_local:
            # LM Studio (OpenAI-compatible) expects response_format.type to be "json_schema" or "text".
            # Use a permissive schema to force valid JSON object output without over-constraining keys.
            response_format = {"type": "json_schema", "json_schema": _OPENAI_LOCAL_JSON_SCHEMA}
        else:
            response_format = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        last_err: Exception | None = None
        for attempt in range(1, 7):
            prompt = req.prompt
            if attempt > 1:
                prompt += (
                    "\n\nIMPORTANT: Output MUST be valid JSON only. "
                    "No trailing commas, no comments, no extra text, and do not include raw newlines inside JSON strings."
                )
            if is_local:
                body: dict[str, Any] = {
                    "model": self.cfg.model,
                    "messages": [
                        {"role": "system", "content": "Return ONLY valid JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": int(self.cfg.max_tokens),
                    "response_format": response_format,
                }
            else:
                body = {
                    "model": self.cfg.model,
                    "input": [
                        {"role": "system", "content": "Return ONLY valid JSON."},
                        {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
                    ],
                    "max_output_tokens": int(self.cfg.max_tokens),
                    "text": {"format": _to_responses_text_format(response_format)},
                }
                if str(getattr(self.cfg, "reasoning_effort", "") or "").strip():
                    body["reasoning"] = {"effort": str(self.cfg.reasoning_effort).strip()}
            try:
                resp = requests.post(url, headers=headers, json=body, timeout=120)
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
    if 200 <= int(resp.status_code) < 300:
        return
    body = (resp.text or "").strip()
    headers = {k: v for k, v in (resp.headers or {}).items()}
    raise _HTTPStatusError(int(resp.status_code), str(resp.url), body, headers)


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
    return min(30.0, 1.0 * (2 ** max(0, int(attempt) - 1)))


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


_OPENAI_LOCAL_JSON_SCHEMA: dict[str, Any] = {
    "name": "freeform_json_object",
    "schema": {
        "type": "object",
        "additionalProperties": True,
    },
}
