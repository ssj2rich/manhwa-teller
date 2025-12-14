from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from private_manga_narrator.llm.text_client import TextClient, TextRequest


ScriptMode = Literal["literal_reader", "recap_storyteller", "kid_friendly", "funny"]


@dataclass(frozen=True)
class ScriptInput:
    ocr_text: str
    vision_json: dict[str, Any]
    series_memory: dict[str, Any]
    mode: ScriptMode
    ssml: bool = False
    recent_narrations: list[str] | None = None
    next_narrations: list[str] | None = None
    refine: bool = False
    draft_json: dict[str, Any] | None = None


def write_panel_script(client: TextClient, inp: ScriptInput) -> dict[str, Any]:
    prompt = _build_prompt(inp)
    return client.complete_json(TextRequest(prompt=prompt))


def _build_prompt(inp: ScriptInput) -> str:
    if inp.mode == "literal_reader":
        schema = {
            "narration": "1-2 sentences describing the panel contextually",
            "spoken_lines": [
                {"speaker": "NARRATOR", "text": "..."},
                {"speaker": "UNKNOWN", "text": "..."},
            ],
        }
        if inp.ssml:
            schema["ssml"] = "<speak>...</speak>"
        rules = (
            "- If OCR_TEXT includes dialogue, include it in spoken_lines.\n"
            "- If speaker is unknown, use \"UNKNOWN\".\n"
            "- Avoid jokes. Avoid paraphrasing dialogue.\n"
        )
    else:
        schema = {
            "narration": "...",
            "key_facts": ["..."],
            "characters_mentioned": ["..."],
        }
        if inp.ssml:
            schema["ssml"] = "<speak>...</speak>"
        rules = (
            "- Maintain plot facts; do not invent events.\n"
            "- Convert dialogue into reported speech when appropriate.\n"
            "- If the image/text is too unclear to add value, set narration to an empty string and key_facts to [].\n"
            "- Keep narration concise (1-2 sentences) unless something important happens.\n"
        )
        if inp.mode == "kid_friendly":
            rules += "- Keep a gentle, kid-friendly tone; no adult humor.\n"
        if inp.mode == "funny":
            rules += "- Add light jokes, but must not change plot facts.\n"

    recent = [str(s).strip() for s in (inp.recent_narrations or []) if str(s).strip()]
    upcoming = [str(s).strip() for s in (inp.next_narrations or []) if str(s).strip()]
    draft_json = inp.draft_json or {}
    pass_label = "REFINE" if inp.refine else "DRAFT"
    refine_rules = ""
    if inp.refine:
        refine_rules = (
            "- When PASS=REFINE: improve cohesion with surrounding narrations, remove repetition, and fix tone/continuity.\n"
            "- NEXT_NARRATIONS_JSON is provided ONLY for continuity (names/pronouns/setting), NOT for spoilers.\n"
            "- Do NOT mention or imply events/visuals that are not clearly present in the CURRENT image/OCR.\n"
            "- Do NOT foreshadow or reference future panels/pages (avoid 'later', 'soon', 'next', etc.).\n"
            "- If a detail only appears in NEXT_NARRATIONS_JSON, ignore it for the current narration.\n"
        )
    return (
        "You are narrating a comic for a blind listener.\n"
        f"MODE: {inp.mode}\n\n"
        f"PASS: {pass_label}\n\n"
        "Return ONLY valid JSON matching this schema:\n"
        f"{json.dumps(schema, ensure_ascii=False)}\n\n"
        "Inputs:\n"
        f"OCR_TEXT:\n{inp.ocr_text or ''}\n\n"
        f"VISION_SUMMARY_JSON:\n{json.dumps(inp.vision_json or {}, ensure_ascii=False)}\n\n"
        f"RECENT_NARRATIONS_JSON:\n{json.dumps(recent, ensure_ascii=False)}\n\n"
        f"NEXT_NARRATIONS_JSON:\n{json.dumps(upcoming, ensure_ascii=False)}\n\n"
        f"CURRENT_DRAFT_JSON:\n{json.dumps(draft_json, ensure_ascii=False)}\n\n"
        f"SERIES_MEMORY_JSON:\n{json.dumps(inp.series_memory or {}, ensure_ascii=False)}\n\n"
        "Rules:\n"
        f"{rules}"
        + refine_rules
    )
