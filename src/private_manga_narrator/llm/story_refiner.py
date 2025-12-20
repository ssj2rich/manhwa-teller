from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from private_manga_narrator.llm.text_client import TextClient, TextRequest


STORY_REFINE_PROMPT_VERSION = 2


@dataclass(frozen=True)
class StoryPageInput:
    shot_id: str
    narration: str
    key_facts: list[str]
    characters_mentioned: list[str]
    ocr_text: str = ""


@dataclass(frozen=True)
class StoryRefineBatchInput:
    pages: list[StoryPageInput]
    previous_context: list[dict[str, str]]
    series_memory: dict[str, Any] | None = None


def refine_story_batch(client: TextClient, inp: StoryRefineBatchInput) -> dict[str, Any]:
    prompt = _build_prompt(inp)
    return client.complete_json(TextRequest(prompt=prompt))


def _build_prompt(inp: StoryRefineBatchInput) -> str:
    schema = {
        "pages": [{"shot_id": "...", "narration": "..."}],
        "batch_notes": ["..."],
    }
    pages = [
        {
            "shot_id": p.shot_id,
            "narration": p.narration,
            "key_facts": list(p.key_facts or []),
            "characters_mentioned": list(p.characters_mentioned or []),
            "ocr_text": p.ocr_text,
        }
        for p in (inp.pages or [])
    ]
    prev = [
        {"shot_id": str(x.get("shot_id") or ""), "narration": str(x.get("narration") or "")}
        for x in (inp.previous_context or [])
        if str(x.get("shot_id") or "").strip() and str(x.get("narration") or "").strip()
    ]
    return (
        "You are a manga chapter narrative editor and narrator.\n"
        "Input is a sequence of per-shot script JSONs (OCR + key_facts) from a manga chapter.\n"
        "Your job: rewrite them into a cohesive, engaging STORY while preserving the facts.\n"
        "Write like narration a 16–25 year old manga/anime fan would enjoy: modern, punchy, high-momentum.\n"
        "Avoid old-fashioned/flowery novel voice. Use contractions. Keep it vivid but lean.\n"
        "Think: anime recap energy + inner monologue edge (without inventing facts).\n\n"
        "Return ONLY valid JSON matching this schema:\n"
        f"{json.dumps(schema, ensure_ascii=False)}\n\n"
        "Hard constraints:\n"
        "- Output exactly one object in pages[] per input page, in the same order.\n"
        "- Each output object MUST include the same shot_id as the input.\n"
        "- Do not invent events, dialogue, character identities, or setting details not supported by key_facts/OCR.\n"
        "- You may smooth transitions by referencing past events (including previous_context), but do not spoil future pages.\n"
        "- Do not mention page/panel numbers, filenames, or shot_id in narration.\n"
        "- Avoid camera/layout words (e.g. \"close-up\", \"panel\", \"motion lines\", \"white space\").\n"
        "- Prefer meaning and stakes over composition: what’s happening, what it implies, how it shifts the moment.\n"
        "- When the input is minimal (e.g. only a single word like \"LIFE?\"), only read the content.\n"
        "- If text speech is available (OCR), weave it in naturally as quotes or integrated lines.\n\n"
        "Style constraints (to hit the younger manga vibe):\n"
        "- Present tense preferred. Short sentences. Varied rhythm. No repetitive sentence starters.\n"
        "- Keep each narration typically 1–2 sentences; 3 max only if absolutely needed for clarity.\n"
        "- Modern wording is good; keep it readable (don’t overdo slang).\n"
        "- No melodramatic purple prose, no long metaphors, no literary lecturing.\n\n"
        "Humor constraint (IMPORTANT):\n"
        "- Across this whole batch, include EXACTLY ONE light joke or smart remark in the narration of ONE page.\n"
        "- It must NOT add new facts or new dialogue beyond what OCR/key_facts support.\n"
        "- Make it a narrator aside or dry observation that fits the moment.\n"
        "- Do NOT include jokes on more than one page.\n\n"
        "PREVIOUS_CONTEXT_JSON:\n"
        f"{json.dumps(prev, ensure_ascii=False)}\n\n"
        "INPUT_PAGES_JSON:\n"
        f"{json.dumps(pages, ensure_ascii=False)}\n\n"
        "SERIES_MEMORY_JSON:\n"
        f"{json.dumps(inp.series_memory or {}, ensure_ascii=False)}\n"
    )
