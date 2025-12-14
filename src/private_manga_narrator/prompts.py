from __future__ import annotations

# Runtime prompt templates used by the tool when talking to VLM/LLM providers.
# Placeholders use a simple {{NAME}} convention.

VISION_PROMPT_JSON = """\
You are helping generate an accessible narration of a comic panel for a blind listener.
Return ONLY valid JSON matching this schema:
{
  "scene": "...",
  "characters_seen": [{"name":"...","visual_notes":"..."}],
  "actions": ["..."],
  "emotions": [{"character":"...","emotion":"..."}],
  "important_visuals": ["..."],
  "safety_or_content_flags": []
}

Rules:
- Do not invent dialogue. If OCR text is provided separately, do not repeat it unless needed.
- Be factual: describe what is clearly visible.
- Keep scene <= 2 sentences.
- If character identity is unknown, name as "unknown_1", "unknown_2".

Context memory (JSON): {{SERIES_MEMORY_JSON}}
Recent panels summaries (JSON list): {{RECENT_PANEL_SUMMARIES_JSON}}
OCR_TEXT (may be empty): {{OCR_TEXT}}
"""

SCRIPT_LITERAL_READER_JSON = """\
You are narrating a comic for a blind listener.
Goal: faithfully read dialogue and captions, and add minimal descriptions only when needed.

Inputs:
OCR_TEXT:
{{OCR_TEXT}}

VISION_SUMMARY_JSON:
{{VISION_JSON}}

Return ONLY JSON:
{
  "narration": "1-3 sentences describing the panel contextually",
  "spoken_lines": [
    {"speaker":"NARRATOR","text":"..."},
    {"speaker":"CHARACTER_NAME_OR_UNKNOWN","text":"..."}
  ]
}

Rules:
- If OCR_TEXT includes dialogue, include it in spoken_lines.
- If speaker is unknown, use "UNKNOWN".
- Avoid jokes. Avoid paraphrasing dialogue.
"""

SCRIPT_RECAP_STORYTELLER_JSON = """\
Write a flowing recap narration for a blind listener.
Convert dialogue into reported speech when appropriate.
Maintain continuity with prior context.

Return ONLY JSON:
{
  "narration": "...",
  "key_facts": ["..."],
  "characters_mentioned": ["..."]
}
"""

