from __future__ import annotations

import hashlib
import re
from typing import Literal


ScriptMode = Literal["literal_reader", "recap_storyteller", "kid_friendly", "funny"]

SCRIPT_MODES: tuple[ScriptMode, ...] = ("literal_reader", "recap_storyteller", "kid_friendly", "funny")


_MIX_RE = re.compile(r"^\s*\[?\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]?\s*$")


def parse_mix_mode(mode_str: str) -> list[int] | None:
    """Parse a 4-int weight list (literal, recap, kid, funny) from a string like '[70,20,0,10]'."""
    m = _MIX_RE.match(mode_str or "")
    if not m:
        return None
    weights = [int(m.group(i)) for i in range(1, 5)]
    if any(w < 0 for w in weights):
        return None
    if sum(weights) <= 0:
        return None
    return weights


def choose_script_mode(*, weights: list[int], chapter_id: str, shot_id: str, seed: str = "") -> ScriptMode:
    if len(weights) != 4:
        raise ValueError("weights must have 4 ints: [literal, recap, kid, funny]")
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("weights must be non-negative and sum to > 0")

    total = sum(weights)
    # Deterministic selection so resume/re-runs don't reshuffle personalities unless weights/seed change.
    key = f"{seed}\0{chapter_id}\0{shot_id}".encode("utf-8", errors="replace")
    digest = hashlib.sha256(key).digest()
    r = int.from_bytes(digest[:8], "big") % total

    cum = 0
    for mode, w in zip(SCRIPT_MODES, weights, strict=False):
        cum += int(w)
        if r < cum:
            return mode
    return SCRIPT_MODES[-1]

