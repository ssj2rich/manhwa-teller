from __future__ import annotations

import re
from pathlib import Path


_NAT_SPLIT = re.compile(r"(\d+)")


def natural_key(text: str) -> tuple:
    parts = _NAT_SPLIT.split(text)
    key: list[object] = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part.casefold())
    return tuple(key)


def natural_sort_paths(paths: list[Path]) -> list[Path]:
    return sorted(paths, key=lambda p: natural_key(p.name))
