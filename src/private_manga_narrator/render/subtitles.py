from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SubtitleLine:
    text: str
    duration_ms: int


def write_srt(lines: list[SubtitleLine], out_path: Path, *, pause_ms: int = 250) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = 0
    parts: list[str] = []
    for idx, line in enumerate(lines, start=1):
        start = t
        end = t + max(0, int(line.duration_ms))
        parts.append(str(idx))
        parts.append(f"{_fmt_srt_ts(start)} --> {_fmt_srt_ts(end)}")
        parts.append((line.text or "").strip() or " ")
        parts.append("")
        t = end + max(0, int(pause_ms))
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _fmt_srt_ts(ms: int) -> str:
    ms = max(0, int(ms))
    s, ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

