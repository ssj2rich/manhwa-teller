from __future__ import annotations

import inspect
from rich.console import Console

_CONSOLE: Console | None = None


def get_console() -> Console:
    global _CONSOLE
    if _CONSOLE is None:
        # Some Rich versions don't accept `encoding=`; keep this compatible.
        kwargs: dict[str, object] = {"highlight": False, "force_terminal": True}
        if "encoding" in inspect.signature(Console).parameters:
            kwargs["encoding"] = "utf-8"
        _CONSOLE = Console(**kwargs)  # type: ignore[arg-type]
    return _CONSOLE
