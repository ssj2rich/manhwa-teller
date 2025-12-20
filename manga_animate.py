from __future__ import annotations

import runpy
from pathlib import Path


def _tool_script_path() -> Path:
    return Path(__file__).resolve().parent / "tools" / "manga_animate" / "manga_animate.py"


def main() -> int:
    script_path = _tool_script_path()
    if not script_path.exists():
        raise SystemExit(f"Animator script not found: {script_path}")

    try:
        runpy.run_path(str(script_path), run_name="__main__")
    except ModuleNotFoundError as e:
        raise SystemExit(
            "\n".join(
                [
                    f"Missing dependency: {e.name!r}",
                    "",
                    "The animator tool has its own virtualenv with extra deps (torch/diffusers/etc).",
                    "Activate it, then rerun:",
                    "  cd tools\\manga_animate",
                    "  .\\.venv\\Scripts\\activate",
                    "  cd ..\\..",
                    "  python manga_animate.py <args>",
                ]
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
