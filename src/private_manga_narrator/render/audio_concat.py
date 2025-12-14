from __future__ import annotations

import wave
from pathlib import Path


def concat_wav_files(in_paths: list[Path], out_path: Path) -> None:
    in_paths = [p for p in in_paths if p and p.is_file()]
    if not in_paths:
        raise ValueError("No wav files provided (or paths were not files).")

    with wave.open(str(in_paths[0]), "rb") as wf0:
        params = wf0.getparams()
        frames = [wf0.readframes(wf0.getnframes())]

    for p in in_paths[1:]:
        if not p.is_file():
            raise ValueError(f"Expected a wav file path, got: {p}")
        with wave.open(str(p), "rb") as wf:
            if wf.getparams()[:3] != params[:3]:
                raise RuntimeError("WAV files have mismatched format (channels/samplewidth/framerate).")
            frames.append(wf.readframes(wf.getnframes()))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as out:
        out.setparams(params)
        for data in frames:
            out.writeframes(data)
