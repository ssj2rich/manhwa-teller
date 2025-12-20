from __future__ import annotations

import hashlib
import inspect
import os
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from private_manga_narrator.config import TTSConfig


TTSEngine = Literal["edge_tts", "kokoro", "piper", "indextts2", "elevenlabs", "openai"]


@dataclass(frozen=True)
class TTSResult:
    wav_path: Path
    duration_ms: int


class TTSEngineAdapter:
    def synthesize(self, *, text: str, voice_id: str, out_wav: Path, cfg: TTSConfig) -> None:
        raise NotImplementedError


class PiperAdapter(TTSEngineAdapter):
    def synthesize(self, *, text: str, voice_id: str, out_wav: Path, cfg: TTSConfig) -> None:
        if not voice_id:
            raise RuntimeError("piper requires tts.voice_id to be a path to a .onnx voice model.")
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["piper", "--model", voice_id, "--output_file", str(out_wav)]
        proc = subprocess.run(cmd, input=text, text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"piper failed: {proc.stderr.strip() or proc.stdout.strip()}")


class OpenAIAdapter(TTSEngineAdapter):
    def synthesize(self, *, text: str, voice_id: str, out_wav: Path, cfg: TTSConfig) -> None:
        import requests

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for tts.engine=openai.")
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        url = "https://api.openai.com/v1/audio/speech"
        # OpenAI TTS expects the response_format field for audio output; using the old
        # "format" key yields MP3, which breaks downstream WAV handling.
        body = {
            "model": cfg.model or "gpt-4o-mini-tts",
            "voice": voice_id or "alloy",
            "input": text,
            "response_format": "wav",
        }
        spd = getattr(cfg, "speed", 1.0)
        if spd and float(spd) != 1.0:
            body["speed"] = float(spd)
        resp = requests.post(url, headers={"Authorization": f"Bearer {api_key}"}, json=body, timeout=120)
        resp.raise_for_status()
        out_wav.write_bytes(resp.content)


class EdgeTTSAdapter(TTSEngineAdapter):
    def synthesize(self, *, text: str, voice_id: str, out_wav: Path, cfg: TTSConfig) -> None:
        try:
            import asyncio

            import edge_tts  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError("edge_tts requires the edge-tts Python package.") from e

        if not voice_id:
            raise RuntimeError("edge_tts requires tts.voice_id like 'en-US-GuyNeural'.")

        out_wav.parent.mkdir(parents=True, exist_ok=True)

        def _edge_tts_supports_output_format() -> bool:
            try:
                return "output_format" in inspect.signature(edge_tts.Communicate).parameters
            except Exception:
                return False

        def _ffmpeg_convert_to_wav(src: Path, dst: Path) -> None:
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise RuntimeError(
                    "FFmpeg is required to convert Edge TTS output to WAV on this setup. "
                    "Install ffmpeg and ensure `ffmpeg` is on PATH."
                )
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                str(src),
                "-ac",
                "1",
                "-ar",
                str(int(cfg.sample_rate_hz)),
                str(dst),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                stderr = (proc.stderr or "").strip()
                raise RuntimeError(f"ffmpeg failed converting audio.\nCommand: {' '.join(cmd)}\n{stderr}")

        def _run_coro_sync(coro: "asyncio.Future[None] | asyncio.coroutines.CoroWrapper | object") -> None:
            # `asyncio.run()` fails if we're already inside an event loop (e.g. UI contexts).
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(coro)  # type: ignore[arg-type]
                return

            exc: BaseException | None = None

            def _thread_main() -> None:
                nonlocal exc
                loop = asyncio.new_event_loop()
                try:
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(coro)  # type: ignore[arg-type]
                except BaseException as e:
                    exc = e
                finally:
                    try:
                        loop.close()
                    except Exception:
                        pass

            t = threading.Thread(target=_thread_main, daemon=True)
            t.start()
            t.join()
            if exc:
                raise exc

        async def _run() -> None:
            tmp: Path | None = None
            try:
                if _edge_tts_supports_output_format():
                    # Newer edge-tts supports WAV/PCM directly, but it may not match our desired sample rate.
                    if int(cfg.sample_rate_hz) == 24_000:
                        communicate = edge_tts.Communicate(
                            text=text,
                            voice=voice_id,
                            output_format="riff-24khz-16bit-mono-pcm",
                        )
                        await communicate.save(str(out_wav))
                        return

                    tmp = Path(tempfile.mkstemp(suffix=".wav", prefix="pmn_edge_")[1])
                    communicate = edge_tts.Communicate(
                        text=text,
                        voice=voice_id,
                        output_format="riff-24khz-16bit-mono-pcm",
                    )
                    await communicate.save(str(tmp))
                    _ffmpeg_convert_to_wav(tmp, out_wav)
                    return

                # Older edge-tts: no output_format. Save whatever it produces (typically MP3) and convert.
                tmp = Path(tempfile.mkstemp(suffix=".mp3", prefix="pmn_edge_")[1])
                communicate = edge_tts.Communicate(text=text, voice=voice_id)
                await communicate.save(str(tmp))
                _ffmpeg_convert_to_wav(tmp, out_wav)
            finally:
                if tmp is not None:
                    try:
                        tmp.unlink(missing_ok=True)
                    except Exception:
                        pass

        _run_coro_sync(_run())


def synthesize_cached(
    *,
    text: str,
    voice_id: str,
    cfg: TTSConfig,
    cache_dir: Path,
    out_wav: Path,
) -> TTSResult:
    adapter = _adapter(cfg.engine)
    cache_dir = cache_dir / "tts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _tts_cache_key(cfg.engine, voice_id, cfg.sample_rate_hz, text)
    cached = cache_dir / f"{key}.wav"

    if cached.exists():
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, out_wav)
        return TTSResult(out_wav, _wav_duration_ms(out_wav))

    chunks = _split_text(text, max_chars=500)
    if len(chunks) == 1:
        adapter.synthesize(text=text, voice_id=voice_id, out_wav=out_wav, cfg=cfg)
    else:
        tmp_dir = cache_dir / f"tmp_{key}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        parts: list[Path] = []
        for i, chunk in enumerate(chunks, start=1):
            p = tmp_dir / f"part_{i:03d}.wav"
            adapter.synthesize(text=chunk, voice_id=voice_id, out_wav=p, cfg=cfg)
            parts.append(p)
        _concat_wavs(parts, out_wav)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    _normalize_wav_inplace(out_wav, target_dbfs=-18.0)
    shutil.copyfile(out_wav, cached)
    return TTSResult(out_wav, _wav_duration_ms(out_wav))


def _adapter(engine: TTSEngine) -> TTSEngineAdapter:
    if engine == "edge_tts":
        return EdgeTTSAdapter()
    if engine == "piper":
        return PiperAdapter()
    if engine == "openai":
        return OpenAIAdapter()
    raise NotImplementedError(f"TTS engine not wired yet: {engine}")


def _tts_cache_key(engine: str, voice_id: str, sample_rate_hz: int, text: str) -> str:
    h = hashlib.sha256()
    h.update(engine.encode("utf-8"))
    h.update(b"\0")
    h.update(voice_id.encode("utf-8"))
    h.update(b"\0")
    h.update(str(sample_rate_hz).encode("utf-8"))
    h.update(b"\0")
    h.update(text.encode("utf-8"))
    return h.hexdigest()


_SENT_SPLIT = re.compile(r"(?<=[.!?])\\s+")


def _split_text(text: str, *, max_chars: int) -> list[str]:
    text = (text or "").strip()
    if not text:
        return [""]
    if len(text) <= max_chars:
        return [text]

    sentences = _SENT_SPLIT.split(text)
    chunks: list[str] = []
    buf = ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if not buf:
            buf = s
            continue
        if len(buf) + 1 + len(s) <= max_chars:
            buf = buf + " " + s
        else:
            chunks.append(buf)
            buf = s
    if buf:
        chunks.append(buf)
    return chunks or [text]


def _wav_duration_ms(path: Path) -> int:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    return int(round((frames / float(rate)) * 1000.0))


def _concat_wavs(parts: list[Path], out_path: Path) -> None:
    if not parts:
        raise ValueError("No wav parts to concatenate.")
    with wave.open(str(parts[0]), "rb") as wf0:
        params = wf0.getparams()
        frames = [wf0.readframes(wf0.getnframes())]
    for p in parts[1:]:
        with wave.open(str(p), "rb") as wf:
            if wf.getparams()[:3] != params[:3]:
                raise RuntimeError("WAV parts have mismatched format (channels/samplewidth/framerate).")
            frames.append(wf.readframes(wf.getnframes()))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as out:
        out.setparams(params)
        for data in frames:
            out.writeframes(data)


def _normalize_wav_inplace(path: Path, *, target_dbfs: float) -> None:
    with wave.open(str(path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sw != 2:
        return
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    if audio.size == 0:
        return
    rms = float(np.sqrt(np.mean(np.square(audio))))
    if rms <= 1e-6:
        return
    current_dbfs = 20.0 * float(np.log10(rms / 32768.0))
    gain_db = target_dbfs - current_dbfs
    gain = float(10.0 ** (gain_db / 20.0))
    scaled = np.clip(audio * gain, -32768.0, 32767.0).astype(np.int16)
    out_frames = scaled.tobytes()

    with wave.open(str(path), "wb") as out:
        out.setnchannels(nch)
        out.setsampwidth(sw)
        out.setframerate(rate)
        out.writeframes(out_frames)
