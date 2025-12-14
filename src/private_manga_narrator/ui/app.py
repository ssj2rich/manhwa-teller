from __future__ import annotations

from pathlib import Path

import streamlit as st

from private_manga_narrator.config import load_config
from private_manga_narrator.db import Database
from private_manga_narrator.pipeline.render_audio import render_chapter_audio
from private_manga_narrator.pipeline.render_video import render_chapter_video
from private_manga_narrator.tts.tts_engine import synthesize_cached


def main() -> None:
    st.set_page_config(page_title="Private Manga Narrator", layout="wide")
    st.title("Private Manga Narrator")

    cfg_path = Path(st.sidebar.text_input("Config path", value="config.yaml"))
    if not cfg_path.exists():
        st.error(f"Config not found: {cfg_path}")
        return
    cfg = load_config(cfg_path)
    db = Database(cfg.storage.sqlite_path)
    db.init()

    chapters = db.query_all("SELECT chapter_id, series, volume, chapter FROM chapters ORDER BY created_at DESC;")
    if not chapters:
        st.info("No chapters yet. Run `pmn ingest ...` first.")
        return

    chapter_labels = {
        c["chapter_id"]: f'{c["chapter_id"]} ({c["series"]} v{c["volume"]} ch{c["chapter"]})' for c in chapters
    }
    chapter_id = st.sidebar.selectbox("Chapter", options=list(chapter_labels.keys()), format_func=lambda k: chapter_labels[k])

    shots = db.query_all(
        "SELECT shot_id, image_path, ocr_text, narration, audio_path, duration_ms "
        "FROM shots WHERE chapter_id=? ORDER BY shot_id ASC;",
        (chapter_id,),
    )
    if not shots:
        st.info("No shots yet. Run `pmn segment-panels ...` first.")
        return

    st.sidebar.subheader("Actions")
    if st.sidebar.button("Save narration edits"):
        edited = st.session_state.get("shots_editor")
        if edited is not None:
            for row in edited:
                db.execute("UPDATE shots SET narration=? WHERE shot_id=?;", (row.get("narration") or "", row["shot_id"]))
            st.success("Saved.")

    st.sidebar.markdown("---")
    st.sidebar.write("TTS")
    voice_id = st.sidebar.text_input("Voice ID", value=cfg.tts.voice_id)
    regen_selected = st.sidebar.button("Regenerate audio for selected")
    regen_chapter_audio = st.sidebar.button("Regenerate chapter WAV+SRT")
    regen_chapter_video = st.sidebar.button("Regenerate chapter MP4 (static)")

    st.sidebar.markdown("---")
    output_root = Path(shots[0]["image_path"]).parent.parent
    final_wav = output_root / "final" / f"{chapter_id}.wav"
    if final_wav.exists():
        st.sidebar.audio(final_wav.read_bytes())

    cols = ["shot_id", "ocr_text", "narration"]
    editor_data = [{k: (s.get(k) or "") for k in cols} for s in shots]
    edited_rows = st.data_editor(
        editor_data,
        key="shots_editor",
        use_container_width=True,
        num_rows="fixed",
        column_config={
            "shot_id": st.column_config.TextColumn(disabled=True),
            "ocr_text": st.column_config.TextColumn(disabled=True),
            "narration": st.column_config.TextColumn(),
        },
    )

    selected_id = st.selectbox("Preview panel", options=[s["shot_id"] for s in shots])
    selected = next(s for s in shots if s["shot_id"] == selected_id)
    img_path = Path(selected["image_path"])
    if img_path.exists():
        st.image(str(img_path), caption=selected_id, use_container_width=True)

    if regen_selected:
        selected_ids = {row["shot_id"] for row in edited_rows if (row.get("narration") or "").strip()}
        audio_dir = Path(shots[0]["image_path"]).parent.parent / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        for sid in selected_ids:
            row = next(s for s in shots if s["shot_id"] == sid)
            narration = next(r for r in edited_rows if r["shot_id"] == sid).get("narration") or ""
            out_wav = audio_dir / f"{sid}.wav"
            res = synthesize_cached(
                text=narration,
                voice_id=voice_id,
                cfg=cfg.tts,
                cache_dir=cfg.storage.cache_dir,
                out_wav=out_wav,
            )
            db.execute(
                "UPDATE shots SET narration=?, audio_path=?, duration_ms=?, status=? WHERE shot_id=?;",
                (narration, str(out_wav), int(res.duration_ms), "tts_done", sid),
            )
        st.success(f"Regenerated {len(selected_ids)} audio files.")

    if regen_chapter_audio:
        render_chapter_audio(db, cfg, chapter_id=chapter_id, force=True)
        st.success("Regenerated chapter WAV+SRT.")

    if regen_chapter_video:
        render_chapter_video(db, cfg, chapter_id=chapter_id, force=True, burn_subs=False)
        st.success("Regenerated chapter MP4.")


if __name__ == "__main__":
    main()
