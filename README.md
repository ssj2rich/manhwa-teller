## private_manga_narrator

Local-first pipeline to turn manhwa/manga chapters into an accessible narration timeline:

- ingest → segment-panels → detect-text → ocr → analyze → write-script → tts → render-audio → render-video

This repo is designed to be resumable: each stage records state in SQLite so you can re-run steps without repeating earlier work.

