"""CLI command implementation for fetching YouTube audio and generating timed lyrics SRT."""

import os
import logging
from typing import Optional

from yt_timed_lyrics.lyrics import download
from yt_timed_lyrics.transcriber import transcribe
from yt_timed_lyrics.meta import build_fetch_meta, write_metadata

logger = logging.getLogger("yt_timed_lyrics.cli.fetch")


def run_fetch_pipeline(
    url: str,
    lang: str = "en",
    word_level: bool = False,
    use_modal: Optional[bool] = None,
    use_mlx: Optional[bool] = None,
):
    """Execute YouTube audio download → transcription → SRT generation pipeline."""
    logger.info("Starting YouTube fetch pipeline for: %s", url)
    try:
        mp3_path, target_dir, lyrics, dl_meta = download(url)
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        return

    with open(mp3_path, "rb") as f:
        audio_bytes = f.read()
    logger.info("Audio ready — %.2f MB", len(audio_bytes) / 1024 / 1024)

    if lyrics:
        lyrics_path = os.path.join(target_dir, "lyrics.txt")
        with open(lyrics_path, "w", encoding="utf-8") as f:
            f.write(lyrics)
        logger.info("Saved Genius lyrics → %s", lyrics_path)
    else:
        logger.warning("No Genius lyrics found — using raw Whisper transcription.")

    result = transcribe(audio_bytes, lyrics, lang, word_level, use_modal=use_modal, use_mlx=use_mlx)

    trans_meta = result.pop("_meta", {})
    captions = {"lines_srt": result["lines"]}
    if "words" in result:
        captions["words_srt"] = result["words"]

    video_id = os.path.splitext(os.path.basename(mp3_path))[0]
    line_srt_name = f"{video_id}_line_lyrics.srt"
    srt_path = os.path.join(target_dir, line_srt_name)
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(result["lines"])

    word_srt_name = None
    if "words" in result:
        word_srt_name = f"{video_id}_word_lyrics.srt"
        words_srt_path = os.path.join(target_dir, word_srt_name)
        with open(words_srt_path, "w", encoding="utf-8") as f:
            f.write(result["words"])

    output_files = {
        "mp3": os.path.basename(mp3_path),
        "line_srt": line_srt_name,
    }
    if word_srt_name:
        output_files["word_srt"] = word_srt_name
    if lyrics:
        output_files["lyrics_txt"] = "lyrics.txt"

    meta = build_fetch_meta(
        url=url,
        lang=lang or "auto",
        word_level=word_level,
        use_modal=use_modal,
        use_mlx=use_mlx,
        youtube_info=dl_meta.get("youtube"),
        genius_info=dl_meta.get("genius"),
        transcription_info=trans_meta,
        captions=captions,
        output_files=output_files,
    )
    write_metadata(target_dir, meta)

    logger.info("✅ Done! Timed lyrics saved → %s", srt_path)
    print(f"\n  ✅ Output: {target_dir}/")
    print(f"     ├── {os.path.basename(mp3_path)}")
    if lyrics:
        print(f"     ├── lyrics.txt")
    if word_srt_name:
        print(f"     ├── {word_srt_name}")
    print(f"     ├── {line_srt_name}")
    print(f"     └── meta.json\n")
