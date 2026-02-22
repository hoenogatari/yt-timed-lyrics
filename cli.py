"""cli.py — Lightweight TUI for yt-timed-lyrics.

Usage:
    uv run cli.py                         # interactive — prompts for URL
    uv run cli.py <URL>                   # direct — skips prompt
    uv run cli.py <URL> --lang auto       # auto-detect language
    uv run cli.py <URL> --words           # also generate word-by-word timed lyrics
"""

import os
import sys
import logging
import argparse

from dotenv import load_dotenv

# ── Pretty header ────────────────────────────────────────────────
HEADER = r"""
  ╭─────────────────────────────────────╮
  │   YouTube → Timed Lyrics Pipeline   │
  ╰─────────────────────────────────────╯
"""


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )


def setup_modal_env():
    """Load Modal credentials and config from .env into the environment."""
    for key in ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_GPU"]:
        val = os.getenv(key)
        if val:
            os.environ[key] = val


def prompt_url() -> str:
    """Interactively ask the user for a YouTube URL."""
    print(HEADER)
    while True:
        url = input("  Paste a YouTube URL: ").strip()
        if url:
            return url
        print("  ⚠  Please enter a valid URL.\n")


def run_pipeline(url: str, lang: str = "en", word_level: bool = False):
    """Execute the full download → transcribe → save pipeline."""
    log = logging.getLogger("yt-timed-lyrics")

    import downloader
    import transcriber

    # 1. Download audio + fetch Genius lyrics
    log.info("Starting pipeline for: %s", url)
    try:
        mp3_path, target_dir, lyrics = downloader.download(url)
    except Exception as exc:
        log.error("Download failed: %s", exc)
        return

    with open(mp3_path, "rb") as f:
        audio_bytes = f.read()
    log.info("Audio ready — %.2f MB", len(audio_bytes) / 1024 / 1024)

    # Save Genius lyrics to disk
    if lyrics:
        lyrics_path = os.path.join(target_dir, "lyrics.txt")
        with open(lyrics_path, "w", encoding="utf-8") as f:
            f.write(lyrics)
        log.info("Saved Genius lyrics → %s", lyrics_path)
    else:
        log.warning("No Genius lyrics found — will use raw Whisper transcription.")

    # 2. Transcribe on Modal GPU
    log.info("Sending audio to Modal for GPU transcription…")
    with transcriber.app.run():
        result = transcriber.transcribe.remote(audio_bytes, lyrics, lang, word_level)

    # 3. Save line-level SRT
    video_id = os.path.splitext(os.path.basename(mp3_path))[0]
    line_srt_name = f"{video_id}_line_lyrics.srt"
    srt_path = os.path.join(target_dir, line_srt_name)
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(result["lines"])

    # 4. Save word-level SRT (if requested)
    word_srt_name = None
    if "words" in result:
        word_srt_name = f"{video_id}_word_lyrics.srt"
        words_srt_path = os.path.join(target_dir, word_srt_name)
        with open(words_srt_path, "w", encoding="utf-8") as f:
            f.write(result["words"])

    log.info("✅ Done! Timed lyrics saved → %s", srt_path)
    print(f"\n  ✅ Output: {target_dir}/")
    print(f"     ├── {os.path.basename(mp3_path)}")
    if lyrics:
        print(f"     ├── lyrics.txt")
    if word_srt_name:
        print(f"     ├── {word_srt_name}")
    print(f"     └── {line_srt_name}\n")


def main():
    load_dotenv()
    setup_logging()
    setup_modal_env()

    parser = argparse.ArgumentParser(
        description="YouTube → timed lyrics pipeline",
    )
    parser.add_argument("url", nargs="?", default=None, help="YouTube URL to process")
    parser.add_argument("--lang", default="en", help="Language code for Whisper (default: en, use 'auto' for detection)")
    parser.add_argument("--words", action="store_true", help="Also generate word-by-word timed lyrics SRT")
    args = parser.parse_args()

    # If no URL arg, show TUI prompt
    url = args.url if args.url else prompt_url()
    lang = None if args.lang == "auto" else args.lang

    run_pipeline(url, lang=lang, word_level=args.words)


if __name__ == "__main__":
    main()
