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


def run_pipeline(url: str, lang: str = "en", word_level: bool = False, use_modal: bool | None = None, use_mlx: bool | None = None):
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

    # 2. Transcribe (Local MLX, Local CPU, or Modal GPU)
    result = transcriber.transcribe(audio_bytes, lyrics, lang, word_level, use_modal=use_modal, use_mlx=use_mlx)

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


def run_ugc_pipeline(
    video_path: str,
    style: int = 1,
    font_dir: str | None = None,
    font_name: str = "Inter",
    base_color: str | None = None,
    impact_color: str | None = "yellow",
    burn: bool = False,
    use_modal: bool | None = None,
    use_mlx: bool | None = None,
):
    """Execute the UGC masked subtitle pipeline."""
    log = logging.getLogger("yt-timed-lyrics")
    
    if not os.path.exists(video_path):
        log.error(f"Video file not found: {video_path}")
        return
        
    import transcriber
    import masker
    import color_extractor
    import compositor
    import subtitle_engine
    from moviepy import VideoFileClip
    
    import time
    import shutil
    
    # Setup directories
    video_dir = os.path.dirname(os.path.abspath(video_path))
    cache_dir = os.path.join(video_dir, ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    
    basename = os.path.basename(video_path)
    safe_basename = os.path.splitext(basename)[0]
    
    # Standard procedure for creating organized output folders
    timestamp = int(time.time())
    out_dir = os.path.join(video_dir, f"{timestamp}_{safe_basename}")
    os.makedirs(out_dir, exist_ok=True)
    
    audio_path = os.path.join(cache_dir, basename + ".mp3")
    srt_path = os.path.join(cache_dir, basename + ".srt")
    mask_path = os.path.join(cache_dir, basename + "_mask.mp4")
    
    # We will output ASS files directly to the organized folder
    ass_path = os.path.join(out_dir, f"{safe_basename}.ass")
    
    # Extract audio for whisper
    if not os.path.exists(audio_path):
        log.info("Extracting audio from video for transcription...")
        clip = VideoFileClip(video_path)
        clip.audio.write_audiofile(audio_path, logger=None)
        clip.close()
    
    # Get word-level SRT from Whisper
    if not os.path.exists(srt_path):
        log.info("Transcribing audio for word-level timestamps...")
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()
        result = transcriber.transcribe(audio_bytes, None, None, True, use_modal=use_modal, use_mlx=use_mlx)
        
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(result.get("words", result.get("lines")))
    else:
        log.info("Using cached transcription from .cache...")
        
    # Get subject tracking mask (Local or Modal SAM 2)
    if not os.path.exists(mask_path):
        with open(video_path, "rb") as f:
            video_bytes = f.read()

        if use_modal:
            log.info("Sending video to Modal for SAM tracking...")
            import modal
            modal.enable_output()
            with masker.app.run():
                mask_bytes = masker.generate_mask_video.remote(video_bytes)
        else:
            log.info("Running ultra-fast local subject segmentation on Mac...")
            try:
                mask_bytes = masker.generate_mask_video_fast(video_bytes)
            except Exception as exc_fast:
                log.warning("Fast segmentation failed (%s), falling back to SAM 2...", exc_fast)
                mask_bytes = masker.generate_mask_video.local(video_bytes)

        with open(mask_path, "wb") as f:
            f.write(mask_bytes)
    else:
        log.info("Using cached SAM mask track from .cache...")
        
    def parse_color_str(color_name: str) -> tuple[int, int, int] | None:
        if not color_name: return None
        cmap = {"yellow": (255, 255, 0), "white": (255, 255, 255), "black": (0, 0, 0), "red": (255, 0, 0), "cyan": (0, 255, 255), "green": (0, 255, 0)}
        clean = color_name.lower().strip()
        if clean in cmap: return cmap[clean]
        if clean.startswith("#") and len(clean) == 7:
            return (int(clean[1:3], 16), int(clean[3:5], 16), int(clean[5:7], 16))
        return None

    # Handle Base Color (fill)
    parsed_base = parse_color_str(base_color)
    if parsed_base:
        log.info(f"Using forced base color: {base_color} {parsed_base}")
        colors = {"fill_color": parsed_base, "stroke_color": (0, 0, 0)}
    else:
        log.info("Extracting dominant video colors...")
        colors = color_extractor.get_subtitle_colors(video_path)

    # Handle Impact Color
    parsed_impact = parse_color_str(impact_color)
    
    # Get video dimensions and FPS for subtitle engine
    probe_clip = VideoFileClip(video_path)
    video_w, video_h = probe_clip.size
    video_fps = probe_clip.fps or 30
    probe_clip.close()
    
    # Generate styled .ass subtitles (word grouping + mask-aware positioning)
    bg_ass_path = ass_path.replace(".ass", "_bg.ass")
    fg_ass_path = ass_path.replace(".ass", "_fg.ass")
    
    # Force regenerate ASS to respect style changes
    log.info(f"Generating styled ASS subtitles (Mode {style})...")
    paths = subtitle_engine.generate_ass_from_srt(
        srt_path=srt_path,
        mask_video_path=mask_path,
        output_ass_path=ass_path,
        video_w=video_w,
        video_h=video_h,
        video_fps=video_fps,
        fill_color=colors["fill_color"],
        stroke_color=colors["stroke_color"],
        impact_color=parsed_impact,
        font_pool=[font_name],
        style_mode=style,
    )
    bg_ass_path = paths.get("bg_ass")
    fg_ass_path = paths.get("fg_ass")
    
    # Copy original video into output folder for completeness
    out_video_path = os.path.join(out_dir, basename)
    if not os.path.exists(out_video_path):
        shutil.copy2(video_path, out_video_path)
    
    if burn:
        # Composite! (FFmpeg ASS burn-in → MoviePy mask overlay)
        burned_path = os.path.join(out_dir, f"{safe_basename}_ugc_style{style}_burned.mp4")
        log.info(f"Burning subtitles to final video with colors: Fill {colors['fill_color']}, Stroke {colors['stroke_color']}...")
        compositor.composite_ugc_video(video_path, mask_path, bg_ass_path, fg_ass_path, burned_path, colors, font_dir)
        log.info(f"✅ Burned UGC Video ready at: {burned_path}")
    else:
        log.info("Skipping intensive burn-in process (--burn not provided).")
        
    log.info(f"📂 Output files organized in: {out_dir}")



def main():
    load_dotenv()
    setup_logging()
    setup_modal_env()

    parser = argparse.ArgumentParser(
        description="YouTube → timed lyrics pipeline",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--mlx", action="store_true", help="Force local Apple Silicon MLX execution")
    mode_group.add_argument("--modal", action="store_true", help="Force cloud GPU execution via Modal")
    mode_group.add_argument("--local", action="store_true", help="Force local CPU/GPU execution (no Modal)")

    subparsers = parser.add_subparsers(dest="command")

    # Command: fetch (Original functionality)
    fetch_parser = subparsers.add_parser("fetch", help="Fetch YouTube audio and transcribe")
    fetch_parser.add_argument("url", nargs="?", default=None, help="YouTube URL to process")
    fetch_parser.add_argument("--lang", default="en", help="Language code for Whisper")
    fetch_parser.add_argument("--words", action="store_true", help="Generate word-level SRT")
    fetch_mode = fetch_parser.add_mutually_exclusive_group()
    fetch_mode.add_argument("--mlx", action="store_true", help="Force local Apple Silicon MLX execution")
    fetch_mode.add_argument("--modal", action="store_true", help="Force cloud GPU execution via Modal")
    fetch_mode.add_argument("--local", action="store_true", help="Force local CPU/GPU execution (no Modal)")
    
    # Command: ugc-mask
    ugc_parser = subparsers.add_parser("ugc-mask", help="Generate masked UGC subtitles")
    ugc_parser.add_argument("video", help="Local video file path")
    ugc_parser.add_argument("--style", type=int, default=2, choices=[1, 2, 3], help="Style mode (1: Karaoke, 2: Impact Background, 3: Italic Impact)")
    ugc_parser.add_argument("--font-dir", type=str, default=None, help="Path to local font directory")
    ugc_parser.add_argument("--font", type=str, default="Inter", help="Font family to use (default: Inter)")
    ugc_parser.add_argument("--color", type=str, default=None, dest="base_color", help="Base subtitle color (e.g. 'white', 'yellow', '#FFFFFF'). Defaults to auto-extracted color.")
    ugc_parser.add_argument("--impact-color", type=str, default="yellow", help="Color for impact words (default: yellow)")
    ugc_parser.add_argument("--burn", action="store_true", help="Burn subtitles into a final composited video (compute intensive)")
    ugc_mode = ugc_parser.add_mutually_exclusive_group()
    ugc_mode.add_argument("--mlx", action="store_true", help="Force local Apple Silicon MLX execution")
    ugc_mode.add_argument("--modal", action="store_true", help="Force cloud GPU execution via Modal")
    ugc_mode.add_argument("--local", action="store_true", help="Force local CPU/GPU execution (no Modal)")

    args = parser.parse_args()

    use_modal = None
    use_mlx = None
    if getattr(args, "mlx", False):
        use_mlx = True
        use_modal = False
    elif getattr(args, "modal", False):
        use_modal = True
        use_mlx = False
    elif getattr(args, "local", False):
        use_modal = False
        use_mlx = False

    if args.command == "ugc-mask":
        run_ugc_pipeline(
            args.video, 
            style=args.style, 
            font_dir=args.font_dir, 
            font_name=args.font,
            base_color=args.base_color,
            impact_color=args.impact_color,
            burn=args.burn,
            use_modal=use_modal,
            use_mlx=use_mlx,
        )
    elif args.command == "fetch":
        url = args.url if args.url else prompt_url()
        lang = None if args.lang == "auto" else args.lang
        run_pipeline(url, lang=lang, word_level=args.words, use_modal=use_modal, use_mlx=use_mlx)
    else:
        # Default interactive
        url = prompt_url()
        run_pipeline(url, lang="en", word_level=False, use_modal=use_modal)


if __name__ == "__main__":
    main()
