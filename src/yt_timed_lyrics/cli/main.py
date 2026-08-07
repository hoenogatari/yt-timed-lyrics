"""CLI main entry point for yt-timed-lyrics."""

import os
import sys
import logging
import argparse
from dotenv import load_dotenv

from yt_timed_lyrics.cli.fetch import run_fetch_pipeline
from yt_timed_lyrics.cli.ugc_mask import run_ugc_pipeline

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
    """Load Modal credentials and config from .env into environment."""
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


def main():
    load_dotenv()
    setup_logging()
    setup_modal_env()

    parser = argparse.ArgumentParser(
        description="YouTube → timed lyrics and UGC video caption pipeline",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--mlx", action="store_true", help="Force local Apple Silicon MLX execution")
    mode_group.add_argument("--modal", action="store_true", help="Force cloud GPU execution via Modal")
    mode_group.add_argument("--local", action="store_true", help="Force local CPU/GPU execution (no Modal)")

    subparsers = parser.add_subparsers(dest="command")

    # Command: fetch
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
    ugc_parser.add_argument("--style", type=int, default=3, choices=[1, 2, 3], help="Style mode (1: Karaoke, 2: Impact Background, 3: Italic Impact)")
    ugc_parser.add_argument("--preset", type=str, default=None, help="Style preset name (e.g. italic_impact, karaoke, neon_cyber)")
    ugc_parser.add_argument("--font-dir", type=str, default=None, help="Path to local font directory")
    ugc_parser.add_argument("--font", type=str, default=None, help="Font family to use (default: preset or Impact)")
    ugc_parser.add_argument("--color", type=str, default=None, dest="base_color", help="Base subtitle color")
    ugc_parser.add_argument("--impact-color", type=str, default=None, help="Color for impact words")
    ugc_parser.add_argument("--burn", action="store_true", help="Burn subtitles into final composited video")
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
            preset=args.preset,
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
        run_fetch_pipeline(url, lang=lang, word_level=args.words, use_modal=use_modal, use_mlx=use_mlx)
    else:
        # Fallback interactive mode or direct URL argument check
        if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
            url = sys.argv[1]
            run_fetch_pipeline(url, lang="en", word_level=False, use_modal=use_modal, use_mlx=use_mlx)
        else:
            url = prompt_url()
            run_fetch_pipeline(url, lang="en", word_level=False, use_modal=use_modal, use_mlx=use_mlx)


if __name__ == "__main__":
    main()
