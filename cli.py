"""cli.py — Backward-compatible CLI entry point shim for yt-timed-lyrics.

Delegates execution to yt_timed_lyrics.cli.main.
"""

from yt_timed_lyrics.cli.main import main

if __name__ == "__main__":
    main()
