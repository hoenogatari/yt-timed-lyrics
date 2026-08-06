# YouTube → Timed Lyrics & UGC Masked Captions

> Automated timed lyrics generator from YouTube URLs and 3D depth-of-field masked UGC video captioning pipeline.

This repository provides a unified suite for:
1. **YouTube Timed Lyrics (`fetch`)**: Downloads YouTube audio, fetches official Genius lyrics, transcribes with Whisper (Local MLX / CPU / Modal GPU), and aligns line-level and word-level SRTs.
2. **UGC Masked Subtitles (`ugc-mask`)**: Generates 3D depth-of-field video captions where subtitles dynamically place behind moving human subjects using SAM-2 / rembg segmentation and two-pass sandwich compositing.

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/hoenogatari/yt-timed-lyrics.git
cd yt-timed-lyrics
uv sync
```

### 2. Configure `.env`

```bash
cp .env.example .env
```

| Key | Default | Description |
|-----|---------|-------------|
| `USE_MODAL` | `false` | Set to `true` for Modal cloud GPU execution |
| `USE_MLX` | `false` | Set to `true` for local Apple Silicon GPU acceleration |
| `WHISPER_MODEL` | `base` | Local Whisper model (`tiny`, `base`, `small`, `medium`, `large-v3`) |
| `GENIUS_API_KEY` | — | Genius API key ([genius.com/api-clients](https://genius.com/api-clients)) |

---

## Usage & Commands

### 1. YouTube Timed Lyrics (`fetch`)

```bash
# Interactive mode
uv run cli.py

# Direct URL fetch (local execution)
uv run cli.py fetch https://www.youtube.com/watch?v=oTwVce9eWb4 --local --words

# Cloud GPU execution via Modal
uv run cli.py fetch https://www.youtube.com/watch?v=oTwVce9eWb4 --modal
```

### 2. UGC Masked Video Captions (`ugc-mask`)

```bash
# Generate ASS subtitle files with mask-aware positioning
uv run cli.py ugc-mask videos/my_reel.mp4 --style 2

# Burn subtitles into final composited video (sandwich effect)
uv run cli.py ugc-mask videos/my_reel.mp4 --style 3 --burn --color yellow
```

---

## Project Structure

```
yt-lyrics/
├── pyproject.toml              # Package configuration & dependencies
├── README.md                   # Project documentation
├── ARCHITECTURE.md             # Architecture & data flow guide
├── cli.py                      # CLI entry point shim
├── scripts/                    # Helper scripts
│   ├── merge_srt.py            # SRT block merging utility
│   └── patch_lyricsgenius.py   # Upstream compatibility patch
├── tests/                      # Automated unit test suite
│   ├── test_srt.py
│   ├── test_impact_analyzer.py
│   └── test_subtitle_engine.py
└── src/
    └── yt_timed_lyrics/
        ├── cli/                # Command line interface & subparsers
        ├── lyrics/             # YouTube downloader & Genius API
        ├── mlx/                # Apple Silicon MLX local speech-to-text backend
        ├── modal/              # Modal cloud GPU backend (Whisper & SAM-2)
        ├── subtitles/          # SRT parsing, NLP impact scoring & ASS styling
        ├── transcriber/        # Unified speech-to-text orchestration interface
        └── video/              # rembg masker, color extraction & compositor
```

---

## Running Tests

Run the unit test suite with `pytest`:

```bash
uv run pytest
```

---

## License

MIT
