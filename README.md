# YouTube → Timed Lyrics

> Perfectly-timed lyrics from any YouTube URL, powered by **Modal GPU** and **Genius API**.

Downloads audio from a YouTube URL, fetches the official lyrics from Genius, transcribes the audio with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on a cloud GPU via [Modal](https://modal.com), and aligns the transcription to the real lyrics — producing clean `.srt` subtitle files with accurate timestamps. Supports both **line-level** and **word-by-word** timed lyrics.

---

## How It Works

```
YouTube URL
    │
    ▼
┌──────────────────────┐
│  1. yt-dlp (local)   │  Downloads audio as MP3
└──────────┬───────────┘
           │
┌──────────▼───────────┐
│  2. Genius API       │  Fetches official song metadata & lyrics
└──────────┬───────────┘
           │
┌──────────▼───────────┐
│  3. Modal GPU (T4)   │  Transcribes audio with faster-whisper
│     + Alignment      │  Aligns Whisper output to Genius lyrics
└──────────┬───────────┘
           │
           ▼
   Artist - Song/
   ├── video_id.mp3
   ├── lyrics.txt
   ├── video_id_word_lyrics.srt   ← word-by-word (with --words)
   └── video_id_line_lyrics.srt   ← line-level timed lyrics
```

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/yt-timed-lyrics.git
cd yt-timed-lyrics
uv sync
```

### 2. Patch upstream dependency

`lyricsgenius` uses `typing.Self` which requires Python 3.11+. If you're on Python 3.10, run:

```bash
uv run python scripts/patch_lyricsgenius.py
```

### 3. Configure `.env`

```bash
cp .env.example .env
```

| Key | Default | Description / Where to get it |
|-----|---------|-------------------------------|
| `USE_MODAL` | `false` | Set to `true` to use Modal cloud GPU; `false` for local CPU/GPU execution |
| `WHISPER_MODEL` | `base` | Local Whisper model (`tiny`, `base`, `small`, `medium`, `large-v3`) |
| `WHISPER_DEVICE` | `cpu` | Local execution device (`cpu`, `cuda`, `auto`) |
| `CPU_THREADS` | auto (`os.cpu_count()`) | Multi-threading core count for CTranslate2 / Whisper on Mac |
| `GENIUS_API_KEY` | — | [genius.com/api-clients](https://genius.com/api-clients) |
| `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` | — | [modal.com/settings](https://modal.com/settings) (Required only if `USE_MODAL=true`) |



### 4. Run

**Interactive mode** — just launch it:

```bash
uv run cli.py
```

```
  ╭─────────────────────────────────────╮
  │   YouTube → Timed Lyrics Pipeline   │
  ╰─────────────────────────────────────╯

  Paste a YouTube URL: _
```

**Direct mode** — pass the URL as an argument:

```bash
uv run cli.py https://www.youtube.com/watch?v=oTwVce9eWb4
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--local` | default | Force local CPU/GPU execution using `faster-whisper` (bypasses Modal). |
| `--modal` | off | Force cloud GPU execution via Modal serverless GPU. |
| `--lang` | `en` | Language code for Whisper (`en`, `es`, `ja`, etc.). Use `auto` for auto-detection. |
| `--words` | off | Also generate a word-by-word timed lyrics SRT (`*_word_lyrics.srt`). |

```bash
# Force local execution (default if USE_MODAL=false)
uv run cli.py fetch <URL> --local

# Force Modal cloud GPU execution
uv run cli.py fetch <URL> --modal

# Auto-detect language locally
uv run cli.py fetch <URL> --lang auto
```

> **Note:** The Whisper model (~3GB) is cached in a Modal Volume on first run. Subsequent runs load instantly from cache.

## Project Structure

```
./
├── cli.py                # TUI entry point (interactive or direct)
├── downloader.py         # Local download + Genius lyrics fetch
├── transcriber.py        # Modal GPU transcription + alignment
├── scripts/
│   └── patch_lyricsgenius.py
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

## Tech Stack

| Component | Role |
|-----------|------|
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | YouTube audio download |
| [Genius API](https://docs.genius.com) | Official lyrics & metadata |
| [Modal](https://modal.com) | Serverless GPU compute |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Speech-to-text (large-v3) |
| [thefuzz](https://github.com/seatgeek/thefuzz) | Fuzzy string matching for alignment |

## License

MIT
