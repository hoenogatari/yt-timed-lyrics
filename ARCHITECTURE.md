# Architecture & Technical Reference

This document outlines the package architecture of `yt-timed-lyrics`, its core subpackages, and data flows for both YouTube timed lyrics alignment and 3D depth-of-field UGC video captioning.

---

## High-Level Architecture Overview

The codebase is structured under `src/yt_timed_lyrics/` into five clean domain modules:

```
src/yt_timed_lyrics/
├── cli/                # Command-line entry points & subcommands
├── lyrics/             # YouTube metadata extraction & Genius lyrics fetching
├── mlx/                # Apple Silicon MLX local speech-to-text backend
├── modal/              # Modal cloud GPU backend (Whisper transcription & SAM-2 masking)
├── subtitles/          # SRT parsing, NLTK linguistic impact scoring, ASS styling engine
├── transcriber/        # Unified speech-to-text orchestration interface
└── video/              # Subject segmentation (rembg), color extraction, sandwich compositing
```

---

## Data Pipelines

### 1. YouTube Timed Lyrics Pipeline (`fetch`)

```
YouTube URL
   │
   ▼
[lyrics.downloader]
   ├─► yt-dlp ──► MP3 Audio
   └─► Genius API ──► Lyric Text
   │
   ▼
[transcriber]
   ├─► MLX / faster-whisper / Modal GPU ──► Word Timestamps
   └─► Alignment Engine ──► Aligned SRT (line & word-level)
```

1. **Extraction**: `yt-dlp` extracts the audio stream as `.mp3`.
2. **Lyric Fetch**: `lyricsgenius` cleans video titles and retrieves official song lyrics.
3. **Speech-to-Text**: Whisper generates word-level timestamps on local Apple Silicon (MLX), CPU/CUDA (`faster-whisper`), or Modal serverless GPU (`large-v3`).
4. **Alignment**: Fuzzy matcher aligns official lyrics against Whisper word timing to produce accurate line and word-level `.srt` files.

---

### 2. UGC Masked Captions Pipeline (`ugc-mask`)

```
Input Video (.mp4)
   │
   ├─► [transcriber] ──► Word-level SRT
   ├─► [video.masker] ──► Subject B&W Mask (mask.mp4)
   └─► [video.color_extractor] ──► Color Palette
   │
   ▼
[subtitles.ass_engine] + [subtitles.impact_analyzer]
   ├─► NLTK POS Tagging & Silence Pause Scoring ──► Impact Emphasis Words
   ├─► Quadrant Mask Analysis ──► Occlusion Prevention Coordinates
   └─► Styled SubStation Alpha Generation ──► bg.ass & fg.ass
   │
   ▼
[video.compositor] (Two-Pass Sandwich Composite)
   ├─► Pass 1: Burn bg.ass on base video (FFmpeg)
   ├─► Pass 2: Overlay masked subject over background text (MoviePy)
   └─► Pass 3: Burn fg.ass on composited frame ──► Final 3D Video
```

1. **Segmentation (`video.masker`)**: Runs fast local `rembg` (Apple Silicon/CPU) or remote SAM-2 on Modal GPU to isolate human subjects to a black-and-white mask video.
2. **Color Palette (`video.color_extractor`)**: Samples video frame luminance and clusters HSV colors to calculate dynamic contrast text fill and stroke colors.
3. **Linguistic Salience (`subtitles.impact_analyzer`)**: Uses NLTK POS-tagging and uncapped silence padding heuristics to score and identify high-emphasis "impact words".
4. **Placement (`subtitles.ass_engine`)**: Evaluates mask video quadrants to place text in open spaces and renders styled `.ass` files.
5. **Sandwich Compositing (`video.compositor`)**: Bakes background text, overlays the human subject mask, and burns foreground text to render a 3D depth-of-field video caption effect.
