# UGC Dynamic Subtitles - Architecture Reference

This document outlines the high-level architecture of the `yt-timed-lyrics` UGC subtitle project, what each core script does, and how data safely flows from raw video to a final composited multi-layer reel.

## High-Level Data Flow (The `ugc-mask` Pipeline)

When you run `uv run cli.py ugc-mask videos/my_video.mp4`, the data moves through several distinct phases:

1. **Extraction (Initialization)**
   - The `.mp3` audio is extracted. 
   - Whisper transcribes the audio into a highly accurate word-by-word `.srt`.
   - `masker.py` (SAM 2) analyzes the video and cuts out the human speaker, generating a black-and-white `mask.mp4`.
   - `color_extractor.py` scans the video frames to generate dynamic color combinations (unless you override this with `--color` via the CLI).

2. **NLP Analysis & Grouping (`subtitle_engine.py` & `impact_test.py`)** 
   - The SRT is split into small object arrays (`Phrase` and `Word` classes).
   - Our `impact_test.py` NLTK algorithm scans each phrase. It looks at the **grammar** (Adjectives and Nouns get high scores) and the **timing** (words with >0.4s silences padding them get maximum "pause bonus" points). 
   - It returns the precise indices representing the "impact words" of the sentence.

3. **Spatial & Styling Pipeline (`subtitle_engine.py`)**
   - Taking the impact words from NLP, the engine applies your chosen `--style` Mode (e.g. Mode 3 injects `{\i1}` tagging into the object array).
   - The engine opens the `mask.mp4` and analyzes pixel quadrants. If the speaker takes up the bottom half of the screen, the text automatically navigates to the top half to prevent occlusion.
   - It renders everything into standard `bg.ass` and `fg.ass` SubStation Alpha formats.

4. **Sandwich Compositing (`compositor.py`)**
   - **Pass 1:** FFmpeg burns `bg.ass` onto the raw video.
   - **Pass 2:** MoviePy layers the human speaker (from `mask.mp4`) directly over the background text so the background text effectively hides *behind* the subject.
   - **Pass 3:** FFmpeg burns `fg.ass` onto the final composited frame, creating a 3D depth-of-field text effect. 
   - *(Note: If `--burn` is omitted, this entire hardware-intensive step is skipped)*.

---

## Core File Roster

### `cli.py`
The entry point. It manages routing the commands and handles sorting your local environment. 
- Organizes the generated data by dynamically creating new folders with Unix-timestamp prefixes (e.g. `1712869500_my_video/`).
- Catches overrides like `--font Inter`, `--color white`, and `--impact-color yellow`.

### `subtitle_engine.py`
The brain of the subtitle layouts. 
- Groups random strings of SRT words into intelligent visual clusters based on silent pauses.
- Implements the 3 different styling modes stringing the raw text up into ASS syntax correctly.
- Prevents ASS macro overriding (fixes the infamous double brackets `\{\\\i1\}` bug).
- Evaluates the spatial quadrant empty-space checks.

### `impact_test.py`
The NLTK linguistic evaluator. 
- Analyzes custom arrays of `.srt` words, tagging tokens as Nouns, Verbs, etc. 
- Adds time multipliers (`pause_before` and `pause_after`) to heavily promote manually emphasized words.
- Returns perfect boundaries (e.g., this phrase's impact words live between index `[2]` and `[4]`). This prevents the engine from confusing recurring duplicate words in a sentence.

### `compositor.py`
The renderer. 
- Operates a specialized, sequence-locked FFmpeg $\rightarrow$ MoviePy pipeline.
- Bound down to `threads=1` inside MoviePy to ensure laptops and low-RAM hardware don't suffer catastrophic Out-Of-Memory float container crashes when mapping high-resolution mask tracking frames.

### `masker.py`
The Segment Anything 2 (SAM-2) wrapper. Takes the raw frames, figures out where the primary moving human subject is, and isolates them to a B&W threshold video.

### `color_extractor.py`
The automated colorist. It strips frames natively, converts them to HSV to ignore generic whites/blacks from lighting, and uses K-Means clustering to extract the video's aesthetic color palette recursively.
