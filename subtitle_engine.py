"""subtitle_engine.py — Groups word-level SRT into phrases and generates styled .ass subtitles.

Pipeline:
    1. Parse word-level SRT → [{word, start, end}, ...]
    2. Group words into natural phrases (pause detection + max words + NLTK sentence boundaries)
    3. Sample mask video to compute safe placement zones per phrase
    4. Assign fonts, sizes, positions per phrase
    5. Write .ass subtitle file
"""

import os
import re
import random
import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

logger = logging.getLogger("subtitle_engine")

# ── Configuration ────────────────────────────────────────────────

# Pause threshold in seconds — gap bigger than this starts a new phrase
PAUSE_THRESHOLD = 0.4

# Max words per phrase — hard cap for readability
MAX_WORDS_PER_PHRASE = 7

# Min words per phrase — avoid single-word phrases when possible
MIN_WORDS_PER_PHRASE = 2

# Font pool — bold display fonts suitable for UGC captions
# Order matters: first is the default/fallback
DEFAULT_FONT_POOL = [
    "Impact",
    "Bebas Neue",
    "Oswald",
    "Anton",
    "Bangers",
]

# Font size range relative to video height
FONT_SIZE_RATIO_LARGE = 0.11   # for 1-2 word phrases
FONT_SIZE_RATIO_MEDIUM = 0.08  # for 3-4 word phrases
FONT_SIZE_RATIO_SMALL = 0.065  # for 5+ word phrases

# Margins from edges (as fraction of video dimension)
MARGIN_X_FRAC = 0.05
MARGIN_Y_FRAC = 0.06


# ── Data Classes ─────────────────────────────────────────────────

@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Phrase:
    words: list[Word]
    text: str = ""
    start: float = 0.0
    end: float = 0.0
    # Style fields (filled during style assignment)
    font_name: str = ""
    font_size: int = 48
    pos_x: int = 0
    pos_y: int = 0
    alignment: int = 5  # ASS numpad center

    def __post_init__(self):
        if self.words:
            self.text = " ".join(w.text for w in self.words)
            self.start = self.words[0].start
            self.end = self.words[-1].end


# ── Step 1: Parse SRT ────────────────────────────────────────────

def parse_word_srt(srt_path: str) -> list[Word]:
    """Parses a word-level SRT file into a list of Word objects."""
    with open(srt_path, "r", encoding="utf-8") as f:
        content = f.read()

    blocks = content.strip().split("\n\n")
    words = []
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue
        time_line = lines[1]
        text = " ".join(lines[2:]).strip()
        if not text:
            continue

        times = re.findall(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})", time_line)
        if len(times) == 2:
            s_h, s_m, s_s, s_ms = map(int, times[0])
            e_h, e_m, e_s, e_ms = map(int, times[1])
            start = s_h * 3600 + s_m * 60 + s_s + s_ms / 1000.0
            end = e_h * 3600 + e_m * 60 + e_s + e_ms / 1000.0
            words.append(Word(text=text, start=start, end=end))

    logger.info("Parsed %d words from SRT", len(words))
    return words


# ── Step 2: Group Words → Phrases ────────────────────────────────

def _try_nltk_sent_boundary(text: str) -> list[str]:
    """Attempt to find sentence boundaries using NLTK. Returns sentences or empty list on failure."""
    try:
        import nltk
        # Ensure punkt_tab tokenizer data is available
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)
        return nltk.sent_tokenize(text)
    except Exception:
        return []


def group_words_to_phrases(
    words: list[Word],
    pause_threshold: float = PAUSE_THRESHOLD,
    max_words: int = MAX_WORDS_PER_PHRASE,
    min_words: int = MIN_WORDS_PER_PHRASE,
) -> list[Phrase]:
    """Groups words into natural phrases using pause detection and word count limits.

    Strategy:
        1. Primary: Pause detection — gap > threshold starts a new phrase
        2. Secondary: Hard cap at max_words per phrase, with look-back to avoid
           splitting off trailing function words (articles, pronouns, prepositions)
        3. Merge short phrases (< min_words) with neighbors when possible
    """
    if not words:
        return []

    # Common function words that shouldn't end a phrase alone
    _FUNCTION_WORDS = {
        "i", "a", "an", "the", "my", "me", "we", "he", "she", "it",
        "in", "on", "at", "to", "of", "is", "and", "or", "but", "so",
        "do", "if", "no", "not", "this", "that", "you", "your", "they",
    }

    raw_phrases: list[list[Word]] = []
    current: list[Word] = [words[0]]

    for i in range(1, len(words)):
        gap = words[i].start - words[i - 1].end
        at_max = len(current) >= max_words

        if gap > pause_threshold or at_max:
            # Look-back: if we're splitting due to max_words and the last
            # 1-2 words are function words, split before them instead
            if at_max and len(current) >= 3:
                spill = []
                while (
                    len(current) > 2
                    and len(spill) < 2
                    and current[-1].text.lower() in _FUNCTION_WORDS
                ):
                    spill.insert(0, current.pop())
                raw_phrases.append(current)
                current = spill + [words[i]]
            else:
                raw_phrases.append(current)
                current = [words[i]]
        else:
            current.append(words[i])

    if current:
        raw_phrases.append(current)

    # Merge very short phrases with neighbors
    merged: list[list[Word]] = []
    i = 0
    while i < len(raw_phrases):
        chunk = list(raw_phrases[i])
        # Forward-merge: absorb next phrases if this one is too short
        while (
            len(chunk) < min_words
            and i + 1 < len(raw_phrases)
            and len(chunk) + len(raw_phrases[i + 1]) <= max_words
        ):
            i += 1
            chunk.extend(raw_phrases[i])
        merged.append(chunk)
        i += 1

    # Handle trailing single-word phrases: merge into previous if possible
    if len(merged) > 1 and len(merged[-1]) == 1:
        last = merged[-1]
        prev = merged[-2]
        if len(prev) + len(last) <= max_words + 1:  # allow slight overflow for final phrase
            merged[-2] = prev + last
            merged.pop()

    phrases = [Phrase(words=w) for w in merged]
    logger.info("Grouped %d words into %d phrases", len(words), len(phrases))

    return phrases


# ── Step 3: Mask-Aware Positioning ──────────────────────────────

def _get_mask_bbox_at_time(mask_video_path: str, timestamp: float, video_fps: float) -> tuple[int, int, int, int] | None:
    """Reads the mask video at a given timestamp and returns (top, bottom, left, right) of the white region.
    Returns None if no mask content is found.
    """
    cap = cv2.VideoCapture(mask_video_path)
    if not cap.isOpened():
        return None

    frame_idx = int(timestamp * video_fps)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = max(0, min(frame_idx, total_frames - 1))

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return None

    # Convert to grayscale and threshold
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    # Find bounding box of white pixels
    coords = cv2.findNonZero(binary)
    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    return (y, y + h, x, x + w)  # top, bottom, left, right


def compute_text_positions(
    phrases: list[Phrase],
    mask_video_path: str,
    video_w: int,
    video_h: int,
    video_fps: float,
) -> list[Phrase]:
    """Computes safe text positions for each phrase based on the mask bounding box.

    Places text in the largest vertical free zone (above or below the mask subject).
    """
    margin_x = int(video_w * MARGIN_X_FRAC)
    margin_y = int(video_h * MARGIN_Y_FRAC)

    for phrase in phrases:
        # Sample mask at the midpoint of the phrase
        mid_time = (phrase.start + phrase.end) / 2.0
        bbox = _get_mask_bbox_at_time(mask_video_path, mid_time, video_fps)

        if bbox is None:
            # No mask content — place at bottom-center
            phrase.pos_x = video_w // 2
            phrase.pos_y = video_h - margin_y - phrase.font_size
            phrase.alignment = 2  # bottom-center
            continue

        mask_top, mask_bottom, mask_left, mask_right = bbox

        # Space above mask vs below mask
        space_above = mask_top - margin_y
        space_below = video_h - mask_bottom - margin_y

        if space_below >= space_above and space_below > phrase.font_size * 1.5:
            # Place below the mask
            phrase.pos_x = video_w // 2
            phrase.pos_y = mask_bottom + margin_y + phrase.font_size // 2
            phrase.alignment = 8  # top-center (anchor at top of text, below mask)
        elif space_above > phrase.font_size * 1.5:
            # Place above the mask
            phrase.pos_x = video_w // 2
            phrase.pos_y = max(margin_y + phrase.font_size, mask_top - margin_y)
            phrase.alignment = 2  # bottom-center (anchor at bottom of text, above mask)
        else:
            # Very little space — try to the side of the mask
            mask_center_x = (mask_left + mask_right) // 2
            if mask_center_x > video_w // 2:
                # Mask is right-of-center, place text left
                phrase.pos_x = max(margin_x + phrase.font_size, mask_left // 2)
                phrase.pos_y = video_h // 2
                phrase.alignment = 4  # middle-left
            else:
                # Mask is left-of-center, place text right
                phrase.pos_x = min(video_w - margin_x, mask_right + (video_w - mask_right) // 2)
                phrase.pos_y = video_h // 2
                phrase.alignment = 6  # middle-right

    return phrases


# ── Step 4: Style Assignment ────────────────────────────────────

def assign_styles(
    phrases: list[Phrase],
    video_w: int,
    video_h: int,
    font_pool: list[str] | None = None,
    seed: int = 42,
) -> list[Phrase]:
    """Assigns font, size, and style to each phrase."""
    rng = random.Random(seed)
    fonts = font_pool or DEFAULT_FONT_POOL.copy()

    for phrase in phrases:
        # Font: rotate through pool with some randomness
        phrase.font_name = rng.choice(fonts)

        # Size: based on word count
        wc = len(phrase.words)
        if wc <= 2:
            ratio = FONT_SIZE_RATIO_LARGE
        elif wc <= 4:
            ratio = FONT_SIZE_RATIO_MEDIUM
        else:
            ratio = FONT_SIZE_RATIO_SMALL

        # Add slight random variation (±10%)
        jitter = rng.uniform(0.9, 1.1)
        phrase.font_size = int(video_h * ratio * jitter)

        # Clamp: ensure text doesn't exceed available width
        # Rough estimate: each char ~0.6 * font_size wide
        estimated_text_width = len(phrase.text) * phrase.font_size * 0.55
        max_text_width = video_w * (1 - 2 * MARGIN_X_FRAC)
        if estimated_text_width > max_text_width and len(phrase.text) > 0:
            phrase.font_size = int(max_text_width / (len(phrase.text) * 0.55))
            phrase.font_size = max(phrase.font_size, int(video_h * 0.04))  # floor

    return phrases


# ── Step 5: ASS File Generation ─────────────────────────────────

def _ass_timestamp(seconds: float) -> str:
    """Formats seconds as ASS timestamp: H:MM:SS.cc (centiseconds)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int((seconds % 1) * 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_color(rgb: tuple[int, int, int], alpha: int = 0) -> str:
    """Converts (R, G, B) to ASS color format &HAABBGGRR&."""
    r, g, b = rgb
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}&"


def generate_ass(
    phrases: list[Phrase],
    output_path: str,
    video_w: int,
    video_h: int,
    fill_color: tuple[int, int, int] = (255, 255, 255),
    stroke_color: tuple[int, int, int] = (0, 0, 0),
    font_pool: list[str] | None = None,
) -> str:
    """Generates an ASS subtitle file from styled phrases.

    Returns the path to the generated .ass file.
    """
    fonts = font_pool or DEFAULT_FONT_POOL.copy()

    # Build unique styles for each font in the pool
    styles_section = "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"

    for font_name in fonts:
        safe_name = font_name.replace(" ", "_")
        styles_section += (
            f"Style: {safe_name},"
            f"{font_name},48,"
            f"{_ass_color(fill_color)},"
            f"{_ass_color((255, 255, 255))},"
            f"{_ass_color(stroke_color)},"
            f"{_ass_color((0, 0, 0), alpha=128)},"
            f"-1,0,0,0,"  # Bold, no italic/underline/strikeout
            f"100,100,0,0,"  # ScaleX, ScaleY, Spacing, Angle
            f"1,3.5,1.5,"  # BorderStyle=1(outline+shadow), Outline, Shadow
            f"5,"  # Alignment=5 (center-middle, will be overridden per event)
            f"20,20,20,"  # MarginL, MarginR, MarginV
            f"1\n"  # Encoding
        )

    # Build events
    events_section = "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"

    for phrase in phrases:
        safe_style = phrase.font_name.replace(" ", "_")
        start_ts = _ass_timestamp(phrase.start)
        end_ts = _ass_timestamp(phrase.end)

        # Override tags for position, font size, and alignment
        override = (
            f"{{\\an{phrase.alignment}"
            f"\\pos({phrase.pos_x},{phrase.pos_y})"
            f"\\fs{phrase.font_size}"
            f"\\bord{max(2, int(phrase.font_size * 0.08))}"
            f"\\shad{max(1, int(phrase.font_size * 0.04))}"
            f"}}"
        )

        # Escape special ASS characters in text
        text = phrase.text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")

        events_section += (
            f"Dialogue: 0,{start_ts},{end_ts},{safe_style},,0,0,0,,{override}{text}\n"
        )

    # Assemble the full .ass file
    ass_content = f"""[Script Info]
Title: YT-Timed-Lyrics Subtitles
ScriptType: v4.00+
PlayResX: {video_w}
PlayResY: {video_h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
{styles_section}
[Events]
{events_section}"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(ass_content)

    logger.info("Generated ASS subtitle file: %s (%d events)", output_path, len(phrases))
    return output_path


# ── Public API ───────────────────────────────────────────────────

def generate_ass_from_srt(
    srt_path: str,
    mask_video_path: str,
    output_ass_path: str,
    video_w: int,
    video_h: int,
    video_fps: float,
    fill_color: tuple[int, int, int] = (255, 255, 255),
    stroke_color: tuple[int, int, int] = (0, 0, 0),
    font_pool: list[str] | None = None,
    seed: int = 42,
) -> str:
    """Full pipeline: SRT → Phrases → Styled → Positioned → .ass file.

    Returns the path to the generated .ass file.
    """
    # 1. Parse
    words = parse_word_srt(srt_path)

    # 2. Group
    phrases = group_words_to_phrases(words)

    # 3. Assign styles (fonts, sizes)
    phrases = assign_styles(phrases, video_w, video_h, font_pool, seed)

    # 4. Compute mask-aware positions
    phrases = compute_text_positions(phrases, mask_video_path, video_w, video_h, video_fps)

    # 5. Generate .ass
    return generate_ass(
        phrases, output_ass_path,
        video_w, video_h,
        fill_color, stroke_color,
        font_pool,
    )
