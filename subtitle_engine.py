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
from impact_test import extract_impact_words
from dataclasses import dataclass, field

import cv2
import numpy as np

logger = logging.getLogger("subtitle_engine")

# ── Configuration ────────────────────────────────────────────────

# Pause threshold in seconds — gap bigger than this starts a new phrase
PAUSE_THRESHOLD = 0.4

# Max words per phrase — hard cap for readability (max 4 words on canvas)
MAX_WORDS_PER_PHRASE = 4

# Min words per phrase
MIN_WORDS_PER_PHRASE = 1

# How long to keep the last word visible after it's spoken when a silence follows
WORD_LINGER_SECS = 0.15


# Font pool — bold display fonts suitable for UGC captions
DEFAULT_FONT_POOL = [
    "Impact",
    "Bebas Neue",
    "Oswald",
    "Anton",
    "Bangers",
]

# Font size range relative to video height (punchier impact scaling)
FONT_SIZE_RATIO_LARGE = 0.14   # for 1-2 word phrases
FONT_SIZE_RATIO_MEDIUM = 0.10  # for 3-4 word phrases
FONT_SIZE_RATIO_SMALL = 0.08   # fallback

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
    is_background: bool = False

    def __post_init__(self):
        if self.words:
            self.text = " ".join(w.text for w in self.words)
            if not self.start:
                self.start = self.words[0].start
            if not self.end:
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

    # Calculate dynamic stretch threshold
    durs = [w.end - w.start for w in words]
    mean_dur = sum(durs) / len(durs) if durs else 0
    variance = sum((x - mean_dur)**2 for x in durs) / len(durs) if durs else 0
    std_dur = variance ** 0.5
    stretch_threshold = mean_dur + (1.2 * std_dur)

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

        curr_dur = words[i].end - words[i].start
        prev_dur = words[i-1].end - words[i-1].start
        is_curr_stretched = curr_dur >= stretch_threshold
        is_prev_stretched = prev_dur >= stretch_threshold

        if gap > pause_threshold or at_max or is_curr_stretched or is_prev_stretched:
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

    # Merge very short phrases with neighbors, but ONLY when the gap between them
    # is small enough to be acceptable visually. A big pause must stay as a phrase
    # boundary even if that means an orphan single-word event.
    merged: list[list[Word]] = []
    i = 0
    while i < len(raw_phrases):
        chunk = list(raw_phrases[i])
        # Forward-merge: absorb next phrase only if:
        #   (a) this chunk is still under min_words,
        #   (b) the combined length fits in max_words, AND
        #   (c) the gap between them is not a meaningful pause
        while (
            len(chunk) < min_words
            and i + 1 < len(raw_phrases)
            and len(chunk) + len(raw_phrases[i + 1]) <= max_words
        ):
            gap_between = raw_phrases[i + 1][0].start - chunk[-1].end
            if gap_between > pause_threshold:
                break  # respect the silence — don't merge across a real pause
            i += 1
            chunk.extend(raw_phrases[i])
        merged.append(chunk)
        i += 1

    # Handle trailing single-word phrases: merge into previous if gap is small
    if len(merged) > 1 and len(merged[-1]) == 1:
        last = merged[-1]
        prev = merged[-2]
        gap_between = last[0].start - prev[-1].end
        if len(prev) + len(last) <= max_words + 1 and gap_between <= pause_threshold:
            merged[-2] = prev + last
            merged.pop()

    phrases = [Phrase(words=w) for w in merged]
    logger.info("Grouped %d words into %d base phrases", len(words), len(phrases))

    return phrases

def apply_styling(
    phrases: list[Phrase],
    font_pool: list[str],
    style_mode: int = 1,
    global_mean_dur: float | None = None,
) -> list[Phrase]:
    """
    Applies fonts, styles, and impact words routing based on the selected mode.

    Args:
        phrases:         Grouped phrases to style.
        font_pool:       List of font names.
        style_mode:      1 = Karaoke, 2 = Impact background, 3 = Italic/bold impact.
        global_mean_dur: Mean word duration across the full clip for accurate stretch
                         scoring. When provided, impact detection is calibrated globally
                         instead of phrase-locally.
    """
    styled_phrases = []

    if style_mode == 1:
        # Mode 1: Cumulative Karaoke — reveal words one at a time.
        # Each sub-event starts when word[i] begins and ends when word[i+1] starts,
        # UNLESS the gap to the next word is a real pause — in that case we cut the
        # event at word[i].end + WORD_LINGER_SECS so the screen goes blank.
        for p in phrases:
            cumulative_words = []
            for i, w in enumerate(p.words):
                cumulative_words.append(w)
                if i + 1 < len(p.words):
                    gap = p.words[i + 1].start - w.end
                    if gap > PAUSE_THRESHOLD:
                        # Blank the screen during silence; next word restarts accumulation.
                        end_time = w.end + WORD_LINGER_SECS
                        new_p = Phrase(words=list(cumulative_words))
                        new_p.start = w.start
                        new_p.end = end_time
                        styled_phrases.append(new_p)
                        cumulative_words = []  # fresh start after the pause
                        continue
                    else:
                        end_time = p.words[i + 1].start
                else:
                    end_time = p.end

                new_p = Phrase(words=list(cumulative_words))
                new_p.start = w.start
                new_p.end = end_time
                styled_phrases.append(new_p)

    elif style_mode == 2:
        # Mode 2: Impact Words in Background
        for p in phrases:
            impacts = extract_impact_words(p.words, max_words=2, global_mean_dur=global_mean_dur)
            if impacts:
                # Use the first impact chunk for background
                imp = impacts[0]
                start_idx = imp['start_idx']
                end_idx = imp['end_idx']

                bg_w = p.words[start_idx:end_idx + 1]
                fg_w = p.words[:start_idx] + p.words[end_idx + 1:]

                bg_p = Phrase(words=bg_w)
                bg_p.is_background = True
                bg_p.start = p.start
                bg_p.end = p.end
                styled_phrases.append(bg_p)

                if fg_w:
                    fg_p = Phrase(words=fg_w)
                    fg_p.start = p.start
                    fg_p.end = p.end
                    styled_phrases.append(fg_p)
            else:
                styled_phrases.append(p)

    elif style_mode == 3:
        # Mode 3: Italic Impact & Dynamic Bold
        # A word is BOLD if it's phrase-final or follows a notable pause AND is a
        # content POS. A word is ITALIC if its total impact score is high (driven by
        # uncapped pause_score + stretch_score) and it's not a stop word.
        from impact_test import get_word_scores
        for p in phrases:
            scores = get_word_scores(p.words, global_mean_dur=global_mean_dur)
            for i, w_score in enumerate(scores):
                is_phrase_final = i == len(p.words) - 1
                notable_pause = w_score['pause_after_raw'] > 0.2
                content_pos = w_score['pos_tag'].startswith(('NN', 'VB', 'JJ'))

                is_bold = (is_phrase_final or notable_pause) and content_pos
                is_italic = w_score['points'] >= 8.0 and not w_score['is_stop']

                # Wrap words in macro tags, resolved in generate_ass
                if is_bold:
                    p.words[i].text = "[BOLD_START]" + p.words[i].text + "[BOLD_END]"
                if is_italic:
                    p.words[i].text = "[ITALIC_START]" + p.words[i].text + "[ITALIC_END]"

            p.text = " ".join(w.text for w in p.words)
            styled_phrases.append(p)

    else:
        styled_phrases = phrases

    return styled_phrases


# ── Step 3: Mask-Aware Positioning ──────────────────────────────

def _get_mask_frame(mask_video_path: str, timestamp: float, video_fps: float) -> np.ndarray | None:
    """Reads the mask video at a given timestamp and returns a binary numpy array."""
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

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return binary

def compute_text_positions(
    phrases: list[Phrase],
    mask_video_path: str,
    video_w: int,
    video_h: int,
    video_fps: float,
) -> list[Phrase]:
    """Computes safe text positions using quadrant-based free space analysis."""
    margin_x = int(video_w * MARGIN_X_FRAC)
    margin_y = int(video_h * MARGIN_Y_FRAC)

    for phrase in phrases:
        mid_time = (phrase.start + phrase.end) / 2.0
        binary = _get_mask_frame(mask_video_path, mid_time, video_fps)

        if binary is None:
            # Default placement
            phrase.pos_x = video_w // 2
            phrase.pos_y = video_h - margin_y - phrase.font_size
            phrase.alignment = 2
            continue

        # Quadrant analysis (Top vs Bottom free space)
        # We consider "white" (255) as blocked, "black" (0) as free space.
        top_half = binary[0:video_h//2, :]
        bottom_half = binary[video_h//2:video_h, :]

        black_top = np.sum(top_half == 0)
        black_bottom = np.sum(bottom_half == 0)

        # Bounding box of the subject to avoid overlapping completely
        coords = cv2.findNonZero(binary)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            mask_top, mask_bottom, mask_left, mask_right = y, y+h, x, x+w
        else:
            mask_top, mask_bottom, mask_left, mask_right = 0, 0, 0, 0

        if phrase.is_background:
            # Background Impact Word: center behind the top of the subject's head
            head_y = mask_top
            if head_y < video_h * 0.1: 
                head_y = video_h // 3 # Fallback if head is out of frame
            
            phrase.pos_x = video_w // 2
            phrase.pos_y = head_y + (phrase.font_size // 2)
            phrase.alignment = 5 # middle-center
        else:
            # Foreground text: place in freest vertical half
            space_above = mask_top - margin_y
            space_below = video_h - mask_bottom - margin_y

            # Prefer the half with more black pixels, or fallback to bounding box space
            if black_bottom > black_top and space_below > phrase.font_size:
                phrase.pos_x = video_w // 2
                phrase.pos_y = mask_bottom + margin_y + phrase.font_size // 2
                phrase.alignment = 8
            elif space_above > phrase.font_size:
                phrase.pos_x = video_w // 2
                phrase.pos_y = max(margin_y + phrase.font_size, mask_top - margin_y)
                phrase.alignment = 2
            else:
                # Fallback to absolute bottom
                phrase.pos_x = video_w // 2
                phrase.pos_y = video_h - margin_y - phrase.font_size
                phrase.alignment = 2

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
        if phrase.is_background:
            ratio = 0.20 # Huge font for background impact words
        elif wc <= 2:
            ratio = FONT_SIZE_RATIO_LARGE
        elif wc <= 4:
            ratio = FONT_SIZE_RATIO_MEDIUM
        else:
            ratio = FONT_SIZE_RATIO_SMALL

        # Add slight random variation (±10%)
        jitter = rng.uniform(0.9, 1.1)
        phrase.font_size = int(video_h * ratio * jitter)

        # Clamp: ensure text doesn't exceed available width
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
    """Converts (R, G, B) to ASS color format &HAABBGGRR."""
    r, g, b = rgb
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def generate_ass(
    phrases: list[Phrase],
    output_path: str,
    video_w: int,
    video_h: int,
    fill_color: tuple[int, int, int] = (255, 255, 255),
    stroke_color: tuple[int, int, int] = (0, 0, 0),
    impact_color: tuple[int, int, int] | None = None,
    font_pool: list[str] | None = None,
    style_mode: int = 1,
) -> str:
    """Generates an ASS subtitle file from styled phrases."""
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

        # Override tags for position, font size, alignment, and impact color
        if phrase.is_background and impact_color:
            r, g, b = impact_color
            color_tag = f"\\c&H{b:02X}{g:02X}{r:02X}&"
        else:
            color_tag = ""
        override = (
            f"{{\\an{phrase.alignment}"
            f"\\pos({phrase.pos_x},{phrase.pos_y})"
            f"\\fs{phrase.font_size}"
            f"\\bord{max(3, int(phrase.font_size * 0.10))}"
            f"\\shad{max(2, int(phrase.font_size * 0.05))}"
            f"{color_tag}"
            f"}}"
        )

        # Reconstruct text with styles
        if style_mode == 3:
            # Word-by-word fade-in
            word_texts = []
            for w in phrase.words:
                rel_start = int(max(0, w.start - phrase.start) * 1000)
                rel_end = rel_start + 100  # 100ms fade-in
                w_escaped = w.text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
                word_texts.append(f"{{\\alpha&HFF&\\t({rel_start},{rel_end},\\alpha&H00&)}}{w_escaped}")
            text = " ".join(word_texts)
        else:
            text = phrase.text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
        
        # Restore macro tags
        c_tag = f"\\c&H{impact_color[2]:02X}{impact_color[1]:02X}{impact_color[0]:02X}&" if impact_color else ""
        text = text.replace("[ITALIC_START]", r"{\i1" + c_tag + r"}").replace("[ITALIC_END]", r"{\c}{\i0}")
        text = text.replace("[BOLD_START]", r"{\b1}").replace("[BOLD_END]", r"{\b0}")
        # Legacy compatibility
        text = text.replace("[IMPACT_START]", r"{\i1" + c_tag + r"}").replace("[IMPACT_END]", r"{\c}{\i0}")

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
    impact_color: tuple[int, int, int] | None = None,
    font_pool: list[str] | None = None,
    seed: int = 42,
    style_mode: int = 1,
) -> dict[str, str | None]:
    """Full pipeline: SRT → Phrases → Styled → Positioned → .ass file.

    Returns a dict with 'bg_ass' and 'fg_ass' paths.
    """
    # 1. Parse
    words = parse_word_srt(srt_path)

    # Compute global mean word duration — used by impact scoring for stretch calibration.
    # Doing this BEFORE grouping ensures we capture the full timing distribution of the clip.
    all_durs = [w.end - w.start for w in words]
    global_mean_dur = sum(all_durs) / len(all_durs) if all_durs else None
    logger.info("Global mean word duration: %.3fs", global_mean_dur or 0)

    # 2. Group & apply styles (global_mean_dur threaded into impact detection)
    base_phrases = group_words_to_phrases(words)
    phrases = apply_styling(base_phrases, font_pool or DEFAULT_FONT_POOL, style_mode, global_mean_dur=global_mean_dur)

    # 3. Assign styles (fonts, sizes)
    phrases = assign_styles(phrases, video_w, video_h, font_pool, seed)

    # 4. Compute mask-aware positions
    phrases = compute_text_positions(phrases, mask_video_path, video_w, video_h, video_fps)

    # 5. Split foreground and background phrases
    bg_phrases = [p for p in phrases if p.is_background]
    fg_phrases = [p for p in phrases if not p.is_background]

    paths = {"bg_ass": None, "fg_ass": None}
    
    # 6. Generate .ass
    if bg_phrases:
        bg_path = output_ass_path.replace(".ass", "_bg.ass")
        generate_ass(bg_phrases, bg_path, video_w, video_h, fill_color, stroke_color, impact_color, font_pool, style_mode)
        paths["bg_ass"] = bg_path
        
    if fg_phrases:
        fg_path = output_ass_path.replace(".ass", "_fg.ass")
        generate_ass(fg_phrases, fg_path, video_w, video_h, fill_color, stroke_color, impact_color, font_pool, style_mode)
        paths["fg_ass"] = fg_path
        
    return paths
