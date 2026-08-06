"""ASS subtitle generation engine with phrase grouping, impact word styling, and spatial mask positioning."""

import os
import random
import logging
from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np

from yt_timed_lyrics.subtitles.models import Word, Phrase
from yt_timed_lyrics.subtitles.parser import parse_word_srt
from yt_timed_lyrics.subtitles.impact_analyzer import extract_impact_words, get_word_scores

logger = logging.getLogger("yt_timed_lyrics.subtitles.ass_engine")

PAUSE_THRESHOLD = 0.4
MAX_WORDS_PER_PHRASE = 4
MIN_WORDS_PER_PHRASE = 1
WORD_LINGER_SECS = 0.15

DEFAULT_FONT_POOL = [
    "Impact",
    "Bebas Neue",
    "Oswald",
    "Anton",
    "Bangers",
]

FONT_SIZE_RATIO_LARGE = 0.14   # for 1-2 word phrases
FONT_SIZE_RATIO_MEDIUM = 0.10  # for 3-4 word phrases
FONT_SIZE_RATIO_SMALL = 0.08   # fallback

MARGIN_X_FRAC = 0.05
MARGIN_Y_FRAC = 0.06


def group_words_to_phrases(
    words: List[Word],
    pause_threshold: float = PAUSE_THRESHOLD,
    max_words: int = MAX_WORDS_PER_PHRASE,
    min_words: int = MIN_WORDS_PER_PHRASE,
) -> List[Phrase]:
    """Groups words into natural phrases using pause detection and word count limits."""
    if not words:
        return []

    durs = [w.end - w.start for w in words]
    mean_dur = sum(durs) / len(durs) if durs else 0
    variance = sum((x - mean_dur) ** 2 for x in durs) / len(durs) if durs else 0
    std_dur = variance ** 0.5
    stretch_threshold = mean_dur + max(0.15, 1.2 * std_dur)

    _FUNCTION_WORDS = {
        "i", "a", "an", "the", "my", "me", "we", "he", "she", "it",
        "in", "on", "at", "to", "of", "is", "and", "or", "but", "so",
        "do", "if", "no", "not", "this", "that", "you", "your", "they",
    }

    raw_phrases: List[List[Word]] = []
    current: List[Word] = [words[0]]

    for i in range(1, len(words)):
        gap = words[i].start - words[i - 1].end
        at_max = len(current) >= max_words

        curr_dur = words[i].end - words[i].start
        prev_dur = words[i - 1].end - words[i - 1].start
        is_curr_stretched = curr_dur >= stretch_threshold
        is_prev_stretched = prev_dur >= stretch_threshold

        if gap > pause_threshold or at_max or is_curr_stretched or is_prev_stretched:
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

    merged: List[List[Word]] = []
    i = 0
    while i < len(raw_phrases):
        chunk = list(raw_phrases[i])
        while (
            len(chunk) < min_words
            and i + 1 < len(raw_phrases)
            and len(chunk) + len(raw_phrases[i + 1]) <= max_words
        ):
            gap_between = raw_phrases[i + 1][0].start - chunk[-1].end
            if gap_between > pause_threshold:
                break
            i += 1
            chunk.extend(raw_phrases[i])
        merged.append(chunk)
        i += 1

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
    phrases: List[Phrase],
    font_pool: List[str],
    style_mode: int = 1,
    global_mean_dur: Optional[float] = None,
) -> List[Phrase]:
    """Applies fonts, styles, and impact word routing based on style_mode (1, 2, or 3)."""
    styled_phrases = []

    if style_mode == 1:
        # Mode 1: Cumulative Karaoke
        for p in phrases:
            cumulative_words = []
            for i, w in enumerate(p.words):
                cumulative_words.append(w)
                if i + 1 < len(p.words):
                    gap = p.words[i + 1].start - w.end
                    if gap > PAUSE_THRESHOLD:
                        end_time = w.end + WORD_LINGER_SECS
                        new_p = Phrase(words=list(cumulative_words))
                        new_p.start = w.start
                        new_p.end = end_time
                        styled_phrases.append(new_p)
                        cumulative_words = []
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
        # Mode 3: Selective Italic/Color Impact & Dynamic Bold
        for p in phrases:
            # Extract top 1-2 impact words for contrast
            max_imp = 1 if len(p.words) <= 3 else 2
            impact_chunks = extract_impact_words(p.words, max_words=max_imp, global_mean_dur=global_mean_dur)
            impact_indices = set()
            for chunk in impact_chunks:
                for idx in range(chunk['start_idx'], chunk['end_idx'] + 1):
                    impact_indices.add(idx)

            scores = get_word_scores(p.words, global_mean_dur=global_mean_dur)
            for i, w_score in enumerate(scores):
                is_phrase_final = i == len(p.words) - 1
                notable_pause = w_score['pause_after_raw'] > 0.2
                content_pos = w_score['pos_tag'].startswith(('NN', 'VB', 'JJ', 'RB'))

                is_bold = (is_phrase_final or notable_pause) and content_pos
                is_italic = (i in impact_indices or w_score['pause_after_raw'] >= 0.2) and not w_score['is_stop']

                if is_bold:
                    p.words[i].text = "[BOLD_START]" + p.words[i].text + "[BOLD_END]"
                if is_italic:
                    p.words[i].text = "[ITALIC_START]" + p.words[i].text + "[ITALIC_END]"

            p.text = " ".join(w.text for w in p.words)
            styled_phrases.append(p)

    else:
        styled_phrases = phrases

    return styled_phrases


def _get_mask_frame(mask_video_path: str, timestamp: float, video_fps: float) -> Optional[np.ndarray]:
    if not mask_video_path or not os.path.exists(mask_video_path):
        return None

    cap = cv2.VideoCapture(mask_video_path)
    if not cap.isOpened():
        return None

    frame_idx = int(timestamp * video_fps)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = max(0, min(frame_idx, total_frames - 1))

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return binary


def compute_text_positions(
    phrases: List[Phrase],
    mask_video_path: str,
    video_w: int,
    video_h: int,
    video_fps: float,
) -> List[Phrase]:
    """Computes safe text positions using quadrant-based free space analysis."""
    margin_x = int(video_w * MARGIN_X_FRAC)
    margin_y = int(video_h * MARGIN_Y_FRAC)

    for phrase in phrases:
        mid_time = (phrase.start + phrase.end) / 2.0
        binary = _get_mask_frame(mask_video_path, mid_time, video_fps)

        if binary is None:
            phrase.pos_x = video_w // 2
            phrase.pos_y = video_h - margin_y - phrase.font_size
            phrase.alignment = 2
            continue

        top_half = binary[0:video_h // 2, :]
        bottom_half = binary[video_h // 2:video_h, :]

        black_top = np.sum(top_half == 0)
        black_bottom = np.sum(bottom_half == 0)

        coords = cv2.findNonZero(binary)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            mask_top, mask_bottom = y, y + h
        else:
            mask_top, mask_bottom = 0, 0

        if phrase.is_background:
            head_y = mask_top
            if head_y < video_h * 0.1:
                head_y = video_h // 3

            phrase.pos_x = video_w // 2
            phrase.pos_y = head_y + (phrase.font_size // 2)
            phrase.alignment = 5
        else:
            space_above = mask_top - margin_y
            space_below = video_h - mask_bottom - margin_y

            if black_bottom > black_top and space_below > phrase.font_size:
                phrase.pos_x = video_w // 2
                phrase.pos_y = mask_bottom + margin_y + phrase.font_size // 2
                phrase.alignment = 8
            elif space_above > phrase.font_size:
                phrase.pos_x = video_w // 2
                phrase.pos_y = max(margin_y + phrase.font_size, mask_top - margin_y)
                phrase.alignment = 2
            else:
                phrase.pos_x = video_w // 2
                phrase.pos_y = video_h - margin_y - phrase.font_size
                phrase.alignment = 2

    return phrases


def assign_styles(
    phrases: List[Phrase],
    video_w: int,
    video_h: int,
    font_pool: Optional[List[str]] = None,
    seed: int = 42,
) -> List[Phrase]:
    """Assigns font, size, and style to each phrase."""
    rng = random.Random(seed)
    fonts = font_pool or DEFAULT_FONT_POOL.copy()

    for phrase in phrases:
        phrase.font_name = rng.choice(fonts)

        wc = len(phrase.words)
        if phrase.is_background:
            ratio = 0.20
        elif wc <= 2:
            ratio = FONT_SIZE_RATIO_LARGE
        elif wc <= 4:
            ratio = FONT_SIZE_RATIO_MEDIUM
        else:
            ratio = FONT_SIZE_RATIO_SMALL

        jitter = rng.uniform(0.9, 1.1)
        phrase.font_size = int(video_h * ratio * jitter)

        estimated_text_width = len(phrase.text) * phrase.font_size * 0.55
        max_text_width = video_w * (1 - 2 * MARGIN_X_FRAC)
        if estimated_text_width > max_text_width and len(phrase.text) > 0:
            phrase.font_size = int(max_text_width / (len(phrase.text) * 0.55))
            phrase.font_size = max(phrase.font_size, int(video_h * 0.04))

    return phrases


def _ass_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int((seconds % 1) * 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_color(rgb: Tuple[int, int, int], alpha: int = 0) -> str:
    r, g, b = rgb
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def generate_ass(
    phrases: List[Phrase],
    output_path: str,
    video_w: int,
    video_h: int,
    fill_color: Tuple[int, int, int] = (255, 255, 255),
    stroke_color: Tuple[int, int, int] = (0, 0, 0),
    impact_color: Optional[Tuple[int, int, int]] = None,
    font_pool: Optional[List[str]] = None,
    style_mode: int = 1,
) -> str:
    """Generates an ASS subtitle file from styled phrases."""
    fonts = font_pool or DEFAULT_FONT_POOL.copy()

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
            f"-1,0,0,0,"
            f"100,100,0,0,"
            f"1,3.5,1.5,"
            f"5,"
            f"20,20,20,"
            f"1\n"
        )

    events_section = "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"

    for phrase in phrases:
        safe_style = phrase.font_name.replace(" ", "_")
        start_ts = _ass_timestamp(phrase.start)
        end_ts = _ass_timestamp(phrase.end)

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
            f"{color_tag}}}"
        )

        if style_mode == 3:
            word_texts = []
            for w in phrase.words:
                rel_start = int(max(0, w.start - phrase.start) * 1000)
                rel_end = rel_start + 100
                w_escaped = w.text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
                word_texts.append(f"{{\\alpha&HFF&\\t({rel_start},{rel_end},\\alpha&H00&)}}{w_escaped}")
            text = " ".join(word_texts)
        else:
            text = phrase.text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")

        if impact_color:
            c_tag = f"\\c&H{impact_color[2]:02X}{impact_color[1]:02X}{impact_color[0]:02X}&"
            reset_c_tag = f"\\c&H{fill_color[2]:02X}{fill_color[1]:02X}{fill_color[0]:02X}&"
        else:
            c_tag = ""
            reset_c_tag = ""

        text = text.replace("[ITALIC_START]", r"{\i1" + c_tag + r"}").replace("[ITALIC_END]", r"{\i0" + reset_c_tag + r"}")
        text = text.replace("[BOLD_START]", r"{\b1}").replace("[BOLD_END]", r"{\b0}")

        events_section += (
            f"Dialogue: 0,{start_ts},{end_ts},{safe_style},,0,0,0,,{override}{text}\n"
        )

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


def generate_ass_from_srt(
    srt_path: str,
    mask_video_path: str,
    output_ass_path: str,
    video_w: int,
    video_h: int,
    video_fps: float,
    fill_color: Tuple[int, int, int] = (255, 255, 255),
    stroke_color: Tuple[int, int, int] = (0, 0, 0),
    impact_color: Optional[Tuple[int, int, int]] = None,
    font_pool: Optional[List[str]] = None,
    seed: int = 42,
    style_mode: int = 1,
) -> Dict[str, Optional[str]]:
    """Full pipeline: SRT → Phrases → Styled → Positioned → .ass file."""
    words = parse_word_srt(srt_path)

    all_durs = [w.end - w.start for w in words]
    global_mean_dur = sum(all_durs) / len(all_durs) if all_durs else None

    base_phrases = group_words_to_phrases(words)
    phrases = apply_styling(base_phrases, font_pool or DEFAULT_FONT_POOL, style_mode, global_mean_dur=global_mean_dur)
    phrases = assign_styles(phrases, video_w, video_h, font_pool, seed)
    phrases = compute_text_positions(phrases, mask_video_path, video_w, video_h, video_fps)

    bg_phrases = [p for p in phrases if p.is_background]
    fg_phrases = [p for p in phrases if not p.is_background]

    paths = {"bg_ass": None, "fg_ass": None}

    if bg_phrases:
        bg_path = output_ass_path.replace(".ass", "_bg.ass")
        generate_ass(bg_phrases, bg_path, video_w, video_h, fill_color, stroke_color, impact_color, font_pool, style_mode)
        paths["bg_ass"] = bg_path

    if fg_phrases:
        fg_path = output_ass_path.replace(".ass", "_fg.ass")
        generate_ass(fg_phrases, fg_path, video_w, video_h, fill_color, stroke_color, impact_color, font_pool, style_mode)
        paths["fg_ass"] = fg_path

    return paths
