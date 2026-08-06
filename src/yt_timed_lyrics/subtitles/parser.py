"""SRT subtitle parser, formatter, and block merger."""

import re
import logging
from typing import List
from yt_timed_lyrics.subtitles.models import Word, SRTBlock

logger = logging.getLogger("yt_timed_lyrics.subtitles.parser")


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into SRT timestamp string (HH:MM:SS,mmm)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds % 1) * 1000))
    if ms >= 1000:
        s += 1
        ms -= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_srt_timestamp(time_str: str) -> float:
    """Parse SRT timestamp string (HH:MM:SS,mmm) into float seconds."""
    parts = time_str.replace('.', ',').split(':')
    if len(parts) != 3:
        raise ValueError(f"Invalid timestamp format: {time_str}")
    h, m = int(parts[0]), int(parts[1])
    s_ms = parts[2].split(',')
    s = int(s_ms[0])
    ms = int(s_ms[1]) if len(s_ms) > 1 else 0
    return h * 3600 + m * 60 + s + ms / 1000.0


def parse_word_srt(srt_path: str) -> List[Word]:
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

        match = re.search(r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})", time_line)
        if match:
            start_str, end_str = match.groups()
            start = parse_srt_timestamp(start_str)
            end = parse_srt_timestamp(end_str)
            words.append(Word(text=text, start=start, end=end))

    logger.info("Parsed %d words from SRT (%s)", len(words), srt_path)
    return words


def parse_srt_blocks(srt_path: str) -> List[SRTBlock]:
    """Parses an SRT file into a list of SRTBlock objects."""
    with open(srt_path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if not content:
        return []

    raw_blocks = content.split("\n\n")
    blocks = []
    idx_counter = 1

    for b in raw_blocks:
        lines = [line.strip() for line in b.split("\n") if line.strip()]
        if len(lines) >= 3:
            time_line = lines[1]
            text = " ".join(lines[2:])
            match = re.search(r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})", time_line)
            if match:
                start_str, end_str = match.groups()
                start_t = parse_srt_timestamp(start_str)
                end_t = parse_srt_timestamp(end_str)
                blocks.append(SRTBlock(
                    index=idx_counter,
                    start_time=start_t,
                    end_time=end_t,
                    start_str=start_str,
                    end_str=end_str,
                    text=text,
                ))
                idx_counter += 1

    return blocks


def merge_word_list(words: List[Word], max_words: int = 4, pause_threshold: float = 0.3) -> List[SRTBlock]:
    """Merges a list of word dictionaries or Word objects into multi-word SRT phrase blocks."""
    if not words:
        return []

    durs = [w.end - w.start for w in words]
    mean_dur = sum(durs) / len(durs)
    variance = sum((x - mean_dur) ** 2 for x in durs) / len(durs)
    std_dur = variance ** 0.5
    stretch_threshold = mean_dur + max(0.15, 1.2 * std_dur)

    phrases: List[List[Word]] = []
    current_phrase: List[Word] = []

    for i in range(len(words)):
        curr_word = words[i]
        curr_dur = curr_word.end - curr_word.start

        if current_phrase:
            prev_word = current_phrase[-1]
            gap = curr_word.start - prev_word.end
            prev_dur = prev_word.end - prev_word.start

            is_curr_stretched = curr_dur >= stretch_threshold
            is_prev_stretched = prev_dur >= stretch_threshold

            if len(current_phrase) >= max_words or gap > pause_threshold or is_curr_stretched or is_prev_stretched:
                phrases.append(current_phrase)
                current_phrase = []

        current_phrase.append(curr_word)

    if current_phrase:
        phrases.append(current_phrase)

    merged = []
    for idx, phrase in enumerate(phrases, 1):
        start_str = format_srt_timestamp(phrase[0].start)
        end_str = format_srt_timestamp(phrase[-1].end)
        text = " ".join(w.text for w in phrase)
        merged.append(SRTBlock(
            index=idx,
            start_time=phrase[0].start,
            end_time=phrase[-1].end,
            start_str=start_str,
            end_str=end_str,
            text=text,
        ))

    return merged


def write_srt_blocks(filepath: str, blocks: List[SRTBlock]):
    """Writes a list of SRTBlock items to disk in standard SRT format."""
    with open(filepath, "w", encoding="utf-8") as f:
        for idx, b in enumerate(blocks, 1):
            f.write(f"{idx}\n")
            f.write(f"{b.start_str} --> {b.end_str}\n")
            f.write(f"{b.text}\n\n")
