"""Whisper transcription and Genius lyrics alignment utilities."""

import re
import logging
from typing import List, Any

logger = logging.getLogger("yt_timed_lyrics.transcriber.alignment")


def format_srt_time(seconds: float) -> str:
    """Formats float seconds into SRT timestamp string H:MM:SS,mmm."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def raw_transcription_to_srt(segments: List[Any]) -> str:
    """Converts Whisper segments directly to a raw SRT string."""
    srt, idx = "", 1
    for seg in segments:
        srt += f"{idx}\n"
        srt += f"{format_srt_time(seg.start)} --> {format_srt_time(seg.end)}\n"
        srt += f"{seg.text.strip()}\n\n"
        idx += 1
    return srt


def aligned_transcription_to_srt(segments: List[Any], official_lyrics: str) -> str:
    """Aligns Whisper word-level timestamps to official Genius lyric lines."""
    clean = re.sub(r"\[.*?\]", "", official_lyrics)
    lines = [l.strip() for l in clean.split("\n") if l.strip()]

    words = []
    for seg in segments:
        for w in seg.words:
            words.append({"word": w.word.strip(), "start": w.start, "end": w.end})

    logger.info("Aligning %d Whisper words → %d lyric lines", len(words), len(lines))

    srt, idx, wi = "", 1, 0
    total = len(words)

    for line in lines:
        n_words = len(line.split())
        if not n_words:
            continue

        start_t = end_t = None
        matched = 0

        while wi < total and matched < n_words:
            if start_t is None:
                start_t = words[wi]["start"]
            end_t = words[wi]["end"]
            matched += 1
            wi += 1

        if start_t is not None and end_t is not None:
            srt += f"{idx}\n"
            srt += f"{format_srt_time(start_t)} --> {format_srt_time(end_t)}\n"
            srt += f"{line}\n\n"
            idx += 1
        elif wi >= total:
            skipped = len(lines) - idx + 1
            logger.warning("Whisper words exhausted — %d lyric line(s) left unaligned.", skipped)
            break

    logger.info("Aligned %d / %d lyric lines.", idx - 1, len(lines))
    return srt


def word_level_to_srt(segments: List[Any]) -> str:
    """Converts Whisper word timestamps to a word-by-word SRT string."""
    srt, idx = "", 1
    for seg in segments:
        for w in seg.words:
            word = w.word.strip()
            if not word:
                continue
            srt += f"{idx}\n"
            srt += f"{format_srt_time(w.start)} --> {format_srt_time(w.end)}\n"
            srt += f"{word}\n\n"
            idx += 1
    logger.info("Generated %d word-level SRT entries.", idx - 1)
    return srt


def aligned_word_level_to_srt(segments: List[Any], official_lyrics: str) -> str:
    """Aligns official Genius words with Whisper word-level timing."""
    clean = re.sub(r"\[.*?\]", "", official_lyrics)
    lyric_words = []
    for line in clean.split("\n"):
        for w in line.split():
            w = w.strip()
            if w:
                lyric_words.append(w)

    whisper_words = []
    for seg in segments:
        for w in seg.words:
            if w.word.strip():
                whisper_words.append({"start": w.start, "end": w.end})

    logger.info("Aligning %d Whisper timestamps → %d lyric words", len(whisper_words), len(lyric_words))

    srt, idx = "", 1
    total = len(whisper_words)

    for i, word in enumerate(lyric_words):
        if i >= total:
            logger.warning("Whisper timestamps exhausted — %d lyric word(s) left unaligned.", len(lyric_words) - i)
            break
        srt += f"{idx}\n"
        srt += f"{format_srt_time(whisper_words[i]['start'])} --> {format_srt_time(whisper_words[i]['end'])}\n"
        srt += f"{word}\n\n"
        idx += 1

    logger.info("Aligned %d / %d lyric words.", idx - 1, len(lyric_words))
    return srt
