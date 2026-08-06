"""Local faster-whisper transcription engine."""

import os
import tempfile
import logging
from typing import Optional, Dict
from faster_whisper import WhisperModel

from yt_timed_lyrics.transcriber.alignment import (
    raw_transcription_to_srt,
    aligned_transcription_to_srt,
    word_level_to_srt,
    aligned_word_level_to_srt,
)

logger = logging.getLogger("yt_timed_lyrics.transcriber.local")


def run_whisper_and_align(
    model: WhisperModel,
    audio_bytes: bytes,
    official_lyrics: Optional[str] = None,
    language: str = "en",
    word_level: bool = False,
) -> Dict[str, str]:
    """Common transcription and alignment pipeline given a loaded Whisper model."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        logger.info("Transcribing audio locally…")
        transcribe_opts = {"word_timestamps": True}
        if language and language != "auto":
            transcribe_opts["language"] = language
        if official_lyrics:
            import re
            clean_prompt = re.sub(r"\[.*?\]", "", official_lyrics)
            transcribe_opts["initial_prompt"] = clean_prompt

        segments, info = model.transcribe(tmp_path, **transcribe_opts)
        logger.info("Detected language '%s' (confidence %.0f%%)", info.language, info.language_probability * 100)

        segments = list(segments)

        if official_lyrics:
            srt = aligned_transcription_to_srt(segments, official_lyrics)
        else:
            srt = raw_transcription_to_srt(segments)

        result: Dict[str, str] = {"lines": srt}

        if word_level:
            if official_lyrics:
                result["words"] = aligned_word_level_to_srt(segments, official_lyrics)
            else:
                result["words"] = word_level_to_srt(segments)

        result["_meta"] = {
            "language": info.language,
            "language_probability": round(info.language_probability, 4),
            "segment_count": len(segments),
        }

        return result
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def transcribe_local(
    audio_bytes: bytes,
    official_lyrics: Optional[str] = None,
    language: str = "en",
    word_level: bool = False,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, str]:
    """Transcribe audio locally using faster-whisper."""
    model_name = model_name or os.environ.get("WHISPER_MODEL", "base")
    device = device or os.environ.get("WHISPER_DEVICE", "cpu")
    cpu_threads = int(os.environ.get("CPU_THREADS", str(os.cpu_count() or 4)))
    compute_type = "int8" if device == "cpu" else "float16"

    logger.info("Loading local faster-whisper model '%s' on %s (threads=%d, compute_type=%s)…", model_name, device, cpu_threads, compute_type)
    model = WhisperModel(model_name, device=device, compute_type=compute_type, cpu_threads=cpu_threads)

    return run_whisper_and_align(model, audio_bytes, official_lyrics, language, word_level)
