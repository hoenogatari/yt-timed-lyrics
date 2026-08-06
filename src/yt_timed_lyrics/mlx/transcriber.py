"""Apple Silicon MLX local speech-to-text transcription engine."""

import os
import tempfile
import logging
from typing import Optional, Dict

from yt_timed_lyrics.transcriber.alignment import (
    raw_transcription_to_srt,
    aligned_transcription_to_srt,
    word_level_to_srt,
    aligned_word_level_to_srt,
)

logger = logging.getLogger("yt_timed_lyrics.mlx.transcriber")


class SimpleWord:
    def __init__(self, word: str, start: float, end: float):
        self.word = word
        self.start = start
        self.end = end


class SimpleSegment:
    def __init__(self, text: str, start: float, end: float, words: list):
        self.text = text
        self.start = start
        self.end = end
        self.words = words


def transcribe_mlx(
    audio_bytes: bytes,
    official_lyrics: Optional[str] = None,
    language: str = "en",
    word_level: bool = False,
    model_name: Optional[str] = None,
) -> Dict[str, str]:
    """Transcribe audio locally on Apple Silicon using mlx-whisper."""
    import mlx_whisper

    model_path = model_name or os.environ.get("MLX_WHISPER_MODEL", "mlx-community/whisper-base-mlx")
    logger.info("Transcribing locally with MLX Whisper ('%s') on Apple Silicon…", model_path)

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        kwargs = {"word_timestamps": True}
        if language and language != "auto":
            kwargs["language"] = language

        result_dict = mlx_whisper.transcribe(tmp_path, path_or_hf_repo=model_path, **kwargs)

        segments = []
        for s in result_dict.get("segments", []):
            words = [SimpleWord(w["word"], w["start"], w["end"]) for w in s.get("words", [])]
            segments.append(SimpleSegment(s.get("text", ""), s.get("start", 0.0), s.get("end", 0.0), words))

        if official_lyrics:
            srt = aligned_transcription_to_srt(segments, official_lyrics)
        else:
            srt = raw_transcription_to_srt(segments)

        res: Dict[str, str] = {"lines": srt}
        if word_level:
            if official_lyrics:
                res["words"] = aligned_word_level_to_srt(segments, official_lyrics)
            else:
                res["words"] = word_level_to_srt(segments)

        res["_meta"] = {
            "language": result_dict.get("language"),
            "language_probability": round(result_dict.get("language_probability", 0.0), 4),
            "segment_count": len(segments),
        }

        return res
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
