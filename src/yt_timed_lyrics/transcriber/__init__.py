"""Transcription package providing unified interface across MLX, faster-whisper local, and Modal cloud GPU."""

import os
import logging
from typing import Optional, Dict

from yt_timed_lyrics.transcriber.local import transcribe_local
from yt_timed_lyrics.mlx import transcribe_mlx
from yt_timed_lyrics.modal import transcriber_app as app, transcribe_remote

logger = logging.getLogger("yt_timed_lyrics.transcriber")


def transcribe(
    audio_bytes: bytes,
    official_lyrics: Optional[str] = None,
    language: str = "en",
    word_level: bool = False,
    use_modal: Optional[bool] = None,
    use_mlx: Optional[bool] = None,
) -> Dict[str, str]:
    """Unified entry point for transcription.

    Routes to MLX local runtime if use_mlx is True,
    otherwise Modal GPU if use_modal is True,
    otherwise faster-whisper locally.
    """
    if use_mlx is None:
        use_mlx_env = os.environ.get("USE_MLX", "false").lower()
        use_mlx = use_mlx_env in ("true", "1", "yes")

    if use_modal is None and not use_mlx:
        use_modal_env = os.environ.get("USE_MODAL", "false").lower()
        use_modal = use_modal_env in ("true", "1", "yes")

    if use_mlx:
        return transcribe_mlx(audio_bytes, official_lyrics, language, word_level)
    elif use_modal:
        logger.info("Sending audio to Modal for GPU transcription…")
        with app.run():
            return transcribe_remote.remote(audio_bytes, official_lyrics, language, word_level)
    else:
        logger.info("Transcribing audio locally with faster-whisper…")
        return transcribe_local(audio_bytes, official_lyrics, language, word_level)


__all__ = ["transcribe", "transcribe_local", "transcribe_mlx", "transcribe_remote"]
