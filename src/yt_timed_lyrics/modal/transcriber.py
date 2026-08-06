"""Modal cloud GPU speech-to-text transcription backend."""

import os
import modal
from typing import Optional, Dict

app = modal.App("yt-timed-lyrics")

model_volume = modal.Volume.from_name("whisper-model-cache", create_if_missing=True)
MODEL_DIR = "/cache/whisper"
MODAL_GPU = os.environ.get("MODAL_GPU", "T4")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("ffmpeg")
    .pip_install(
        "faster-whisper",
        "torch",
        "torchaudio",
        "thefuzz[speedup]",
    )
)


@app.function(image=image, gpu=MODAL_GPU, timeout=600, volumes={MODEL_DIR: model_volume})
def transcribe_remote(
    audio_bytes: bytes,
    official_lyrics: Optional[str] = None,
    language: str = "en",
    word_level: bool = False,
) -> Dict[str, str]:
    """Transcribe audio on Modal cloud GPU."""
    from faster_whisper import WhisperModel
    import logging
    from yt_timed_lyrics.transcriber.local import run_whisper_and_align

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("yt_timed_lyrics.modal.transcriber")

    model_path = os.path.join(MODEL_DIR, "large-v3")
    if os.path.exists(model_path):
        logger.info("Loading cached faster-whisper large-v3 from volume…")
        model = WhisperModel(model_path, device="cuda", compute_type="float16")
    else:
        logger.info("Downloading faster-whisper large-v3 (first run, will be cached)…")
        model = WhisperModel("large-v3", device="cuda", compute_type="float16", download_root=MODEL_DIR)
        model_volume.commit()
        logger.info("Model cached to volume for future runs.")

    return run_whisper_and_align(model, audio_bytes, official_lyrics, language, word_level)
