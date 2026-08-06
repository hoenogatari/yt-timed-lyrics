"""transcriber.py — Modal GPU transcription + Genius lyrics alignment."""

import modal
import os

app = modal.App("yt-timed-lyrics")

# Persistent volume for caching the Whisper model (~3GB)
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


def _format_time(seconds: float) -> str:
    h  = int(seconds // 3600)
    m  = int((seconds % 3600) // 60)
    s  = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ── Raw transcription (no Genius lyrics available) ───────────────
def _raw_transcription(segments, logger) -> str:
    srt, idx = "", 1
    for seg in segments:
        srt += f"{idx}\n"
        srt += f"{_format_time(seg.start)} --> {_format_time(seg.end)}\n"
        srt += f"{seg.text.strip()}\n\n"
        if idx % 10 == 0:
            logger.info("Processed %d segments…", idx)
        idx += 1
    return srt


# ── Aligned transcription (Genius lyrics available) ──────────────
def _aligned_transcription(segments, official_lyrics, logger) -> str:
    import re

    # Clean section headers like [Intro], [Chorus], etc.
    clean = re.sub(r"\[.*?\]", "", official_lyrics)
    lines = [l.strip() for l in clean.split("\n") if l.strip()]

    # Flatten Whisper output to word-level timestamps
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
            srt += f"{_format_time(start_t)} --> {_format_time(end_t)}\n"
            srt += f"{line}\n\n"
            idx += 1
        elif wi >= total:
            skipped = len(lines) - idx + 1
            logger.warning(
                "Whisper words exhausted — %d lyric line(s) left unaligned.",
                skipped,
            )
            break

    logger.info("Aligned %d / %d lyric lines.", idx - 1, len(lines))
    return srt


# ── Word-level transcription (one word per subtitle) ─────────────
def _word_level_srt(segments, logger) -> str:
    srt, idx = "", 1
    for seg in segments:
        for w in seg.words:
            word = w.word.strip()
            if not word:
                continue
            srt += f"{idx}\n"
            srt += f"{_format_time(w.start)} --> {_format_time(w.end)}\n"
            srt += f"{word}\n\n"
            idx += 1
    logger.info("Generated %d word-level SRT entries.", idx - 1)
    return srt


# ── Aligned word-level (Genius words + Whisper timestamps) ───────
def _aligned_word_level_srt(segments, official_lyrics, logger) -> str:
    import re

    clean = re.sub(r"\[.*?\]", "", official_lyrics)
    lyric_words = []
    for line in clean.split("\n"):
        for w in line.split():
            w = w.strip()
            if w:
                lyric_words.append(w)

    # Flatten Whisper word timestamps
    whisper_words = []
    for seg in segments:
        for w in seg.words:
            if w.word.strip():
                whisper_words.append({"start": w.start, "end": w.end})

    logger.info("Aligning %d Whisper timestamps → %d lyric words",
                len(whisper_words), len(lyric_words))

    srt, idx = "", 1
    total = len(whisper_words)

    for i, word in enumerate(lyric_words):
        if i >= total:
            logger.warning(
                "Whisper timestamps exhausted — %d lyric word(s) left unaligned.",
                len(lyric_words) - i,
            )
            break
        srt += f"{idx}\n"
        srt += f"{_format_time(whisper_words[i]['start'])} --> {_format_time(whisper_words[i]['end'])}\n"
        srt += f"{word}\n\n"
        idx += 1

    logger.info("Aligned %d / %d lyric words.", idx - 1, len(lyric_words))
    return srt


def _run_whisper_and_align(model, audio_bytes: bytes, official_lyrics: str = None, language: str = "en", word_level: bool = False, logger=None) -> dict:
    """Common transcription and alignment pipeline using a loaded Whisper model."""
    import tempfile
    import os

    if logger is None:
        import logging
        logger = logging.getLogger("transcriber")

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        logger.info("Transcribing audio…")
        transcribe_opts = {"word_timestamps": True}
        if language:
            transcribe_opts["language"] = language
            logger.info("Language set to '%s'.", language)
        if official_lyrics:
            import re
            clean_prompt = re.sub(r"\[.*?\]", "", official_lyrics)  # strip [Chorus] etc.
            transcribe_opts["initial_prompt"] = clean_prompt
            logger.info("Using Genius lyrics as initial prompt for Whisper.")

        segments, info = model.transcribe(tmp_path, **transcribe_opts)
        logger.info(
            "Detected language '%s' (confidence %.0f%%)",
            info.language,
            info.language_probability * 100,
        )

        segments = list(segments)

        if official_lyrics:
            srt = _aligned_transcription(segments, official_lyrics, logger)
        else:
            srt = _raw_transcription(segments, logger)

        result = {"lines": srt}

        if word_level:
            if official_lyrics:
                result["words"] = _aligned_word_level_srt(segments, official_lyrics, logger)
            else:
                result["words"] = _word_level_srt(segments, logger)

        logger.info("Done — %d line-level SRT entries generated.", srt.count("\n\n"))
        return result
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def transcribe_mlx(
    audio_bytes: bytes,
    official_lyrics: str = None,
    language: str = "en",
    word_level: bool = False,
    model_name: str = None,
) -> dict:
    """Transcribe audio locally on Apple Silicon using mlx-whisper."""
    import tempfile
    import logging
    import mlx_whisper

    log = logging.getLogger("transcriber-mlx")
    model_path = model_name or os.environ.get("MLX_WHISPER_MODEL", "mlx-community/whisper-base-mlx")
    log.info("Transcribing locally with MLX Whisper ('%s') on Apple Silicon…", model_path)

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        kwargs = {"word_timestamps": True}
        if language and language != "auto":
            kwargs["language"] = language

        result_dict = mlx_whisper.transcribe(tmp_path, path_or_hf_repo=model_path, **kwargs)

        class SimpleWord:
            def __init__(self, word, start, end):
                self.word = word
                self.start = start
                self.end = end

        class SimpleSegment:
            def __init__(self, text, start, end, words):
                self.text = text
                self.start = start
                self.end = end
                self.words = words

        segments = []
        for s in result_dict.get("segments", []):
            words = [SimpleWord(w["word"], w["start"], w["end"]) for w in s.get("words", [])]
            segments.append(SimpleSegment(s.get("text", ""), s.get("start", 0.0), s.get("end", 0.0), words))

        if official_lyrics:
            srt = _aligned_transcription(segments, official_lyrics, log)
        else:
            srt = _raw_transcription(segments, log)

        res = {"lines": srt}
        if word_level:
            if official_lyrics:
                res["words"] = _aligned_word_level_srt(segments, official_lyrics, log)
            else:
                res["words"] = _word_level_srt(segments, log)

        log.info("Done MLX transcription — %d line-level SRT entries generated.", srt.count("\n\n"))
        return res
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def transcribe_local(
    audio_bytes: bytes,
    official_lyrics: str = None,
    language: str = "en",
    word_level: bool = False,
    model_name: str = None,
    device: str = None,
) -> dict:
    """Transcribe audio locally using faster-whisper without Modal."""
    from faster_whisper import WhisperModel
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("transcriber-local")

    model_name = model_name or os.environ.get("WHISPER_MODEL", "base")
    device = device or os.environ.get("WHISPER_DEVICE", "cpu")
    cpu_threads = int(os.environ.get("CPU_THREADS", str(os.cpu_count() or 4)))
    compute_type = "int8" if device == "cpu" else "float16"

    logger.info("Loading local faster-whisper model '%s' on %s (threads=%d, compute_type=%s)…", model_name, device, cpu_threads, compute_type)
    model = WhisperModel(model_name, device=device, compute_type=compute_type, cpu_threads=cpu_threads)

    return _run_whisper_and_align(model, audio_bytes, official_lyrics, language, word_level, logger)


# ── Modal GPU Function ──────────────────────────────────────────
@app.function(image=image, gpu=MODAL_GPU, timeout=600, volumes={MODEL_DIR: model_volume})
def transcribe_remote(audio_bytes: bytes, official_lyrics: str = None, language: str = "en", word_level: bool = False) -> dict:
    """Transcribe audio on Modal cloud GPU."""
    from faster_whisper import WhisperModel
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("transcriber-remote")

    # Load model from volume cache, or download and cache it
    model_path = os.path.join(MODEL_DIR, "large-v3")
    if os.path.exists(model_path):
        logger.info("Loading cached faster-whisper large-v3 from volume…")
        model = WhisperModel(model_path, device="cuda", compute_type="float16")
    else:
        logger.info("Downloading faster-whisper large-v3 (first run, will be cached)…")
        model = WhisperModel("large-v3", device="cuda", compute_type="float16",
                             download_root=MODEL_DIR)
        model_volume.commit()
        logger.info("Model cached to volume for future runs.")

    return _run_whisper_and_align(model, audio_bytes, official_lyrics, language, word_level, logger)


# Alias for backward compatibility
transcribe_modal = transcribe_remote


def transcribe(
    audio_bytes: bytes,
    official_lyrics: str = None,
    language: str = "en",
    word_level: bool = False,
    use_modal: bool | None = None,
    use_mlx: bool | None = None,
) -> dict:
    """Unified entrypoint for transcription.

    Routes to MLX local runtime if use_mlx is True,
    otherwise Modal GPU if use_modal is True (or USE_MODAL env is "true"),
    otherwise faster-whisper locally.
    """
    if use_mlx is None:
        use_mlx_env = os.environ.get("USE_MLX", "false").lower()
        use_mlx = use_mlx_env in ("true", "1", "yes")

    if use_modal is None and not use_mlx:
        use_modal_env = os.environ.get("USE_MODAL", "false").lower()
        use_modal = use_modal_env in ("true", "1", "yes")

    import logging
    log = logging.getLogger("transcriber")

    if use_mlx:
        return transcribe_mlx(audio_bytes, official_lyrics, language, word_level)
    elif use_modal:
        log.info("Sending audio to Modal for GPU transcription…")
        with app.run():
            return transcribe_remote.remote(audio_bytes, official_lyrics, language, word_level)
    else:
        log.info("Transcribing audio locally with faster-whisper…")
        return transcribe_local(audio_bytes, official_lyrics, language, word_level)

