"""Pipeline metadata collection and persistence."""

import os
import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger("yt_timed_lyrics.meta")


def _resolve_engine(use_modal: Optional[bool], use_mlx: Optional[bool]) -> str:
    if use_mlx:
        return "mlx"
    if use_modal:
        return "modal"
    return "local"


def _resolve_whisper_config(engine: str) -> Dict[str, Any]:
    if engine == "mlx":
        model = os.environ.get("MLX_WHISPER_MODEL", "mlx-community/whisper-base-mlx")
        return {"model": model, "device": "apple_silicon"}
    if engine == "modal":
        model = os.environ.get("MODAL_GPU", "T4")
        return {"model": f"large-v3 (GPU: {model})", "device": "cloud"}
    model = os.environ.get("WHISPER_MODEL", "base")
    device = os.environ.get("WHISPER_DEVICE", "cpu")
    return {"model": model, "device": device}


def write_metadata(out_dir: str, meta: Dict[str, Any]) -> str:
    """Write a meta.json sidecar file to out_dir and return the path."""
    meta["generated_at"] = datetime.now(timezone.utc).isoformat()
    path = os.path.join(out_dir, "meta.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    logger.info("Metadata written → %s", path)
    return path


def build_fetch_meta(
    url: str,
    lang: str,
    word_level: bool,
    use_modal: Optional[bool],
    use_mlx: Optional[bool],
    youtube_info: Optional[Dict[str, Any]] = None,
    genius_info: Optional[Dict[str, Any]] = None,
    transcription_info: Optional[Dict[str, Any]] = None,
    captions: Optional[Dict[str, str]] = None,
    output_files: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build the metadata dict for a fetch pipeline run."""
    engine = _resolve_engine(use_modal, use_mlx)
    meta: Dict[str, Any] = {
        "pipeline": "fetch",
        "input": {
            "url": url,
            "lang": lang,
            "word_level": word_level,
            "engine": engine,
        },
    }
    if youtube_info:
        meta["youtube"] = {
            "video_id": youtube_info.get("id"),
            "title": youtube_info.get("title"),
            "uploader": youtube_info.get("uploader"),
            "duration": youtube_info.get("duration"),
            "webpage_url": youtube_info.get("webpage_url") or url,
            "thumbnail": youtube_info.get("thumbnail"),
            "upload_date": youtube_info.get("upload_date"),
        }
    if genius_info:
        meta["lyrics"] = genius_info
    whisper = _resolve_whisper_config(engine)
    meta["transcription"] = {
        "engine": engine,
        "whisper_model": whisper["model"],
        "whisper_device": whisper["device"],
    }
    if transcription_info:
        meta["transcription"]["detected_language"] = transcription_info.get("language")
        meta["transcription"]["language_probability"] = transcription_info.get("language_probability")
        meta["transcription"]["segment_count"] = transcription_info.get("segment_count")
    if captions:
        meta["captions"] = captions
    if output_files:
        meta["output"] = output_files
    return meta


def build_ugc_meta(
    video_path: str,
    style: int,
    font_name: Optional[str],
    font_dir: Optional[str],
    base_color: Optional[str],
    impact_color: Optional[str],
    burn: bool,
    use_modal: Optional[bool],
    use_mlx: Optional[bool],
    preset: Optional[str] = None,
    video_info: Optional[Dict[str, Any]] = None,
    colors: Optional[Dict[str, Any]] = None,
    mask_info: Optional[Dict[str, Any]] = None,
    transcription_info: Optional[Dict[str, Any]] = None,
    captions: Optional[Dict[str, str]] = None,
    output_files: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build the metadata dict for a ugc-mask pipeline run."""
    engine = _resolve_engine(use_modal, use_mlx)
    meta: Dict[str, Any] = {
        "pipeline": "ugc_mask",
        "input": {
            "video": os.path.abspath(video_path),
            "style": style,
            "preset": preset,
            "font": font_name,
            "font_dir": font_dir,
            "base_color": base_color,
            "impact_color": impact_color,
            "burn": burn,
            "engine": engine,
        },
    }
    if video_info:
        meta["video"] = video_info
    if colors:
        meta["colors"] = {
            "fill_color": list(colors["fill_color"]) if colors.get("fill_color") else None,
            "stroke_color": list(colors["stroke_color"]) if colors.get("stroke_color") else None,
        }
    if mask_info:
        meta["mask"] = mask_info
    whisper = _resolve_whisper_config(engine)
    meta["transcription"] = {
        "engine": engine,
        "whisper_model": whisper["model"],
        "whisper_device": whisper["device"],
    }
    if transcription_info:
        meta["transcription"]["detected_language"] = transcription_info.get("language")
        meta["transcription"]["language_probability"] = transcription_info.get("language_probability")
        meta["transcription"]["segment_count"] = transcription_info.get("segment_count")
    if captions:
        meta["captions"] = captions
    if output_files:
        meta["output"] = output_files
    return meta
