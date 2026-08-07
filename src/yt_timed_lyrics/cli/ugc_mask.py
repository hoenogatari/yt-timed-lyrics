"""CLI command implementation for UGC masked video captioning."""

import os
import time
import shutil
import logging
from typing import Optional

from moviepy import VideoFileClip

from yt_timed_lyrics.transcriber import transcribe
from yt_timed_lyrics.video.masker import generate_mask_video_fast
from yt_timed_lyrics.modal.masker import generate_mask_video, app as masker_app
from yt_timed_lyrics.video.color_extractor import get_subtitle_colors
from yt_timed_lyrics.video.compositor import composite_ugc_video
from yt_timed_lyrics.subtitles.ass_engine import generate_ass_from_srt
from yt_timed_lyrics.meta import build_ugc_meta, write_metadata

logger = logging.getLogger("yt_timed_lyrics.cli.ugc_mask")


def parse_color_str(color_name: Optional[str]) -> Optional[tuple[int, int, int]]:
    if not color_name:
        return None
    cmap = {
        "yellow": (255, 255, 0),
        "white": (255, 255, 255),
        "black": (0, 0, 0),
        "red": (255, 0, 0),
        "cyan": (0, 255, 255),
        "green": (0, 255, 0),
    }
    clean = color_name.lower().strip()
    if clean in cmap:
        return cmap[clean]
    if clean.startswith("#") and len(clean) == 7:
        return (int(clean[1:3], 16), int(clean[3:5], 16), int(clean[5:7], 16))
    return None


from yt_timed_lyrics.subtitles.config import get_preset

def run_ugc_pipeline(
    video_path: str,
    style: int = 3,
    preset: Optional[str] = None,
    font_dir: Optional[str] = None,
    font_name: Optional[str] = None,
    base_color: Optional[str] = None,
    impact_color: Optional[str] = None,
    burn: bool = False,
    use_modal: Optional[bool] = None,
    use_mlx: Optional[bool] = None,
):
    """Execute UGC masked subtitle generation and optional video compositing pipeline."""
    preset_obj = get_preset(preset) if preset else get_preset()
    if preset:
        style = preset_obj.style_mode

    if not os.path.exists(video_path):
        logger.error("Video file not found: %s", video_path)
        return

    video_dir = os.path.dirname(os.path.abspath(video_path))
    cache_dir = os.path.join(video_dir, ".cache")
    os.makedirs(cache_dir, exist_ok=True)

    basename = os.path.basename(video_path)
    safe_basename = os.path.splitext(basename)[0]

    timestamp = int(time.time())
    out_dir = os.path.join(video_dir, f"{timestamp}_{safe_basename}")
    os.makedirs(out_dir, exist_ok=True)

    audio_path = os.path.join(cache_dir, basename + ".mp3")
    srt_path = os.path.join(cache_dir, basename + ".srt")
    mask_path = os.path.join(cache_dir, basename + "_mask.mp4")
    ass_path = os.path.join(out_dir, f"{safe_basename}.ass")

    trans_meta = {}
    if not os.path.exists(audio_path):
        logger.info("Extracting audio from video for transcription...")
        clip = VideoFileClip(video_path)
        clip.audio.write_audiofile(audio_path, logger=None)
        clip.close()

    if not os.path.exists(srt_path):
        logger.info("Transcribing audio for word-level timestamps...")
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()
        result = transcribe(audio_bytes, None, None, True, use_modal=use_modal, use_mlx=use_mlx)
        trans_meta = result.pop("_meta", {})

        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(result.get("words", result.get("lines")))
    else:
        logger.info("Using cached transcription from .cache...")

    with open(srt_path, "r", encoding="utf-8") as f:
        srt_content = f.read()

    mask_engine = "cached"
    if not os.path.exists(mask_path):
        with open(video_path, "rb") as f:
            video_bytes = f.read()

        if use_modal:
            logger.info("Sending video to Modal for SAM tracking...")
            mask_engine = "sam2_modal"
            import modal
            modal.enable_output()
            with masker_app.run():
                mask_bytes = generate_mask_video.remote(video_bytes)
        else:
            logger.info("Running fast local subject segmentation...")
            mask_engine = "fast_local"
            try:
                mask_bytes = generate_mask_video_fast(video_bytes)
            except Exception as exc_fast:
                logger.warning("Fast segmentation failed (%s), falling back to SAM 2...", exc_fast)
                mask_bytes = generate_mask_video.local(video_bytes)
                mask_engine = "sam2_local"

        with open(mask_path, "wb") as f:
            f.write(mask_bytes)
    else:
        logger.info("Using cached mask track from .cache...")

    # Copy mask clip into run directory for easy access
    out_mask_name = f"{safe_basename}_mask.mp4"
    out_mask_path = os.path.join(out_dir, out_mask_name)
    if not os.path.exists(out_mask_path):
        shutil.copy2(mask_path, out_mask_path)

    # Resolve theme colors
    parsed_base = parse_color_str(base_color) if base_color else None
    if parsed_base:
        fill_color = parsed_base
        stroke_color = (0, 0, 0)
    elif preset:
        fill_color = preset_obj.theme.fill_color
        stroke_color = preset_obj.theme.stroke_color
    else:
        logger.info("Extracting dominant video colors...")
        colors = get_subtitle_colors(video_path)
        fill_color = colors["fill_color"]
        stroke_color = colors["stroke_color"]

    # Resolve impact color
    if impact_color:
        parsed_impact = parse_color_str(impact_color)
    else:
        parsed_impact = preset_obj.theme.impact_color

    # Resolve fonts
    if font_name:
        font_pool = [font_name]
    else:
        font_pool = preset_obj.typography.font_pool

    probe_clip = VideoFileClip(video_path)
    video_w, video_h = probe_clip.size
    video_fps = probe_clip.fps or 30.0
    probe_clip.close()

    logger.info("Generating styled ASS subtitles (Mode %d, Preset '%s')...", style, preset_obj.name)
    paths = generate_ass_from_srt(
        srt_path=srt_path,
        mask_video_path=mask_path,
        output_ass_path=ass_path,
        video_w=video_w,
        video_h=video_h,
        video_fps=video_fps,
        fill_color=fill_color,
        stroke_color=stroke_color,
        impact_color=parsed_impact,
        font_pool=font_pool,
        style_mode=style,
    )
    bg_ass_path = paths.get("bg_ass")
    fg_ass_path = paths.get("fg_ass")

    out_video_path = os.path.join(out_dir, basename)
    if not os.path.exists(out_video_path):
        shutil.copy2(video_path, out_video_path)

    colors_dict = {"fill_color": fill_color, "stroke_color": stroke_color}

    if burn:
        burned_path = os.path.join(out_dir, f"{safe_basename}_ugc_style{style}_burned.mp4")
        logger.info("Burning subtitles to final video with colors: Fill %s, Stroke %s...", fill_color, stroke_color)
        composite_ugc_video(video_path, mask_path, bg_ass_path, fg_ass_path, burned_path, colors_dict, font_dir)
        logger.info("✅ Burned UGC Video ready at: %s", burned_path)
    else:
        logger.info("Skipping burn-in process (--burn not provided).")

    output_files = {
        "video_copy": basename,
        "mask_video": out_mask_name,
        "bg_ass": os.path.basename(bg_ass_path) if bg_ass_path else None,
        "fg_ass": os.path.basename(fg_ass_path) if fg_ass_path else None,
    }
    if burn:
        output_files["burned_video"] = f"{safe_basename}_ugc_style{style}_burned.mp4"

    captions = {"word_srt": srt_content}

    mask_info = {
        "mask_video": out_mask_name,
        "segmentation_engine": mask_engine,
        "cached": mask_engine == "cached",
        "file_size_bytes": os.path.getsize(out_mask_path) if os.path.exists(out_mask_path) else 0,
    }

    meta = build_ugc_meta(
        video_path=video_path,
        style=style,
        preset=preset_obj.name,
        font_name=font_name or (font_pool[0] if font_pool else "Impact"),
        font_dir=font_dir,
        base_color=base_color,
        impact_color=impact_color,
        burn=burn,
        use_modal=use_modal,
        use_mlx=use_mlx,
        video_info={
            "width": video_w,
            "height": video_h,
            "fps": video_fps,
            "basename": basename,
        },
        colors=colors_dict,
        mask_info=mask_info,
        transcription_info=trans_meta,
        captions=captions,
        output_files=output_files,
    )
    write_metadata(out_dir, meta)

    logger.info("📂 Output files organized in: %s", out_dir)
