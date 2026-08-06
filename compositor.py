"""compositor.py — Two-pass compositing: FFmpeg ASS burn-in → MoviePy mask overlay.

Pipeline (sandwich):
    Layer 1: Base video with ASS subtitles burned in via FFmpeg
    Layer 2: Foreground subject (base video masked by SAM 2 B&W mask)
    Result:  Subtitles appear BEHIND the person
"""

import os
import subprocess
import logging
import tempfile
import shutil

from moviepy import VideoFileClip, CompositeVideoClip

import sys

logger = logging.getLogger("compositor")


def _get_ffmpeg_encoder() -> tuple[str, list[str]]:
    """Detect optimal video encoder for the current platform (macOS VideoToolbox vs libx264)."""
    if sys.platform == "darwin":
        try:
            res = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True)
            if "h264_videotoolbox" in res.stdout:
                logger.info("Using macOS VideoToolbox hardware video encoder (h264_videotoolbox).")
                return "h264_videotoolbox", ["-b:v", "6M"]
        except Exception:
            pass
    return "libx264", ["-preset", "fast", "-crf", "18"]


def _burn_ass_subtitles(base_video_path: str, ass_path: str, output_path: str) -> str:
    """Burns ASS subtitles onto the base video using FFmpeg's ass filter.

    This is Step 1 of the sandwich — produces a video with subtitles baked in,
    which will then have the foreground mask overlaid on top.

    Returns the path to the output video with subtitles.
    """
    # Use clean temporary file without special characters or spaces to avoid FFmpeg filter escaping bugs
    with tempfile.NamedTemporaryFile(suffix=".ass", delete=False) as tmp_ass:
        clean_ass_path = tmp_ass.name
    shutil.copy2(ass_path, clean_ass_path)

    encoder, enc_opts = _get_ffmpeg_encoder()

    cmd = [
        "ffmpeg",
        "-y",  # overwrite
        "-i", base_video_path,
        "-vf", f"subtitles=filename='{clean_ass_path}'",
        "-c:v", encoder,
    ] + enc_opts + [
        "-c:a", "aac",
        "-b:a", "192k",
        output_path,
    ]

    logger.info("Burning ASS subtitles via FFmpeg (encoder: %s)...", encoder)
    logger.debug("FFmpeg command: %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if os.path.exists(clean_ass_path):
        os.remove(clean_ass_path)

    if result.returncode != 0:
        logger.error("FFmpeg subtitle burn-in failed:\n%s", result.stderr)
        raise RuntimeError(f"FFmpeg subtitle burn-in failed: {result.stderr[-500:]}")

    logger.info("Subtitles burned into: %s", output_path)
    return output_path


def _apply_mask_overlay(subbed_video_path: str, base_video_path: str, mask_video_path: str, output_path: str):
    """Overlays a masked foreground (person) on top of the subbed video.

    This is Step 2: the subtitle-burned video is the background,
    and the original base video with the SAM mask applied becomes the foreground.
    The result: subtitles appear behind the person.
    """
    num_threads = os.cpu_count() or 4
    encoder, _ = _get_ffmpeg_encoder()
    logger.info("Applying mask overlay via MoviePy (threads=%d, codec=%s)...", num_threads, encoder)

    # Background: video with subtitles already burned in
    bg_clip = VideoFileClip(subbed_video_path)

    # Foreground: original video masked by SAM output
    fg_clip = VideoFileClip(base_video_path)
    mask_clip = VideoFileClip(mask_video_path)
    mask = mask_clip.to_mask()
    fg_clip = fg_clip.with_mask(mask)

    # Composite: bg (subs) + fg (masked person on top)
    final = CompositeVideoClip([bg_clip, fg_clip.with_position("center")])

    final.write_videofile(
        output_path,
        fps=bg_clip.fps,
        codec=encoder,
        audio_codec="aac",
        threads=num_threads,
    )

    bg_clip.close()
    fg_clip.close()
    mask_clip.close()
    final.close()

    logger.info("Final composite written to: %s", output_path)


def _composite_native_moviepy(base_vid: str, mask_vid: str, bg_ass: str, fg_ass: str, out_vid: str):
    """Fallback 100% Python native MoviePy sandwich compositor (requires zero FFmpeg filter flags)."""
    import pysubs2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from moviepy import VideoFileClip, CompositeVideoClip, VideoClip

    logger.info("Running native MoviePy sandwich compositor...")
    base_clip = VideoFileClip(base_vid)
    w, h = base_clip.size
    fps = base_clip.fps
    dur = base_clip.duration

    def make_sub_clip(ass_path, default_color):
        if not ass_path or not os.path.exists(ass_path):
            return None
        subs = pysubs2.load(ass_path)
        if not subs:
            return None

        try:
            font = ImageFont.truetype("Impact", size=int(h * 0.12))
        except Exception:
            font = ImageFont.load_default()

        def make_frame(t):
            ms = int(t * 1000)
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)

            for line in subs:
                if line.start <= ms <= line.end:
                    import re
                    txt = re.sub(r"\{.*?\}", "", line.text).strip()
                    for tag in ["[BOLD_START]", "[BOLD_END]", "[ITALIC_START]", "[ITALIC_END]", "[IMPACT_START]", "[IMPACT_END]"]:
                        txt = txt.replace(tag, "")
                    if not txt:
                        continue

                    # Position
                    pos_m = re.search(r"\\pos\((\d+),(\d+)\)", line.text)
                    if pos_m:
                        px, py = int(pos_m.group(1)), int(pos_m.group(2))
                    else:
                        px, py = w // 2, int(h * 0.35 if "bg" in ass_path else h * 0.75)

                    fill_c = (255, 255, 0, 255) if ("bg" in ass_path or r"\c&H" in line.text) else default_color
                    
                    bbox = draw.textbbox((0, 0), txt, font=font)
                    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    tx, ty = px - tw // 2, py - th // 2
                    draw.text((tx, ty), txt, font=font, fill=fill_c, stroke_width=5, stroke_fill=(0, 0, 0, 255))

            return np.array(img)

        return VideoClip(make_frame, duration=dur).with_fps(fps)

    layers = [base_clip]

    bg_sub_clip = make_sub_clip(bg_ass, (255, 255, 0, 255))
    if bg_sub_clip:
        layers.append(bg_sub_clip)

    if mask_vid and os.path.exists(mask_vid):
        fg_clip = VideoFileClip(base_vid)
        mask_clip = VideoFileClip(mask_vid)
        fg_clip = fg_clip.with_mask(mask_clip.to_mask())
        layers.append(fg_clip.with_position("center"))

    fg_sub_clip = make_sub_clip(fg_ass, (255, 255, 255, 255))
    if fg_sub_clip:
        layers.append(fg_sub_clip)

    final = CompositeVideoClip(layers)
    encoder, _ = _get_ffmpeg_encoder()
    final.write_videofile(out_vid, fps=fps, codec=encoder, audio_codec="aac", threads=os.cpu_count() or 4)

    base_clip.close()
    final.close()
    logger.info("Native MoviePy sandwich composite written to: %s", out_vid)


def composite_ugc_video(
    base_video_path: str,
    mask_video_path: str,
    bg_ass_path: str,
    fg_ass_path: str,
    output_path: str,
    colors: dict | None = None,
    font_dir: str | None = None,
):
    """Three-pass sandwich compositing pipeline with automatic MoviePy fallback.

    Args:
        base_video_path: Original video file
        mask_video_path: B&W mask video from SAM 2
        bg_ass_path: Path to the .ass subtitle file for background layer
        fg_ass_path: Path to the .ass subtitle file for foreground layer
        output_path: Final output video path
        colors: Dict with fill_color and stroke_color (unused here — already in .ass)
        font_dir: Optional directory containing custom font files
    """
    cache_dir = os.path.dirname(output_path)
    if bg_ass_path and os.path.exists(bg_ass_path):
        cache_dir = os.path.dirname(bg_ass_path)
    
    bg_subbed_intermediate = os.path.join(cache_dir, "_bg_subbed_intermediate.mp4")
    sandwich_intermediate = os.path.join(cache_dir, "_sandwich_intermediate.mp4")

    try:
        current_base = base_video_path
        
        # Step 1: Burn Background ASS subtitles onto the base video
        if bg_ass_path and os.path.exists(bg_ass_path):
            try:
                _burn_ass_subtitles(current_base, bg_ass_path, bg_subbed_intermediate)
                current_base = bg_subbed_intermediate
            except Exception as exc:
                logger.warning("FFmpeg burn-in failed (%s). Falling back to native MoviePy sandwich compositor...", exc)
                _composite_native_moviepy(base_video_path, mask_video_path, bg_ass_path, fg_ass_path, output_path)
                return

        # Step 2: Apply the foreground mask overlay
        _apply_mask_overlay(current_base, base_video_path, mask_video_path, sandwich_intermediate)
        
        # Step 3: Burn Foreground ASS subtitles onto the composited video
        if fg_ass_path and os.path.exists(fg_ass_path):
            try:
                _burn_ass_subtitles(sandwich_intermediate, fg_ass_path, output_path)
            except Exception as exc:
                logger.warning("FFmpeg burn-in failed (%s). Falling back to native MoviePy sandwich compositor...", exc)
                _composite_native_moviepy(base_video_path, mask_video_path, bg_ass_path, fg_ass_path, output_path)
        else:
            shutil.copy2(sandwich_intermediate, output_path)
            
    finally:
        # Clean up intermediate files
        for temp_file in [bg_subbed_intermediate, sandwich_intermediate]:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                    logger.debug("Cleaned up intermediate file: %s", temp_file)
                except OSError:
                    pass
