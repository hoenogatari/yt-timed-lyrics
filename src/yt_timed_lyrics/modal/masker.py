"""Modal cloud GPU subject segmentation SAM-2 backend."""

import os
import modal

app = modal.App("yt-lyrics-masker")

MODEL_DIR = "/models"
model_volume = modal.Volume.from_name("sam2-model-cache", create_if_missing=True)
MODAL_GPU = os.environ.get("MODAL_GPU", "A10G")

image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.10")
    .apt_install("ffmpeg", "libsm6", "libxext6", "git", "gcc", "g++", "build-essential")
    .pip_install(
        "torch>=2.5.1",
        "torchvision>=0.20.1",
        "opencv-python",
        "moviepy",
        "pillow",
        "transformers",
        "einops",
    )
    .run_commands(
        "git clone https://github.com/facebookresearch/sam2.git /opt/sam2",
        "cd /opt/sam2 && pip install -e .",
    )
)


def _download_sam2_model(logger):
    import urllib.request

    model_name = "sam2_hiera_tiny.pt"
    model_url = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt"

    if os.path.exists(MODEL_DIR):
        model_dir = MODEL_DIR
    else:
        model_dir = os.path.expanduser("~/.cache/sam2")

    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, model_name)

    if not os.path.exists(model_path):
        logger.info("Downloading SAM 2 model %s to %s...", model_name, model_dir)
        urllib.request.urlretrieve(model_url, model_path)
        try:
            model_volume.commit()
        except Exception:
            pass
        logger.info("SAM 2 model downloaded and cached.")
    else:
        logger.info("Using cached SAM 2 model.")

    return model_path


@app.function(
    image=image,
    gpu=MODAL_GPU,
    timeout=600,
    volumes={MODEL_DIR: model_volume}
)
def generate_mask_video(video_bytes: bytes) -> bytes:
    """Takes a video, runs SAM 2 on Modal GPU to track subject, and returns B&W mask video bytes."""
    import tempfile
    import logging
    import cv2
    import torch
    import numpy as np
    from moviepy import ImageSequenceClip, VideoFileClip
    from PIL import Image
    from sam2.build_sam import build_sam2_video_predictor

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("yt_timed_lyrics.modal.masker")

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
        tmp_in.write(video_bytes)
        input_vid_path = tmp_in.name

    frames_dir = tempfile.mkdtemp()
    clip = VideoFileClip(input_vid_path)

    fps = clip.fps or 30.0
    width, height = clip.size

    is_cuda = torch.cuda.is_available()
    proc_fps = fps if is_cuda else min(6.0, fps)
    max_dim = 640 if is_cuda else 480

    is_resized = max(width, height) > max_dim
    if is_resized or proc_fps != fps:
        scale = max_dim / float(max(width, height))
        proc_w, proc_h = int(width * scale), int(height * scale)
        clip_proc = clip.resized(new_size=(proc_w, proc_h))
    else:
        clip_proc = clip
        proc_w, proc_h = width, height

    frame_idx = 0
    for frame in clip_proc.iter_frames(fps=proc_fps):
        frame_name = f"{frame_idx:05d}.jpg"
        frame_path = os.path.join(frames_dir, frame_name)
        Image.fromarray(frame).save(frame_path, quality=85)
        frame_idx += 1

    clip.close()
    if is_resized or proc_fps != fps:
        clip_proc.close()

    model_path = _download_sam2_model(logger)
    model_cfg = "sam2_hiera_t.yaml"

    if torch.cuda.is_available():
        device = torch.device("cuda")
        autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast_ctx = torch.autocast(device_type="cuda", dtype=autocast_dtype)
    else:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        autocast_ctx = torch.no_grad()

    with autocast_ctx:
        predictor = build_sam2_video_predictor(model_cfg, model_path, device=device)
        inference_state = predictor.init_state(
            video_path=frames_dir,
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
        )

        center_x = proc_w // 2
        center_y = proc_h // 2
        points = np.array([[center_x, center_y]], dtype=np.float32)
        labels = np.array([1], np.int32)

        predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=1,
            points=points,
            labels=labels,
        )

        video_segments = {}
        for out_frame_idx, _, out_mask_logits in predictor.propagate_in_video(inference_state):
            mask = (out_mask_logits[0] > 0.0).cpu().numpy().squeeze()
            video_segments[out_frame_idx] = mask

    mask_frames = []
    for i in range(frame_idx):
        if i in video_segments:
            mask = video_segments[i]
            mask_img = (mask * 255).astype(np.uint8)
            if (proc_w, proc_h) != (width, height):
                mask_img = cv2.resize(mask_img, (width, height), interpolation=cv2.INTER_NEAREST)
            mask_rgb = cv2.cvtColor(mask_img, cv2.COLOR_GRAY2RGB)
            mask_frames.append(mask_rgb)
        else:
            mask_frames.append(np.zeros((height, width, 3), dtype=np.uint8))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_out:
        output_vid_path = tmp_out.name

    mask_clip = ImageSequenceClip(mask_frames, fps=proc_fps)
    mask_clip.write_videofile(output_vid_path, codec="libx264", audio=False, logger=None)

    with open(output_vid_path, "rb") as f:
        out_bytes = f.read()

    os.remove(input_vid_path)
    os.remove(output_vid_path)
    import shutil
    shutil.rmtree(frames_dir)

    return out_bytes
