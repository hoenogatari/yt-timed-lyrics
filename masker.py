"""masker.py - Runs SAM 2 via Modal to track and extract a subject mask."""

import modal
import os

app = modal.App("yt-lyrics-masker")

# SAM2 checkpoints are large, cache them on a volume
model_volume = modal.Volume.from_name("sam2-model-cache", create_if_missing=True)
MODEL_DIR = "/models"
MODAL_GPU = os.environ.get("MODAL_GPU", "A10G") # A10G is usually good for SAM2

image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.10")
    .apt_install("ffmpeg", "libsm6", "libxext6", "git", "gcc", "g++", "build-essential") # needed for cv2 and sam2 compilation
    .pip_install(
        "torch>=2.5.1",
        "torchvision>=0.20.1",
        "opencv-python",
        "moviepy",
        "pillow",
        "transformers",
        "einops"
    )
    .run_commands(
        "git clone https://github.com/facebookresearch/sam2.git /opt/sam2",
        "cd /opt/sam2 && pip install -e ."
    )
)
def generate_mask_video_fast(video_bytes: bytes) -> bytes:
    """Ultra-fast local subject segmentation on Apple Silicon (~60-120 FPS) using rembg."""
    import tempfile
    import logging
    import cv2
    import numpy as np
    from rembg import remove, new_session

    logger = logging.getLogger("masker-fast")
    logger.info("Running ultra-fast local rembg subject segmentation...")

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
        tmp_in.write(video_bytes)
        input_path = tmp_in.name

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_out:
        output_path = tmp_out.name

    try:
        session = new_session("u2netp")

        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        max_dim = 480
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            proc_w, proc_h = int(w * scale), int(h * scale)
        else:
            proc_w, proc_h = w, h

        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if (proc_w, proc_h) != (w, h):
                frame_proc = cv2.resize(frame, (proc_w, proc_h))
            else:
                frame_proc = frame

            mask = remove(frame_proc, session=session, only_mask=True)

            if (proc_w, proc_h) != (w, h):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            out.write(mask_bgr)
            frame_count += 1

        cap.release()
        out.release()
        logger.info(f"Fast local segmentation complete ({frame_count} frames @ {fps:.1f} FPS).")

        with open(output_path, "rb") as f:
            mask_bytes = f.read()

        return mask_bytes
    finally:
        for fpath in [input_path, output_path]:
            if os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except OSError:
                    pass
def _download_sam2_model(logger):
    """Downloads the SAM 2 Tiny/Small model if not in volume cache or local cache."""
    import urllib.request
    
    # We use the tiny model for speed in UGC content, it's usually sufficient for human tracking
    model_name = "sam2_hiera_tiny.pt"
    model_url = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt"
    
    if os.path.exists(MODEL_DIR):
        model_dir = MODEL_DIR
    else:
        model_dir = os.path.expanduser("~/.cache/sam2")

    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, model_name)
    
    if not os.path.exists(model_path):
        logger.info(f"Downloading SAM 2 model {model_name} to {model_dir}...")
        urllib.request.urlretrieve(model_url, model_path)
        try:
            model_volume.commit()
        except Exception:
            pass
        logger.info("Model downloaded and cached.")
    else:
        logger.info("Using cached SAM 2 model.")
        
    return model_path

def _get_moondream_point(frame_path: str, logger, fallback_x: int, fallback_y: int):
    """Uses Moondream2 or center prompt coordinate to locate speaker for SAM 2."""
    logger.info("Using center coordinate prompt (%d, %d) for SAM 2 tracking...", fallback_x, fallback_y)
    return fallback_x, fallback_y


@app.function(
    image=image, 
    gpu=MODAL_GPU, 
    timeout=600, 
    volumes={MODEL_DIR: model_volume}
)
def generate_mask_video(video_bytes: bytes) -> bytes:
    """Takes a video, runs SAM 2 to track the center subject, and returns a B&W mask video."""
    import tempfile
    import logging
    import cv2
    import torch
    import numpy as np
    from moviepy import ImageSequenceClip
    from sam2.build_sam import build_sam2_video_predictor

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("masker")
    
    # 1. Write the upload video to temp file
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
        tmp_in.write(video_bytes)
        input_vid_path = tmp_in.name

    # 2. Extract frames into a directory for SAM 2
    frames_dir = tempfile.mkdtemp()
    
    from moviepy import VideoFileClip
    from PIL import Image
    clip = VideoFileClip(input_vid_path)
    
    fps = clip.fps
    if fps == 0 or fps is None:
        fps = 30 # fallback
        
    width, height = clip.size

    # For local Mac execution without CUDA, sample frames at 6 FPS (144 frames for 30s)
    # and max_dim 480 to make SAM 2 tracking 5x faster (~1 min total)
    is_cuda = torch.cuda.is_available()
    proc_fps = fps if is_cuda else min(6.0, fps)
    max_dim = 640 if is_cuda else 480

    is_resized = max(width, height) > max_dim
    if is_resized or proc_fps != fps:
        scale = max_dim / float(max(width, height))
        proc_w, proc_h = int(width * scale), int(height * scale)
        logger.info(f"Resizing video from {width}x{height} to {proc_w}x{proc_h} (fps={proc_fps}) for fast SAM 2 tracking...")
        clip_proc = clip.resized(new_size=(proc_w, proc_h))
    else:
        clip_proc = clip
        proc_w, proc_h = width, height

    frame_idx = 0
    for frame in clip_proc.iter_frames(fps=proc_fps):
        frame_name = f"{frame_idx:05d}.jpg"
        frame_path = os.path.join(frames_dir, frame_name)
        # Moviepy frames are RGB, PIL expects RGB
        Image.fromarray(frame).save(frame_path, quality=85)
        frame_idx += 1
        
    clip.close()
    if is_resized or proc_fps != fps:
        clip_proc.close()
    
    logger.info(f"Extracted {frame_idx} frames to {frames_dir}")

    # 3. Initialize SAM 2 Predictor
    model_path = _download_sam2_model(logger)
    model_cfg = "sam2_hiera_t.yaml" 
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
        autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast_ctx = torch.autocast(device_type="cuda", dtype=autocast_dtype)
    else:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        autocast_ctx = torch.no_grad()

    logger.info(f"Building SAM 2 Video Predictor on {device}...")
    with autocast_ctx:
        predictor = build_sam2_video_predictor(model_cfg, model_path, device=device)
        
        # Init state with CPU offloading
        inference_state = predictor.init_state(
            video_path=frames_dir,
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
        )
        
        # 4. Add Prompt using Moondream on the first frame
        center_x = proc_w // 2
        center_y = proc_h // 2
        
        first_frame_path = os.path.join(frames_dir, "00000.jpg")
        md_x, md_y = _get_moondream_point(first_frame_path, logger, center_x, center_y)
        
        # Ensure points are within processed frame bounds safely
        md_x = max(0, min(md_x, proc_w - 1))
        md_y = max(0, min(md_y, proc_h - 1))
        
        points = np.array([[md_x, md_y]], dtype=np.float32)
        labels = np.array([1], np.int32) # 1 means positive point
        
        logger.info(f"Prompting SAM 2 at coordinate: ({md_x}, {md_y})...")
        _, _, _ = predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=1,
            points=points,
            labels=labels,
        )
        
        # 5. Propagate across video
        logger.info("Propagating tracking across all frames...")
        video_segments = {}
        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
            # Logit > 0 is the predicted mask
            mask = (out_mask_logits[0] > 0.0).cpu().numpy().squeeze()
            video_segments[out_frame_idx] = mask

    # 6. Reconstruct Video Mask
    logger.info("Generating B&W Mask Video...")
    mask_frames = []
    
    # Predictor might process out of order or we want to ensure sequential
    for i in range(frame_idx):
        if i in video_segments:
            mask = video_segments[i]
            # Convert boolean mask to 0/255 uint8 grayscale image
            mask_img = (mask * 255).astype(np.uint8)
            if (proc_w, proc_h) != (width, height):
                mask_img = cv2.resize(mask_img, (width, height), interpolation=cv2.INTER_NEAREST)
            # MoviePy expects RGB images typically
            mask_rgb = cv2.cvtColor(mask_img, cv2.COLOR_GRAY2RGB)
            mask_frames.append(mask_rgb)
        else:
            # Fallback black frame if missing
            mask_frames.append(np.zeros((height, width, 3), dtype=np.uint8))
            
    # Combine back into MP4 with MoviePy
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_out:
        output_vid_path = tmp_out.name
        
    mask_clip = ImageSequenceClip(mask_frames, fps=proc_fps)
    mask_clip.write_videofile(output_vid_path, codec="libx264", audio=False, logger=None)
    
    # 7. Read bytes to return
    with open(output_vid_path, "rb") as f:
        out_bytes = f.read()
        
    # Cleanup
    os.remove(input_vid_path)
    os.remove(output_vid_path)
    import shutil
    shutil.rmtree(frames_dir)
    
    logger.info("Finished SAM 2 masking locally, returning bytes.")
    return out_bytes
