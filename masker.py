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

def _download_sam2_model(logger):
    """Downloads the SAM 2 Tiny/Small model if not in volume cache."""
    import urllib.request
    
    # We use the tiny model for speed in UGC content, it's usually sufficient for human tracking
    model_name = "sam2_hiera_tiny.pt"
    model_url = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt"
    
    model_path = os.path.join(MODEL_DIR, model_name)
    
    if not os.path.exists(model_path):
        logger.info(f"Downloading SAM 2 model {model_name} to volume...")
        urllib.request.urlretrieve(model_url, model_path)
        model_volume.commit()
        logger.info("Model downloaded and cached.")
    else:
        logger.info("Using cached SAM 2 model.")
        
    return model_path

def _get_moondream_point(frame_path: str, logger, fallback_x: int, fallback_y: int):
    """Uses Moondream2 to find the person in the frame and return (x, y)."""
    import re
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    
    logger.info("Loading Moondream2 to locate the speaker...")
    model_id = "vikhyatk/moondream2"
    revision = "2024-08-26"
    
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, revision=revision
        ).to("cuda")
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        
        image = Image.open(frame_path)
        enc_image = model.encode_image(image)
        answer = model.answer_question(enc_image, "Point at the face or person.", tokenizer)
        
        logger.info(f"Moondream response: {answer}")
        
        # Expecting something like x, y in normalized coords or raw text.
        # Often Moondream returns normalized coords, e.g., "The face is at [0.45, 0.55]"
        numbers = re.findall(r"0?\.\d+", answer)
        if len(numbers) >= 2:
            norm_x, norm_y = float(numbers[0]), float(numbers[1])
            x, y = int(norm_x * image.width), int(norm_y * image.height)
            logger.info(f"Parsed normalized coordinates: ({x}, {y})")
            return x, y
        else:
            ints = re.findall(r"\d+", answer)
            if len(ints) >= 2:
                # If it's pure pixel coords
                x, y = int(ints[0]), int(ints[1])
                logger.info(f"Parsed pixel coordinates: ({x}, {y})")
                return x, y
            else:
                logger.warning("Could not parse Moondream coordinate output. Using fallback center.")
                return fallback_x, fallback_y
    except Exception as e:
        logger.error(f"Moondream targeting failed: {e}")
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
    
    frame_idx = 0
    for frame in clip.iter_frames():
        frame_name = f"{frame_idx:05d}.jpg"
        frame_path = os.path.join(frames_dir, frame_name)
        # Moviepy frames are RGB, PIL expects RGB
        Image.fromarray(frame).save(frame_path, quality=95)
        frame_idx += 1
        
    clip.close()
    
    logger.info(f"Extracted {frame_idx} frames to {frames_dir}")

    # 3. Initialize SAM 2 Predictor
    model_path = _download_sam2_model(logger)
    
    # Use config that matches the downloaded model (tiny)
    model_cfg = "sam2_hiera_t.yaml" 
    
    # Needs bfloat16 or float16 based on GPU
    device = torch.device("cuda")
    if torch.cuda.is_bf16_supported():
        autocast_dtype = torch.bfloat16
    else:
        autocast_dtype = torch.float16

    logger.info("Building SAM 2 Video Predictor...")
    with torch.autocast(device_type="cuda", dtype=autocast_dtype):
        predictor = build_sam2_video_predictor(model_cfg, model_path, device=device)
        
        # Init state
        inference_state = predictor.init_state(video_path=frames_dir)
        
        # 4. Add Prompt using Moondream on the first frame
        center_x = width // 2
        center_y = height // 2
        
        first_frame_path = os.path.join(frames_dir, "00000.jpg")
        md_x, md_y = _get_moondream_point(first_frame_path, logger, center_x, center_y)
        
        # Ensure points are within frame bounds safely
        md_x = max(0, min(md_x, width - 1))
        md_y = max(0, min(md_y, height - 1))
        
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
            # MoviePy expects RGB images typically
            mask_rgb = cv2.cvtColor(mask_img, cv2.COLOR_GRAY2RGB)
            mask_frames.append(mask_rgb)
        else:
            # Fallback black frame if missing
            mask_frames.append(np.zeros((height, width, 3), dtype=np.uint8))
            
    # Combine back into MP4 with MoviePy
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_out:
        output_vid_path = tmp_out.name
        
    mask_clip = ImageSequenceClip(mask_frames, fps=fps)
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
