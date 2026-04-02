"""color_extractor.py - Extracts dynamic complementary colors for subtitles."""

import cv2
import numpy as np
import logging
from sklearn.cluster import KMeans
from typing import Tuple

logger = logging.getLogger("color_extractor")
logging.basicConfig(level=logging.INFO)

def extract_dominant_colors(video_path: str, k: int = 3, sample_frames: int = 10) -> list[Tuple[int, int, int]]:
    """Extracts the dominant k colors from a video by sampling multiple frames.
    Returns colors in (R, G, B) format.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # If the video is extremely short
    if total_frames == 0:
        return [(255, 255, 255)] # fallback
        
    step = max(1, total_frames // sample_frames)
    
    pixels = []

    for i in range(0, total_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize aggressively to speed up clustering
        frame = cv2.resize(frame, (100, 100))
        
        # Flatten image and append
        pixels.append(frame.reshape((-1, 3)))

    cap.release()

    if not pixels:
        return [(255, 255, 255)] # fallback

    # Stack all sampled pixels
    pixels = np.vstack(pixels)

    logger.info("Clustering colors...")
    kmeans = KMeans(n_clusters=k, n_init='auto', random_state=42)
    kmeans.fit(pixels)
    
    colors = kmeans.cluster_centers_.astype(int)
    # Convert numpy arrays to standard python tuples
    result = [tuple(color) for color in colors]
    
    logger.info(f"Extracted colors: {result}")
    return result

def get_subtitle_colors(video_path: str) -> dict:
    """Returns a dict containing the primary text color and a stroke/background color."""
    colors = extract_dominant_colors(video_path, k=3)
    
    # We want contrasting colors. For now, we will pick the dominant color
    # and adjust the user's requested palette based on brightness.
    # We will enforce a Red/Yellow pop theme by default, using the dominant colors
    # just as secondary reference, but let's implement a dynamic pop generator.
    
    c1 = colors[0] # most dominant
    luminance = (0.299 * c1[0] + 0.587 * c1[1] + 0.114 * c1[2])
    
    # Simple logic: If video is dark, use vibrant yellow with red stroke.
    # If video is bright/yellowish, use bright red text with shadow/stroke.
    if luminance < 128:
        text_fill = (255, 230, 0) # Pop yellow
        stroke_fill = (255, 0, 50) # Bright red stroke
    else:
        text_fill = (255, 0, 60) # High-vis red
        stroke_fill = (40, 40, 40) # Dark shadow stroke
        
    return {
        "fill_color": text_fill,
        "stroke_color": stroke_fill,
    }
