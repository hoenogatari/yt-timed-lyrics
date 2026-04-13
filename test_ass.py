import os
from subtitle_engine import parse_word_srt, group_words_to_phrases, apply_styling, assign_styles, generate_ass_from_srt

srt_path = r"d:\Code\yt-lyrics\video\.cache\i hate my job!!_30.mp4.srt"
dummy_mask = r"d:\Code\yt-lyrics\video\.cache\i hate my job!!_30.mp4_mask.mp4" # Just pass any valid path or mock
out_ass = "test_output.ass"

# We don't need a real mask video if we just want to look at the text formatting, 
# although compute_text_positions tries to open it. If it fails, it falls back nicely.
try:
    generate_ass_from_srt(
        srt_path=srt_path,
        mask_video_path=dummy_mask,
        output_ass_path=out_ass,
        video_w=1080,
        video_h=1920,
        video_fps=30.0,
        style_mode=3
    )
    print("test_output_fg.ass generated successfully. Check it.")
except Exception as e:
    import traceback
    traceback.print_exc()
