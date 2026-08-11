"""Unit tests for subtitle engine grouping, styling modes, and ASS generation."""

import os
import tempfile
import pytest
from yt_timed_lyrics.subtitles.models import Word, Phrase
from yt_timed_lyrics.subtitles.ass_engine import (
    group_words_to_phrases,
    apply_styling,
    generate_ass,
)


def test_group_words_to_phrases():
    words = [
        Word(text="This", start=0.0, end=0.3),
        Word(text="is", start=0.4, end=0.6),
        Word(text="a", start=0.7, end=0.8),
        Word(text="phrase", start=0.9, end=1.2),
        Word(text="Next", start=2.5, end=2.8),  # long pause
        Word(text="phrase", start=2.9, end=3.3),
    ]

    phrases = group_words_to_phrases(words, pause_threshold=0.5, max_words=4)
    assert len(phrases) == 2
    assert phrases[0].text == "This is a phrase"
    assert phrases[1].text == "Next phrase"


def test_apply_styling_modes():
    words = [
        Word(text="Great", start=0.0, end=0.5),
        Word(text="music", start=0.6, end=1.0),
    ]
    phrases = [Phrase(words=words)]

    # Mode 1: Karaoke
    karaoke_phrases = apply_styling(phrases, ["Inter"], style_mode=1)
    assert len(karaoke_phrases) == 2

    # Mode 3: Italic/Bold impact tags
    style3_phrases = apply_styling([Phrase(words=[Word(text="Amazing", start=0.0, end=0.8)])], ["Inter"], style_mode=3)
    assert len(style3_phrases) == 1
    assert "START]" in style3_phrases[0].text


def test_generate_ass_file():
    phrases = [
        Phrase(
            words=[Word(text="Hello", start=0.0, end=1.0)],
            font_name="Inter",
            font_size=48,
            pos_x=540,
            pos_y=960,
            alignment=5,
        )
    ]

    with tempfile.NamedTemporaryFile(suffix=".ass", mode="w+", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        generate_ass(phrases, tmp_path, video_w=1080, video_h=1920)
        assert os.path.exists(tmp_path)
        with open(tmp_path, "r", encoding="utf-8") as f:
            content = f.read()
        assert "[Script Info]" in content
        assert "PlayResX: 1080" in content
        assert "Hello" in content
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_mode3_impact_color_reset_tags():
    words = [
        Word(text="I", start=0.0, end=0.2),
        Word(text="hate", start=0.3, end=0.7),
        Word(text="my", start=0.8, end=0.9),
        Word(text="job", start=1.0, end=1.5),
    ]
    phrases = [Phrase(words=words)]
    styled = apply_styling(phrases, ["Inter"], style_mode=3)

    with tempfile.NamedTemporaryFile(suffix=".ass", mode="w+", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        generate_ass(
            styled,
            tmp_path,
            video_w=1080,
            video_h=1920,
            fill_color=(255, 255, 255),
            impact_color=(255, 255, 0),
            style_mode=3,
        )
        with open(tmp_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Check yellow impact tag: &H00FFFF& (Yellow BGR)
        assert r"\c&H00FFFF&" in content
        # Check white color reset tag: &HFFFFFF& (White BGR)
        assert r"\c&HFFFFFF&" in content
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_assign_styles_font_smoothing_and_clamping():
    from yt_timed_lyrics.subtitles.ass_engine import assign_styles
    phrases = [
        Phrase(words=[Word(text="I", start=0.0, end=0.5)]),
        Phrase(words=[Word(text="want", start=0.5, end=1.0), Word(text="to", start=1.0, end=1.2), Word(text="understand", start=1.2, end=1.8), Word(text="this", start=1.8, end=2.0)]),
        Phrase(words=[Word(text="now", start=2.1, end=2.5)]),
    ]
    assigned = assign_styles(phrases, video_w=1080, video_h=1920)
    
    # Verify all font sizes remain within strict bounds (7% to 14% of video_h: 134px to 268px)
    for p in assigned:
        assert 134 <= p.font_size <= 268

    # Verify font size jumps are smoothed (difference between consecutive phrases is controlled)
    diff1 = abs(assigned[1].font_size - assigned[0].font_size)
    assert diff1 < 100


def test_compute_text_positions_hysteresis(tmp_path):
    import numpy as np
    import cv2
    from yt_timed_lyrics.subtitles.ass_engine import compute_text_positions

    # Create dummy mask video with a centered subject in lower third
    mask_video = str(tmp_path / "dummy_mask.mp4")
    w, h, fps = 480, 360, 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(mask_video, fourcc, fps, (w, h), isColor=False)
    
    # Draw frame with subject in center
    frame = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(frame, (180, 100), (300, 320), 255, -1)
    for _ in range(60):
        out.write(frame)
    out.release()

    phrases = [
        Phrase(words=[Word(text="First", start=0.0, end=0.5)], font_size=30),
        Phrase(words=[Word(text="Second", start=0.6, end=1.0)], font_size=30),
    ]

    positioned = compute_text_positions(phrases, mask_video, w, h, fps)
    assert len(positioned) == 2
    # Verify second phrase retains position hysteresis (identical position and alignment to first phrase)
    assert positioned[0].pos_x == positioned[1].pos_x
    assert positioned[0].pos_y == positioned[1].pos_y
    assert positioned[0].alignment == positioned[1].alignment

