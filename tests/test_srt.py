"""Unit tests for SRT timestamp parsing and block merging."""

import os
import tempfile
import pytest
from yt_timed_lyrics.subtitles.models import Word
from yt_timed_lyrics.subtitles.parser import (
    format_srt_timestamp,
    parse_srt_timestamp,
    merge_word_list,
    write_srt_blocks,
    parse_srt_blocks,
)


def test_timestamp_formatting_and_parsing():
    secs = 125.456
    ts = format_srt_timestamp(secs)
    assert ts == "00:02:05,456"

    parsed = parse_srt_timestamp(ts)
    assert pytest.approx(parsed, 0.001) == secs


def test_merge_word_list():
    words = [
        Word(text="Hello", start=0.0, end=0.3),
        Word(text="world", start=0.4, end=0.7),
        Word(text="this", start=0.8, end=1.0),
        Word(text="is", start=1.1, end=1.3),
        Word(text="test", start=2.5, end=2.9),  # 1.2s gap before 'test' -> pause boundary
    ]

    blocks = merge_word_list(words, max_words=4, pause_threshold=0.5)
    assert len(blocks) == 2
    assert blocks[0].text == "Hello world this is"
    assert blocks[1].text == "test"


def test_write_and_parse_srt_blocks():
    words = [
        Word(text="Quick", start=0.0, end=0.3),
        Word(text="brown", start=0.4, end=0.7),
        Word(text="fox", start=0.8, end=1.1),
    ]
    blocks = merge_word_list(words, max_words=3)

    with tempfile.NamedTemporaryFile(suffix=".srt", mode="w+", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        write_srt_blocks(tmp_path, blocks)
        parsed = parse_srt_blocks(tmp_path)
        assert len(parsed) == 1
        assert parsed[0].text == "Quick brown fox"
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
