"""Subtitles parsing, NLP impact scoring, and ASS file generation package."""

from yt_timed_lyrics.subtitles.models import Word, Phrase, SRTBlock
from yt_timed_lyrics.subtitles.parser import (
    parse_word_srt,
    parse_srt_blocks,
    merge_word_list,
    write_srt_blocks,
    format_srt_timestamp,
    parse_srt_timestamp,
)
from yt_timed_lyrics.subtitles.impact_analyzer import extract_impact_words, get_word_scores
from yt_timed_lyrics.subtitles.ass_engine import generate_ass_from_srt, group_words_to_phrases, apply_styling

from yt_timed_lyrics.subtitles.config import (
    TypographyConfig,
    ThemeConfig,
    GroupingConfig,
    StylePreset,
    get_preset,
)
from yt_timed_lyrics.subtitles.strategies import (
    BaseStyleStrategy,
    StyleRegistry,
)

__all__ = [
    "Word",
    "Phrase",
    "SRTBlock",
    "parse_word_srt",
    "parse_srt_blocks",
    "merge_word_list",
    "write_srt_blocks",
    "format_srt_timestamp",
    "parse_srt_timestamp",
    "extract_impact_words",
    "get_word_scores",
    "generate_ass_from_srt",
    "group_words_to_phrases",
    "apply_styling",
    "TypographyConfig",
    "ThemeConfig",
    "GroupingConfig",
    "StylePreset",
    "get_preset",
    "BaseStyleStrategy",
    "StyleRegistry",
]
