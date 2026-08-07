"""Unit tests for modular subtitle style strategies and configuration presets."""

import pytest
from yt_timed_lyrics.subtitles.models import Word, Phrase
from yt_timed_lyrics.subtitles.config import (
    TypographyConfig,
    ThemeConfig,
    GroupingConfig,
    StylePreset,
    get_preset,
)
from yt_timed_lyrics.subtitles.strategies import (
    BaseStyleStrategy,
    KaraokeStrategy,
    BackgroundImpactStrategy,
    ItalicImpactStrategy,
    StyleRegistry,
)


def sample_phrases():
    w1 = Word("Hey", 0.0, 0.5)
    w2 = Word("everyone", 0.5, 1.0)
    w3 = Word("welcome", 1.0, 1.5)
    w4 = Word("back", 1.5, 2.0)
    return [Phrase(words=[w1, w2, w3, w4])]


def test_preset_lookup():
    preset = get_preset("italic_impact")
    assert preset.style_mode == 3
    assert preset.theme.impact_color == (255, 255, 0)

    neon = get_preset("neon_cyber")
    assert neon.theme.impact_color == (0, 255, 255)
    assert "Bebas Neue" in neon.typography.font_pool


def test_style_registry_lookup():
    s1 = StyleRegistry.get(1)
    assert isinstance(s1, KaraokeStrategy)

    s2 = StyleRegistry.get(2)
    assert isinstance(s2, BackgroundImpactStrategy)

    s3 = StyleRegistry.get(3)
    assert isinstance(s3, ItalicImpactStrategy)

    # Test fallback
    s_fallback = StyleRegistry.get("non_existent_mode")
    assert isinstance(s_fallback, ItalicImpactStrategy)


def test_custom_strategy_registration():
    class TestCustomStrategy(BaseStyleStrategy):
        def apply(self, phrases, grouping_config, global_mean_dur=None):
            for p in phrases:
                p.text = "CUSTOM: " + p.text
            return phrases

    StyleRegistry.register("custom_test", TestCustomStrategy)
    strat = StyleRegistry.get("custom_test")
    assert isinstance(strat, TestCustomStrategy)

    phrases = sample_phrases()
    result = strat.apply(phrases, GroupingConfig())
    assert result[0].text.startswith("CUSTOM:")


def test_italic_impact_strategy_formatting():
    strat = ItalicImpactStrategy()
    phrases = sample_phrases()
    result = strat.apply(phrases, GroupingConfig())
    assert len(result) == 1
    # Ensure tags are placed in words
    text = result[0].text
    assert "[BOLD_START]" in text or "[ITALIC_START]" in text
