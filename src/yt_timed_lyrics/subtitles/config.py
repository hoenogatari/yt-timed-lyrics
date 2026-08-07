"""Configuration schemas and styling presets for scalable subtitle generation."""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any


@dataclass
class TypographyConfig:
    """Typography and font sizing configuration."""
    font_pool: List[str] = field(default_factory=lambda: [
        "Impact", "Bebas Neue", "Oswald", "Anton", "Bangers"
    ])
    font_size_ratio_large: float = 0.14   # for 1-2 word phrases
    font_size_ratio_medium: float = 0.10  # for 3-4 word phrases
    font_size_ratio_small: float = 0.08   # fallback
    margin_x_frac: float = 0.05
    margin_y_frac: float = 0.06
    uppercase: bool = False
    letter_spacing: float = 0.0


@dataclass
class ThemeConfig:
    """Color and outline styling theme configuration."""
    fill_color: Tuple[int, int, int] = (255, 255, 255)
    stroke_color: Tuple[int, int, int] = (0, 0, 0)
    impact_color: Optional[Tuple[int, int, int]] = (255, 255, 0)  # default yellow
    outline_ratio: float = 0.10
    shadow_ratio: float = 0.05
    border_style: int = 1


@dataclass
class GroupingConfig:
    """Word grouping and phrase timing configuration."""
    pause_threshold: float = 0.4
    max_words_per_phrase: int = 4
    min_words_per_phrase: int = 1
    word_linger_secs: float = 0.15
    spill_function_words: bool = True


@dataclass
class StylePreset:
    """Complete style preset bundle combining typography, theme, and grouping rules."""
    name: str = "default"
    typography: TypographyConfig = field(default_factory=TypographyConfig)
    theme: ThemeConfig = field(default_factory=ThemeConfig)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    style_mode: int = 3  # 1: Karaoke, 2: Impact Background, 3: Italic Impact

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "style_mode": self.style_mode,
            "typography": {
                "font_pool": self.typography.font_pool,
                "font_size_ratio_large": self.typography.font_size_ratio_large,
                "font_size_ratio_medium": self.typography.font_size_ratio_medium,
                "font_size_ratio_small": self.typography.font_size_ratio_small,
            },
            "theme": {
                "fill_color": self.theme.fill_color,
                "stroke_color": self.theme.stroke_color,
                "impact_color": self.theme.impact_color,
            },
            "grouping": {
                "pause_threshold": self.grouping.pause_threshold,
                "max_words_per_phrase": self.grouping.max_words_per_phrase,
                "min_words_per_phrase": self.grouping.min_words_per_phrase,
            }
        }


# Built-in presets
PRESETS: Dict[str, StylePreset] = {
    "italic_impact": StylePreset(
        name="italic_impact",
        style_mode=3,
        theme=ThemeConfig(fill_color=(255, 255, 255), stroke_color=(0, 0, 0), impact_color=(255, 255, 0)),
    ),
    "karaoke": StylePreset(
        name="karaoke",
        style_mode=1,
        theme=ThemeConfig(fill_color=(255, 255, 255), stroke_color=(0, 0, 0), impact_color=(255, 255, 0)),
    ),
    "background_impact": StylePreset(
        name="background_impact",
        style_mode=2,
        theme=ThemeConfig(fill_color=(255, 255, 255), stroke_color=(0, 0, 0), impact_color=(255, 255, 0)),
    ),
    "neon_cyber": StylePreset(
        name="neon_cyber",
        style_mode=3,
        theme=ThemeConfig(fill_color=(255, 255, 255), stroke_color=(0, 0, 0), impact_color=(0, 255, 255)),
        typography=TypographyConfig(font_pool=["Bebas Neue", "Oswald"]),
    ),
}


import os

def get_preset(name: Optional[str] = None) -> StylePreset:
    """Retrieves a style preset by name or environment variable SUBTITLE_PRESET."""
    preset_name = name or os.getenv("SUBTITLE_PRESET", "italic_impact")
    return PRESETS.get(preset_name.lower(), PRESETS["italic_impact"])
