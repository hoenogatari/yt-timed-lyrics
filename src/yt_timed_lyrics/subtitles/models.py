"""Data models for subtitle processing and phrase representation."""

from dataclasses import dataclass
from typing import List


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Phrase:
    words: List[Word]
    text: str = ""
    start: float = 0.0
    end: float = 0.0
    font_name: str = ""
    font_size: int = 48
    pos_x: int = 0
    pos_y: int = 0
    alignment: int = 5  # ASS numpad center
    is_background: bool = False

    def __post_init__(self):
        if self.words:
            if not self.text:
                self.text = " ".join(w.text for w in self.words)
            if not self.start:
                self.start = self.words[0].start
            if not self.end:
                self.end = self.words[-1].end


@dataclass
class SRTBlock:
    index: int
    start_time: float
    end_time: float
    start_str: str
    end_str: str
    text: str
