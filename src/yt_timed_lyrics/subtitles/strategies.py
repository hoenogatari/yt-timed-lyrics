"""Plug-and-play strategy pattern for subtitle styling modes."""

from abc import ABC, abstractmethod
from typing import List, Dict, Type, Optional, Set, Any
import logging

from yt_timed_lyrics.subtitles.models import Phrase, Word
from yt_timed_lyrics.subtitles.impact_analyzer import extract_impact_words, get_word_scores
from yt_timed_lyrics.subtitles.config import StylePreset, GroupingConfig

logger = logging.getLogger("yt_timed_lyrics.subtitles.strategies")


class BaseStyleStrategy(ABC):
    """Abstract base strategy for applying subtitle styles to phrases."""

    @abstractmethod
    def apply(
        self,
        phrases: List[Phrase],
        grouping_config: GroupingConfig,
        global_mean_dur: Optional[float] = None
    ) -> List[Phrase]:
        """Transforms base phrases into styled phrases with inline formatting or background routing."""
        pass


class KaraokeStrategy(BaseStyleStrategy):
    """Style Mode 1: Cumulative Karaoke revelation strategy."""

    def apply(
        self,
        phrases: List[Phrase],
        grouping_config: GroupingConfig,
        global_mean_dur: Optional[float] = None
    ) -> List[Phrase]:
        styled_phrases = []
        pause_thresh = grouping_config.pause_threshold
        word_linger = grouping_config.word_linger_secs

        for p in phrases:
            cumulative_words = []
            for i, w in enumerate(p.words):
                cumulative_words.append(w)
                if i + 1 < len(p.words):
                    gap = p.words[i + 1].start - w.end
                    if gap > pause_thresh:
                        end_time = w.end + word_linger
                        new_p = Phrase(words=list(cumulative_words))
                        new_p.start = w.start
                        new_p.end = end_time
                        styled_phrases.append(new_p)
                        cumulative_words = []
                        continue
                    else:
                        end_time = p.words[i + 1].start
                else:
                    end_time = p.end

                new_p = Phrase(words=list(cumulative_words))
                new_p.start = w.start
                new_p.end = end_time
                styled_phrases.append(new_p)

        return styled_phrases


class BackgroundImpactStrategy(BaseStyleStrategy):
    """Style Mode 2: Routes impact words to a separate background spatial phrase layer."""

    def apply(
        self,
        phrases: List[Phrase],
        grouping_config: GroupingConfig,
        global_mean_dur: Optional[float] = None
    ) -> List[Phrase]:
        styled_phrases = []

        for p in phrases:
            impacts = extract_impact_words(p.words, max_words=2, global_mean_dur=global_mean_dur)
            if impacts:
                imp = impacts[0]
                start_idx = imp['start_idx']
                end_idx = imp['end_idx']

                bg_w = p.words[start_idx:end_idx + 1]
                fg_w = p.words[:start_idx] + p.words[end_idx + 1:]

                bg_p = Phrase(words=bg_w)
                bg_p.is_background = True
                bg_p.start = p.start
                bg_p.end = p.end
                styled_phrases.append(bg_p)

                if fg_w:
                    fg_p = Phrase(words=fg_w)
                    fg_p.start = p.start
                    fg_p.end = p.end
                    styled_phrases.append(fg_p)
            else:
                styled_phrases.append(p)

        return styled_phrases


class ItalicImpactStrategy(BaseStyleStrategy):
    """Style Mode 3: Selective Italic/Color Impact & Dynamic Bold contrast strategy."""

    def apply(
        self,
        phrases: List[Phrase],
        grouping_config: GroupingConfig,
        global_mean_dur: Optional[float] = None
    ) -> List[Phrase]:
        styled_phrases = []

        for p in phrases:
            max_imp = 1 if len(p.words) <= 3 else 2
            impact_chunks = extract_impact_words(p.words, max_words=max_imp, global_mean_dur=global_mean_dur)
            impact_indices: Set[int] = set()
            for chunk in impact_chunks:
                for idx in range(chunk['start_idx'], chunk['end_idx'] + 1):
                    impact_indices.add(idx)

            scores = get_word_scores(p.words, global_mean_dur=global_mean_dur)
            for i, w_score in enumerate(scores):
                is_phrase_final = i == len(p.words) - 1
                notable_pause = w_score['pause_after_raw'] > 0.2
                content_pos = w_score['pos_tag'].startswith(('NN', 'VB', 'JJ', 'RB'))

                is_bold = (is_phrase_final or notable_pause) and content_pos
                is_italic = (i in impact_indices or w_score['pause_after_raw'] >= 0.2) and not w_score['is_stop']

                if is_bold:
                    p.words[i].text = "[BOLD_START]" + p.words[i].text + "[BOLD_END]"
                if is_italic:
                    p.words[i].text = "[ITALIC_START]" + p.words[i].text + "[ITALIC_END]"

            p.text = " ".join(w.text for w in p.words)
            styled_phrases.append(p)

        return styled_phrases


class StyleRegistry:
    """Registry mapping style mode numbers and strategy names to Strategy instances."""

    _strategies: Dict[Any, Type[BaseStyleStrategy]] = {
        1: KaraokeStrategy,
        2: BackgroundImpactStrategy,
        3: ItalicImpactStrategy,
        "karaoke": KaraokeStrategy,
        "background_impact": BackgroundImpactStrategy,
        "italic_impact": ItalicImpactStrategy,
    }

    @classmethod
    def register(cls, key: Any, strategy_cls: Type[BaseStyleStrategy]):
        """Registers a new custom style strategy."""
        cls._strategies[key] = strategy_cls
        logger.info("Registered style strategy: %s -> %s", key, strategy_cls.__name__)

    @classmethod
    def get(cls, key: Any) -> BaseStyleStrategy:
        """Instantiates and returns the requested style strategy."""
        strategy_cls = cls._strategies.get(key)
        if not strategy_cls:
            logger.warning("Style strategy '%s' not found. Falling back to ItalicImpactStrategy.", key)
            strategy_cls = ItalicImpactStrategy
        return strategy_cls()
