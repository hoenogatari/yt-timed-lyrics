"""Unit tests for NLTK impact analyzer and emphasis word scoring."""

import pytest
from yt_timed_lyrics.subtitles.models import Word
from yt_timed_lyrics.subtitles.impact_analyzer import get_word_scores, extract_impact_words


def test_get_word_scores():
    words = [
        Word(text="The", start=0.0, end=0.2),
        Word(text="explosive", start=0.3, end=0.8),
        Word(text="talent", start=0.9, end=1.5),
    ]

    scores = get_word_scores(words)
    assert len(scores) == 3
    # Nouns & Adjectives should score higher than stop words
    the_score = next(s for s in scores if s["word"] == "The")
    talent_score = next(s for s in scores if s["word"] == "talent")

    assert talent_score["points"] > the_score["points"]
    assert the_score["is_stop"] is True


def test_extract_impact_words():
    words = [
        Word(text="I", start=0.0, end=0.2),
        Word(text="have", start=0.3, end=0.4),
        Word(text="a", start=0.5, end=0.6),
        Word(text="big", start=0.7, end=1.2),
        Word(text="dream", start=1.3, end=2.0),
    ]

    impacts = extract_impact_words(words, max_words=2)
    assert len(impacts) >= 1
    # Should pick "big dream" or "dream" as impact words
    imp = impacts[0]
    extracted_text = " ".join(words[i].text for i in range(imp["start_idx"], imp["end_idx"] + 1))
    assert "dream" in extracted_text
