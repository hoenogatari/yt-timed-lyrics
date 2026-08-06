"""NLTK-based linguistic evaluator and impact/emphasis word scoring."""

import logging
from typing import Any, List, Dict, Optional
import nltk

logger = logging.getLogger("yt_timed_lyrics.subtitles.impact_analyzer")


def setup_nltk():
    """Download required NLTK tokenizers and POS taggers cleanly."""
    for resource_path, download_name in [
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(download_name, quiet=True)
            except Exception as e:
                logger.warning("Failed downloading NLTK resource %s: %s", download_name, e)


setup_nltk()


# POS tag → base salience score (content words score positive, function words negative)
_POS_POINTS_MAP = {
    'NNP': 15, 'NNPS': 15,       # Proper nouns — highest salience
    'NN': 10,  'NNS': 10,        # Common nouns
    'JJ': 10,  'JJR': 10, 'JJS': 10,  # Adjectives
    'VB': 8,   'VBD': 8, 'VBG': 8, 'VBN': 8, 'VBP': 8, 'VBZ': 8,  # Verbs
    'RB': 5,   'RBR': 5, 'RBS': 5,   # Adverbs
    'CD': 5,                     # Cardinal numbers
}

_STOP_WORDS = {
    "is", "are", "am", "was", "were", "do", "does", "did", "have", "has", "had",
    "i", "you", "he", "she", "it", "we", "they", "my", "your", "his", "her",
    "this", "that", "these", "those", "here", "there", "what", "where", "who", "when", "why", "how",
    "like", "just", "okay", "oh", "all", "so", "then", "get", "got", "can", "will", "would", "could", "should",
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "with", "about",
    "let", "me", "somebody", "tell", "because", "right", "no", "yes", "want", "wanted",
    "it's", "give", "people", "show", "know", "think", "see", "look", "make", "take", "come", "say", "be", "been"
}


def get_word_scores(
    words: List[Any],
    global_mean_dur: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Scores each word for impact/salience using timing and POS signals.

    Scoring components (all additive):
      - pos_score     : POS-tag salience
      - pause_score   : pause_after_raw * 20 + pause_before_raw * 8
      - stretch_score : how much longer this word is vs the mean duration
      - stop_penalty  : -10 for function/stop words

    Args:
        words: List of Word objects with .text, .start, .end
        global_mean_dur: Mean word duration across full clip.

    Returns:
        List of dicts with word scores.
    """
    if not words:
        return []

    texts = [w.text for w in words]
    try:
        tagged = nltk.pos_tag(texts)
    except Exception as e:
        logger.warning("POS tagging failed: %s", e)
        tagged = [(t, "NN") for t in texts]

    durations = [w.end - w.start for w in words]
    local_mean = sum(durations) / len(durations) if durations else 1.0
    mean_dur = global_mean_dur if (global_mean_dur and global_mean_dur > 0) else local_mean

    word_info = []

    for i, (word_text, tag) in enumerate(tagged):
        w_lower = word_text.lower()
        is_stop = len(w_lower) <= 2 or w_lower in _STOP_WORDS or not word_text.isalpha()

        pos_score = _POS_POINTS_MAP.get(tag, 1)
        stop_penalty = -10 if is_stop else 0

        pause_before_raw = max(0.0, words[i].start - words[i - 1].end) if i > 0 else 0.0
        pause_after_raw  = max(0.0, words[i + 1].start - words[i].end) if i < len(words) - 1 else 0.0

        pause_score = pause_after_raw * 20.0 + pause_before_raw * 8.0

        duration = durations[i]
        stretch_ratio = duration / mean_dur if mean_dur > 0 else 1.0
        stretch_score = max(0.0, stretch_ratio - 1.0) * 15.0

        total = pos_score + pause_score + stretch_score + stop_penalty

        word_info.append({
            "word": word_text,
            "pos_tag": tag,
            "is_stop": is_stop,
            "length": len(word_text),
            "duration": duration,
            "stretch_ratio": stretch_ratio,
            "pause_before_raw": pause_before_raw,
            "pause_after_raw": pause_after_raw,
            "pos_score": pos_score,
            "pause_score": pause_score,
            "stretch_score": stretch_score,
            "stop_penalty": stop_penalty,
            "points": total,
            "pause_after": pause_after_raw,
        })

    return word_info


def extract_impact_words(
    words: List[Any],
    max_words: int = 2,
    global_mean_dur: Optional[float] = None,
) -> List[Dict[str, int]]:
    """Extracts the highest-scoring continuous chunk(s) of up to max_words from a phrase."""
    if not words:
        return []

    word_info = get_word_scores(words, global_mean_dur=global_mean_dur)
    try:
        tagged = nltk.pos_tag([w.text for w in words])
    except Exception:
        tagged = [(w.text, "NN") for w in words]

    n = len(word_info)

    all_chunks = []
    for length in range(1, max_words + 1):
        for i in range(n - length + 1):
            chunk = word_info[i:i + length]

            if chunk[0]['is_stop'] or chunk[-1]['is_stop']:
                continue

            total_points = sum(w['points'] for w in chunk)

            structural_bonus = 0.0
            if length == 2:
                w1_tag = tagged[i][1]
                w2_tag = tagged[i + 1][1]
                if w1_tag.startswith('J') and w2_tag.startswith('N'):
                    structural_bonus += 5.0
                elif w1_tag.startswith('N') and w2_tag.startswith('N'):
                    structural_bonus += 3.0
                elif w1_tag.startswith('N') and (w2_tag.startswith('J') or w2_tag.startswith('V')):
                    structural_bonus -= 3.0

            char_bonus = sum(w['length'] for w in chunk) * 0.1
            final_score = total_points + structural_bonus + char_bonus

            max_pause = max(w['pause_after_raw'] for w in chunk)
            max_stretch = max(w['stretch_ratio'] for w in chunk)
            has_signal = max_pause >= 0.04 or max_stretch >= 1.1 or any(not w['is_stop'] for w in chunk)

            if final_score > 0 and has_signal:
                all_chunks.append({
                    "text": " ".join(w["word"] for w in chunk),
                    "score": final_score,
                    "start_idx": i,
                    "end_idx": i + length - 1,
                })

    all_chunks.sort(key=lambda x: x['score'], reverse=True)

    selected = []
    used = set()
    for chunk in all_chunks:
        indices = set(range(chunk['start_idx'], chunk['end_idx'] + 1))
        if not indices & used:
            selected.append({"start_idx": chunk['start_idx'], "end_idx": chunk['end_idx']})
            used |= indices

    selected.sort(key=lambda x: x['start_idx'])
    return selected
