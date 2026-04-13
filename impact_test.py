import sys
import nltk

def setup_nltk():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)

    try:
        nltk.data.find("taggers/averaged_perceptron_tagger_eng")
    except LookupError:
        nltk.download("averaged_perceptron_tagger", quiet=True)
        nltk.download("averaged_perceptron_tagger_eng", quiet=True)

setup_nltk()


from typing import Any, List, Dict, Optional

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
    """
    Scores each word for impact/salience using timing and POS signals.

    Scoring components (all additive):
      - pos_score     : POS-tag salience (see _POS_POINTS_MAP)
      - pause_score   : pause_after_raw * 20 — linear, uncapped; big pauses matter a lot
      - stretch_score : how much longer this word is vs. the mean — held/stressed words rank up
      - stop_penalty  : -10 for function/stop words

    Args:
        words:           List of Word objects with .text, .start, .end
        global_mean_dur: Mean word duration across the full clip. When provided, stretch
                         scores are relative to the whole recording, not just the local phrase.
                         If None, the mean of the supplied words is used (phrase-local fallback).

    Returns:
        List of dicts:
          word, pos_tag, is_stop, length,
          duration, stretch_ratio,
          pause_before_raw, pause_after_raw,
          pos_score, pause_score, stretch_score, stop_penalty,
          points  (total)
    """
    if not words:
        return []

    texts = [w.text for w in words]
    tagged = nltk.pos_tag(texts)

    # Determine the mean duration reference for stretch scoring
    durations = [w.end - w.start for w in words]
    local_mean = sum(durations) / len(durations) if durations else 1.0
    mean_dur = global_mean_dur if (global_mean_dur and global_mean_dur > 0) else local_mean

    word_info = []

    for i, (word_text, tag) in enumerate(tagged):
        w_lower = word_text.lower()
        is_stop = len(w_lower) <= 2 or w_lower in _STOP_WORDS or not word_text.isalpha()

        # ── POS score ──────────────────────────────────────────────
        pos_score = _POS_POINTS_MAP.get(tag, 1)

        # ── Stop-word penalty ──────────────────────────────────────
        stop_penalty = -10 if is_stop else 0

        # ── Pause signals ──────────────────────────────────────────
        # pause_after_raw: the silence AFTER this word.
        # This is our best signal: a singer/speaker who pauses after a word
        # is emphasising it. We use the raw duration (seconds), not capped.
        pause_before_raw = max(0.0, words[i].start - words[i - 1].end) if i > 0 else 0.0
        pause_after_raw  = max(0.0, words[i + 1].start - words[i].end) if i < len(words) - 1 else 0.0

        # Weight pause_after more than pause_before (it's the breathing/stress signal)
        pause_score = pause_after_raw * 20.0 + pause_before_raw * 8.0

        # ── Stretch score ──────────────────────────────────────────
        # Words held longer than the mean duration are stressed/sung-out.
        duration = durations[i]
        stretch_ratio = duration / mean_dur if mean_dur > 0 else 1.0
        stretch_score = max(0.0, stretch_ratio - 1.0) * 15.0

        total = pos_score + pause_score + stretch_score + stop_penalty

        word_info.append({
            "word":            word_text,
            "pos_tag":         tag,
            "is_stop":         is_stop,
            "length":          len(word_text),
            "duration":        duration,
            "stretch_ratio":   stretch_ratio,
            "pause_before_raw": pause_before_raw,
            "pause_after_raw": pause_after_raw,
            "pos_score":       pos_score,
            "pause_score":     pause_score,
            "stretch_score":   stretch_score,
            "stop_penalty":    stop_penalty,
            "points":          total,
            # Legacy alias kept for compatibility with subtitle_engine mode 3
            "pause_after":     pause_after_raw,
        })

    return word_info


def extract_impact_words(
    words: List[Any],
    max_words: int = 2,
    global_mean_dur: Optional[float] = None,
) -> List[Dict[str, int]]:
    """
    Extracts the highest-scoring continuous chunk(s) of up to `max_words` from a phrase.

    The scoring now uses pause_after_raw (uncapped) and stretch_ratio so that words
    immediately before phrase-breaks (big pauses) rank highest — not just POS-frequent words.

    Args:
        words:           List of Word objects (phrase-level).
        max_words:       Maximum chunk length (1 or 2).
        global_mean_dur: Global mean word duration for stretch scoring context.

    Returns:
        List of {start_idx, end_idx} dicts, sorted chronologically, non-overlapping.
    """
    if not words:
        return []

    word_info = get_word_scores(words, global_mean_dur=global_mean_dur)
    tagged = nltk.pos_tag([w.text for w in words])
    n = len(word_info)

    all_chunks = []
    for length in range(1, max_words + 1):
        for i in range(n - length + 1):
            chunk = word_info[i:i + length]

            # Discard chunks anchored on stop words
            if chunk[0]['is_stop'] or chunk[-1]['is_stop']:
                continue

            total_points = sum(w['points'] for w in chunk)

            # Structural bonus for common meaningful bigram patterns
            structural_bonus = 0.0
            if length == 2:
                w1_tag = tagged[i][1]
                w2_tag = tagged[i + 1][1]
                if w1_tag.startswith('J') and w2_tag.startswith('N'):
                    structural_bonus += 5.0   # "big dream", "raw talent"
                elif w1_tag.startswith('N') and w2_tag.startswith('N'):
                    structural_bonus += 3.0   # "night life", "street code"
                elif w1_tag.startswith('N') and (w2_tag.startswith('J') or w2_tag.startswith('V')):
                    structural_bonus -= 3.0   # typically weaker

            char_bonus = sum(w['length'] for w in chunk) * 0.1
            final_score = total_points + structural_bonus + char_bonus

            # Minimum bar: the dominant signal (pause or stretch) must be present.
            # A pure POS score with zero timing signal is not a reliable impact marker.
            max_pause = max(w['pause_after_raw'] for w in chunk)
            max_stretch = max(w['stretch_ratio'] for w in chunk)
            has_timing_signal = max_pause >= 0.08 or max_stretch >= 1.3

            if final_score > 0 and has_timing_signal:
                all_chunks.append({
                    "text":      " ".join(w["word"] for w in chunk),
                    "score":     final_score,
                    "start_idx": i,
                    "end_idx":   i + length - 1,
                })

    all_chunks.sort(key=lambda x: x['score'], reverse=True)

    # Greedy non-overlapping selection
    selected = []
    used = set()
    for chunk in all_chunks:
        indices = set(range(chunk['start_idx'], chunk['end_idx'] + 1))
        if not indices & used:
            selected.append({"start_idx": chunk['start_idx'], "end_idx": chunk['end_idx']})
            used |= indices

    selected.sort(key=lambda x: x['start_idx'])
    return selected


# ── CLI / Debug entry point ──────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    from subtitle_engine import parse_word_srt, group_words_to_phrases
    srt_path = r"d:\Code\yt-lyrics\video\.cache\i hate my job!!_30.mp4.srt"

    try:
        words = parse_word_srt(srt_path)

        # Compute global mean duration — the key context for stretch scoring
        all_durs = [w.end - w.start for w in words]
        global_mean = sum(all_durs) / len(all_durs)
        print(f"Global mean word duration: {global_mean:.3f}s\n")

        phrases = group_words_to_phrases(words)
        print(f"Total phrases: {len(phrases)}\n")

        for p in phrases:
            print(f"Phrase: {p.text}")
            scores = get_word_scores(p.words, global_mean_dur=global_mean)
            for s in scores:
                bar = "#" * max(0, int(s['points'] / 2))
                print(
                    f"  {s['word']:<18} pts={s['points']:6.1f}  "
                    f"pos={s['pos_score']:+3}  pause={s['pause_score']:5.2f}  "
                    f"stretch={s['stretch_score']:5.2f}  {bar}"
                )

            impacts = extract_impact_words(p.words, max_words=2, global_mean_dur=global_mean)
            if impacts:
                for imp in impacts:
                    txt = " ".join(p.words[imp['start_idx']:imp['end_idx'] + 1][j].text
                                   for j in range(imp['end_idx'] - imp['start_idx'] + 1))
                    print(f"  → IMPACT: {txt}")
            else:
                print("  → (no impact word detected)")
            print("-" * 60)

    except Exception:
        import traceback
        traceback.print_exc()
