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



def extract_impact_words(text: str, max_words: int = 2) -> list[str]:
    """
    Extracts the highest scoring continuous phrase of up to `max_words` length.
    Uses an additive points system to heavily favor NOUN + NOUN or ADJ + NOUN chunks.
    """
    words = nltk.word_tokenize(text)
    tagged = nltk.pos_tag(words)
    
    # HIGHER score is better
    points_map = {
        'NNP': 15, 'NNPS': 15,           # Proper Nouns (huge impact)
        'NN': 10, 'NNS': 10,             # Regular Nouns (food, job, ice)
        'JJ': 10, 'JJR': 10, 'JJS': 10,  # Adjectives (fast, light)
        'VB': 8, 'VBD': 8, 'VBG': 8, 'VBN': 8, 'VBP': 8, 'VBZ': 8, # Verbs (hate, taste, 'coke')
        'RB': 5, 'RBR': 5, 'RBS': 5,     # Adverbs
        'CD': 5,                         # Numbers / quantities
    }
    
    # Expanded stop words to prevent matching auxiliary verbs or weak pronouns
    stop_words = {
        "is", "are", "am", "was", "were", "do", "does", "did", "have", "has", "had",
        "i", "you", "he", "she", "it", "we", "they", "my", "your", "his", "her",
        "this", "that", "these", "those", "here", "there", "what", "where", "who", "when", "why", "how",
        "like", "just", "okay", "oh", "all", "so", "then", "get", "got", "can", "will", "would", "could", "should",
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "with", "about",
        "let", "me", "somebody", "tell", "because", "right", "no", "yes", "want", "wanted",
        "it's", "give", "people", "show", "know", "think", "see", "look", "make", "take", "come", "say", "be", "been"
    }

    word_info = []
    for word, tag in tagged:
        w_lower = word.lower()
        is_stop = len(w_lower) <= 2 or w_lower in stop_words or not word.isalnum()
        
        base_points = points_map.get(tag, 1) # Default 1 pt
        if is_stop:
            base_points = -10 # Massive penalty to prevent inclusion
            
        word_info.append({
            "word": word,
            "points": base_points,
            "is_stop": is_stop,
            "length": len(word)
        })

    # Generate all valid 1-gram and 2-gram chunks
    all_chunks = []
    n = len(word_info)
    for length in range(1, max_words + 1):
        for i in range(n - length + 1):
            chunk = word_info[i:i+length]
            
            if chunk[0]['is_stop'] or chunk[-1]['is_stop']:
                continue
                
            total_points = sum(w['points'] for w in chunk)
            structural_bonus = 0
            if length == 2:
                w1_tag = tagged[i][1]
                w2_tag = tagged[i+1][1]
                if w1_tag.startswith('J') and w2_tag.startswith('N'):
                    structural_bonus += 5
                elif w1_tag.startswith('N') and w2_tag.startswith('N'):
                    structural_bonus += 3
                elif w1_tag.startswith('N') and (w2_tag.startswith('J') or w2_tag.startswith('V')):
                    structural_bonus -= 3
            
            char_bonus = sum(w['length'] for w in chunk) * 0.1
            final_score = total_points + structural_bonus + char_bonus
            
            # Require a minimum score to be considered 'impactful'
            # A single strong word is ~10 points, so let's set threshold to 7.5
            if final_score > 7.5:
                chunk_str = " ".join(w["word"] for w in chunk)
                all_chunks.append({
                    "text": chunk_str,
                    "score": final_score,
                    "start_idx": i,
                    "end_idx": i + length - 1
                })
            
    # Sort by score descending
    all_chunks.sort(key=lambda x: x['score'], reverse=True)
    
    # Pick non-overlapping chunks
    selected_chunks = []
    used_indices = set()
    
    for chunk in all_chunks:
        # Check for overlap
        chunk_indices = set(range(chunk['start_idx'], chunk['end_idx'] + 1))
        if not chunk_indices.intersection(used_indices):
            # No overlap, add it
            selected_chunks.append(chunk)
            used_indices.update(chunk_indices)
            
    # Sort selected chunks chronologically so they can be displayed sequentially
    selected_chunks.sort(key=lambda x: x['start_idx'])
    
    return [c['text'] for c in selected_chunks]

if __name__ == "__main__":
    from subtitle_engine import parse_word_srt, group_words_to_phrases
    srt_path = r"d:\Code\yt-lyrics\video\.cache\i hate my job!!_30.mp4.srt"
    
    try:
        words = parse_word_srt(srt_path)
        phrases = group_words_to_phrases(words)
        
        print(f"Total phrases: {len(phrases)}\n")
        
        for p in phrases:
            impacts = extract_impact_words(p.text, max_words=2)
            print(f"Phrase: {p.text}")
            print(f"Impact: {impacts}")
            print("-" * 40)
    except Exception as e:
        print(f"Error: {e}")
