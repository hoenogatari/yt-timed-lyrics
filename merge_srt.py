import sys
import re

def parse_srt(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read().strip()
        
    blocks = content.split('\n\n')
    words = []
    
    for block in blocks:
        lines = block.split('\n')
        if len(lines) >= 3:
            # line 0 is index
            # line 1 is "HH:MM:SS,mmm --> HH:MM:SS,mmm"
            # line 2+ is text
            time_line = lines[1]
            text = ' '.join(lines[2:]).strip()
            
            match = re.search(r'(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})', time_line)
            if match:
                start_str, end_str = match.groups()
                
                # convert to seconds
                def parse_time(t_str):
                    h, m, s_ms = t_str.split(':')
                    s, ms = s_ms.split(',')
                    return int(h)*3600 + int(m)*60 + int(s) + int(ms)/1000.0
                
                words.append({
                    'start_str': start_str,
                    'end_str': end_str,
                    'start': parse_time(start_str),
                    'end': parse_time(end_str),
                    'text': text
                })
    return words

def merge_subtitles(words, max_words=4, pause_threshold=0.3):
    if not words:
        return []
    
    # Calculate dynamic stretch threshold
    durs = [w['end'] - w['start'] for w in words]
    mean_dur = sum(durs) / len(durs)
    variance = sum((x - mean_dur)**2 for x in durs) / len(durs)
    std_dur = variance ** 0.5
    # A word is stretched if it's significantly longer than the average
    stretch_threshold = mean_dur + (1.2 * std_dur)
        
    phrases = []
    current_phrase = []
    
    for i in range(len(words)):
        curr_word = words[i]
        curr_dur = curr_word['end'] - curr_word['start']
        
        # Check gap with prev
        if current_phrase:
            prev_word = current_phrase[-1]
            gap = curr_word['start'] - prev_word['end']
            prev_dur = prev_word['end'] - prev_word['start']
            
            is_curr_stretched = curr_dur >= stretch_threshold
            is_prev_stretched = prev_dur >= stretch_threshold
            
            # Break if we hit max words, a long pause, OR if either the 
            # current word or previous word is considered "stretched"
            if len(current_phrase) >= max_words or gap > pause_threshold or is_curr_stretched or is_prev_stretched:
                phrases.append(current_phrase)
                current_phrase = []
                
        current_phrase.append(curr_word)
            
    if current_phrase:
        phrases.append(current_phrase)
        
    # Convert phrases back to SRT format blocks
    merged = []
    for phrase in phrases:
        merged.append({
            'start_str': phrase[0]['start_str'],
            'end_str': phrase[-1]['end_str'],
            'text': ' '.join(w['text'] for w in phrase)
        })
        
    return merged

def write_srt(filepath, merged_phrases):
    with open(filepath, 'w', encoding='utf-8') as f:
        for idx, phrase in enumerate(merged_phrases, 1):
            f.write(f"{idx}\n")
            f.write(f"{phrase['start_str']} --> {phrase['end_str']}\n")
            f.write(f"{phrase['text']}\n\n")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python merge_srt.py <input.srt> [output.srt]")
        sys.exit(1)
        
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else input_file.replace('.srt', '_merged.srt')
    
    words = parse_srt(input_file)
    print(f"Parsed {len(words)} words.")
    
    merged = merge_subtitles(words, max_words=5, pause_threshold=0.2)
    print(f"Merged into {len(merged)} phrases.")
    
    write_srt(output_file, merged)
    print(f"Saved to {output_file}")
