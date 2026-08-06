"""Utility script to parse and merge word-level SRT subtitles into multi-word phrases."""

import sys
from yt_timed_lyrics.subtitles.parser import parse_word_srt, merge_word_list, write_srt_blocks


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/merge_srt.py <input.srt> [output.srt]")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else input_file.replace('.srt', '_merged.srt')

    words = parse_word_srt(input_file)
    print(f"Parsed {len(words)} words.")

    merged = merge_word_list(words, max_words=5, pause_threshold=0.2)
    print(f"Merged into {len(merged)} phrases.")

    write_srt_blocks(output_file, merged)
    print(f"Saved to {output_file}")


if __name__ == '__main__':
    main()
