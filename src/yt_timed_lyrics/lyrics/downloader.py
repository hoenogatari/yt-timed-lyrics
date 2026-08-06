"""Local YouTube audio download and Genius lyrics fetching module."""

import os
import re
import logging
from typing import Dict, Tuple, Optional
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

import yt_dlp
import lyricsgenius
from dotenv import load_dotenv

logger = logging.getLogger("yt_timed_lyrics.lyrics.downloader")


def _sanitize(name: str) -> str:
    """Remove characters that are illegal in Windows/macOS filenames."""
    return re.sub(r'[\\/*?:"<>|]', "", name).strip()


def _clean_url(url: str) -> str:
    """Strip playlist, radio, and tracking params from a YouTube URL."""
    parsed = urlparse(url)
    if "youtube.com" not in parsed.netloc and "youtu.be" not in parsed.netloc:
        return url

    qs = parse_qs(parsed.query)
    if "v" in qs:
        clean_query = urlencode({"v": qs["v"][0]})
        cleaned = urlunparse(parsed._replace(query=clean_query))
        if cleaned != url:
            logger.info("Cleaned URL → %s", cleaned)
        return cleaned
    return url


def _clean_title(raw_title: str) -> str:
    """Strip YouTube noise from a video title to get a clean song name."""
    noise = re.compile(
        r"\s*[\(\[]"
        r"(official\s*(audio|video|music\s*video|visualizer|lyric\s*video|hd|4k)|"
        r"lyric\s*video|lyrics?|audio|video|visualizer|hd|4k|"
        r"live(\s*version)?|acoustic(\s*version)?|performance|"
        r"explicit|clean|remaster(ed)?|"
        r"feat\.?[^)\]]*|ft\.?[^)\]]*)"
        r"[\)\]]",
        re.IGNORECASE,
    )
    cleaned = noise.sub("", raw_title).strip()
    cleaned = re.sub(r"\s+(ft\.?|feat\.?)\s+.*$", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s*-\s*Topic$", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def _parse_artist_song(title: str) -> Tuple[Optional[str], str]:
    """Try to split 'Artist - Song' from a YouTube title."""
    for sep in [" - ", " – ", " — ", " | "]:
        if sep in title:
            parts = title.split(sep, 1)
            return parts[0].strip(), parts[1].strip()
    return None, title


def _fetch_genius_lyrics(api_key: str, raw_title: str, uploader: str) -> Tuple[str, str, Optional[str]]:
    """Query Genius for official lyrics with query cleaning."""
    artist_name, song_title, lyrics = uploader, raw_title, None

    genius = lyricsgenius.Genius(api_key)
    genius.verbose = False

    cleaned = _clean_title(raw_title)
    parsed_artist, parsed_song = _parse_artist_song(cleaned)

    attempts = []
    if parsed_artist:
        attempts.append((parsed_song, parsed_artist, f"'{parsed_song}' by {parsed_artist}"))
    attempts.append((cleaned, None, f"'{cleaned}'"))
    if cleaned != raw_title:
        attempts.append((raw_title, None, f"'{raw_title}' (raw)"))

    for query, artist_hint, desc in attempts:
        try:
            logger.info("Genius search: %s", desc)
            song = genius.search_song(query, artist_hint) if artist_hint else genius.search_song(query)
            if song:
                artist_name = song.artist
                song_title = song.title
                lyrics = song.lyrics
                logger.info("✓ Found lyrics: %s — %s", artist_name, song_title)
                break
        except Exception as exc:
            logger.warning("Genius API error: %s", exc)

    if not lyrics:
        logger.warning("Song not found on Genius after %d attempt(s).", len(attempts))

    return artist_name, song_title, lyrics


def download(url: str, base_dir: str = "downloads") -> Tuple[str, str, Optional[str], Dict]:
    """Download audio via yt-dlp and fetch Genius lyrics.

    Returns:
        (mp3_path, output_dir, lyrics_or_none, youtube_info_dict)
    """
    load_dotenv()
    genius_key = os.getenv("GENIUS_API_KEY")
    url = _clean_url(url)

    logger.info("Extracting metadata from YouTube…")
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(url, download=False)
        video_title = info.get("title", "Unknown Title")
        uploader = info.get("uploader", "Unknown Artist")
        video_id = info.get("id", "unknown")

    genius_info = {"artist": uploader, "title": video_title, "found": False}
    if genius_key:
        artist, title, lyrics = _fetch_genius_lyrics(genius_key, video_title, uploader)
        if lyrics:
            genius_info = {"artist": artist, "title": title, "found": True}
    else:
        logger.warning("GENIUS_API_KEY not set — skipping lyrics fetch.")
        artist, title, lyrics = uploader, video_title, None

    folder = _sanitize(f"{artist} - {title}")
    out_dir = os.path.join(base_dir, folder)
    os.makedirs(out_dir, exist_ok=True)

    logger.info("Downloading audio → %s/", folder)
    ydl_opts = {
        "format": "bestaudio/best",
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "128",
        }],
        "outtmpl": os.path.join(out_dir, "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
    }
    if os.path.exists("cookies.txt"):
        logger.info("Using cookies.txt for yt-dlp auth.")
        ydl_opts["cookiefile"] = "cookies.txt"

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    mp3_path = os.path.join(out_dir, f"{video_id}.mp3")

    youtube_meta = {
        "id": info.get("id"),
        "title": info.get("title"),
        "uploader": info.get("uploader"),
        "duration": info.get("duration"),
        "webpage_url": info.get("webpage_url"),
        "thumbnail": info.get("thumbnail"),
        "upload_date": info.get("upload_date"),
    }

    return mp3_path, out_dir, lyrics, {"youtube": youtube_meta, "genius": genius_info}
