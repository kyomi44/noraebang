"""Ingest: local file or URL -> song dir with source copy, normalised audio.wav and meta.json."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from deepcuts import audio
from deepcuts.config import Config
from deepcuts.errors import DeepcutsError, MissingExtra
from deepcuts.models import SongMeta
from deepcuts.workspace import SongDir, slugify

URL_RE = re.compile(r"^https?://", re.IGNORECASE)
TRACKNO_RE = re.compile(r"^\s*\d{1,3}\s*[-._)]?\s+")
SPOTIFY_URL_RE = re.compile(
    r"^https?://open\.spotify\.com/(?:intl-[a-z0-9-]+/)?(track|album|playlist)/([A-Za-z0-9]+)",
    re.IGNORECASE,
)
_NEXT_DATA_RE = re.compile(
    r'<script\s+id="__NEXT_DATA__"\s+type="application/json">(.*?)</script>',
    re.DOTALL,
)
_UNWANTED_YT_TOKENS = (
    "karaoke",
    "instrumental",
    "cover",
    "remix",
    "sped up",
    "slowed",
    "nightcore",
    "8d audio",
    "reaction",
    "live",
    "acoustic",
)


@dataclass(frozen=True)
class SpotifyTrack:
    """Resolved public metadata for a Spotify track (from open.spotify.com/embed)."""

    title: str
    artist: str
    album: str | None = None
    duration_s: float | None = None
    uri: str = ""
    url: str = ""
    cover_url: str | None = None


def is_spotify_url(source: str) -> bool:
    """Return True iff `source` is a public `open.spotify.com` track/album/playlist URL."""
    return bool(SPOTIFY_URL_RE.match((source or "").strip()))


def parse_spotify_url(url: str) -> tuple[str, str]:
    """Return `(kind, spotify_id)` for a Spotify track/album/playlist URL."""
    m = SPOTIFY_URL_RE.match((url or "").strip())
    if not m:
        raise DeepcutsError(f"Unsupported Spotify URL (expected track, album, or playlist): {url}")
    return m.group(1).lower(), m.group(2)


def _clean_spotify_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").replace("\xa0", " ")).strip()


def _best_cover_url(entity: dict[str, Any]) -> str | None:
    sources = (
        (entity.get("visualIdentity") or {}).get("image")
        or (entity.get("coverArt") or {}).get("sources")
        or []
    )
    best_url: str | None = None
    best_w = -1
    for item in sources:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        w = int(item.get("maxWidth") or item.get("width") or 0)
        if w > best_w:
            best_w = w
            best_url = str(item["url"])
    return best_url


def parse_spotify_embed_html(html: str, *, source_url: str = "") -> list[SpotifyTrack]:
    """Extract track metadata from a public `open.spotify.com/embed/...` HTML response."""
    m = _NEXT_DATA_RE.search(html or "")
    if not m:
        raise DeepcutsError(f"Could not find __NEXT_DATA__ metadata in Spotify embed: {source_url}")
    try:
        doc = json.loads(m.group(1))
        entity = doc["props"]["pageProps"]["state"]["data"]["entity"]
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise DeepcutsError(f"Malformed Spotify embed metadata for {source_url}: {exc}") from exc

    kind = str(entity.get("type") or "").lower()
    cover_url = _best_cover_url(entity)

    if kind == "track":
        title = _clean_spotify_text(entity.get("name") or entity.get("title"))
        artists = [
            _clean_spotify_text(a.get("name"))
            for a in (entity.get("artists") or [])
            if isinstance(a, dict) and _clean_spotify_text(a.get("name"))
        ]
        artist = (
            ", ".join(artists) or _clean_spotify_text(entity.get("subtitle")) or "Unknown Artist"
        )
        dur_ms = entity.get("duration")
        dur_s = float(dur_ms) / 1000.0 if isinstance(dur_ms, (int, float)) and dur_ms > 0 else None
        uri = str(entity.get("uri") or "")
        tid = uri.split(":")[-1] if uri.startswith("spotify:track:") else ""
        turl = f"https://open.spotify.com/track/{tid}" if tid else source_url
        if not title:
            raise DeepcutsError(f"Spotify track embed missing title: {source_url}")
        return [
            SpotifyTrack(
                title=title,
                artist=artist,
                album=None,
                duration_s=dur_s,
                uri=uri,
                url=turl,
                cover_url=cover_url,
            )
        ]

    if kind in ("album", "playlist"):
        album_name = (
            _clean_spotify_text(entity.get("name") or entity.get("title"))
            if kind == "album"
            else None
        )
        default_artist = _clean_spotify_text(entity.get("subtitle"))
        tracks: list[SpotifyTrack] = []
        for item in entity.get("trackList") or []:
            if not isinstance(item, dict):
                continue
            title = _clean_spotify_text(item.get("title") or item.get("name"))
            if not title:
                continue
            artist = _clean_spotify_text(item.get("subtitle")) or default_artist or "Unknown Artist"
            dur_ms = item.get("duration")
            dur_s = (
                float(dur_ms) / 1000.0 if isinstance(dur_ms, (int, float)) and dur_ms > 0 else None
            )
            uri = str(item.get("uri") or "")
            tid = uri.split(":")[-1] if uri.startswith("spotify:track:") else ""
            turl = f"https://open.spotify.com/track/{tid}" if tid else source_url
            tracks.append(
                SpotifyTrack(
                    title=title,
                    artist=artist,
                    album=album_name,
                    duration_s=dur_s,
                    uri=uri,
                    url=turl,
                    cover_url=cover_url,
                )
            )
        if not tracks:
            raise DeepcutsError(f"Spotify {kind} embed contained zero tracks: {source_url}")
        return tracks

    raise DeepcutsError(f"Unsupported Spotify entity type {kind!r} for {source_url}")


def resolve_spotify_url(url: str, *, timeout: float = 15.0) -> list[SpotifyTrack]:
    """Resolve a public Spotify track, album, or playlist URL into `SpotifyTrack` metadata."""
    kind, spotify_id = parse_spotify_url(url)
    embed_url = f"https://open.spotify.com/embed/{kind}/{spotify_id}"
    try:
        resp = httpx.get(
            embed_url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=timeout,
            follow_redirects=True,
        )
        resp.raise_for_status()
    except Exception as exc:
        raise DeepcutsError(f"Failed to fetch Spotify embed metadata ({embed_url}): {exc}") from exc
    return parse_spotify_embed_html(resp.text, source_url=url)


def _norm_match_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def select_youtube_match_for_spotify_track(
    track: SpotifyTrack, entries: Sequence[dict[str, Any]]
) -> dict[str, Any] | None:
    """Rank yt-dlp YouTube search entries to find the closest official audio match for `track`."""
    sp_title_norm = _norm_match_text(track.title)
    sp_artist_norm = _norm_match_text(track.artist.split(",")[0])
    sp_title_words = [w for w in sp_title_norm.split() if len(w) >= 2]
    sp_combined_lower = f"{track.title} {track.artist}".lower()

    best_entry: dict[str, Any] | None = None
    best_score = float("-inf")

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        yt_url = entry.get("webpage_url") or entry.get("url")
        if not yt_url:
            continue
        yt_title = str(entry.get("title") or "")
        yt_channel = str(entry.get("channel") or entry.get("uploader") or "")
        yt_title_norm = _norm_match_text(yt_title)
        yt_chan_norm = _norm_match_text(yt_channel)
        yt_full_lower = f"{yt_title} {yt_channel}".lower()

        score = -0.5 * idx  # light preference for top search rank when tied
        if sp_title_norm and sp_title_norm in yt_title_norm:
            score += 20.0
        elif sp_title_words:
            overlap = sum(1 for w in sp_title_words if w in yt_title_norm)
            score += 14.0 * (overlap / len(sp_title_words))

        if sp_artist_norm and (sp_artist_norm in yt_chan_norm or sp_artist_norm in yt_title_norm):
            score += 15.0

        # Strongly prefer auto-generated YouTube Music Topic / Official Audio tracks
        if yt_channel.lower().endswith(" - topic"):
            score += 18.0
        if "official audio" in yt_full_lower:
            score += 8.0

        # Duration match is the strongest signal separating studio audio from music videos/intros
        yt_dur = entry.get("duration")
        if track.duration_s is not None and isinstance(yt_dur, (int, float)) and yt_dur > 0:
            diff_s = abs(float(yt_dur) - float(track.duration_s))
            if diff_s <= 5.0:
                score += 25.0
            elif diff_s <= 15.0:
                score += 15.0 - 0.5 * (diff_s - 5.0)
            elif diff_s <= 45.0:
                score -= 0.4 * (diff_s - 15.0)
            else:
                score -= 35.0

        # Penalize covers, karaoke, remixes, live, slowed, etc. unless present in Spotify title
        for bad_tok in _UNWANTED_YT_TOKENS:
            if bad_tok in yt_full_lower and bad_tok not in sp_combined_lower:
                score -= 30.0

        if score > best_score:
            best_score = score
            best_entry = entry

    return best_entry


def parse_filename(stem: str) -> tuple[str | None, str]:
    """'03 - Artist - Title' / 'Artist - Title' / 'Title' -> (artist, title)."""
    stem = TRACKNO_RE.sub("", stem).strip()
    if " - " in stem:
        artist, title = stem.split(" - ", 1)
        return artist.strip() or None, title.strip()
    return None, stem


def ingest(
    source: str,
    cfg: Config,
    artist: str | None = None,
    title: str | None = None,
    album: str | None = None,
    force: bool = False,
) -> SongDir:
    if is_spotify_url(source):
        tracks = resolve_spotify_url(source)
        if len(tracks) > 1:
            listing = ", ".join(f"{i}. {t.title}" for i, t in enumerate(tracks[:12], 1))
            raise DeepcutsError(
                f"Spotify URL resolved to {len(tracks)} tracks ({listing}). "
                "Pass a single track URL to `ingest()` or use `ingest_spotify_collection()`."
            )
        return ingest_spotify_track(
            tracks[0], cfg, artist=artist, title=title, album=album, force=force
        )

    if URL_RE.match(source):
        return _ingest_url(source, cfg, artist, title, album, force)

    src = Path(source).expanduser().resolve()
    if not src.exists():
        raise DeepcutsError(f"file not found: {src}")
    t = audio.tags(src)
    guess_artist, guess_title = parse_filename(src.stem)
    artist = artist or t.get("artist") or t.get("album_artist") or guess_artist or "Unknown Artist"
    title = title or t.get("title") or guess_title
    album = album or t.get("album")

    song = SongDir(cfg.library_path / slugify(artist, title)).create()
    if song.meta_path.exists() and song.audio.exists() and not force:
        return song
    dst = song.root / f"source{src.suffix.lower()}"
    shutil.copy2(src, dst)
    return _finish(song, dst, cfg, artist, title, album, str(src))


def _yt_dlp_js_runtimes() -> dict[str, dict[str, str | None]] | None:
    """Return documented yt-dlp `js_runtimes` mapping when Node/Deno/Bun is installed."""
    runtimes: dict[str, dict[str, str | None]] = {}
    for name in ("deno", "node", "bun"):
        exe = shutil.which(name)
        if exe:
            runtimes[name] = {"path": exe}
    if "node" not in runtimes:
        for cand in (
            "/opt/homebrew/opt/node@20/bin/node",
            "/opt/homebrew/bin/node",
            "/usr/local/bin/node",
        ):
            if Path(cand).is_file():
                runtimes["node"] = {"path": cand}
                break
    return runtimes or None


def ingest_spotify_track(
    track: SpotifyTrack,
    cfg: Config,
    *,
    artist: str | None = None,
    title: str | None = None,
    album: str | None = None,
    force: bool = False,
) -> SongDir:
    """Resolve a `SpotifyTrack` to its best YouTube audio upload via `yt-dlp` and ingest it."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise MissingExtra("download", "yt-dlp") from exc

    eff_artist = artist or track.artist or "Unknown Artist"
    eff_title = title or track.title
    eff_album = album or track.album

    song = SongDir(cfg.library_path / slugify(eff_artist, eff_title)).create()
    if song.meta_path.exists() and song.audio.exists() and not force:
        return song

    primary_artist = eff_artist.split(",")[0].strip()
    js_rt = _yt_dlp_js_runtimes()
    search_opts: dict[str, Any] = {"quiet": True, "noplaylist": True, "extract_flat": True}
    if js_rt:
        search_opts["js_runtimes"] = js_rt
    entries: list[dict[str, Any]] = []
    for query in (
        f"ytsearch6:{primary_artist} {eff_title}",
        f"ytsearch6:{primary_artist} - {eff_title} audio",
    ):
        with yt_dlp.YoutubeDL(search_opts) as ydl:
            search_info = ydl.extract_info(query, download=False)
        entries = list((search_info or {}).get("entries") or [])
        if entries:
            break
    chosen = select_youtube_match_for_spotify_track(track, entries)
    if chosen is None:
        raise DeepcutsError(
            f"No matching YouTube audio found for Spotify track: {eff_artist} - {eff_title}"
        )
    yt_url = str(chosen.get("webpage_url") or chosen.get("url"))

    opts: dict[str, Any] = {
        "format": "bestaudio/best",
        "outtmpl": str(song.root / "source.%(ext)s"),
        "quiet": True,
        "noplaylist": True,
    }
    if js_rt:
        opts["js_runtimes"] = js_rt
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([yt_url])
    src = song.source_file()
    if src is None:
        raise DeepcutsError(f"download produced no file for {yt_url}")

    # Best-effort Spotify cover art fetch so Norae Studio shows the real album art
    if track.cover_url and not (song.root / "cover.jpg").exists():
        try:
            cov = httpx.get(track.cover_url, timeout=10.0, follow_redirects=True)
            if cov.status_code == 200 and cov.content:
                (song.root / "cover.jpg").write_bytes(cov.content)
        except Exception:
            pass

    origin = track.url or yt_url
    return _finish(song, src, cfg, eff_artist, eff_title, eff_album, origin)


def ingest_spotify_collection(
    url: str,
    cfg: Config,
    *,
    track_indices: Sequence[int] | None = None,
    max_tracks: int | None = None,
    force: bool = False,
) -> list[SongDir]:
    """Resolve a Spotify track, album, or playlist URL and ingest selected 1-based track indices."""
    tracks = resolve_spotify_url(url)
    if track_indices is not None:
        selected: list[SpotifyTrack] = []
        for idx_1 in track_indices:
            if idx_1 < 1 or idx_1 > len(tracks):
                raise DeepcutsError(
                    f"Track index {idx_1} out of range for Spotify collection ({len(tracks)} tracks)"
                )
            selected.append(tracks[idx_1 - 1])
    else:
        selected = list(tracks[:max_tracks]) if max_tracks is not None else list(tracks)
    return [ingest_spotify_track(t, cfg, force=force) for t in selected]


def _ingest_url(
    url: str, cfg: Config, artist: str | None, title: str | None, album: str | None, force: bool
) -> SongDir:
    try:
        import yt_dlp
    except ImportError as exc:
        raise MissingExtra("download", "yt-dlp") from exc

    with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    raw_title = info.get("track") or info.get("title") or "Untitled"
    guess_artist, guess_title = (
        parse_filename(raw_title) if not info.get("track") else (None, raw_title)
    )
    artist = (
        artist or info.get("artist") or guess_artist or info.get("uploader") or "Unknown Artist"
    )
    title = title or guess_title
    album = album or info.get("album")

    song = SongDir(cfg.library_path / slugify(artist, title)).create()
    if song.meta_path.exists() and song.audio.exists() and not force:
        return song
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(song.root / "source.%(ext)s"),
        "quiet": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    src = song.source_file()
    if src is None:
        raise DeepcutsError(f"download produced no file for {url}")
    return _finish(song, src, cfg, artist, title, album, url)


def _finish(
    song: SongDir, src: Path, cfg: Config, artist: str, title: str, album: str | None, origin: str
) -> SongDir:
    audio.to_wav(src, song.audio)
    meta = SongMeta(
        artist=artist,
        title=title,
        album=album,
        duration=audio.duration(song.audio),
        source=origin,
        language=cfg.language,
    )
    song.save_meta(meta)
    return song
