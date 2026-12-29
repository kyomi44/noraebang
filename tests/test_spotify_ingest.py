"""Unit tests for public Spotify embed metadata resolution and YouTube match ranking."""

from __future__ import annotations

import json

import pytest

from deepcuts.errors import DeepcutsError
from deepcuts.stages.ingest import (
    SpotifyTrack,
    is_spotify_url,
    parse_spotify_embed_html,
    parse_spotify_url,
    select_youtube_match_for_spotify_track,
)


def _wrap_next_data(entity: dict) -> str:
    payload = {"props": {"pageProps": {"state": {"data": {"entity": entity}}}}}
    return f'<html><script id="__NEXT_DATA__" type="application/json">{json.dumps(payload)}</script></html>'


def test_spotify_url_detection_and_parsing() -> None:
    assert is_spotify_url("https://open.spotify.com/album/2yRYufZvDSL3bMVFg4gtWP?si=abc")
    assert is_spotify_url("https://open.spotify.com/intl-en/track/4BXsA1y3Y4KwZQnZ8H4Bd8")
    assert is_spotify_url("https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M")
    assert not is_spotify_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert not is_spotify_url("/Users/me/song.flac")

    assert parse_spotify_url("https://open.spotify.com/album/2yRYufZvDSL3bMVFg4gtWP?si=1") == (
        "album",
        "2yRYufZvDSL3bMVFg4gtWP",
    )
    assert parse_spotify_url("https://open.spotify.com/intl-es/track/4BXsA1y3Y4KwZQnZ8H4Bd8") == (
        "track",
        "4BXsA1y3Y4KwZQnZ8H4Bd8",
    )
    with pytest.raises(DeepcutsError):
        parse_spotify_url("https://open.spotify.com/artist/2xEm2V0agYeSKR0xBLzMxu")


def test_parse_spotify_embed_track_and_album() -> None:
    track_html = _wrap_next_data(
        {
            "type": "track",
            "name": "Bite The Hand",
            "duration": 180669,
            "uri": "spotify:track:4BXsA1y3Y4KwZQnZ8H4Bd8",
            "artists": [{"name": "Mila Degray"}],
            "visualIdentity": {
                "image": [
                    {"url": "https://img/64.jpg", "maxWidth": 64},
                    {"url": "https://img/300.jpg", "maxWidth": 300},
                ]
            },
        }
    )
    tracks = parse_spotify_embed_html(track_html)
    assert len(tracks) == 1
    assert tracks[0].title == "Bite The Hand"
    assert tracks[0].artist == "Mila Degray"
    assert tracks[0].duration_s == pytest.approx(180.669)
    assert tracks[0].cover_url == "https://img/300.jpg"

    album_html = _wrap_next_data(
        {
            "type": "album",
            "name": "Porcelain Saint",
            "subtitle": "Mila Degray",
            "trackList": [
                {
                    "title": "Bite The Hand",
                    "subtitle": "Mila\xa0Degray",
                    "duration": 180669,
                    "uri": "spotify:track:4BXsA1y3Y4KwZQnZ8H4Bd8",
                },
                {
                    "title": "Tug On Your Sleeve",
                    "subtitle": "Mila Degray",
                    "duration": 177400,
                    "uri": "spotify:track:0AdLS10EcT7nhVU99ygUZv",
                },
            ],
        }
    )
    alb = parse_spotify_embed_html(album_html)
    assert len(alb) == 2
    assert alb[0].album == "Porcelain Saint"
    assert alb[0].artist == "Mila Degray"
    assert alb[1].title == "Tug On Your Sleeve"


def test_select_youtube_match_prefers_topic_and_rejects_karaoke_or_wrong_duration() -> None:
    sp = SpotifyTrack(
        title="Bite The Hand",
        artist="Mila Degray",
        album="Porcelain Saint",
        duration_s=181.0,
    )
    entries = [
        {
            "title": "Mila Degray - Bite The Hand (Karaoke Version)",
            "channel": "Karaoke Kings",
            "duration": 181,
            "webpage_url": "https://yt/karaoke",
        },
        {
            "title": "Mila Degray - Bite The Hand (Live at Basement)",
            "channel": "Fan Cam",
            "duration": 260,
            "webpage_url": "https://yt/live",
        },
        {
            "title": "Bite The Hand",
            "channel": "Mila Degray - Topic",
            "duration": 181,
            "webpage_url": "https://yt/topic",
        },
    ]
    chosen = select_youtube_match_for_spotify_track(sp, entries)
    assert chosen is not None
    assert chosen["webpage_url"] == "https://yt/topic"


def test_select_youtube_match_allows_acoustic_when_in_spotify_title() -> None:
    sp = SpotifyTrack(
        title="black hair - acoustic",
        artist="Mila Degray",
        album="Porcelain Saint",
        duration_s=202.0,
    )
    entries = [
        {
            "title": "black hair - acoustic",
            "channel": "Mila Degray - Topic",
            "duration": 203,
            "webpage_url": "https://yt/acoustic_topic",
        },
        {
            "title": "black hair",
            "channel": "Mila Degray - Topic",
            "duration": 240,
            "webpage_url": "https://yt/non_acoustic",
        },
    ]
    chosen = select_youtube_match_for_spotify_track(sp, entries)
    assert chosen is not None
    assert chosen["webpage_url"] == "https://yt/acoustic_topic"
