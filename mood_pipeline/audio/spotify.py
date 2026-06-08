import re
from typing import Any

import pandas as pd
import spotipy
from spotipy.oauth2 import SpotifyOAuth

from ..constants import (
    SPOTIFY_ID_COLUMN,
    SPOTIFY_PLAYLIST_PAGE_SIZE,
    SPOTIFY_REFERENCE_PATTERN,
    UNKNOWN_REFERENCE_KIND,
)
from ..results import SpotifyReference


def parse_spotify_reference(url: str) -> SpotifyReference:
    match = re.search(SPOTIFY_REFERENCE_PATTERN, url)
    if match:
        return SpotifyReference(kind=match.group(1), identifier=match.group(2))
    return SpotifyReference(kind=UNKNOWN_REFERENCE_KIND, identifier=url)


def create_playlist_client(client_id: str, client_secret: str) -> spotipy.Spotify:
    return spotipy.Spotify(
        auth_manager=SpotifyOAuth(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri="http://127.0.0.1:3000",
            scope="playlist-read-private playlist-read-collaborative user-library-read",
            cache_path=".cache",
        )
    )


def fetch_playlist_track_metadata(
    spotify_client: spotipy.Spotify, playlist_id: str
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    page = spotify_client.playlist_items(
        playlist_id=playlist_id, limit=SPOTIFY_PLAYLIST_PAGE_SIZE
    )
    while page:
        rows.extend(
            _track_to_row(track)
            for entry in page["items"]
            if (track := entry.get("item") or entry.get("track")) and track.get("id")
        )
        page = spotify_client.next(page) if page.get("next") else None
    return pd.DataFrame(rows)


def _track_to_row(track: dict[str, Any]) -> dict[str, str]:
    return {
        SPOTIFY_ID_COLUMN: track["id"],
        "name": track.get("name", ""),
        "artists": ", ".join(artist["name"] for artist in track.get("artists", [])),
    }
