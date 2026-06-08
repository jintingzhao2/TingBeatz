from collections.abc import Sequence

import pandas as pd

from ..constants import (
    HAS_AUDIO_FEATURES_COLUMN,
    SPOTIFY_ID_COLUMN,
    SPOTIFY_PLAYLIST_KIND,
    SPOTIFY_TRACK_KIND,
)
from ..results import SpotifyReference
from .reccobeats import (
    fetch_reccobeats_audio_features,
    map_spotify_to_reccobeats_ids,
)
from .spotify import create_playlist_client, fetch_playlist_track_metadata


def fetch_audio_features(
    reference: SpotifyReference,
    client_id: str,
    client_secret: str,
) -> pd.DataFrame:
    if reference.kind == SPOTIFY_TRACK_KIND:
        return _reccobeats_features([reference.identifier])
    if reference.kind == SPOTIFY_PLAYLIST_KIND:
        return _fetch_playlist_features(
            client_id, client_secret, reference.identifier
        )
    return pd.DataFrame()


def _fetch_playlist_features(
    client_id: str,
    client_secret: str,
    playlist_id: str,
) -> pd.DataFrame:
    """List a playlist's tracks (id, name, artists) via Spotify, add ReccoBeats features."""
    client = create_playlist_client(client_id, client_secret)
    metadata = fetch_playlist_track_metadata(client, playlist_id)
    if metadata.empty:
        return metadata
    audio_features = _reccobeats_features(metadata[SPOTIFY_ID_COLUMN].tolist())
    if audio_features.empty:
        return metadata.assign(**{HAS_AUDIO_FEATURES_COLUMN: False})
    return audio_features.merge(metadata, on=SPOTIFY_ID_COLUMN, how="left")


def _reccobeats_features(spotify_ids: Sequence[str]) -> pd.DataFrame:
    """Spotify ids -> ReccoBeats ids -> audio features (tagged with spotify_id)."""
    id_mapping = map_spotify_to_reccobeats_ids(list(spotify_ids))
    return fetch_reccobeats_audio_features(id_mapping)
