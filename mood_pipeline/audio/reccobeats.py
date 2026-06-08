import re
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd
import requests

from ..constants import (
    HTTP_REQUEST_TIMEOUT_SECONDS,
    HTTP_STATUS_OK,
    RECCOBEATS_AUDIO_FEATURES_URL,
    RECCOBEATS_BATCH_SIZE,
    RECCOBEATS_MAX_WORKERS,
    RECCOBEATS_TRACK_LOOKUP_URL,
    SPOTIFY_ID_COLUMN,
    SPOTIFY_TRACK_ID_PATTERN,
)


def map_spotify_to_reccobeats_ids(spotify_track_ids: Sequence[str]) -> dict[str, str]:
    batches = list(_in_batches(spotify_track_ids, RECCOBEATS_BATCH_SIZE))
    id_mapping: dict[str, str] = {}
    for batch_mapping in _run_in_threads(_fetch_reccobeats_id_batch, batches):
        id_mapping.update(batch_mapping)
    return id_mapping


def _in_batches(items: Sequence[str], batch_size: int) -> Iterator[list[str]]:
    """Yield fixed-size slices of a sequence."""
    for start in range(0, len(items), batch_size):
        yield list(items[start : start + batch_size])


def _fetch_reccobeats_id_batch(spotify_track_ids: Sequence[str]) -> dict[str, str]:
    """Look up one batch of Spotify ids and return spotify_id -> reccobeats_id."""
    response = requests.get(
        RECCOBEATS_TRACK_LOOKUP_URL,
        params={"ids": ",".join(spotify_track_ids)},
        timeout=HTTP_REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return _parse_reccobeats_id_mapping(response.json())


def _parse_reccobeats_id_mapping(payload: Mapping[str, Any]) -> dict[str, str]:
    """Map Spotify ids (read from each entry's href) to ReccoBeats ids."""
    id_mapping: dict[str, str] = {}
    for entry in payload.get("content", []):
        spotify_id = _extract_spotify_id(entry.get("href", ""))
        if spotify_id:
            id_mapping[spotify_id] = entry["id"]
    return id_mapping


def _extract_spotify_id(href: str) -> str | None:
    """Read a Spotify track id out of a ReccoBeats href."""
    match = re.search(SPOTIFY_TRACK_ID_PATTERN, href)
    return match.group(1) if match else None


def fetch_reccobeats_audio_features(
    reccobeats_id_by_spotify_id: Mapping[str, str],
) -> pd.DataFrame:
    """Fetch audio features for each mapped track in parallel, tagged with its Spotify id."""
    pairs = list(reccobeats_id_by_spotify_id.items())  # (spotify_id, reccobeats_id)
    feature_rows = [
        features
        for features in _run_in_threads(_fetch_audio_features_for_pair, pairs)
        if features is not None
    ]
    return pd.DataFrame(feature_rows)


def _fetch_audio_features_for_pair(
    spotify_id_and_reccobeats_id: tuple[str, str],
) -> dict[str, Any] | None:
    """Adapt the (spotify_id, reccobeats_id) pair from the mapping for threaded calls."""
    spotify_id, reccobeats_id = spotify_id_and_reccobeats_id
    return _fetch_audio_features(reccobeats_id, spotify_id)


def _fetch_audio_features(reccobeats_id: str, spotify_id: str) -> dict[str, Any] | None:
    """Fetch one track's audio features, or None if ReccoBeats has none."""
    response = requests.get(
        RECCOBEATS_AUDIO_FEATURES_URL.format(reccobeats_id=reccobeats_id),
        timeout=HTTP_REQUEST_TIMEOUT_SECONDS,
    )
    if response.status_code != HTTP_STATUS_OK:
        return None
    return {**response.json(), SPOTIFY_ID_COLUMN: spotify_id}


def _run_in_threads(worker, items: list) -> list:
    """Map ``worker`` over ``items`` on a thread pool (I/O-bound HTTP), preserving order.

    Returns an empty list for no items; caps workers at the number of items.
    """
    if not items:
        return []
    worker_count = min(RECCOBEATS_MAX_WORKERS, len(items))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(worker, items))
