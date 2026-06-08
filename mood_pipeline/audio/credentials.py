import os
from dataclasses import dataclass

from dotenv import load_dotenv

from ..constants import SPOTIFY_REDIRECT_URI


@dataclass(frozen=True)
class SpotifyCredentials:
    client_id: str
    client_secret: str
    redirect_uri: str


def load_spotify_credentials() -> SpotifyCredentials:
    load_dotenv()
    return SpotifyCredentials(
        client_id=os.getenv("SPOTIFY_CLIENT_ID", ""),
        client_secret=os.getenv("SPOTIFY_CLIENT_SECRET", ""),
        redirect_uri=SPOTIFY_REDIRECT_URI,
    )
