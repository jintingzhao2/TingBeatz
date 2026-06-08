SPOTIFY_1M_TRACKS_PATH = "data/spotify_data.csv"
SPOTIFY_600K_TRACKS_PATH = "data/tracks.csv"
SPOTIFY_12M_SONGS_PATH = "data/tracks_features.csv"
SPOTIFY_ID_COLUMN = "spotify_id"
HAS_AUDIO_FEATURES_COLUMN = "has_audio_features"
FEATURE_COLUMNS: list[str] = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "mode",
]
COLUMNS_TO_KEEP: list[str] = [
    "id",
    "name",
    "artists",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]
PRINCIPAL_COMPONENT_COLUMNS: list[str] = [
    "principal_component_1",
    "principal_component_2",
]
FEATURE_COLUMN = "feature"
IMPORTANCE_COLUMN = "importance"
MEAN_ABSOLUTE_COEFFICIENT_COLUMN = "mean_absolute_coefficient"
COUNT_COLUMN = "count"
PERCENT_COLUMN = "percent"
RANDOM_SEED = 42
KMEANS_INITIALIZATION_COUNT = 10
CLUSTER_COUNT = 12
RANDOM_FOREST_PATH = f"models/random_forest_k{CLUSTER_COUNT}.joblib"
LOGISTIC_REGRESSION_PATH = f"models/logistic_regression_k{CLUSTER_COUNT}.joblib"
RANDOM_FOREST_TREE_COUNT = 100
LOGISTIC_REGRESSION_MAX_ITERATIONS = 1_000
PRINCIPAL_COMPONENT_COUNT = 2
TWO_DIMENSION_PLOT_SAMPLE_SIZE = 5_000
MOOD_NAMES_BY_CLUSTER: dict[int, str] = {
    0: "Calm, Sleepy, Quiet",
    1: "Energetic, Dance, Moody R&B",
    2: "Fast-Paced, Aggressive, Party",
    3: "Happy, Bright, Upbeat",
    4: "Melancholy Acoustic",
    5: "Electronic Instrumental, EDM, Synth-Pop",
    6: "Lo-Fi, Calm Acoustic Instrumental",
    7: "Spoken Word Poetry and Rap",
    8: "Warm Mellow Acoustic",
    9: "Live Concert Energy",
    10: "Dark Electronic Rock",
    11: "Driving Rock-Pop",
}
SPOTIFY_PLAYLIST_PAGE_SIZE = 100
SPOTIFY_REDIRECT_URI = "http://127.0.0.1:3000"
SPOTIFY_TRACK_KIND = "track"
SPOTIFY_PLAYLIST_KIND = "playlist"
UNKNOWN_REFERENCE_KIND = "unknown"
SPOTIFY_REFERENCE_PATTERN = r"(track|playlist)/([A-Za-z0-9]+)"
SPOTIFY_TRACK_ID_PATTERN = r"track/([A-Za-z0-9]+)"
RECCOBEATS_TRACK_LOOKUP_URL = "https://api.reccobeats.com/v1/track"
RECCOBEATS_AUDIO_FEATURES_URL = (
    "https://api.reccobeats.com/v1/track/{reccobeats_id}/audio-features"
)
RECCOBEATS_BATCH_SIZE = 40
RECCOBEATS_MAX_WORKERS = 16
HTTP_REQUEST_TIMEOUT_SECONDS = 30
HTTP_STATUS_OK = 200
