import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium", layout_file="layouts/app.grid.json")


@app.cell
def _(mo):
    mo.md("""
    # 🎧 TingBeatz — Classifying Songs by Mood

    1. I first have to turn an unsupervised ML problem into a supervised problem. Since the data we have are songs and their audio features, we do not have a target variable to classify them on. I will use **K-Means** on ten features (9 audio characteristics + major/minor mode) to discover mood groupings, like *Chill/Study* music, *Energetic/Party*, and more.
    2. After I label all the songs, I will create classifier models with Random Forest and Logistic Regression.
    3. I'll save the models in order for users to be able to classify songs given a Spotify track or playlist URL.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import spotipy
    from mood_charts import (
        playlist,
        scatter_2d,
        supervised,
        tuning,
    )
    from mood_pipeline import constants, results
    from mood_pipeline.audio import credentials, features, spotify
    from mood_pipeline.clustering import kmeans, profiles, selection
    from mood_pipeline.data import loading
    from mood_pipeline.modeling import (
        classifiers,
        persistence,
        prediction,
        projection,
        sampling,
        scaling,
    )

    return (
        classifiers,
        constants,
        credentials,
        features,
        kmeans,
        loading,
        mo,
        persistence,
        playlist,
        prediction,
        profiles,
        projection,
        sampling,
        scaling,
        scatter_2d,
        selection,
        spotify,
        supervised,
        tuning,
    )


@app.cell
def _(mo, playlist, prediction):
    def render_mood_tagging(audio_features, classifier, scaler):
        if audio_features.empty:
            return mo.md(
                "No track or playlist found for that input — is the id/URL valid and public?"
            )
        if "has_audio_features" in audio_features.columns:
            return mo.md(
                "Found tracks, but **ReccoBeats** returned no audio features for them."
            )
        return _render_tagged_tracks(
            prediction.predict_moods(audio_features, classifier, scaler)
        )

    def _render_tagged_tracks(result):
        tagged = result.tagged_tracks
        if tagged.empty:
            return mo.md(
                "Found tracks, but **all** had incomplete ReccoBeats features — nothing to tag."
            )
        breakdown = prediction.mood_breakdown(tagged)
        preferred_columns = [
            "name",
            "artists",
            "id",
            "mood",
            "energy",
            "valence",
            "danceability",
            "tempo",
        ]
        display_columns = [
            column for column in preferred_columns if column in tagged.columns
        ]
        songs_by_mood = tagged.sort_values("mood")[display_columns].reset_index(
            drop=True
        )
        return mo.vstack(
            [
                mo.md(
                    f"### {len(tagged)} song(s) tagged{_dropped_note(result.dropped_track_count)}"
                ),
                mo.ui.plotly(playlist.build_playlist_mood_chart(breakdown)),
                mo.md("**Which songs are in which mood:**"),
                mo.ui.table(songs_by_mood, page_size=15),
            ]
        )

    def _dropped_note(dropped_count):
        if not dropped_count:
            return ""
        return f"  ·  skipped {dropped_count} track(s) with incomplete features"

    return (render_mood_tagging,)


@app.cell
def _(constants, loading):
    _one_million_df = loading.load_track_features(
        constants.SPOTIFY_1M_TRACKS_PATH
    ).pipe(loading.clean_spotify_1million_tracks)

    _six_hundred_k_df = loading.load_track_features(
        constants.SPOTIFY_600K_TRACKS_PATH
    ).pipe(loading.clean_spotify_dataset_19212020_600k_tracks)

    _one_point_two_million_df = loading.load_track_features(
        constants.SPOTIFY_12M_SONGS_PATH
    ).pipe(loading.clean_spotify_12m_songs)

    cleaned_track_features = loading.merge_datasets(
        df1=_one_million_df, df2=_six_hundred_k_df, df3=_one_point_two_million_df
    )
    cleaned_track_features.head()
    return (cleaned_track_features,)


@app.cell
def _(cleaned_track_features):
    cleaned_track_features.info()
    return


@app.cell
def _(cleaned_track_features):
    cleaned_track_features.describe()
    return


@app.cell
def _(mo):
    mo.md("""
    ## 1. Scale the Features

    Unlike a lot of the fearures where they range from 0 to 1, features, like `tempo` and `loudness` are in different scales. As you can see above, the loudness can range from -60 to 7.234. And tempo can range from 0 to 250. So since K-Means uses Euclidean distance, I need to standardize every feature to mean 0 / std 1 first.
    """)
    return


@app.cell
def _(cleaned_track_features, persistence, scaling):
    scaler = persistence.load_or_train(
        path="models/scaler.joblib",
        build=lambda: scaling.fit_feature_scaler(df=cleaned_track_features),
    )

    scaled_features = scaling.scale_features(scaler=scaler, df=cleaned_track_features)
    return scaled_features, scaler


@app.cell
def _(mo):
    mo.md("""
    ## 2. Choose *k* — how many moods/clusters?

    I looped through **every k from 4 to 25** on a **200k random sample**. The reason why 200k is because with our 2 million row dataset it would take over long to run silhouette. In order for us to find a good **k**, we can use intertia and silhouette.

    - **Inertia (elbow):** we'll see where the bend is, that's the ideal number of clusters for clean clusters
    - **Silhouette:** the higher the value, the better the **k**

    Below, we see that the silhouette graph peaked at **k=6**, however that might be too few moods for our use case. The other options could be 12 or 16, but won't get us that much of a clean cluster. Additionally, we can see the score ranges around 0.15-0.16, which isn't ideal and won't get us that clean for clustering. This is because we are trying to classify songs by mood, we won't get clean cut cluster, since moods are continuous and always overlapping.
    """)
    return


@app.cell
def _(sampling, scaled_features, selection):
    _tuning_sample_indices = sampling.select_random_indices(
        population_size=len(scaled_features)
    )
    tuning_frame = selection.evaluate_cluster_counts(
        feature_matrix=scaled_features[_tuning_sample_indices],
        cluster_counts=range(4, 26),
    )
    return (tuning_frame,)


@app.cell
def _(tuning, tuning_frame):
    tuning.build_cluster_tuning_figure(df=tuning_frame)
    return


@app.cell
def _(mo):
    mo.md("""
    ### I decided to do k=12 instead of 6 because I wanted the mood categories to be more granular than 6 big broad clusters.
    """)
    return


@app.cell
def _(cleaned_track_features, constants, kmeans, scaled_features):
    _kmeans_model = kmeans.fit_kmeans(
        feature_matrix=scaled_features, cluster_count=constants.CLUSTER_COUNT
    )

    clustered_tracks = kmeans.attach_cluster_labels(
        cleaned_track_features,
        kmeans.predict_cluster_labels(_kmeans_model, scaled_features),
    )
    return (clustered_tracks,)


@app.cell
def _(mo):
    mo.md("""
    ## 3. Classify each Cluster into a Mood
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    1. For cluster 0, that it's the quietest, low danceability, low energy, and low speechiness, but high acousticness and instrumentalness. The least lively. This would be more **calm songs, songs to sleep to, background music, etc.**
    2. For cluster 1, we can see that there's a high dance, energy, and valence score. This can be songs that are **modern hip-hop**
    3. For Cluster 2, it's not as danceable, but it's **energtic, louder, less speechiness**. It could be like a **punk rock.**
    5. For Cluster 3, it's high danceability, good energy, and the highest valence/happiness for the cluster. It is entirely in a major key (mode=1). This is would most likely be all your **happy, feel good songs.**
    5. For Cluster 4, high acousticness (0.736) but in a minor key (mode=0). It has low energy (0.320) and lower valence (0.359). So it could be sadder or moodier songs.
    6. For Cluster 5, very high instrumentalness (0.821) and high energy (0.757), low valence (0.340), and low speechiness. This is loud, energetic music, which could be **EDM.**
    7. For Cluster 6, it's similar to cluster 0, but slightly more energetic and happier. High acousticness (0.845) and high instrumentalness (0.845), but with moderate tempos (122 BPM). It could be **lofi study music, soft jazz, etc.**
    8. For Cluster 7, this cluster has the highest speechiness (0.838) paired with high liveness (0.473). Instrumentalness is practically zero. So it could be **spoken word poetry, rap, or podcast.**
    9. For Cluster 8, high acousticness (0.772) and low energy (0.290), but exclusively in a major key (mode=1). This is similar to cluster 4, but it's a bit happier.
    10. For Cluster 9, the highest in liveness (0.769) and has high energy (0.714). This is most likely **a concert.**
    11. For Cluster 10, this has the highest energy (0.808) and very loud (-6.029), but with low valence/happiness (0.349) and entirely in a minor key (mode=0.0). This could be **dark/moodier electronic rock**
    12. For Cluster 11, high energy (0.748), strictly major key (mode=1), and very low acousticness/instrumentalness. However, the valence is relatively low (0.344). This could be **rock-pop**
    """)
    return


@app.cell
def _(clustered_tracks, profiles):
    (profiles.build_cluster_profile(clustered_tracks).round(3))
    return


@app.cell
def _(clustered_tracks, kmeans):
    labeled_tracks = kmeans.assign_mood_names(clustered_tracks)
    return (labeled_tracks,)


@app.cell
def _(projection, scaled_features):
    pca_projection = projection.project_with_pca(scaled_features)
    return (pca_projection,)


@app.cell
def _(mo):
    mo.md("""
    ## 4. Explore in 2D — drag a box to list its songs

    For display we project the 10 features to **2D with PCA** (clustering itself used
    all 10 dimensions). Points are colored by mood. **Click
    and drag a rectangle** over any region — the table below lists the songs inside.
    """)
    return


@app.cell
def _(constants, labeled_tracks, pca_projection, projection, sampling):
    _two_dimension_indices = sampling.select_random_indices(
        population_size=len(labeled_tracks),
        sample_size=constants.TWO_DIMENSION_PLOT_SAMPLE_SIZE,
    )
    mood_map_sample = projection.attach_principal_components(
        labeled_tracks, pca_projection.coordinates, row_indices=_two_dimension_indices
    )
    return (mood_map_sample,)


@app.cell
def _(mo, mood_map_sample, scatter_2d):
    mood_scatter_chart = mo.ui.plotly(
        scatter_2d.build_mood_scatter_figure(mood_map_sample)
    )
    mood_scatter_chart
    return


@app.cell
def _(mo):
    mo.md("""
    ## 5. Result

    Every track now carries a `cluster` id and a `mood` pseudo-label (`labeled_tracks`),
    usable for downstream tasks — playlist generation, mood-based recommendation,
    or as targets for a future supervised model.
    """)
    return


@app.cell
def _(labeled_tracks, mo):
    _preview_columns = [
        "id",
        "name",
        "mood",
        "cluster",
        "energy",
        "valence",
        "danceability",
    ]
    mo.ui.table(
        labeled_tracks[_preview_columns].head(50),
        page_size=10,
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## 6. Supervised Learning

    K-Means handed every track a mood, but those labels came from the features themselves. The next step is to treat the twelve moods as
    **pseudo-labels** and train supervised classifiers to predict them from the audio features. If a model recovers the moods with high accuracy, the clusters make sense and aren't nonsense. Additionally, once we have the trained model it will be able to choose the mood and we never re-run K-Means.
    """)
    return


@app.cell
def _(clustered_tracks):
    clustered_tracks.head()
    return


@app.cell
def _(classifiers, clustered_tracks, scaled_features):
    supervised_split = classifiers.create_supervised_split(
        feature_matrix=scaled_features, cluster_labels=clustered_tracks["cluster"]
    )
    return (supervised_split,)


@app.cell
def _(classifiers, constants, persistence, supervised_split):
    logistic_regression = persistence.load_or_train(
        path=constants.LOGISTIC_REGRESSION_PATH,
        build=lambda: classifiers.train_logistic_regression(
            supervised_split.training_features, supervised_split.training_labels
        ),
    )
    logistic_evaluation = classifiers.evaluate_classifier(
        classifier=logistic_regression,
        test_features=supervised_split.test_features,
        test_labels=supervised_split.test_labels,
    )
    return logistic_evaluation, logistic_regression


@app.cell
def _(classifiers, constants, persistence, supervised_split):
    random_forest = persistence.load_or_train(
        path=constants.RANDOM_FOREST_PATH,
        build=lambda: classifiers.train_random_forest(
            supervised_split.training_features, supervised_split.training_labels
        ),
    )
    random_forest_evaluation = classifiers.evaluate_classifier(
        classifier=random_forest,
        test_features=supervised_split.test_features,
        test_labels=supervised_split.test_labels,
    )
    return random_forest, random_forest_evaluation


@app.cell
def _(classifiers, logistic_evaluation, mo, random_forest_evaluation):
    mo.vstack(
        [
            mo.md("### Model Comparison"),
            mo.ui.table(
                classifiers.build_model_comparison(
                    logistic_evaluation, random_forest_evaluation
                ),
                selection=None,
            ),
            mo.md(
                "Both models recover the K-Means moods with **very high accuracy** — "
                "expected, since they're learning K-Means' own (near-linear) decision "
                "boundary. That's the point: the moods are a clean, learnable signal, so "
                "the Random Forest is a trustworthy **song-tagging engine** for §9."
            ),
        ]
    )
    return


@app.cell
def _(classifiers, random_forest_evaluation, supervised_split):
    classifiers.build_classification_report(
        supervised_split.test_labels, random_forest_evaluation.predictions
    )
    return


@app.cell
def _(classifiers, logistic_regression, random_forest, supervised):
    supervised.build_feature_influence_figure(
        classifiers.build_feature_importance(random_forest),
        classifiers.build_logistic_coefficient_magnitudes(logistic_regression),
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## 9. Tag a Spotify track or playlist with moods (the application)

    The whole point of the proposal: drop in a **Spotify track or playlist** and see
    **what % of it falls in each mood** — and exactly which songs carry which label.

    - **A single track** goes **straight to ReccoBeats** (its id is in the URL) for the
      audio features — **no Spotify call, no login** needed.
    - **A playlist** uses **Spotify** (one-time OAuth login) to list its track ids,
      then **ReccoBeats** for each track's audio features.

    Either way we scale the same 10 features with the fitted scaler and predict each
    song's mood with the trained **Random Forest** — no re-clustering needed.

    Paste a **full Spotify track or playlist URL**
    (e.g. `https://open.spotify.com/track/1MJg43HY0AfUyUHlKWxk4H`) — a bare id won't work.
    Credentials **pre-fill from your gitignored `.env`** (`SPOTIFY_CLIENT_ID` /
    `SPOTIFY_CLIENT_SECRET`, via python-dotenv) and are only needed for **playlists**.
    **ReccoBeats needs no key.**
    """)
    return


@app.cell
def _(credentials, mo):
    creds = credentials.load_spotify_credentials()
    spotify_reference = mo.ui.text(
        label="Spotify track or playlist URL",
        placeholder="https://open.spotify.com/track/1MJg43HY0AfUyUHlKWxk4H",
        full_width=True,
    )
    fetch_button = mo.ui.run_button(label="Classify the songs")
    mo.vstack([spotify_reference, fetch_button])
    return creds, fetch_button, spotify_reference


@app.cell
def _(
    constants,
    creds,
    features,
    fetch_button,
    mo,
    random_forest,
    render_mood_tagging,
    scaler,
    spotify,
    spotify_reference,
):
    mo.stop(
        not fetch_button.value,
        mo.md(
            "Paste a Spotify **track or playlist URL**, then press **Classify**. "
            "*(Tracks need no login; playlists use a one-time Spotify login.)*"
        ),
    )
    _reference = spotify.parse_spotify_reference(spotify_reference.value)
    mo.stop(
        _reference.kind == constants.UNKNOWN_REFERENCE_KIND,
        mo.md(
            "Enter a **full Spotify track or playlist URL** "
            "(e.g. `https://open.spotify.com/track/...`) — a bare id won't work."
        ),
    )

    _audio_features = features.fetch_audio_features(
        _reference,
        client_id=creds.client_id,
        client_secret=creds.client_secret,
    )

    _output = render_mood_tagging(_audio_features, random_forest, scaler)
    _output
    return


@app.cell
def _():
    # Example tracks and how the trained Random Forest tags them (k=12, key dropped):
    # 6dGnYIeXmHdcikdzNNDMm2 - Driving Rock-Pop
    # 5vjLSffimiIP26QG5WcN2K - Warm Mellow Acoustic
    # 55Am8neGJkdj2ADaM3aw5H - Melancholy Acoustic
    # 4TMczfHTXHSDPHOsxqS1sa - Bittersweet Dance-Pop
    # 0nrRP2bk19rLc0orkWPQk2 - Driving Rock-Pop
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
