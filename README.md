# TingBeatz
Author: Jin Ting Zhao

## Goal
The goal of the project was to give a mood label to the Spotify dataset. Given the audio features, the plan was to use K-means clustering to get an idea of what clusters would make sense. Then once we had the labels, we can make it possible to make this a supervised learning project. 


## Data
The data for our unsupervised project is from 3 Kaggle datasets:
1. https://www.kaggle.com/datasets/rodolfofigueroa/spotify-12m-songs/data
2. https://www.kaggle.com/datasets/yamaerenay/spotify-dataset-19212020-600k-tracks
3. https://www.kaggle.com/datasets/amitanshjoshi/spotify-1million-tracks

## Get Started
1. Download the 3 Kaggle datasets into the `/data` folder
2. `uv venv`
3. `source .venv/bin/activate`
4. `uv pip install -r requirements.txt`
5. `marimo edit app.py`

## Challenges and Limitations
Once I saw the best k was 6 and the Silhouette score wasn't very high, I realized that it will be difficult to create a lot of interesting moods that resulted in clean clusters. But since k=6 is just a recommendation, I choose to do 12 to create more of a wide variety since there are many more moods. 

For future, I would like to validate the labels created against a small human-labeled set to measure real agreement. Another future improvement is soft clustering, like a Gaussian mixture, so a song can hold multiple moods with probabilities. 