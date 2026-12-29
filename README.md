# 🎵 Vibe Finder — A Song Recommender

Vibe Finder recommends songs that share the same musical "vibe" as a track you
already like. Instead of relying on genre labels, it groups songs by their
**audio features** (danceability, energy, valence, tempo, and more) and suggests
the closest matches within the same cluster.

🔗 **Live app:** https://vibe-finder.streamlit.app/

📊 **Presentation:** [https://docs.google.com/presentation/d/13uJ_OAC1QGCYiFa7tUev3k1J1-n13SwI/edit](https://docs.google.com/presentation/d/13uJ_OAC1QGCYiFa7tUev3klJ1-n13SwI/edit?slide=id.p1#slide=id.p1)

---


## What it does

- Type a song you like → get 5 recommendations with a similar sound
- Browse songs by **genre** and **artist**
- See *why* two songs match, with a feature comparison chart
- Build and manage your own playlists, with a Spotify play button for each track

---

## How it works

1. **Scraping** — the current Billboard Hot 100 is scraped from the web.
2. **Data collection** — for each song, audio features are gathered through the
   Deezer and ReccoBeats public APIs, producing a dataset of
   1,265 songs. 100 audio-drama tracks that Deezer returned for "funk" were removed.
3. **Clustering** — features are scaled, then **K-Means** groups the songs into
   **7 clusters**. The internal metrics (elbow, silhouette, Calinski-Harabasz,
   Davies-Bouldin) don't point to a single "best" number of clusters, so k = 7
   was chosen as a practical balance, for more specific vibes.
4. **Recommending** — for a chosen song, the app picks from the 15 nearest
   tracks *inside its own cluster*, using distances in the feature space.

### Does it actually work?

Yes. Measured as the share of recommendations that share the genre of the
original song (see `notebooks/gnod_evaluation.ipynb`):

| Method | Same-genre hit rate |
|---|---|
| Random pick (whole library) | ~8% |
| 5 closest songs in the same cluster | ~35% |
| The app: 5 picks from the 15 closest | ~31% |

The 5 closest songs are about **4.5× better than random**, and the app's own picks
about **4×**. This suggests that songs which sound close often share a genre, even
though the model never sees the genre.

---

## Tech stack

- **Python**, **pandas**, **scikit-learn** (StandardScaler, K-Means, metrics)
- **requests**, **BeautifulSoup** (web scraping)
- **Deezer** & **ReccoBeats** APIs (audio features)
- **Streamlit** (web app)

The Streamlit app was built with AI-assisted coding (Cursor). I reviewed and tested the code.

---

## Project structure

```
.
├── app.py                        # the Streamlit app
├── requirements.txt
├── data/                         # datasets
│   └── gnod_songs_clustered.csv
└── notebooks/
    ├── gnod_scraping_billboard.ipynb
    ├── gnod_data_collection.ipynb
    ├── gnod_clustering.ipynb
    └── gnod_evaluation.ipynb
```

---

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Author

**Pariya**
