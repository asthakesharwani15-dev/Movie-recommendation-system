"""
Movie Recommendation System — Streamlit App
=============================================
Self-contained: builds the content-based model directly from the two
raw CSVs (tmdb_5000_movies.csv, tmdb_5000_credits.csv) the first time
it runs, and caches the result with @st.cache_resource so it only
happens once per deployment (not on every rerun/click).

This avoids depending on pre-built .pkl files being correctly committed
to git (a common source of FileNotFoundError on Streamlit Cloud) — you
only need the two CSVs in your repo.

Run:
    streamlit run app.py
"""

import ast

import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.porter import PorterStemmer

# ----------------------------------------------------------------------
# Optional: put your own free TMDB API key here (or in Streamlit Cloud's
# "Secrets" settings as TMDB_API_KEY) to show real posters.
# Get one at https://www.themoviedb.org/settings/api (it's free).
# Leave blank to just show a placeholder image instead.
# ----------------------------------------------------------------------
TMDB_API_KEY = st.secrets.get("TMDB_API_KEY", "") if hasattr(st, "secrets") else ""


# ----------------------------------------------------------------------
# Parsing helpers (same logic as build_model.py)
# ----------------------------------------------------------------------
def parse_names(obj_str):
    try:
        return [item["name"] for item in ast.literal_eval(obj_str)]
    except (ValueError, SyntaxError):
        return []


def parse_top_cast(obj_str, top_n=3):
    try:
        people = ast.literal_eval(obj_str)
        return [p["name"] for p in people[:top_n]]
    except (ValueError, SyntaxError):
        return []


def parse_director(obj_str):
    try:
        people = ast.literal_eval(obj_str)
        for p in people:
            if p.get("job") == "Director":
                return [p["name"]]
        return []
    except (ValueError, SyntaxError):
        return []


def collapse_spaces(names):
    return [n.replace(" ", "") for n in names]


@st.cache_resource(show_spinner="Building recommendation model (first run only)...")
def build_model():
    movies = pd.read_csv("tmdb_5000_movies.csv")
    credits = pd.read_csv("tmdb_5000_credits.csv")

    movies = movies.merge(credits, on="title")
    movies = movies[
        ["movie_id" if "movie_id" in movies.columns else "id",
         "title", "overview", "genres", "keywords", "cast", "crew"]
    ].rename(columns={"movie_id": "id"})

    movies.dropna(subset=["overview"], inplace=True)
    movies.drop_duplicates(subset=["title"], inplace=True)
    movies.reset_index(drop=True, inplace=True)

    movies["genres_list"] = movies["genres"].apply(parse_names).apply(collapse_spaces)
    movies["keywords_list"] = movies["keywords"].apply(parse_names).apply(collapse_spaces)
    movies["cast_list"] = movies["cast"].apply(parse_top_cast).apply(collapse_spaces)
    movies["director_list"] = movies["crew"].apply(parse_director).apply(collapse_spaces)
    movies["overview_list"] = movies["overview"].apply(lambda x: x.split())

    movies["tags"] = (
        movies["overview_list"]
        + movies["genres_list"] * 3
        + movies["keywords_list"] * 2
        + movies["cast_list"] * 2
        + movies["director_list"] * 3
    )
    movies["tags"] = movies["tags"].apply(lambda words: " ".join(words).lower())

    final_df = movies[["id", "title", "tags"]].copy()

    ps = PorterStemmer()
    final_df["tags"] = final_df["tags"].apply(
        lambda text: " ".join(ps.stem(w) for w in text.split())
    )

    cv = CountVectorizer(max_features=5000, stop_words="english")
    vectors = cv.fit_transform(final_df["tags"]).toarray()
    similarity = cosine_similarity(vectors).astype("float32")

    return final_df, similarity


def fetch_poster(movie_id):
    """Fetch a poster image URL from TMDB. Falls back to a placeholder
    if no API key is set or the request fails."""
    placeholder = "https://placehold.co/300x450?text=No+Poster"
    if not TMDB_API_KEY:
        return placeholder
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}&language=en-US"
        data = requests.get(url, timeout=5).json()
        poster_path = data.get("poster_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"
        return placeholder
    except Exception:
        return placeholder


def recommend(movie_title, movies, similarity, n=5):
    idx = movies[movies["title"] == movie_title].index[0]
    distances = list(enumerate(similarity[idx]))
    distances = sorted(distances, key=lambda x: x[1], reverse=True)[1: n + 1]

    names, posters = [], []
    for i, _ in distances:
        names.append(movies.iloc[i]["title"])
        posters.append(fetch_poster(movies.iloc[i]["id"]))
    return names, posters


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommendation System")
st.caption("Content-based recommendations powered by the TMDB 5000 dataset")

movies, similarity = build_model()

selected_movie = st.selectbox(
    "Pick a movie you like:",
    movies["title"].values,
)

if st.button("Recommend", type="primary"):
    names, posters = recommend(selected_movie, movies, similarity)

    cols = st.columns(5)
    for col, name, poster in zip(cols, names, posters):
        with col:
            st.image(poster, use_container_width=True)
            st.markdown(f"**{name}**")

with st.expander("How does this work?"):
    st.write(
        """
        This recommender uses **content-based filtering**:

        1. For every movie, a "tags" text is built from its overview,
           genres, keywords, top-3 cast members, and director.
        2. Those tags are converted into vectors using a
           **Bag-of-Words** model (`CountVectorizer`, top 5000 words).
        3. **Cosine similarity** is computed between every pair of movie
           vectors — the closer two vectors point in the same direction,
           the more similar the movies are considered.
        4. When you pick a movie, the app looks up the 5 movies with the
           highest cosine similarity score to it.
        """
    )
