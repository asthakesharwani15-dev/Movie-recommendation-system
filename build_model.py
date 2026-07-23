"""
Movie Recommendation System — Model Building Script
=====================================================
Content-Based Filtering using the TMDB 5000 Movies + Credits dataset.

Pipeline:
 1. Load & merge the two raw CSVs on movie title
 2. Parse the stringified-JSON columns (genres, keywords, cast, crew)
 3. Engineer a single "tags" text field per movie (overview + genres +
    keywords + top-3 cast + director), each repeated/weighted as needed
 4. Clean text (lowercase, remove spaces inside multi-word entities,
    stem words with Porter Stemmer)
 5. Vectorize tags with CountVectorizer (bag-of-words, top 5000 features,
    English stopwords removed)
 6. Compute cosine similarity between every pair of movies
 7. Persist the processed dataframe + similarity matrix to disk (pickle)
    so the Streamlit app (app.py) can load them instantly without
    rebuilding the model every time.

Run:
    python build_model.py
"""

import ast
import pickle

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.porter import PorterStemmer

# ----------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------
MOVIES_CSV = "tmdb_5000_movies.csv"
CREDITS_CSV = "tmdb_5000_credits.csv"

movies = pd.read_csv(MOVIES_CSV)
credits = pd.read_csv(CREDITS_CSV)

print(f"Loaded movies: {movies.shape}, credits: {credits.shape}")

# Merge the two datasets on the movie title
movies = movies.merge(credits, on="title")

# Keep only the columns we actually need for content-based filtering
movies = movies[
    ["movie_id" if "movie_id" in movies.columns else "id",
     "title", "overview", "genres", "keywords", "cast", "crew"]
].rename(columns={"movie_id": "id"})

# Drop rows with missing overview / genres (a handful of rows in this dataset)
movies.dropna(subset=["overview"], inplace=True)
movies.drop_duplicates(subset=["title"], inplace=True)
movies.reset_index(drop=True, inplace=True)

print(f"After merge & cleanup: {movies.shape}")


# ----------------------------------------------------------------------
# 2. Helpers to parse the stringified-JSON list columns
# ----------------------------------------------------------------------
def parse_names(obj_str):
    """genres / keywords columns look like:
    '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]'
    -> ["Action", "Adventure"]
    """
    try:
        return [item["name"] for item in ast.literal_eval(obj_str)]
    except (ValueError, SyntaxError):
        return []


def parse_top_cast(obj_str, top_n=3):
    """cast column -> names of the top-N billed actors."""
    try:
        people = ast.literal_eval(obj_str)
        return [p["name"] for p in people[:top_n]]
    except (ValueError, SyntaxError):
        return []


def parse_director(obj_str):
    """crew column -> the Director's name (list of 0 or 1 name)."""
    try:
        people = ast.literal_eval(obj_str)
        for p in people:
            if p.get("job") == "Director":
                return [p["name"]]
        return []
    except (ValueError, SyntaxError):
        return []


def collapse_spaces(names):
    """'Science Fiction' -> 'ScienceFiction' so the vectorizer treats
    multi-word entities (genres, keywords, actor/director names) as a
    single token instead of splitting them and diluting the signal."""
    return [n.replace(" ", "") for n in names]


# ----------------------------------------------------------------------
# 3. Feature engineering: build one "tags" string per movie
# ----------------------------------------------------------------------
movies["genres_list"] = movies["genres"].apply(parse_names).apply(collapse_spaces)
movies["keywords_list"] = movies["keywords"].apply(parse_names).apply(collapse_spaces)
movies["cast_list"] = movies["cast"].apply(parse_top_cast).apply(collapse_spaces)
movies["director_list"] = movies["crew"].apply(parse_director).apply(collapse_spaces)
movies["overview_list"] = movies["overview"].apply(lambda x: x.split())

# Weighting: genres and director repeated so they influence similarity
# more strongly than a single word in the overview would.
movies["tags"] = (
    movies["overview_list"]
    + movies["genres_list"] * 3
    + movies["keywords_list"] * 2
    + movies["cast_list"] * 2
    + movies["director_list"] * 3
)
movies["tags"] = movies["tags"].apply(lambda words: " ".join(words).lower())

# Final dataframe used downstream (and by the Streamlit app)
final_df = movies[["id", "title", "tags", "genres_list"]].copy()


# ----------------------------------------------------------------------
# 4. Text cleaning: stemming
# ----------------------------------------------------------------------
ps = PorterStemmer()


def stem_text(text):
    return " ".join(ps.stem(word) for word in text.split())


final_df["tags"] = final_df["tags"].apply(stem_text)


# ----------------------------------------------------------------------
# 5. Vectorize + cosine similarity
# ----------------------------------------------------------------------
cv = CountVectorizer(max_features=5000, stop_words="english")
vectors = cv.fit_transform(final_df["tags"]).toarray()

similarity = cosine_similarity(vectors)
print(f"Vector shape: {vectors.shape}")
print(f"Similarity matrix shape: {similarity.shape}")


# ----------------------------------------------------------------------
# 6. Recommendation function (also used by app.py)
# ----------------------------------------------------------------------
def recommend(movie_title, n=5):
    """Return the top-n movies most similar to `movie_title`."""
    matches = final_df[final_df["title"].str.lower() == movie_title.lower()]
    if matches.empty:
        # fall back to a loose "contains" search
        matches = final_df[final_df["title"].str.lower().str.contains(movie_title.lower())]
        if matches.empty:
            print(f"'{movie_title}' not found in the dataset.")
            return []

    idx = matches.index[0]
    distances = list(enumerate(similarity[idx]))
    distances = sorted(distances, key=lambda x: x[1], reverse=True)[1: n + 1]

    return [(final_df.iloc[i]["title"], round(score, 3)) for i, score in distances]


# ----------------------------------------------------------------------
# 7. Persist artifacts for the Streamlit app
# ----------------------------------------------------------------------
pickle.dump(final_df, open("movies.pkl", "wb"))
pickle.dump(similarity, open("similarity.pkl", "wb"))
print("Saved movies.pkl and similarity.pkl")


# ----------------------------------------------------------------------
# 8. Quick demo when run directly
# ----------------------------------------------------------------------
if __name__ == "__main__":
    for demo_title in ["Avatar", "The Dark Knight Rises", "Iron Man"]:
        print(f"\nBecause you liked '{demo_title}':")
        for title, score in recommend(demo_title):
            print(f"  {title}  (similarity: {score})")
