# Movie Recommendation System (Content-Based)

An end-to-end machine learning project that recommends movies similar to
one you already like, built on the **TMDB 5000 Movies + Credits** dataset.

## How it works

This is a **content-based filtering** system (not collaborative filtering —
it doesn't need any user ratings, just metadata about each movie):

1. **Merge** `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` on title.
2. **Parse** the stringified-JSON columns (`genres`, `keywords`, `cast`, `crew`)
   into plain Python lists.
3. **Engineer** a single `tags` field per movie combining:
   - Overview text
   - Genres (weighted x3)
   - Keywords (weighted x2)
   - Top 3 billed cast members (weighted x2)
   - Director (weighted x3)
4. **Clean & stem** the text with NLTK's Porter Stemmer.
5. **Vectorize** with `CountVectorizer` (bag-of-words, top 5000 features,
   English stopwords removed).
6. **Compute cosine similarity** between every pair of the ~4,800 movies.
7. **Recommend**: for any movie, return the 5 movies with the highest
   cosine similarity score.

## Project structure

```
movie_recsys/
├── tmdb_5000_movies.csv    # raw dataset (movie metadata)
├── tmdb_5000_credits.csv   # raw dataset (cast & crew)
├── build_model.py          # data prep + model building -> saves .pkl files
├── app.py                  # Streamlit web app (uses the .pkl files)
├── movies.pkl              # generated: cleaned movie data + tags
├── similarity.pkl          # generated: 4797 x 4797 cosine similarity matrix
├── requirements.txt
└── README.md
```

## Setup & usage

```bash
pip install -r requirements.txt

# 1. Build the model (parses data, creates movies.pkl & similarity.pkl)
python build_model.py

# 2. Launch the interactive web app
streamlit run app.py
```

`build_model.py` also prints sample recommendations to the console when run
directly, e.g.:

```
Because you liked 'Iron Man':
  Iron Man 2  (similarity: 0.65)
  Iron Man 3  (similarity: 0.615)
  The Avengers  (similarity: 0.532)
  Avengers: Age of Ultron  (similarity: 0.522)
  Captain America: Civil War  (similarity: 0.5)
```

## Using it in your own code

```python
from build_model import recommend

recommend("Avatar", n=5)
# [('Jupiter Ascending', 0.413), ('Small Soldiers', 0.395), ...]
```

## Showing real movie posters (optional)

By default the Streamlit app shows placeholder poster images. To show
real posters, get a free API key from [TMDB](https://www.themoviedb.org/settings/api)
and paste it into the `TMDB_API_KEY` variable at the top of `app.py`.

## Possible improvements

- Swap `CountVectorizer` for `TfidfVectorizer` to down-weight very common words.
- Add a **collaborative filtering** component (e.g. SVD via the `surprise`
  library) if user rating data becomes available, and blend it with this
  content-based score for a hybrid recommender.
- Use word embeddings (e.g. Sentence-Transformers) instead of bag-of-words
  for semantic similarity on the overview text.
- Deploy the Streamlit app to Streamlit Community Cloud or Hugging Face Spaces.
