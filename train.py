"""
Train the hybrid movie recommender from TML1M CSVs.
Outputs artifacts into recommender/artifacts/
"""
import os, pickle
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DATA_DIR = os.path.join("..", "backend", "database", "data")
OUT_DIR  = "artifacts"
os.makedirs(OUT_DIR, exist_ok=True)

TOP_K = 50          # neighbors kept per movie for content-based
CF_FACTORS = 64     # SVD latent factors

# ---------------------------------------------------------------------------
# 1. Load CSVs
# ---------------------------------------------------------------------------
print("Loading CSVs...")
movies  = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))
ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))

print(f"  movies: {len(movies)}  ratings: {len(ratings)}")

# Keep only movies that have at least 1 rating (for CF + content consistency)
rated_ids = ratings["MovieID"].unique()
movies = movies[movies["MovieID"].isin(rated_ids)].reset_index(drop=True)
print(f"  movies with ratings: {len(movies)}")

# ---------------------------------------------------------------------------
# 2. Content-based features: genre + cast + director + plot (WEIGHTED)
# ---------------------------------------------------------------------------
print("Building content features...")

def clean(s):
    return "" if pd.isna(s) else str(s)

# Genre tokens — pipe-separated
movies["genre_tokens"] = movies["Genre"].apply(
    lambda x: " ".join(
        "GENRE_" + g.strip().replace(" ", "_").replace("'", "")
        for g in clean(x).split("|") if g.strip()
    )
)

# Top-5 cast tokens — comma-separated
movies["cast_tokens"] = movies["Cast"].apply(
    lambda x: " ".join(
        "ACTOR_" + c.strip().replace(" ", "_").replace("'", "")
        for c in clean(x).split(",")[:5] if c.strip()
    )
)

# Director tokens
movies["director_tokens"] = movies["Director"].apply(
    lambda x: " ".join(
        "DIR_" + d.strip().replace(" ", "_").replace("'", "")
        for d in clean(x).split(",") if d.strip()
    )
)

movies["plot_text"] = movies["Plot"].apply(clean)

# --- Weighted TF-IDF: genre > people > plot ---
tfidf_genre = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
X_genre = tfidf_genre.fit_transform(movies["genre_tokens"])

tfidf_people = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
X_people = tfidf_people.fit_transform(
    movies["cast_tokens"] + " " + movies["director_tokens"]
)

tfidf_plot = TfidfVectorizer(stop_words="english", max_features=10000, min_df=2)
X_plot = tfidf_plot.fit_transform(movies["plot_text"])

# Combine with explicit weights
X_content = hstack([X_genre * 3.0, X_people * 1.5, X_plot * 1.0])
X_content = normalize(X_content)
print(f"  content matrix: {X_content.shape}")

# Cosine similarity — compute per-row top-K without materializing full dense matrix
content_neighbors = {}
movie_ids = movies["MovieID"].tolist()
n = len(movie_ids)

# Sparse matrix multiply (still sparse), then per-row top-K
sim_sparse = X_content @ X_content.T
for i in range(n):
    row = sim_sparse.getrow(i).toarray().flatten()
    row[i] = 0  # exclude self
    top_idx = np.argpartition(row, -TOP_K)[-TOP_K:]
    top_idx = top_idx[np.argsort(row[top_idx])[::-1]]
    content_neighbors[int(movie_ids[i])] = [
        int(movie_ids[j]) for j in top_idx if row[j] > 0
    ]

print(f"  content neighbors built for {len(content_neighbors)} movies")

# ---------------------------------------------------------------------------
# 3. Collaborative filtering: item-item from SVD
# ---------------------------------------------------------------------------
print("Building collaborative filtering model...")

user_ids = ratings["UserID"].unique()
movie_ids_cf = ratings["MovieID"].unique()
user_to_idx = {int(u): i for i, u in enumerate(user_ids)}
movie_to_idx = {int(m): i for i, m in enumerate(movie_ids_cf)}

rows = ratings["UserID"].map(user_to_idx).values
cols = ratings["MovieID"].map(movie_to_idx).values
vals = ratings["Rating"].astype(np.float32).values

R = csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(movie_ids_cf)))
print(f"  rating matrix: {R.shape}, {R.nnz} non-zero")

# Subtract user mean
user_means = np.asarray(R.sum(axis=1)).flatten() / np.maximum(1, np.diff(R.indptr))
R_norm = R.copy().astype(np.float32)
for i in range(R_norm.shape[0]):
    start, end = R_norm.indptr[i], R_norm.indptr[i+1]
    if end > start:
        R_norm.data[start:end] -= user_means[i]

# Truncated SVD
U, sigma, Vt = svds(R_norm, k=CF_FACTORS)
item_factors = Vt.T @ np.sqrt(np.diag(sigma))
item_factors = item_factors.astype(np.float32)

# Item-item similarity
item_norms = np.linalg.norm(item_factors, axis=1, keepdims=True)
item_norms[item_norms == 0] = 1
item_factors_norm = item_factors / item_norms
cf_sim = item_factors_norm @ item_factors_norm.T

cf_neighbors = {}
for i, mid in enumerate(movie_ids_cf):
    row = cf_sim[i].copy()
    row[i] = -1
    top_idx = np.argpartition(row, -TOP_K)[-TOP_K:]
    top_idx = top_idx[np.argsort(row[top_idx])[::-1]]
    cf_neighbors[int(mid)] = [int(movie_ids_cf[j]) for j in top_idx]

print(f"  CF neighbors built for {len(cf_neighbors)} movies")

# ---------------------------------------------------------------------------
# 4. Popularity (fallback)
# ---------------------------------------------------------------------------
print("Computing popularity...")
stats = ratings.groupby("MovieID").agg(
    n_ratings=("Rating", "count"),
    avg_rating=("Rating", "mean"),
).reset_index()
stats["score"] = stats["avg_rating"] * np.log1p(stats["n_ratings"])
popular_ids = stats.sort_values("score", ascending=False)["MovieID"].astype(int).tolist()

# ---------------------------------------------------------------------------
# 5. Save artifacts
# ---------------------------------------------------------------------------
print("Saving artifacts...")

with open(os.path.join(OUT_DIR, "movies.pkl"), "wb") as f:
    pickle.dump(movies[["MovieID", "Title", "Genre", "Year", "Runtime"]].to_dict("records"), f)

with open(os.path.join(OUT_DIR, "content_neighbors.pkl"), "wb") as f:
    pickle.dump(content_neighbors, f)

with open(os.path.join(OUT_DIR, "cf_neighbors.pkl"), "wb") as f:
    pickle.dump(cf_neighbors, f)

with open(os.path.join(OUT_DIR, "popular.pkl"), "wb") as f:
    pickle.dump(popular_ids[:500], f)

user_rated = ratings.groupby("UserID")["MovieID"].apply(list).to_dict()
with open(os.path.join(OUT_DIR, "user_rated.pkl"), "wb") as f:
    pickle.dump({int(k): [int(x) for x in v] for k, v in user_rated.items()}, f)

print("Done.")
print(f"  artifacts written to {os.path.abspath(OUT_DIR)}")