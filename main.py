from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import pickle, os

ART = os.path.join(os.path.dirname(__file__), "artifacts")

with open(os.path.join(ART, "content_neighbors.pkl"), "rb") as f:
    content_neighbors = pickle.load(f)
with open(os.path.join(ART, "cf_neighbors.pkl"), "rb") as f:
    cf_neighbors = pickle.load(f)
with open(os.path.join(ART, "popular.pkl"), "rb") as f:
    popular = pickle.load(f)
with open(os.path.join(ART, "user_rated.pkl"), "rb") as f:
    user_rated = pickle.load(f)

app = FastAPI(title="Movie Recommender")


class RecommendRequest(BaseModel):
    user_id: Optional[int] = None
    movie_id: Optional[int] = None
    top_k: int = 10


@app.get("/")
def root():
    return {"service": "Movie Recommender", "health": "/health", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "movies": len(content_neighbors)}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    movie_id = req.movie_id
    user_id = req.user_id
    top_k = req.top_k

    seen = set()
    if user_id and user_id in user_rated:
        seen = set(user_rated[user_id])

    recs = []

    # 1. Content-based (primary — now reliable)
    if movie_id and movie_id in content_neighbors:
        for mid in content_neighbors[movie_id]:
            if mid not in seen and mid != movie_id:
                recs.append(mid)
                if len(recs) >= top_k:
                    break

    # 2. CF only if content didn't fill top_k
    if len(recs) < top_k and movie_id and movie_id in cf_neighbors:
        for mid in cf_neighbors[movie_id]:
            if mid not in seen and mid != movie_id and mid not in recs:
                recs.append(mid)
                if len(recs) >= top_k:
                    break

    # 3. User-based fallback
    if user_id and user_id in user_rated and len(recs) < top_k:
        for mid in user_rated[user_id][:5]:
            if mid in content_neighbors:
                for n in content_neighbors[mid][:3]:
                    if n not in seen and n not in recs:
                        recs.append(n)
                        if len(recs) >= top_k:
                            break

    # 4. Popular fallback
    if len(recs) < top_k:
        for mid in popular:
            if mid not in seen and mid not in recs:
                recs.append(mid)
                if len(recs) >= top_k:
                    break

    return {"recommendations": recs[:top_k]}