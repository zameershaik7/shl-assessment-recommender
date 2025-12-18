from typing import List

from fastapi import FastAPI
from pydantic import BaseModel

from .recommender import AssessmentRecommender


# ---------- Pydantic models (request/response) ----------

class RecommendRequest(BaseModel):
    query: str


class AssessmentItem(BaseModel):
    name: str | None
    url: str | None
    score: float


class RecommendResponse(BaseModel):
    query: str
    recommendations: List[AssessmentItem]


# ---------- FastAPI app ----------

app = FastAPI(
    title="SHL Assessment Recommendation API",
    version="1.0.0",
)

# Create a single global recommender instance
recommender = AssessmentRecommender()


# ---------- Endpoints ----------

@app.get("/health")
def health():
    """
    Simple health check endpoint.
    """
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    # Basic guard
    q = (req.query or "").strip()
    if not q:
        return RecommendResponse(query=req.query, recommendations=[])

    recs = recommender.recommend(q, top_k=10)

    items = []
    for r in recs:
        name = r.get("name")
        url = r.get("url")
        score = float(r.get("score", 0.0) or 0.0)  # handle None

        # Convert NaN URLs to None
        if isinstance(url, float):  # e.g., nan
            url = None

        items.append(
            AssessmentItem(
                name=str(name) if name is not None else None,
                url=str(url) if url is not None else None,
                score=score,
            )
        )

    return RecommendResponse(query=req.query, recommendations=items)
