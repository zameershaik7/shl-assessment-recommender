from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Path to data/shl_catalog.csv
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CATALOG_PATH = DATA_DIR / "shl_catalog.csv"


class AssessmentRecommender:
    def __init__(self, model_name: str = "intfloat/e5-small-v2"):
        """
        1. Load catalog from CSV.
        2. Build a text field to embed.
        3. Load embedding model.
        4. Pre-compute embeddings for all catalog items.
        """
        print("[INFO] Loading catalog from:", CATALOG_PATH)
        self.catalog = pd.read_csv(CATALOG_PATH)

        # Make sure we have name column
        if "name" not in self.catalog.columns:
            raise ValueError("Catalog must have a 'name' column")

        # Prepare text column to embed (for now only name)
        self.catalog["text"] = self.catalog["name"].fillna("")

        print("[INFO] Loading embedding model:", model_name)
        self.model = SentenceTransformer(model_name)

        print("[INFO] Encoding catalog items ...")
        self.embeddings = self._build_embeddings()
        print("[INFO] Embeddings shape:", self.embeddings.shape)

    def _build_embeddings(self) -> np.ndarray:
        """
        Encode all catalog texts into vectors.
        """
        sentences = self.catalog["text"].tolist()
        emb = self.model.encode(
            sentences,
            batch_size=32,
            show_progress_bar=True
        )
        return np.asarray(emb)

    def recommend(
        self,
        query: str,
        top_k: int = 10,
        min_k: int = 5
    ) -> List[Dict]:
        """
        Given a natural language query (or JD),
        return top_k recommended assessments as a list of dicts:
        [
          { "name": ..., "url": ..., "score": ... },
          ...
        ]
        """
        if not query or not isinstance(query, str):
            raise ValueError("Query must be a non-empty string")

        # 1. Encode query into vector
        query_emb = self.model.encode([query])  # shape (1, d)

        # 2. Compute cosine similarity with all catalog embeddings
        sims = cosine_similarity(query_emb, self.embeddings)[0]  # shape (N,)

        # 3. Get indices of items sorted by similarity (descending)
        # np.argsort sorts ascending, so we negate sims
        sorted_indices = np.argsort(-sims)

        # 4. Take top_k (or fewer if catalog smaller)
        k = min(top_k, len(sorted_indices))
        top_indices = sorted_indices[:k]

        results: List[Dict] = []
        for idx in top_indices:
            row = self.catalog.iloc[idx]
            score = float(sims[idx])
            results.append(
                {
                    "name": row.get("name"),
                    "url": row.get("url"),
                    "score": score,
                }
            )

        # 5. Ensure at least min_k results if possible
        if len(results) < min_k:
            # If catalog has more items than we used, extend list
            extra_needed = min_k - len(results)
            extra_indices = sorted_indices[k : k + extra_needed]
            for idx in extra_indices:
                row = self.catalog.iloc[idx]
                score = float(sims[idx])
                results.append(
                    {
                        "name": row.get("name"),
                        "url": row.get("url"),
                        "score": score,
                    }
                )

        return results
