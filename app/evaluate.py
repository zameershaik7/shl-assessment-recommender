from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from .recommender import AssessmentRecommender

# ---------- Paths ----------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATASET_PATH = DATA_DIR / "Gen_AI-Dataset.xlsx"


# ---------- Utility: normalize URLs ----------

def normalize_url(u: str) -> str:
    """
    Make URLs comparable by:
    - converting to lowercase
    - removing http/https
    - removing trailing slash
    """
    if not isinstance(u, str):
        return ""
    u = u.strip().lower()
    u = u.replace("https://", "").replace("http://", "")
    if u.endswith("/"):
        u = u[:-1]
    return u


# ---------- Load train ground truth ----------

def load_train_ground_truth() -> Dict[str, List[str]]:
    """
    Returns:
      dict: { query_text: [list of ground-truth URL strings] }
    Uses sheet 'Train-Set' and columns 'Query' and 'Assessment_url'.
    """
    df = pd.read_excel(DATASET_PATH, sheet_name="Train-Set")

    # Debug: print columns once to be sure
    print("Train-Set columns:", df.columns.tolist())

    df["Query"] = df["Query"].astype(str)

    URL_COL = "Assessment_url"  # exact column name from Excel
    df[URL_COL] = df[URL_COL].astype(str)

    gt: Dict[str, List[str]] = {}
    for q, group in df.groupby("Query"):
        urls = [normalize_url(u) for u in group[URL_COL].tolist()]
        gt[q] = list(set(urls))  # unique URLs per query

    return gt


# ---------- Evaluate Recall@K ----------

def evaluate_recall_at_k(
    recommender: AssessmentRecommender,
    k: int = 10
) -> Tuple[float, Dict[str, float]]:
    """
    Compute Recall@K for each query in the train set and the mean recall.

    Returns:
      (mean_recall, per_query_recall_dict)
    """
    ground_truth = load_train_ground_truth()
    per_query_recall: Dict[str, float] = {}

    for query, gt_urls in ground_truth.items():
        preds = recommender.recommend(query, top_k=k)
        pred_urls = [normalize_url(p["url"]) for p in preds]

        hits = sum(1 for u in gt_urls if u in pred_urls)
        recall = hits / len(gt_urls) if gt_urls else 0.0
        per_query_recall[query] = recall

    mean_recall = sum(per_query_recall.values()) / len(per_query_recall)
    return mean_recall, per_query_recall


# ---------- Generate predictions.csv for Test-Set ----------

def generate_predictions_csv(
    recommender: AssessmentRecommender,
    out_path: Path,
    k: int = 10,
) -> None:
    """
    Run recommender on Test-Set queries and save:
      predictions.csv with columns:
        Query,Assessmenturl

    Each (query, url) pair is one row, as required by SHL.
    """
    df_test = pd.read_excel(DATASET_PATH, sheet_name="Test-Set")
    print("Test-Set columns:", df_test.columns.tolist())

    df_test["Query"] = df_test["Query"].astype(str)

    rows = []
    for query in df_test["Query"].tolist():
        preds = recommender.recommend(query, top_k=k)
        for p in preds:
            rows.append(
                {
                    "Query": query,
                    "Assessmenturl": p["url"],  # note: column name for CSV
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    print(f"[INFO] Saved predictions to {out_path}")


# ---------- Main ----------

if __name__ == "__main__":
    rec = AssessmentRecommender()

    # 1) Evaluate on Train-Set
    mean_recall, per_query = evaluate_recall_at_k(rec, k=10)
    print("\nMean Recall@10:", mean_recall)
    print()
    for q, r in per_query.items():
        print(f"Recall@10 = {r:.3f}  |  Query: {q[:80]}...")

    # 2) Generate predictions.csv for Test-Set
    PRED_DIR = ROOT_DIR / "predictions"
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH = PRED_DIR / "predictions.csv"
    generate_predictions_csv(rec, OUT_PATH, k=10)
