from app.recommender import AssessmentRecommender


def main():
    # 1. Create recommender (loads model + embeddings)
    rec = AssessmentRecommender()

    # 2. Example query from train set
    query = (
        "I am hiring for Java developers who can also collaborate "
        "effectively with my business teams. Looking for an assessments "
        "that can be completed in 40 minutes."
    )

    # 3. Get recommendations
    results = rec.recommend(query, top_k=10)

    # 4. Print them nicely
    print("\nTop recommendations:")
    for r in results:
        print(f"{r['score']:.3f}  |  {r['name']}  |  {r['url']}")


if __name__ == "__main__":
    main()
