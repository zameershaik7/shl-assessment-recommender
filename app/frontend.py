import sys
from pathlib import Path

import streamlit as st
import pandas as pd

# Add project root to sys.path so `import app...` works
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from app.recommender import AssessmentRecommender



def main():
    st.set_page_config(page_title="SHL Assessment Recommender", layout="wide")
    st.title("SHL Assessment Recommendation Tool")

    st.write(
        "Enter a job description or hiring requirement and get recommended SHL assessments."
    )

    # Text input
    default_query = (
        "I am hiring for Java developers who can also collaborate effectively "
        "with my business teams. Looking for an assessments that can be "
        "completed in 40 minutes."
    )
    query = st.text_area("Job description / query", value=default_query, height=200)

    top_k = st.slider("Number of recommendations", min_value=5, max_value=10, value=10)

    # Load recommender once (cache)
    @st.cache_resource(show_spinner=True)
    def load_recommender():
        return AssessmentRecommender()

    rec = load_recommender()

    if st.button("Get recommendations"):
        if not query.strip():
            st.warning("Please enter a query.")
            return

        with st.spinner("Computing recommendations..."):
            results = rec.recommend(query, top_k=top_k)

        if not results:
            st.info("No recommendations found.")
            return

        # Convert to DataFrame for nice table
        df = pd.DataFrame(results)
        # Replace NaN with empty string for display
        df = df.fillna("")

        st.subheader("Recommendations")
        st.dataframe(df[["name", "url", "score"]])


if __name__ == "__main__":
    main()
