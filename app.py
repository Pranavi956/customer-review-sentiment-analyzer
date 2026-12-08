import pandas as pd
import streamlit as st

from src.data_cleaning import clean_dataset, clean_review
from src.google_play_scraper import fetch_google_play_reviews
from src.classification import train_sentiment_models_for_app, predict_review_sentiment
from src.analytics import fit_lda, fit_lsa

st.set_page_config(
    page_title="Customer Review Sentiment Analyzer",
    page_icon="💬",
    layout="centered",
)

# Keep the interface focused on the two tasks required for the project.
if "raw_df" not in st.session_state:
    st.session_state.raw_df = pd.DataFrame()
if "clean_df" not in st.session_state:
    st.session_state.clean_df = pd.DataFrame()

st.title("💬 Customer Review Sentiment Analyzer")
st.caption("Collect existing app reviews, train a sentiment model, and analyse a new customer review.")

page = st.sidebar.radio("Go to", ["Collect Reviews", "Sentiment Analyzer", "Topic Analysis"])
st.sidebar.caption("Sentiment labels are derived from star ratings: 1–2 Negative, 3 Neutral, 4–5 Positive.")

if page == "Collect Reviews":
    st.subheader("1. Collect previous customer reviews")
    st.write("Paste the Google Play Store app link or its package ID. The app will collect reviews and prepare the text automatically.")

    app_url = st.text_input(
        "Google Play Store URL or package ID",
        placeholder="https://play.google.com/store/apps/details?id=com.example.app",
    )
    app_name = st.text_input("App name", value="Pizza Hut")
    col1, col2, col3 = st.columns(3)
    with col1:
        country = st.selectbox("Country", ["in", "us", "gb", "ca", "au"], index=0)
    with col2:
        language = st.selectbox("Review language", ["en", "hi"], index=0)
    with col3:
        review_count = st.selectbox("Reviews to collect", [100, 200, 500, 1000], index=2)

    if st.button("Collect and clean reviews", type="primary", use_container_width=True):
        if not app_url.strip():
            st.warning("Please paste a Google Play Store URL or package ID first.")
        else:
            try:
                with st.spinner("Collecting public reviews from Google Play..."):
                    collected = fetch_google_play_reviews(
                        app_url.strip(), app_name.strip() or None,
                        language, country, review_count
                    )
                if collected.empty:
                    st.warning("No reviews were returned. Check the URL/package ID, country and language, then try again.")
                else:
                    cleaned, report = clean_dataset(
                        collected,
                        remove_duplicates=True,
                        drop_any_missing=False,
                    )
                    cleaned["cleaned_text"] = cleaned["review_text"].apply(
                        lambda value: clean_review(
                            value,
                            lowercase=True,
                            remove_urls=True,
                            remove_punctuation=True,
                        )
                    )
                    cleaned = cleaned[cleaned["cleaned_text"].str.strip().ne("")].reset_index(drop=True)
                    st.session_state.raw_df = collected
                    st.session_state.clean_df = cleaned
                    # A new dataset invalidates any model trained on an older dataset.
                    for key in ["live_sentiment_model", "live_sentiment_vectorizer", "live_model_metrics", "live_training_count", "live_class_counts"]:
                        st.session_state.pop(key, None)
                    st.success(f"Collected {len(collected):,} reviews and prepared {len(cleaned):,} for model training.")
                    st.dataframe(cleaned[["review_text", "cleaned_text", "rating"]].head(15), use_container_width=True)
                    st.download_button(
                        "Download cleaned reviews (CSV)",
                        cleaned.to_csv(index=False).encode("utf-8"),
                        file_name="cleaned_google_play_reviews.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
            except Exception as exc:
                st.error(f"Review collection failed: {exc}")

    if not st.session_state.clean_df.empty:
        st.info(f"Reviews currently ready for training: {len(st.session_state.clean_df):,}. Go to **Sentiment Analyzer** to train the model.")

elif page == "Sentiment Analyzer":
    st.subheader("2. Analyse a new customer review")
    st.write("Train a model using the collected reviews, then enter a new review to predict its sentiment.")

    df = st.session_state.clean_df
    if df.empty:
        st.warning("No review dataset is loaded yet. Go to **Collect Reviews** and paste a Google Play Store URL first.")
    elif "rating" not in df.columns:
        st.error("The collected dataset does not contain star ratings, which are needed to create sentiment labels.")
    else:
        st.caption(f"Training data available: {len(df):,} cleaned reviews")
        st.caption("Training labels: 1–2 stars = Negative · 3 stars = Neutral · 4–5 stars = Positive")

        if st.button("Train sentiment model", type="primary", use_container_width=True):
            try:
                with st.spinner("Training and evaluating the sentiment model..."):
                    model, vectorizer, metrics, used_count, class_counts = train_sentiment_models_for_app(df)
                st.session_state.live_sentiment_model = model
                st.session_state.live_sentiment_vectorizer = vectorizer
                st.session_state.live_model_metrics = metrics
                st.session_state.live_training_count = used_count
                st.session_state.live_class_counts = class_counts
                st.success(f"Model trained successfully using {used_count:,} reviews.")
            except Exception as exc:
                st.error(f"Could not train the model: {exc}")

        if "live_sentiment_model" in st.session_state:
            st.success("Your sentiment model is ready. Enter a new review below.")
            with st.expander("View model evaluation (optional)"):
                if st.session_state.get("live_model_metrics"):
                    st.dataframe(pd.DataFrame(st.session_state.live_model_metrics), use_container_width=True)
                st.caption("Logistic Regression is trained on all labelled reviews for the final prediction model. Evaluation scores are measured on a held-out test split.")

        st.divider()
        review = st.text_area(
            "Enter a new customer review",
            height=140,
            placeholder="Example: The pizza was delicious, but the delivery was very late.",
        )
        if st.button("Analyse sentiment", use_container_width=True):
            if not review.strip():
                st.warning("Please enter a review first.")
            elif "live_sentiment_model" not in st.session_state:
                st.warning("Please train the sentiment model first.")
            else:
                prediction, probabilities = predict_review_sentiment(
                    st.session_state.live_sentiment_model,
                    st.session_state.live_sentiment_vectorizer,
                    review,
                )
                st.markdown("### Prediction")
                if prediction == "Positive":
                    st.success("Sentiment: Positive")
                elif prediction == "Negative":
                    st.error("Sentiment: Negative")
                else:
                    st.warning("Sentiment: Neutral")

                if probabilities:
                    st.markdown("**Prediction confidence**")
                    prob_df = pd.DataFrame({
                        "Sentiment": list(probabilities.keys()),
                        "Probability": [float(value) for value in probabilities.values()],
                    }).sort_values("Probability", ascending=False)
                    st.bar_chart(prob_df.set_index("Sentiment"))
                    st.dataframe(
                        prob_df.assign(Probability=prob_df["Probability"].map(lambda value: f"{value:.1%}")),
                        hide_index=True,
                        use_container_width=True,
                    )
                st.caption("Predictions are generated by a model trained on the collected reviews. Results may be less reliable for sarcasm, mixed opinions, or very small datasets.")


else:
    st.subheader("3. Discover topics in customer reviews")
    st.write("Use LSA and LDA to find common themes discussed by customers. Topic modelling discovers what people talk about; it does not replace the sentiment classifier.")

    topic_df = st.session_state.clean_df
    if topic_df.empty:
        st.warning("No review dataset is loaded yet. Go to **Collect Reviews** and collect Google Play Store reviews first.")
    elif "cleaned_text" not in topic_df.columns:
        st.error("Cleaned review text is not available. Please collect and clean the reviews again.")
    else:
        topic_texts = topic_df["cleaned_text"].dropna().astype(str)
        topic_texts = topic_texts[topic_texts.str.strip().ne("")].tolist()
        st.caption(f"Reviews available for topic modelling: {len(topic_texts):,}")
        topic_count = st.slider("Number of topics to discover", min_value=2, max_value=8, value=4)
        col_lsa, col_lda = st.columns(2)

        with col_lsa:
            if st.button("Run LSA", use_container_width=True):
                try:
                    with st.spinner("Discovering topics with LSA..."):
                        lsa_topics = fit_lsa(topic_texts, n_topics=topic_count)
                    st.session_state.lsa_topics = lsa_topics
                    st.session_state.lsa_topic_count = topic_count
                except Exception as exc:
                    st.error(f"LSA could not run: {exc}")

        with col_lda:
            if st.button("Run LDA", use_container_width=True):
                try:
                    with st.spinner("Discovering topics with LDA..."):
                        lda_topics = fit_lda(topic_texts, n_topics=topic_count)
                    st.session_state.lda_topics = lda_topics
                    st.session_state.lda_topic_count = topic_count
                except Exception as exc:
                    st.error(f"LDA could not run: {exc}")

        if "lsa_topics" in st.session_state:
            st.markdown("### LSA — Latent Semantic Analysis")
            st.caption(f"Discovered {len(st.session_state.lsa_topics)} topics using TF-IDF and Truncated SVD.")
            for index, terms in enumerate(st.session_state.lsa_topics, start=1):
                st.write(f"**Topic {index}:** " + ", ".join(terms))

        if "lda_topics" in st.session_state:
            st.markdown("### LDA — Latent Dirichlet Allocation")
            st.caption(f"Discovered {len(st.session_state.lda_topics)} topics using word counts and a probabilistic topic model.")
            for index, terms in enumerate(st.session_state.lda_topics, start=1):
                st.write(f"**Topic {index}:** " + ", ".join(terms))

        st.info("Tip: Topic words are clues to the theme of a group of reviews. Read some original reviews to decide what each topic represents.")

st.divider()
st.caption("Data note: Google Play reviews are collected using the community-maintained google-play-scraper package, not an official Google API. Availability and rate limits may change.")
