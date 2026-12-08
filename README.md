# Customer Review Sentiment Analyzer

A focused Streamlit application with two main sections:

1. **Collect Reviews** — paste a Google Play Store app URL or package ID, collect public reviews, automatically remove empty/duplicate rows and clean review text, then optionally download the prepared CSV.
2. **Sentiment Analyzer** — train a TF-IDF + Logistic Regression sentiment model from the collected star ratings and predict Positive, Neutral or Negative for a newly entered review.

## Run on Windows

Use Python 3.10–3.12 if available.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.
 or 
Open 'https://customer-review-sentiment-analyzer-cqkpewa4attaswzrkczvpa.streamlit.app/' in your browser

## Sentiment labels

- 1–2 stars: Negative
- 3 stars: Neutral
- 4–5 stars: Positive

These are rating-derived (weak) labels, not manually annotated sentiment labels.

## Data source note

Review collection uses the community-maintained `google-play-scraper` package. It is not an official Google API; availability and rate limits may change. Use the app URL/package ID, country and language appropriate for the listing.
