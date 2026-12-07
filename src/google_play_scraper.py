import re
import pandas as pd

def extract_package_id(value):
    value = str(value).strip()
    if not value:
        raise ValueError("Enter a Google Play Store app URL or package ID.")
    if "id=" in value:
        match = re.search(r"[?&]id=([A-Za-z0-9._]+)", value)
        if match:
            return match.group(1)
    if re.fullmatch(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+", value):
        return value
    raise ValueError("Could not find the app package ID. Use a Play Store URL containing ?id=... or enter the package ID.")

def fetch_google_play_reviews(app_url_or_id, app_name=None, lang="en", country="in", count=500):
    """
    Fetch public Google Play reviews using google-play-scraper.
    This is an unofficial community package; availability and rate limits may change.
    """
    from google_play_scraper import Sort, reviews
    package_id = extract_package_id(app_url_or_id)
    rows, token = [], None
    remaining = int(count)
    while remaining > 0:
        batch_count = min(remaining, 200)
        batch, token = reviews(
            package_id,
            lang=lang,
            country=country,
            sort=Sort.NEWEST,
            count=batch_count,
            continuation_token=token
        )
        if not batch:
            break
        for item in batch:
            rows.append({
                "brand": app_name or package_id,
                "app_name": app_name or package_id,
                "review_title": "",
                "review_text": item.get("content", ""),
                "rating": item.get("score"),
                "review_date": item.get("at"),
                "reviewer": item.get("userName", ""),
                "thumbs_up": item.get("thumbsUpCount", 0),
                "app_version": item.get("reviewCreatedVersion", ""),
                "review_id": item.get("reviewId", ""),
                "source": "Google Play Store public app reviews",
                "country": country.upper(),
                "app_id": package_id
            })
        remaining -= len(batch)
        if not token or len(batch) == 0:
            break
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["review_id"]).reset_index(drop=True)
    return df
