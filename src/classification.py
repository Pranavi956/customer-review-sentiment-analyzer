from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score,precision_recall_fscore_support

def labels_from_ratings(rating):
 try: rating=float(rating)
 except (TypeError,ValueError): return None
 return "Negative" if rating<=2 else "Neutral" if rating==3 else "Positive" if rating>=4 else None

def train_classical_models(texts,labels):
 if len(set(labels))<2: raise ValueError("At least two sentiment classes are required")
 Xtr,Xte,ytr,yte=train_test_split(list(texts),list(labels),test_size=.2,random_state=42,stratify=list(labels))
 results={}
 for name,model in {"Multinomial Naive Bayes":MultinomialNB(),"Logistic Regression":LogisticRegression(max_iter=1000,class_weight="balanced"),"Linear SVM":LinearSVC(class_weight="balanced")}.items():
  vec=TfidfVectorizer(max_features=10000,ngram_range=(1,2),stop_words=None); A=vec.fit_transform(Xtr); B=vec.transform(Xte); model.fit(A,ytr)
  results[name]={"model":model,"vectorizer":vec,"X_test":B,"y_test":yte}
 return results

def evaluate_model(model,X_test,y_test):
 pred=model.predict(X_test); p,r,f,_=precision_recall_fscore_support(y_test,pred,average="weighted",zero_division=0)
 return {"Accuracy":round(accuracy_score(y_test,pred),4),"Precision":round(p,4),"Recall":round(r,4),"F1":round(f,4)}


def train_sentiment_models_for_app(df):
    """Train/evaluate NB, Logistic Regression and Linear SVM; refit Logistic Regression for live prediction."""
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    data = df.copy()
    data["rating"] = __import__("pandas").to_numeric(data["rating"], errors="coerce")
    data = data.dropna(subset=["rating", "review_text"])
    data["sentiment"] = data["rating"].apply(labels_from_ratings)
    data = data[data["sentiment"].notna()]
    # Prefer the cleaned text generated during review collection.
    text_column = "cleaned_text" if "cleaned_text" in data.columns else "review_text"
    data["model_text"] = data[text_column].fillna("").astype(str)
    data = data[data["model_text"].str.strip().ne("")]
    counts = data["sentiment"].value_counts()
    if len(counts) < 2:
        raise ValueError("At least two sentiment classes are needed. Collect more reviews with different star ratings.")
    if counts.min() < 2:
        raise ValueError("Each sentiment class needs at least two reviews for a train/test evaluation. Collect more reviews.")

    X_train, X_test, y_train, y_test = train_test_split(
        data["model_text"], data["sentiment"], test_size=0.2,
        random_state=42, stratify=data["sentiment"]
    )
    # Keep negation words such as "not", "no", and "never" for sentiment meaning.
    vectorizer_eval = TfidfVectorizer(max_features=10000, ngram_range=(1,2), stop_words=None)
    Xtr = vectorizer_eval.fit_transform(X_train)
    Xte = vectorizer_eval.transform(X_test)
    estimators = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Linear SVM": LinearSVC(class_weight="balanced")
    }
    rows = []
    for name, estimator in estimators.items():
        estimator.fit(Xtr, y_train)
        pred = estimator.predict(Xte)
        p,r,f,_ = precision_recall_fscore_support(y_test,pred,average="weighted",zero_division=0)
        rows.append({"Model":name,"Accuracy":round(accuracy_score(y_test,pred),4),
                     "Precision":round(p,4),"Recall":round(r,4),"F1":round(f,4)})

    # Refit a probability-capable Logistic Regression model on all labelled reviews.
    # Use the same settings for the final model; do not discard sentiment-changing negations.
    final_vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2), stop_words=None)
    X_all = final_vectorizer.fit_transform(data["model_text"])
    final_model = LogisticRegression(max_iter=1000, class_weight="balanced")
    final_model.fit(X_all, data["sentiment"])
    return final_model, final_vectorizer, rows, len(data), counts.to_dict()

def predict_review_sentiment(model, vectorizer, review_text):
    # Apply the same basic text normalization used for the training reviews.
    from src.data_cleaning import clean_review
    cleaned = clean_review(review_text, lowercase=True, remove_urls=True, remove_punctuation=True)
    X = vectorizer.transform([cleaned])
    predicted = model.predict(X)[0]
    probabilities = {}
    if hasattr(model, "predict_proba"):
        probabilities = dict(zip(model.classes_, model.predict_proba(X)[0]))
    return predicted, probabilities
