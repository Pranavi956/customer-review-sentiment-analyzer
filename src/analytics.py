from collections import Counter
import re
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

def top_terms(texts, n=20):
    words=[]
    for text in texts: words.extend(re.findall(r"\b[a-zA-Z]{3,}\b", str(text).lower()))
    stop={"the","and","was","for","with","this","that","but","you","are","not","very","had","have","from","they","too"}
    return Counter(w for w in words if w not in stop).most_common(n)

def make_wordcloud(texts):
    from wordcloud import WordCloud
    joined=" ".join(map(str,texts))
    if not joined.strip(): raise ValueError("No text available.")
    wc=WordCloud(width=1200,height=600,background_color="white").generate(joined)
    fig,ax=plt.subplots(figsize=(12,6)); ax.imshow(wc,interpolation="bilinear"); ax.axis("off")
    return fig

def fit_lda(texts,n_topics=4):
    vec=CountVectorizer(stop_words="english",max_df=1.0,min_df=1,max_features=3000)
    X=vec.fit_transform(texts)
    if X.shape[1] < 2: raise ValueError("Not enough distinct words. Add more reviews.")
    n=min(n_topics,X.shape[1],max(1,X.shape[0]))
    model=LatentDirichletAllocation(n_components=n,random_state=42,max_iter=10).fit(X)
    terms=vec.get_feature_names_out()
    return [[terms[i] for i in topic.argsort()[-8:][::-1]] for topic in model.components_]

def fit_lsa(texts,n_topics=4):
    """LSA: TF-IDF document-term matrix followed by TruncatedSVD."""
    vec=TfidfVectorizer(stop_words="english",max_features=3000,min_df=1)
    X=vec.fit_transform(texts)
    if X.shape[1] < 2 or X.shape[0] < 2: raise ValueError("LSA needs at least two reviews and two distinct terms.")
    n=min(n_topics,X.shape[1]-1,X.shape[0]-1)
    if n < 1: raise ValueError("Not enough data for LSA.")
    model=TruncatedSVD(n_components=n,random_state=42).fit(X)
    terms=vec.get_feature_names_out()
    return [[terms[i] for i in comp.argsort()[-8:][::-1]] for comp in model.components_]
