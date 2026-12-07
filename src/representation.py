import re
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer

def bow_tfidf(texts,method="TF-IDF",max_features=500):
 cls=CountVectorizer if method=="Bag of Words" else TfidfVectorizer
 vec=cls(max_features=max_features,stop_words="english"); X=vec.fit_transform(texts)
 return vec,X,vec.get_feature_names_out().tolist()

def train_embeddings(texts,method="Word2Vec CBOW",dimensions=100):
 from gensim.models import Word2Vec,FastText
 sentences=[re.findall(r"\b[a-zA-Z][a-zA-Z0-9']+\b",str(t).lower()) for t in texts]
 sentences=[s for s in sentences if s]
 if method=="FastText": return FastText(sentences=sentences,vector_size=dimensions,window=5,min_count=1,workers=1,epochs=20)
 return Word2Vec(sentences=sentences,vector_size=dimensions,window=5,min_count=1,workers=1,sg=0 if method=="Word2Vec CBOW" else 1,epochs=20)

def similar_words(model,word,topn=10):
 if word not in model.wv: raise ValueError(f"{word} is not in the vocabulary")
 return model.wv.most_similar(word,topn=topn)

def load_glove(path):
 from gensim.models import KeyedVectors
 return KeyedVectors.load_word2vec_format(path,binary=False,no_header=True)
