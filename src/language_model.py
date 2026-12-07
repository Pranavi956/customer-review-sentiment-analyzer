from collections import Counter
import re

def tokenize(text): return re.findall(r"\b[\w']+\b",str(text).lower())
def ngram_predict(texts,prefix,n=2,topn=10):
 counts=Counter(); context=tuple(tokenize(prefix)[-(n-1):]) if n>1 else tuple()
 for text in texts:
  words=tokenize(text)
  for i in range(len(words)-n+1):
   gram=tuple(words[i:i+n])
   if n==1 or gram[:-1]==context: counts[gram[-1]]+=1
 return counts.most_common(topn)
