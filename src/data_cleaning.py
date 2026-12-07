import re
import pandas as pd
from bs4 import BeautifulSoup

def clean_review(value,lowercase=True,remove_urls=True,remove_punctuation=True):
 if pd.isna(value): return ""
 text=BeautifulSoup(str(value),"html.parser").get_text(" ").replace("&nbsp;"," ").replace("&amp;","and")
 if remove_urls: text=re.sub(r"https?://\S+|www\.\S+"," ",text)
 if lowercase: text=text.lower()
 if remove_punctuation: text=re.sub(r"[^\w\s]"," ",text)
 return re.sub(r"\s+"," ",text).strip()

def clean_dataset(df,remove_duplicates=True,drop_any_missing=False):
 original=len(df); out=df.copy().dropna(how="all")
 if "review_text" not in out: raise ValueError("Dataset must contain review_text column")
 out["review_text"]=out.review_text.fillna("").astype(str).str.replace(r"\s+"," ",regex=True).str.strip()
 out=out[out.review_text.ne("")]
 if drop_any_missing: out=out.dropna()
 before=len(out)
 if remove_duplicates:
  out["_key"]=out.review_text.str.casefold(); out=out.drop_duplicates("_key").drop(columns="_key")
 return out.reset_index(drop=True),{"original_rows":original,"final_rows":len(out),"rows_removed":original-len(out),"duplicates_removed":before-len(out)}
