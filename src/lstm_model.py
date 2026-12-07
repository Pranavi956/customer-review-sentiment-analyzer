def train_lstm_language_model(texts,epochs=5,max_words=10000):
 import numpy as np
 from tensorflow.keras.preprocessing.text import Tokenizer
 from tensorflow.keras.preprocessing.sequence import pad_sequences
 from tensorflow.keras.models import Sequential
 from tensorflow.keras.layers import Embedding,LSTM,Dense
 tok=Tokenizer(num_words=max_words,oov_token="<OOV>"); tok.fit_on_texts(texts); seqs=[]
 for text in texts:
  seq=tok.texts_to_sequences([text])[0]
  for i in range(2,len(seq)+1): seqs.append(seq[:i])
 if len(seqs)<10: raise ValueError("Not enough training sequences; use more reviews")
 mx=max(map(len,seqs)); pad=pad_sequences(seqs,maxlen=mx,padding="pre"); X,y=pad[:,:-1],pad[:,-1]; vocab=min(max_words,len(tok.word_index)+1)
 model=Sequential([Embedding(vocab,64,input_length=mx-1),LSTM(96),Dense(vocab,activation="softmax")]); model.compile(loss="sparse_categorical_crossentropy",optimizer="adam",metrics=["accuracy"]); model.fit(X,y,epochs=epochs,verbose=0)
 return model,tok,mx

def predict_next(model,tokenizer,max_len,seed):
 import numpy as np
 from tensorflow.keras.preprocessing.sequence import pad_sequences
 seq=tokenizer.texts_to_sequences([seed])[0]; x=pad_sequences([seq],maxlen=max_len-1,padding="pre"); idx=int(np.argmax(model.predict(x,verbose=0)[0])); return tokenizer.index_word.get(idx,"<unknown>")
