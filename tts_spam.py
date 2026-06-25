from sklearn.model_selection import train_test_split
import pandas as pd
import string
import kagglehub
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import re
import numpy as np
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


path = kagglehub.dataset_download(
    "shantanudhakadd/email-spam-detection-dataset-classification"
)
df = pd.read_csv(path+"/spam.csv", encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['tag', 'mail']

def preprocess(txt):

    #lowercasing
    cleantxt=txt.lower()

    #remove numbers
    cleantxt = re.sub(r'\d+', '', cleantxt)

    #punctuation removal
    def rmvpunct(text):
        puncts=string.punctuation
        return  ''.join([i for i in text if i not in puncts])
    cleantxt=rmvpunct(cleantxt)

    #stopwords
    sws=stopwords.words('english')
    def rmvsw(text):
        return ' '.join([wrd for wrd in text.split() if wrd not in sws])
    cleantxt=rmvsw(cleantxt)

    #tokenization
    tokens=cleantxt.split()

    #stemming
    ps=PorterStemmer()
    def stemwords(toks):
        return [ps.stem(wrd) for wrd in toks]
    stemtxt=stemwords(tokens)
    return stemtxt

df['cleantxt'] = df['mail'].apply(preprocess)

model = Word2Vec(
    df['cleantxt'],
    vector_size=100,
    window=5,
    min_count=2,
    sg=0
)

def avgvec(sentence, model, vectorsize):
    valid_vectors = [model.wv[word] for word in sentence if word in model.wv]
    if len(valid_vectors) == 0:
        return [0]*vectorsize
    return np.mean(valid_vectors, axis=0)

X=[avgvec(email, model, 100) for email in df['cleantxt']]
X=np.array(X)
y=df['tag']
X_train, X_test, y_train, y_test=train_test_split(X, y, test_size=0.2, random_state=42)
  
clf=LogisticRegression(class_weight='balanced')

clf.fit(X_train, y_train)

y_pred=clf.predict(X_test)

print(accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
