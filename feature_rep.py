import pandas as pd
import string
import kagglehub
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import re
import numpy as np

np.set_printoptions(threshold=np.inf)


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
        return ' '.join([ps.stem(wrd) for wrd in toks])
    stemtxt=stemwords(tokens)
    return stemtxt

df['cleantxt'] = df['mail'].apply(preprocess)

#BoW
print("\nBag of words Aproach\n")
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['cleantxt'])

print(vectorizer.get_feature_names_out()[:20])
print(X.toarray()[:5,:20])


#Tfidf
print("\nTfidf Aproach\n")
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df['cleantxt'])

print(vectorizer.get_feature_names_out()[:20])
print(X.toarray()[:5,:20])
