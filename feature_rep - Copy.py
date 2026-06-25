import pandas as pd
import string
import kagglehub
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import re
import numpy as np
from gensim.models import Word2Vec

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

print(model.wv["free"])

model = Word2Vec(
    df['cleantxt'],
    vector_size=100,
    window=5,
    min_count=2,
    sg=1
)

print(model.wv["free"])