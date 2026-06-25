
import string
from nltk.corpus import stopwords, wordnet
from nltk.stem.porter import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
txt="OMG!!! I am Running very quickly to the stores and Buying chocolates!!!"
print("original:")
print(txt)

#lowercasing
cleantxt=txt.lower()
print("lowercase: ")
print(cleantxt)

#punctuation removal
def rmvpunct(text):
    puncts=string.punctuation
    return  ''.join([i for i in text if i not in puncts])
cleantxt=rmvpunct(cleantxt)
print("punctuations removed:")
print(cleantxt)

#stopwords
sws=stopwords.words('english')
def rmvsw(text):
    return ' '.join([wrd for wrd in text.split() if wrd not in sws])
cleantxt=rmvsw(cleantxt)
print("stopwords removed:")
print(cleantxt)

#tokenization
tokens=cleantxt.split()
print("tokenization:")
print(tokens)

#stemming
ps=PorterStemmer()
def stemwords(toks):
    return ' '.join([ps.stem(wrd) for wrd in toks])
stemtxt=stemwords(tokens)
print("stemming:")
print(stemtxt)

#lemmatization
lemmatizer=WordNetLemmatizer()
wnmap={"N":wordnet.NOUN,"V":wordnet.VERB,"J":wordnet.ADJ,"R":wordnet.ADV}
def lemwords(toks):
    postxt=pos_tag(toks)
    return " ".join([lemmatizer.lemmatize(word,wnmap.get(typ[0]))for word, typ in postxt])
lemtxt=lemwords(tokens)
print("lemmatization:")
print(lemtxt)