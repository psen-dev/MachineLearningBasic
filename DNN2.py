import kagglehub
import pandas as pd
import numpy as np
import re
import string
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

path = kagglehub.dataset_download("sudarsan27/sentimental-analysis-movie-review")
df = pd.read_csv(path + "/kalki_movie_reviews.csv")

def map_sentiment(r):
    if r in [8,9,10]:
        return 2
    elif r in [5,6,7]:
        return 1
    else:
        return 0

df['sentiment'] = df['Ratings'].apply(map_sentiment)

def preprocess(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))  
    return text

df['clean_comments'] = df['Comments'].apply(preprocess)
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(df['clean_comments'])

sequences = tokenizer.texts_to_sequences(df['clean_comments'])

X = pad_sequences(sequences, maxlen=100)

y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = tf.keras.Sequential([
    
    tf.keras.layers.Embedding(5000, 64),

    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dense(3, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=5)

predictions = model.predict(X_test)

y_pred = np.argmax(predictions, axis=1)
print(classification_report(y_test, y_pred))