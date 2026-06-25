import kagglehub
import pandas as pd
import numpy as np
import re
import string
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import classification_report, confusion_matrix

path = kagglehub.dataset_download(
    "columbine/imdb-dataset-sentiment-analysis-in-csv-format"
)

train_df = pd.read_csv(path + "/Train.csv")
test_df = pd.read_csv(path + "/Test.csv")
def preprocess(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

train_df['clean_text'] = train_df['text'].apply(preprocess)
test_df['clean_text'] = test_df['text'].apply(preprocess)

tokenizer = Tokenizer(num_words=5000)

tokenizer.fit_on_texts(train_df['clean_text'])

X_train = tokenizer.texts_to_sequences(train_df['clean_text'])
X_test = tokenizer.texts_to_sequences(test_df['clean_text'])

X_train = pad_sequences(X_train, maxlen=100)
X_test = pad_sequences(X_test, maxlen=100)

y_train = train_df['label']
y_test = test_df['label']
model = tf.keras.Sequential([

    tf.keras.layers.Embedding(5000, 64),
    tf.keras.layers.LSTM(64),

    tf.keras.layers.Dense(2, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# train
model.fit(X_train, y_train, epochs=5)
predictions = model.predict(X_test)

y_pred = np.argmax(predictions, axis=1)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))