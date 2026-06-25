import nltk
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

nltk.download('punkt')

# Load BERT
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased")
model.eval()

# Document
text = """
Artificial Intelligence is transforming many industries.
Machine learning is a subset of AI that allows systems to learn from data.
Deep learning uses neural networks with many layers.
AI is used in healthcare, finance, education, and transportation.
However, ethical concerns such as bias and privacy remain important challenges.
Researchers continue working on making AI systems safer and more reliable.
"""

# Split into sentences
sentences = nltk.sent_tokenize(text)

# Get sentence embeddings
embeddings = []

for sentence in sentences:
    inputs = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    outputs = model(**inputs)

    # Mean pooling
    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    embeddings.append(embedding)

doc_embedding = np.mean(embeddings, axis=0)

scores = cosine_similarity(
    [doc_embedding],
    embeddings
)[0]

top_n = 3
top_indices = np.argsort(scores)[-top_n:]
top_indices = sorted(top_indices)

summary = " ".join([sentences[i] for i in top_indices])

print("Summary:")
print(summary)