from pypdf import PdfReader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

def getemb(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=500
    )
    outputs = model(**inputs)
    embedding = outputs.last_hidden_state.mean(dim=1)
    return embedding.detach().numpy()

pdfpath = "NCERT-Class-12-Physics-Part-1.pdf"
reader = PdfReader(pdfpath)
booktxt = ""

for page in reader.pages:
    text = page.extract_text()

chunksize = 500
chunks = []

for i in range(0, len(booktxt), chunksize):
    chunk = booktxt[i:i + chunksize]
    if chunk.strip():
        chunks.append(chunk)

chunkemb = []
for i, chunk in enumerate(chunks):
    emb = getemb(chunk)
    chunkemb.append(emb[0])
chunkemb = np.array(chunkemb)


while True:
    query = input("Ask a question (or type exit): ")
    if query.lower() == "exit":
        break
    queryemb = getemb(query)
    similarities = cosine_similarity(queryemb,chunkemb)[0]
    bestind = np.argmax(similarities)
    bestchunk = chunks[bestind]
    bestsc = similarities[bestind]
    print(bestchunk)
    print("cosine similarity:", bestsc)
