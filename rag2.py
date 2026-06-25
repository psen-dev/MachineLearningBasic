from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import numpy as np

embmodel = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
llm= AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

pdfp = "NCERT-Class-12-Physics-Part-1.pdf"  
reader = PdfReader(pdfp)
booktxt = ""
for page in reader.pages:
    txt = page.extract_text()
    if txt:
        booktxt += txt + "\n"

size = 500
chunks = []
for i in range(0, len(booktxt), size-200):
    chunk = booktxt[i:i+size]
    if chunk.strip():
        chunks.append(chunk)

chunkemb = embmodel.encode(
    chunks,
    convert_to_numpy=True,
    show_progress_bar=True
)

while True:
    query = input("you: ")
    queryemb = embmodel.encode([query],convert_to_numpy=True)
    sims = cosine_similarity(queryemb,chunkemb)[0]
    bestind = np.argmax(sims)
    bestchunk = chunks[bestind]
    simscore = sims[bestind]

    prompt = f"Context: {bestchunk} \n Question: {query}\n Answer:"

    inputs = tok(prompt,return_tensors="pt",truncation=True,max_length=512)
    outputs = llm.generate(**inputs,max_new_tokens=150,do_sample=True,temperature=0.7)
    answer = tok.decode(outputs[0],skip_special_tokens=True)

    print(answer)
    print("similarity:", simscore)
    print("best chunk:")
    print(bestchunk[:1000])
