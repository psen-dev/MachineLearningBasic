import json
import numpy as np
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
with open("HDFC_Faq.txt", "r", encoding="utf-8") as f:
    data=json.load(f)
qs=[item["question"] for item in data]
ans=[item["answer"] for item in data]
print(f"Loaded {len(qs)} FAQs")

tok=AutoTokenizer.from_pretrained("distilbert-base-uncased")
model=AutoModel.from_pretrained("distilbert-base-uncased")
model.eval()
def getemb(txt):
    inputs = tok(
        txt,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    outputs=model(**inputs)
    embedding = outputs.last_hidden_state.mean(dim=1)
    return embedding.detach().squeeze().numpy()

emb=np.array([getemb(q) for q in qs])
useremb= getemb("Is password change possible")
sim=cosine_similarity([useremb],emb)[0]
ind=np.argmax(sim)
score=sim[ind]
ans, mq, score=ans[ind],qs[ind],score
print("matched FAQ:", mq)
print(score)
print(ans)