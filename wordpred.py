from transformers import pipeline

unmasker = pipeline("fill-mask", model="bert-base-uncased")

result = unmasker("The quick brown fox jumps over the lazy [MASK].")
print(result)
