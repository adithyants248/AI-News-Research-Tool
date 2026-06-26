from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

def get_embeddings(texts):
    embedding = model.encode(texts)
    return embedding