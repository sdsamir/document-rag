from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Load embedding model once
embedding_model = SentenceTransformer(MODEL_NAME)


def generate_embeddings(chunks):
    texts = [chunk.page_content for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    return embeddings

def generate_query_embedding(query: str):
    embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    )
    return embedding