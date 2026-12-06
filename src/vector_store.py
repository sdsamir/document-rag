
import faiss
import numpy as np

from config import RETRIEVAL_TOP_K


def create_vector_store(chunks, embeddings):

    embeddings = np.asarray(embeddings, dtype="float32")

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Invalid or empty document embeddings.")

    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            "The number of embeddings does not match the number of chunks."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Document embeddings contain invalid values.")

    # Normalize document vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


def search_vector_store(
    index,
    chunks,
    query_embedding,
    top_k=RETRIEVAL_TOP_K
):

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    ).reshape(1, -1)

    if not np.isfinite(query_embedding).all():
        raise ValueError("Query embedding contains invalid values.")

    if query_embedding.shape[1] != index.d:
        raise ValueError("Query embedding dimension does not match the index.")

    # Normalize query vector for cosine similarity
    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, chunk_index in zip(scores[0], indices[0]):

        if chunk_index == -1:
            continue

        results.append({
            "document": chunks[chunk_index],
            "score": float(score)
        })

    return results
