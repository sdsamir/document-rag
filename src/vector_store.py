from config import RETRIEVAL_TOP_K
import faiss
import numpy as np


def create_vector_store(chunks, embeddings):

    embeddings = np.asarray(embeddings, dtype="float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


def search_vector_store( index, chunks, query_embedding, top_k=RETRIEVAL_TOP_K):

    query_embedding = np.asarray(
        query_embedding, dtype="float32"
    ).reshape(1, -1)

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
