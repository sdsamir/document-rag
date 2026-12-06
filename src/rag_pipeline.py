
from config import (
    RETRIEVAL_TOP_K,
    RETRIEVAL_MIN_SCORE,
    MAX_QUESTION_LENGTH,
)

from pathlib import Path
from document_ingestion import extract_pdf_text
from document_converter import convert_to_documents
from recursive_chunking import create_chunks
from embedding_generator import (
    generate_embeddings,
    generate_query_embedding
)
from vector_store import (
    create_vector_store,
    search_vector_store
)
from llm_generator import generate_answer


def process_documents(pdf_paths: list[str]):

    if not pdf_paths:
        raise ValueError("Please provide at least one PDF.")

    all_chunks = []

    for pdf_path in pdf_paths:

        # 1. Extract PDF text
        pages = extract_pdf_text(pdf_path)

        if not pages:
            raise ValueError(
                f"No readable text found in {Path(pdf_path).name}"
            )

        # 2. Convert pages into LangChain Documents
        documents = convert_to_documents(
            pages,
            source=Path(pdf_path).name
        )

        # 3. Create chunks for this PDF
        chunks = create_chunks(documents)

        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("No chunks were generated.")

    # 4. Generate embeddings
    embeddings = generate_embeddings(all_chunks)

    # 5. Create FAISS vector store
    index = create_vector_store(all_chunks, embeddings)

    return {
        "chunks": all_chunks,
        "index": index,
        "document_count": len(pdf_paths),
        "chunk_count": len(all_chunks)
    }


def ask_question( pipeline, question: str, top_k: int = RETRIEVAL_TOP_K ):

    if not pipeline:
        raise ValueError("Documents have not been processed.")

    if not isinstance(question, str):
        raise ValueError("Question must be valid text.")

    question = question.strip()

    if not question:
        raise ValueError("Please enter a question.")

    if len(question) > MAX_QUESTION_LENGTH:
        raise ValueError(
            f"Question cannot exceed {MAX_QUESTION_LENGTH} characters."
        )

    # 1. Generate question embedding
    query_embedding = generate_query_embedding(question)

    # 2. Retrieve relevant chunks
    results = search_vector_store(
        pipeline["index"],
        pipeline["chunks"],
        query_embedding,
        top_k=top_k
    )

    # 3. Retrieval relevance guardrail
    if not results or results[0]["score"] < RETRIEVAL_MIN_SCORE:
        return {
            "answer": (
                "I could not find sufficiently relevant information "
                "in the provided documents to answer this question."
            ),
            "sources": [],
            "retrieved_chunks": []
        }

    # 3. Prepare context with source information
    context_parts = []
    sources = []

    for result in results:

        document = result["document"]
        metadata = document.metadata

        source = {
            "document": metadata["source"],
            "start_page": metadata["start_page"],
            "end_page": metadata["end_page"],
            "score": result["score"]
        }

        sources.append(source)

        context_parts.append(
            f"""
            Source: {source['document']}
            Pages: {source['start_page']}-{source['end_page']}

            Content:
            {document.page_content}
            """
        )

    context = "\n\n".join(context_parts)

    # 4. Generate answer
    answer = generate_answer(context, question)

    return {
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": results
    }
