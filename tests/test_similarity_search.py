
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from document_ingestion import extract_pdf_text
from document_converter import convert_to_documents
from recursive_chunking import create_chunks
from embedding_generator import generate_embeddings, embedding_model
from vector_store import create_vector_store, search_vector_store


PDF_PATH = "C:/4. Engineering/7, Gen Ai/gen-ai-projects/document-rag/tests/test_data/documents/iso27001.pdf"

pages = extract_pdf_text(PDF_PATH)
documents = convert_to_documents(pages, PDF_PATH)
chunks = create_chunks(documents)

embeddings = generate_embeddings(chunks)
index = create_vector_store(chunks, embeddings)

query = "What are the requirements for access control?"

query_embedding = embedding_model.encode(
    [query],
    normalize_embeddings=True
)

results = search_vector_store(
    index, chunks, query_embedding, top_k=3
)

for result in results:
    print("\nSimilarity:", round(result["score"], 4))
    print("Page:", result["document"].metadata["page"])
    print("Text:", result["document"].page_content[:300])
