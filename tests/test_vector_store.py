import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from document_ingestion import extract_pdf_text
from document_converter import convert_to_documents
from recursive_chunking import create_chunks
from embedding_generator import generate_embeddings
from vector_store import create_vector_store


PDF_PATH = "C:/4. Engineering/7, Gen Ai/gen-ai-projects/document-rag/tests/test_data/documents/iso27001.pdf"

# 1. Extract PDF
pages = extract_pdf_text(PDF_PATH)

# 2. Convert to LangChain documents
documents = convert_to_documents(pages, PDF_PATH)

# 3. Create chunks
chunks = create_chunks(documents)

# 4. Generate embeddings
embeddings = generate_embeddings(chunks)

# 5. Create vector store
index = create_vector_store(chunks, embeddings)

print("Total chunks:", len(chunks))
print("Total vectors stored:", index.ntotal)
print("Vector dimensions:", index.d)