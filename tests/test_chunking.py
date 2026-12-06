import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from document_ingestion import extract_pdf_text
from document_converter import convert_to_documents
from recursive_chunking import create_chunks
from embedding_generator import generate_embeddings


PDF_PATH_1 = "C:/4. Engineering/7, Gen Ai/gen-ai-projects/document-rag/tests/test_data/documents/iso27001.pdf"
PDF_PATH = "C:/4. Engineering/7, Gen Ai/gen-ai-projects/document-rag/tests/test_data/documents/HR Policy Manual 2023.pdf"

# 1. Extract PDF content
pages = extract_pdf_text(PDF_PATH)

# 2. Convert into LangChain Documents
documents = convert_to_documents(
    pages,
    source=PDF_PATH
)

# 3. Generate chunks
chunks = create_chunks(documents)

# 4. Display results
print(f"Total pages: {len(documents)}")
print("Total chunks:", len(chunks))

for chunk in chunks:
    print(
        f"Chunk {chunk.metadata['chunk_id']} | "
        f"Pages {chunk.metadata['start_page']}-"
        f"{chunk.metadata['end_page']} | "
        f"Characters: {len(chunk.page_content)}"
    )
    #print("\nContent:")
    #print(chunk.page_content)

print("6. Generating embeddings...")

embeddings = generate_embeddings(chunks)

print("Embedding shape:", embeddings.shape)
print("Total embeddings:", len(embeddings))
