
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from document_ingestion import extract_pdf_text
from document_converter import convert_to_documents
from recursive_chunking import create_chunks
from embedding_generator import generate_embeddings, embedding_model
from vector_store import create_vector_store, search_vector_store
from llm_generator import generate_answer

PDF_PATH_1 = "C:/4. Engineering/7, Gen Ai/gen-ai-projects/document-rag/tests/test_data/documents/iso27001.pdf"
PDF_PATH = "C:/4. Engineering/7, Gen Ai/gen-ai-projects/document-rag/tests/test_data/documents/HR Policy Manual 2023.pdf"

# 1. Document ingestion
pages = extract_pdf_text(PDF_PATH)

# 2. Convert to LangChain documents
documents = convert_to_documents(pages, PDF_PATH)

# 3. Chunking
chunks = create_chunks(documents)

# 4. Generate document embeddings
embeddings = generate_embeddings(chunks)

# 5. Create FAISS index
index = create_vector_store(chunks, embeddings)

# 6. User question
# question = "What are the requirements for access control?"
# question = "What types of leave are available to employees at IIMA, and what are the rules for applying for and extending leave?"
# question = "What are the rules for applying for leave and extending already sanctioned leave at IIMA?"
question = "How is the annual performance appraisal conducted at IIMA? Explain the eligibility criteria, appraisal period, responsibilities of the employee, reporting manager and reviewing authority, and the approval process."


# 7. Generate query embedding
query_embedding = embedding_model.encode(
    [question],
    normalize_embeddings=True
)

# 8. Retrieve relevant chunks
results = search_vector_store(
    index,
    chunks,
    query_embedding,
    top_k=5
)

selected_results = [
    results[0],
    results[2],
    results[3]
]

# 9. Prepare context for LLM
context = "\n\n".join(
    f"Source: {result['document'].metadata['source']}\n"
    f"Pages: {result['document'].metadata['start_page']}-"
    f"{result['document'].metadata['end_page']}\n"
    f"Content: {result['document'].page_content}"
    for result in selected_results
)

for result in results:
    doc = result["document"]

    print("\nSimilarity:", result["score"])
    print(
        "Pages:",
        doc.metadata["start_page"],
        "-",
        doc.metadata["end_page"]
    )
    print("Content:", doc.page_content)
    print("-" * 80)

# 10. Generate answer
answer = generate_answer(context, question)

print("\nQuestion:", question)
print("\nAnswer:", answer)
