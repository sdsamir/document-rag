
from config import (
    CHUNKING_TOKENIZER_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

# Load tokenizer once
tokenizer = AutoTokenizer.from_pretrained(CHUNKING_TOKENIZER_NAME)


def create_chunks(documents):
    if not documents:
        return []

    # Combine all pages
    combined_text = "\n\n".join(
        document.page_content for document in documents
    )

    # Record original page positions
    page_boundaries = []
    current_position = 0

    for document in documents:
        start = current_position
        end = start + len(document.page_content)

        page_boundaries.append({
            "start": start,
            "end": end,
            "page": document.metadata["page"]
        })

        current_position = end + 2

    # Split using token-based chunk sizing
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=lambda text: len(
            tokenizer.encode(text, add_special_tokens=False)
        ),
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""]
    )

    chunk_texts = splitter.split_text(combined_text)

    chunks = []
    search_position = 0

    for index, chunk_text in enumerate(chunk_texts):

        # Find the chunk's character position in the original text
        chunk_start = combined_text.find(chunk_text, search_position)

        if chunk_start == -1:
            raise ValueError(
                f"Could not locate chunk {index} in original text."
            )

        chunk_end = chunk_start + len(chunk_text)

        overlapping_pages = [
            boundary["page"]
            for boundary in page_boundaries
            if chunk_start < boundary["end"]
            and chunk_end > boundary["start"]
        ]

        if not overlapping_pages:
            raise ValueError(f"No page found for chunk {index}.")

        chunk = documents[0].__class__(
            page_content=chunk_text,
            metadata={
                "source": documents[0].metadata["source"],
                "file_type": "pdf",
                "chunk_id": index,
                "start_page": min(overlapping_pages),
                "end_page": max(overlapping_pages)
            }
        )

        chunks.append(chunk)

        # Allow the next chunk to overlap the current one
        search_position = chunk_start + 1

    return chunks
