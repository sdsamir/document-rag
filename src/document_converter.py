
from langchain_core.documents import Document


def convert_to_documents(
    extracted_pages: list[dict],
    source: str
) -> list[Document]:

    documents = []

    for page in extracted_pages:

        documents.append(
            Document(
                page_content=page["text"],
                metadata={
                    "source": source,
                    "page": page["page"],
                    "file_type": "pdf"
                }
            )
        )

    return documents
