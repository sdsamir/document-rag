
import re
import pymupdf

def extract_pdf_text(file_path: str) -> list[dict]:
    extracted_pages = []

    try:
        with pymupdf.open(file_path) as doc:

            for page_number, page in enumerate(doc, start=1):
                page_text = page.get_text("text")
                cleaned_text = clean_extracted_text(page_text)

                if cleaned_text:
                    extracted_pages.append({
                        "page": page_number,
                        "text": cleaned_text
                    })

        return extracted_pages

    except Exception as e:
        raise RuntimeError(
            f"PDF extraction failed: {e}"
        ) from e


def clean_extracted_text(text: str) -> str:
    if not text:
        return ""

    # Remove unwanted control characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', ' ', text)

    # Normalize whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r' *\n *', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()
