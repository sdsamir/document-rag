
import re
from pathlib import Path
import pymupdf

from config import MAX_PDF_SIZE_BYTES
from logging_config import get_logger


logger = get_logger(__name__)


def extract_pdf_text(file_path: str) -> list[dict]:

    pdf_path = Path(file_path)

    logger.info("PDF ingestion started | file=%s", pdf_path.name)

    # 1. Validate file existence
    if not pdf_path.is_file():
        logger.warning("PDF not found | file=%s", pdf_path.name)
        raise ValueError("PDF file does not exist.")

    # 2. Validate file extension
    if pdf_path.suffix.lower() != ".pdf":
        logger.warning("Invalid file extension | file=%s", pdf_path.name)
        raise ValueError("Only PDF files are allowed.")

    # 3. Validate empty files
    file_size = pdf_path.stat().st_size

    if file_size == 0:
        logger.warning("Empty PDF rejected | file=%s", pdf_path.name)
        raise ValueError("The uploaded PDF is empty.")

    # 4. Validate file size
    if file_size > MAX_PDF_SIZE_BYTES:
        logger.warning(
            "PDF size limit exceeded | file=%s | size_bytes=%d",
            pdf_path.name,
            file_size
        )
        raise ValueError("PDF file exceeds the 20 MB size limit.")

    # 5. Open and validate PDF integrity
    try:
        doc = pymupdf.open(str(pdf_path))

    except Exception as e:
        logger.warning(
            "Unable to open PDF | file=%s | error=%s",
            pdf_path.name,
            type(e).__name__
        )
        raise ValueError(
            "Unable to open the PDF. It may be corrupted or invalid."
        ) from e

    with doc:

        # 6. Reject password-protected PDFs
        if doc.needs_pass:
            logger.warning(
                "Password-protected PDF rejected | file=%s",
                pdf_path.name
            )
            raise ValueError(
                "Password-protected PDFs are not supported."
            )

        extracted_pages = []

        # 7. Extract text from each page
        try:
            for page_number, page in enumerate(doc, start=1):

                page_text = page.get_text("text")
                cleaned_text = clean_extracted_text(page_text)

                if cleaned_text:
                    extracted_pages.append({
                        "page": page_number,
                        "text": cleaned_text
                    })

        except Exception:
            logger.exception(
                "PDF text extraction failed | file=%s",
                pdf_path.name
            )
            raise

        if not extracted_pages:
            logger.warning(
                "No extractable text found | file=%s",
                pdf_path.name
            )
        else:
            logger.info(
                "PDF ingestion completed | file=%s | total_pages=%d | readable_pages=%d",
                pdf_path.name,
                len(doc),
                len(extracted_pages)
            )

        return extracted_pages


def clean_extracted_text(text: str) -> str:

    if not text:
        return ""

    # Remove unwanted control characters
    text = re.sub(
        r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]',
        ' ',
        text
    )

    # Normalize whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r' *\n *', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()
