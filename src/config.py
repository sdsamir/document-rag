
# --------------------------------------------------
# Model Configuration
# --------------------------------------------------

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

LLM_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# The tokenizer used for chunking currently uses
# the same model as the LLM.
CHUNKING_TOKENIZER_NAME = LLM_MODEL_NAME


# --------------------------------------------------
# Document Chunking Configuration
# --------------------------------------------------

CHUNK_SIZE = 400

CHUNK_OVERLAP = 60


# --------------------------------------------------
# Retrieval Configuration
# --------------------------------------------------

RETRIEVAL_TOP_K = 3

RETRIEVAL_MIN_SCORE = 0.35


# --------------------------------------------------
# LLM Generation Configuration
# --------------------------------------------------

MAX_NEW_TOKENS = 600

TORCH_DTYPE = "float32"


# --------------------------------------------------
# Input Validation Configuration
# --------------------------------------------------

MAX_DOCUMENT_FILES = 5

MAX_PDF_SIZE_MB = 20
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MB * 1024 * 1024

MAX_TXT_SIZE_MB = 5
MAX_TXT_SIZE_BYTES = MAX_TXT_SIZE_MB * 1024 * 1024

MAX_QUESTION_LENGTH = 1000

SUPPORTED_FILE_TYPES = [".pdf", ".txt"]


# --------------------------------------------------
# Logging Configuration
# --------------------------------------------------

LOG_LEVEL = "INFO"


