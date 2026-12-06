# Document RAG Application

A PDF-based Retrieval-Augmented Generation (RAG) application that lets
users upload one or more text-based PDF documents and ask
natural-language questions about their contents.

The application extracts document text, splits it into searchable
chunks, creates vector embeddings, stores those vectors in an in-memory
FAISS index, retrieves relevant passages for each question, and uses a
local instruction-tuned language model to generate an answer grounded in
the retrieved context.

This README is intended for both business stakeholders who want to
understand the product and engineers who need to run, maintain, or
extend it.

------------------------------------------------------------------------

## 1. Project Overview

### 1.1 Business purpose

Reading and searching long documents manually can be time-consuming.
This application provides a conversational interface over a set of
uploaded PDF documents.

A user can: - Upload HR policies, technical manuals, standards, or
project documents. - Ask questions in natural language. - Receive an
answer generated from the uploaded material. - See the source document
and page range associated with the retrieved passages.

The application is designed to assist document discovery and
understanding. Users should verify important decisions against the
original source documents.

### 1.2 Current capabilities

  -----------------------------------------------------------------------
  Capability                          Current implementation
  ----------------------------------- -----------------------------------
  PDF upload                          One or multiple PDF files through
                                      Gradio

  Text extraction                     PyMuPDF, page by page

  Text cleanup                        Removes selected control characters
                                      and normalizes whitespace

  Document representation             LangChain `Document` objects with
                                      source and page metadata

  Chunking                            Recursive character splitting using
                                      a Qwen tokenizer for token counting

  Embeddings                          `BAAI/bge-small-en-v1.5` through
                                      Sentence Transformers

  Vector search                       FAISS `IndexFlatIP` using
                                      normalized embeddings

  LLM inference                       `Qwen/Qwen2.5-1.5B-Instruct`
                                      through Hugging Face Transformers

  User interface                      Gradio

  Source display                      Source filename and page range from
                                      retrieved chunk metadata

  Index lifetime                      In-memory, held in Gradio session
                                      state
  -----------------------------------------------------------------------

### 1.3 Current scope and boundaries

The current implementation is focused on **text-based PDFs**.

Not currently implemented: - OCR for scanned or image-only PDFs. -
Understanding images, diagrams, charts, or visual layouts. - Structured
table extraction and table-aware retrieval. - Persistent vector database
storage. - User authentication, authorization, or multi-tenant document
isolation beyond the current Gradio session behavior. - Conversation
memory in the retrieval or generation pipeline. - Production monitoring,
evaluation, feedback collection, or audit logging. - Automated document
deletion and retention policies.

These are potential future enhancements, not current capabilities.

------------------------------------------------------------------------

## 2. High-Level Architecture (HLD)

### 2.1 Architecture overview

The application has five logical areas:

1.  **Presentation layer** --- Gradio UI for uploading documents and
    asking questions.
2.  **Document ingestion layer** --- extracts and cleans PDF text.
3.  **Document preparation layer** --- converts pages into LangChain
    documents and creates chunks.
4.  **Retrieval layer** --- generates embeddings, builds the FAISS
    index, and retrieves relevant chunks.
5.  **Generation layer** --- constructs a context-based prompt and
    generates an answer with the Qwen model.

``` mermaid
flowchart TD
    U[Business User] --> UI[Gradio User Interface]
    UI --> UP[PDF Upload]
    UP --> ING[PDF Ingestion - PyMuPDF]
    ING --> CONV[Page to LangChain Document]
    CONV --> CH[Recursive Chunking]
    CH --> EMB[Embedding Generation - BGE]
    EMB --> VS[FAISS Vector Index]
    UI --> Q[User Question]
    Q --> QE[Question Embedding]
    QE --> RET[Similarity Search]
    VS --> RET
    RET --> CTX[Retrieved Context and Source Metadata]
    CTX --> PROMPT[Prompt Construction]
    Q --> PROMPT
    PROMPT --> LLM[Qwen 2.5 1.5B]
    LLM --> ANS[Answer]
    ANS --> UI
```

### 2.2 Main technology choices

  -----------------------------------------------------------------------
  Component               Technology              Responsibility
  ----------------------- ----------------------- -----------------------
  UI                      Gradio                  Document upload,
                                                  processing status, chat

  PDF parser              PyMuPDF                 Extract text from PDF
                                                  pages

  Document model          LangChain Core          Represent text and
                                                  metadata

  Text splitter           LangChain Text          Split documents into
                          Splitters               overlapping chunks

  Tokenizer               Hugging Face            Measure chunk size in
                          Transformers tokenizer  model tokens

  Embedding model         Sentence Transformers / Convert text into dense
                          BGE                     vectors

  Vector index            FAISS CPU               Similarity search over
                                                  document vectors

  Generation model        Qwen2.5-1.5B-Instruct   Generate answers from
                                                  retrieved context

  ML runtime              PyTorch and             Load and run the
                          Transformers            language model
  -----------------------------------------------------------------------

### 2.3 Runtime and storage model

The current application uses an in-memory design:

-   The PDF files are read during the document-processing action.
-   Chunks and embeddings are generated during that action.
-   The FAISS index and chunk list are returned as a pipeline object.
-   The Gradio application stores that object in `gr.State` for the
    session.
-   Each question reuses the stored index. It does not re-extract or
    re-embed the PDFs.
-   The index is not persisted to disk or a database.

As a result, a new session or application restart may require the
documents to be processed again.

------------------------------------------------------------------------

## 3. End-to-End Workflow

### 3.1 Document processing workflow

Document processing runs when the user clicks **Process Documents**.

``` mermaid
flowchart TD
    A[User selects PDF files] --> B{At least one file?}
    B -- No --> X[Show validation message]
    B -- Yes --> C[Process each PDF]
    C --> D[Extract text page by page]
    D --> E{Readable text found?}
    E -- No --> F[Report processing error]
    E -- Yes --> G[Clean extracted text]
    G --> H[Create LangChain Documents]
    H --> I[Create chunks for the PDF]
    I --> J[Add chunks to combined chunk list]
    J --> K{More PDFs?}
    K -- Yes --> C
    K -- No --> L[Generate embeddings for all chunks]
    L --> M[Build FAISS index]
    M --> N[Return pipeline object]
    N --> O[Store pipeline in Gradio session state]
    O --> P[Enable question answering]
```

The pipeline object currently contains:

  Key                Description
  ------------------ ----------------------------------------
  `chunks`           List of LangChain `Document` chunks
  `index`            FAISS similarity-search index
  `document_count`   Number of uploaded PDF paths processed
  `chunk_count`      Number of chunks created

### 3.2 Question-answering workflow

Question answering runs for every submitted question. It reuses the
pipeline stored in the session.

``` mermaid
sequenceDiagram
    actor User
    participant UI as Gradio UI
    participant Pipeline as RAG Pipeline
    participant Embed as BGE Embedding Model
    participant FAISS as FAISS Index
    participant LLM as Qwen Language Model

    User->>UI: Submit question
    UI->>Pipeline: ask_question(pipeline, question)
    Pipeline->>Embed: Generate question embedding
    Embed-->>Pipeline: Query vector
    Pipeline->>FAISS: Search top-k similar vectors
    FAISS-->>Pipeline: Matching chunk indexes and scores
    Pipeline->>Pipeline: Resolve chunks and source metadata
    Pipeline->>LLM: Generate answer using context and question
    LLM-->>Pipeline: Generated answer
    Pipeline-->>UI: Answer and source references
    UI-->>User: Display response
```

The question-answering path performs: 1. Validate the question and
pipeline. 2. Generate an embedding for the question. 3. Search the
existing FAISS index. 4. Retrieve the matching chunks. 5. Build a
context string containing chunk text and source/page information. 6.
Call the language model. 7. Return the answer, source metadata, and
retrieved chunks.

**Important:** Document extraction, chunking, document embedding
generation, and FAISS index construction are not repeated for every
question.

------------------------------------------------------------------------

## 4. Low-Level Design (LLD)

### 4.1 Module responsibilities

  ------------------------------------------------------------------------------------
  Module                     Main responsibility     Key function / object
  -------------------------- ----------------------- ---------------------------------
  `src/app.py`                   Gradio interface and UI `process_uploaded_documents()`,
                             event handling          `chat_with_documents()`

  `src/rag_pipeline.py`          Orchestrates ingestion, `process_documents()`,
                             indexing, retrieval,    `ask_question()`
                             and answer generation   

  `src/document_ingestion.py`    Extracts and cleans PDF `extract_pdf_text()`,
                             text page by page       `clean_extracted_text()`

  `src/document_converter.py`    Converts extracted      `convert_to_documents()`
                             pages into LangChain    
                             documents               

  `src/recursive_chunking.py`    Splits documents into   `create_chunks()`
                             overlapping chunks      

  `src/embedding_generator.py`   Creates document and    `generate_embeddings()`,
                             query embeddings        `generate_query_embedding()`

  `src/vector_store.py`          Creates and searches    `create_vector_store()`,
                             the FAISS index         `search_vector_store()`

  `src/llm_generator.py`         Builds the prompt and   `generate_answer()`
                             generates the answer    
  ------------------------------------------------------------------------------------

### 4.2 Document ingestion

`src/document_ingestion.py` uses PyMuPDF to open a PDF and extract text from
each page.

The output is a list of dictionaries:

``` python
[
    {
        "page": 1,
        "text": "Extracted and cleaned page text..."
    },
    {
        "page": 2,
        "text": "Extracted and cleaned page text..."
    }
]
```

Pages without readable extracted text are skipped. This does not mean
scanned pages are OCR-processed; OCR is outside the current scope.

### 4.3 Document conversion and metadata

`src/document_converter.py` converts each extracted page into a LangChain
`Document`.

The document contains: - `page_content` --- extracted page text. -
`source` --- source PDF filename. - `page` --- page number. -
`file_type` --- currently `pdf`.

Metadata is retained so that chunk-level source references can be shown
later.

### 4.4 Chunking strategy

`src/recursive_chunking.py` uses LangChain's
`RecursiveCharacterTextSplitter`.

Current configuration:

  Setting                                       Value
  -------------------- ------------------------------
  Chunk size                               400 tokens
  Chunk overlap                             60 tokens
  Tokenizer              `Qwen/Qwen2.5-1.5B-Instruct`
  Splitting approach             Recursive separators

The splitter attempts to preserve natural text boundaries by considering
paragraph breaks, line breaks, sentence boundaries, spaces, and finally
individual characters.

The implementation combines the pages of one PDF before splitting, then
maps each chunk to its source page range.

### 4.5 Embedding generation

`src/embedding_generator.py` uses: - Model: `BAAI/bge-small-en-v1.5` -
Library: Sentence Transformers - Normalized embeddings: enabled

The embedding model converts each chunk into a dense numerical vector.
The same embedding model is used to encode a user's question so that the
question and document chunks can be compared in the same vector space.

### 4.6 Vector indexing and retrieval

`src/vector_store.py` uses FAISS `IndexFlatIP`.

-   Embeddings are converted to `float32`.
-   The index uses inner-product similarity.
-   Since the embeddings are normalized, inner product corresponds to
    cosine similarity.
-   The current retrieval function returns the top three matching chunks
    by default.

The returned results contain the matching LangChain document and its
similarity score.

### 4.7 Answer generation

`src/llm_generator.py` uses: - Model: `Qwen/Qwen2.5-1.5B-Instruct` -
Runtime: Hugging Face Transformers and PyTorch - Generation mode:
deterministic decoding with `do_sample=False` - Maximum new tokens: 600

The prompt instructs the model to answer using the supplied context,
preserve the meaning of the source, avoid inventing missing information,
and state when the answer is unavailable.

The model's output is not guaranteed to be correct. Retrieval quality,
chunk boundaries, prompt design, and model capability all affect answer
quality.

### 4.8 UI and session state

`src/app.py` provides: - Multiple PDF upload. - A document-processing
action. - Processing status and document/chunk counts. - A chat
interface. - Source filename and page-range display. - A clear-session
action.

The processed pipeline is held in Gradio session state. The chat history
is maintained by the Gradio chatbot component. The current
implementation does not provide durable conversation memory or a
persistent document store.

------------------------------------------------------------------------

## 5. Data Flow and Data Contracts

### 5.1 Processing data flow

  -----------------------------------------------------------------------
  Stage                   Input                   Output
  ----------------------- ----------------------- -----------------------
  PDF ingestion           PDF file path           Page dictionaries

  Document conversion     Page dictionaries and   LangChain `Document`
                          source name             objects

  Chunking                Page documents          Chunked `Document`
                                                  objects

  Embedding               Chunk list              Embedding matrix

  Index creation          Embeddings              FAISS index

  Query embedding         User question           Query vector

  Retrieval               FAISS index, chunks,    Ranked chunk results
                          query vector            

  Prompt construction     Retrieved context and   Prompt text
                          question                

  Generation              Prompt text             Answer text
  -----------------------------------------------------------------------

### 5.2 Chunk metadata

A chunk currently carries metadata in this general form:

``` python
{
    "source": "example.pdf",
    "file_type": "pdf",
    "chunk_id": 0,
    "start_page": 1,
    "end_page": 2
}
```

The page range is used to show where the retrieved text originated.

### 5.3 RAG pipeline response

`ask_question()` returns a dictionary with:

``` python
{
    "answer": "Generated answer...",
    "sources": [
        {
            "document": "example.pdf",
            "start_page": 1,
            "end_page": 2,
            "score": 0.82
        }
    ],
    "retrieved_chunks": []
}
```

The score is a similarity score from the current FAISS search
configuration; it should not be interpreted as a calibrated probability
that the answer is correct.

------------------------------------------------------------------------

## 6. Repository Structure

The current project structure is expected to look like this:

``` text
document-rag/
│
├── app.py
├── rag_pipeline.py
│
├── document_ingestion.py
├── document_converter.py
├── recursive_chunking.py
├── embedding_generator.py
├── vector_store.py
├── llm_generator.py
│
├── test/
│   ├── test_chunking.py
│   ├── test_vector_store.py
│   ├── test_similarity_search.py
│   ├── test_rag_pipeline.py
│   └── test_data/
│       └── documents/
│           └── iso27001.pdf
│
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

`src/main.py` may also exist in the repository as an IDE-generated
placeholder. The application entry point is `app.py`.

------------------------------------------------------------------------

## 7. Installation and Execution

### 7.1 Prerequisites

-   Python version compatible with the project's dependency
    configuration.
-   Git.
-   `uv` package manager, if following the commands below.
-   Sufficient RAM and CPU resources to load the embedding and language
    models.
-   Internet access on first run to download model files from Hugging
    Face, unless the models are already cached.

The current `pyproject.toml` declares `requires-python = ">=3.14"`. Keep
the Python version used locally consistent with the project
configuration and dependency compatibility.

### 7.2 Clone the repository

``` bash
git clone <repository-url>
cd document-rag
```

### 7.3 Create and activate a virtual environment

With `uv`:

``` bash
uv venv
```

Windows PowerShell:

``` powershell
.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

``` cmd
.venv\Scripts\activate.bat
```

### 7.4 Install dependencies

Install the dependencies listed in `requirements.txt`:

``` bash
uv pip install -r requirements.txt
```

If the environment is not activated, specify the environment explicitly:

``` bash
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 7.5 Run the application

``` bash
uv run python app.py
```

Gradio prints a local URL in the terminal. Open that URL in a browser.

### 7.6 First-run model downloads

The embedding model, tokenizer, and language model are loaded by the
current Python modules. On the first run, Hugging Face may download
model files. Startup time and memory use depend on the machine and
whether the models are already cached.

------------------------------------------------------------------------

## 8. How to Use the Application

1.  Start the application.
2.  Open the Gradio URL shown in the terminal.
3.  Select one or more text-based PDF files.
4.  Click **Process Documents**.
5.  Wait for the processing status to confirm completion and show
    document and chunk counts.
6.  Enter a question in the chat input.
7.  Submit the question.
8.  Review the answer and the displayed source document/page references.
9.  Ask additional questions. The same session's FAISS index is reused.
10. Use **Clear Session** to clear the current uploaded-file selection,
    pipeline state, chat history, and status.

If processing fails, review the error shown in the UI and the terminal
output.

------------------------------------------------------------------------

## 9. Testing and Validation

The repository contains test modules for chunking, vector storage,
similarity search, and the RAG pipeline.

Run tests from the project root:

``` bash
uv run pytest
```

If `pytest` is not installed in the environment:

``` bash
uv pip install pytest
```

Recommended manual smoke test: - Upload one PDF and confirm that
processing completes. - Upload multiple PDFs and confirm the reported
document count. - Ask a question whose answer is clearly present in the
documents. - Confirm that an answer is returned. - Confirm that source
filenames and page ranges are displayed. - Ask a second question and
confirm that documents are not reprocessed. - Clear the session and
confirm that the previous pipeline is no longer available.

Test documents should only be committed to a public repository when
their redistribution license permits it.

------------------------------------------------------------------------

## 10. Configuration Reference

Current configuration values are defined in the respective Python
modules.

  ---------------------------------------------------------------------------------
  Configuration           Current value                  Location
  ----------------------- ------------------------------ --------------------------
  Chunk tokenizer         `Qwen/Qwen2.5-1.5B-Instruct`   `src/recursive_chunking.py`

  Chunk size              `400` tokens                   `src/recursive_chunking.py`

  Chunk overlap           `60` tokens                    `src/recursive_chunking.py`

  Embedding model         `BAAI/bge-small-en-v1.5`       `src/embedding_generator.py`

  Vector index            `faiss.IndexFlatIP`            `src/vector_store.py`

  Retrieval top-k         `3`                            `src/rag_pipeline.py` default

  Generation model        `Qwen/Qwen2.5-1.5B-Instruct`   `src/llm_generator.py`

  Maximum new tokens      `600`                          `src/llm_generator.py`

  Sampling                `False` (`do_sample=False`)    `src/llm_generator.py`
  ---------------------------------------------------------------------------------

These are current implementation defaults, not runtime configuration
controls exposed in the UI.

------------------------------------------------------------------------

## 11. Security, Privacy, and Operational Considerations

The current application is an initial functional implementation and
should not be treated as a production-secure document management
platform.

Before using sensitive or confidential documents, consider:

-   Who can access the Gradio application and uploaded documents.
-   Where uploaded files are stored by the runtime and how temporary
    files are cleaned up.
-   Whether document content is permitted to be processed by the
    selected hosting environment.
-   How API keys and credentials will be stored if external inference
    providers are added.
-   How session isolation, access control, retention, and deletion will
    be enforced.
-   Whether logs or error messages could expose document content or
    sensitive metadata.
-   Whether the source document's license permits storage and
    redistribution.

The current generation model runs locally within the Python application
process. The current code does not send prompts to an external LLM API.
Hosting the application on a third-party platform still means the
documents are processed within that platform's infrastructure;
deployment and data-handling policies must be reviewed separately.

------------------------------------------------------------------------

## 12. Known Limitations

1.  **Text PDFs only:** scanned PDFs and image-only pages are not OCR
    processed.
2.  **No persistent index:** FAISS is built in memory and is lost when
    the process/session state is lost.
3.  **No cross-session document library:** documents are processed
    within the current Gradio session.
4.  **Basic retrieval:** dense vector similarity is used; keyword
    search, hybrid retrieval, reranking, and metadata filtering are not
    currently part of the pipeline.
5.  **Answer quality is not guaranteed:** the LLM may omit relevant
    facts, combine unrelated passages, or generate unsupported
    statements.
6.  **Basic source attribution:** sources show retrieved chunk document
    names and page ranges; they are not independently verified citations
    for every sentence.
7.  **No production evaluation:** a formal question-answer evaluation
    dataset and quality metrics have not yet been integrated.
8.  **No durable chat memory:** chat history is a UI conversation
    history and is not currently used to resolve follow-up questions in
    the retrieval pipeline.
9.  **No authentication or role-based access control:** these need to be
    designed before multi-user production deployment.
10. **Resource requirements:** model loading and inference can be slow
    on CPU-only systems and require sufficient memory.

------------------------------------------------------------------------

## 13. Future Enhancement Roadmap

The following items are possible next development stages. They are not
represented as completed features.

  -----------------------------------------------------------------------
  Area                                Potential enhancement
  ----------------------------------- -----------------------------------
  Code modularity                     Separate inference providers behind
                                      a common interface

  Inference options                   Add configurable Transformers,
                                      Ollama, OpenAI, and Gemini
                                      providers

  Retrieval quality                   Tune chunking, add hybrid search,
                                      metadata filters, and reranking

  Generation quality                  Improve prompt design, context
                                      selection, output validation, and
                                      groundedness checks

  Document support                    Add OCR and later support for
                                      tables, images, and diagrams

  Persistence                         Store indexes and metadata in a
                                      persistent vector database

  Session management                  Add durable conversation/session
                                      handling and document ownership

  Guardrails                          Add input validation,
                                      prompt-injection defenses, and
                                      output checks

  Evaluation                          Add a test question set, retrieval
                                      metrics, answer-quality evaluation,
                                      and regression tests

  Observability                       Add structured logs, latency
                                      measurements, and error monitoring

  Security                            Add authentication, authorization,
                                      retention, and deletion controls

  Deployment                          Prepare a controlled Hugging Face
                                      Spaces deployment and deployment
                                      configuration
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 14. Glossary

  -----------------------------------------------------------------------
  Term                                Meaning
  ----------------------------------- -----------------------------------
  RAG                                 Retrieval-Augmented Generation:
                                      retrieve relevant source content
                                      and provide it to a language model
                                      to help answer a question

  PDF ingestion                       Reading a PDF and extracting its
                                      text

  Chunk                               A smaller segment of document text
                                      used for retrieval

  Embedding                           A numerical vector representation
                                      of text

  Embedding model                     A model that converts text into
                                      vectors

  Vector index                        A data structure used to search
                                      vectors by similarity

  FAISS                               A library for efficient similarity
                                      search over dense vectors

  Retrieval                           Finding document chunks relevant to
                                      a user question

  Top-k                               The number of highest-ranked
                                      retrieval results returned

  LLM                                 Large Language Model, used here to
                                      generate a natural-language answer

  HLD                                 High-Level Design: the major
                                      components and how they interact

  LLD                                 Low-Level Design: module
                                      responsibilities, functions, and
                                      data structures
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 15. Contribution Guidelines

When changing the application:

1.  Keep ingestion, conversion, chunking, embeddings, vector search, and
    generation responsibilities separated.
2.  Preserve source and page metadata through every processing stage.
3.  Add or update tests when changing chunking, retrieval, or pipeline
    behavior.
4.  Avoid committing virtual environments, model caches, generated
    indexes, secrets, or private documents.
5.  Update this README when implementation behavior or configuration
    changes.
6.  Do not describe planned capabilities as available until they have
    been implemented and tested.

------------------------------------------------------------------------

## 16. Project Status

**Status:** Functional initial RAG application under active development.

The current milestone covers PDF ingestion, chunking, embedding
generation, in-memory FAISS retrieval, local LLM answer generation, and
a Gradio user interface. Production hardening, persistence, advanced
retrieval, inference-provider abstraction, evaluation, and security
controls remain future work.

------------------------------------------------------------------------

## License

No license has been selected in this repository yet. Add a `LICENSE`
file before distributing or accepting reuse of the project. Third-party
model and library licenses remain applicable independently of the
project license.
