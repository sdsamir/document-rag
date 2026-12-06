import gradio as gr
from rag_pipeline import process_documents, ask_question
from config import MAX_DOCUMENT_FILES
from logging_config import get_logger

logger = get_logger(__name__)


# --------------------------------------------------
# 1. Process uploaded PDF documents
# --------------------------------------------------

def process_uploaded_documents(pdf_paths):

    if not pdf_paths:
        return "Please upload at least one PDF.", None

    if len(pdf_paths) > MAX_DOCUMENT_FILES:
        logger.warning(
            "Document upload rejected | file_count=%d",
            len(pdf_paths)
        )

        return (
            f"You can upload a maximum of "
            f"{MAX_DOCUMENT_FILES} PDF files at a time.",
            None
        )

    try:
        logger.info(
            "Document processing started | file_count=%d",
            len(pdf_paths)
        )

        pipeline = process_documents(pdf_paths)

        logger.info(
            "Document processing completed | documents=%d | chunks=%d",
            pipeline["document_count"],
            pipeline["chunk_count"]
        )

        status = (
            f"Processing completed successfully!\n\n"
            f"Documents: {pipeline['document_count']}\n"
            f"Chunks created: {pipeline['chunk_count']}\n\n"
            f"You can now ask questions."
        )

        return status, pipeline

    except ValueError as e:
        logger.warning("Document validation failed: %s", e)
        return f"Document processing failed: {str(e)}", None

    except Exception:
        logger.exception("Unexpected document processing failure")

        return (
            "Document processing failed due to an unexpected error. "
            "Please try again.",
            None
        )


# --------------------------------------------------
# 2. Handle user questions
# --------------------------------------------------

def chat_with_documents(message, history, pipeline):

    history = history or []

    if not message or not message.strip():
        return history, ""

    if pipeline is None:
        history.append({
            "role": "user",
            "content": message
        })
        history.append({
            "role": "assistant",
            "content": "Please upload and process PDF documents first."
        })
        return history, ""

    try:
        result = ask_question(pipeline, message)
        answer = result["answer"]

        # Append source information
        if result["sources"]:
            answer += "\n\n---\n**Sources:**\n"

            for source in result["sources"]:
                answer += (
                    f"\n- {source['document']} "
                    f"(Pages {source['start_page']}"
                    f"-{source['end_page']})"
                )

        history.append({
            "role": "user",
            "content": message
        })

        history.append({
            "role": "assistant",
            "content": answer
        })
        return history, ""

    except ValueError as e:

        logger.warning("Question validation failed: %s", e)
        history.append({
            "role": "user",
            "content": message
        })
        history.append({
            "role": "assistant",
            "content": str(e)
        })
        return history, ""

    except Exception:
        logger.exception("Unexpected question processing failure")
        history.append({
            "role": "user",
            "content": message
        })
        history.append({
            "role": "assistant",
            "content": (
                "An unexpected error occurred while generating "
                "the answer. Please try again."
            )
        })
        return history, ""


# --------------------------------------------------
# 3. Clear current session
# --------------------------------------------------

def clear_session():

    return (
        None,       # File upload
        None,       # Pipeline state
        [],         # Chat history
        "Session cleared. Upload PDFs to start again."
    )


# --------------------------------------------------
# 4. Gradio UI
# --------------------------------------------------

with gr.Blocks(title="Ask Your Doc | Beta | 1.0") as demo:

    gr.Markdown("# Ask Your Doc | Beta | 1.0")

    gr.Markdown(
        "Upload PDF documents, process them, "
        "and ask questions using Retrieval-Augmented Generation."
    )

    # Store the processed RAG pipeline in the session
    pipeline_state = gr.State(value=None)

    # Document upload section
    with gr.Group():

        gr.Markdown("### 1. Upload Documents")

        file_input = gr.File(
            label="Upload PDF Documents",
            file_types=[".pdf"],
            file_count="multiple",
            type="filepath"
        )

        with gr.Row():
            process_btn = gr.Button(
                "Process Documents",
                variant="primary"
            )

            clear_btn = gr.Button("Clear Session")

        status_output = gr.Textbox(
            label="Processing Status",
            lines=4,
            interactive=False
        )

    # Chat section
    with gr.Group():

        gr.Markdown("### 2. Ask Questions")

        chatbot = gr.Chatbot(
            label="Document Conversation",
            height=450
        )

        with gr.Row():

            message_input = gr.Textbox(
                placeholder="Ask a question about your documents...",
                label="Your Question",
                scale=8,
                lines=2
            )

            submit_btn = gr.Button(
                "Send",
                variant="primary",
                scale=1
            )

    # Process documents
    process_btn.click(
        fn=process_uploaded_documents,
        inputs=[file_input],
        outputs=[status_output, pipeline_state]
    )

    # Submit question using button
    submit_btn.click(
        fn=chat_with_documents,
        inputs=[message_input, chatbot, pipeline_state],
        outputs=[chatbot, message_input]
    )

    # Submit question using Enter
    message_input.submit(
        fn=chat_with_documents,
        inputs=[message_input, chatbot, pipeline_state],
        outputs=[chatbot, message_input]
    )

    # Clear session
    clear_btn.click(
        fn=clear_session,
        inputs=[],
        outputs=[
            file_input,
            pipeline_state,
            chatbot,
            status_output
        ]
    )


# --------------------------------------------------
# 5. Launch application
# --------------------------------------------------

logger.info("Document RAG application starting")
demo.launch()