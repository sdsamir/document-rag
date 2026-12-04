
import gradio as gr

from rag_pipeline import process_documents, ask_question


# --------------------------------------------------
# 1. Process uploaded PDF documents
# --------------------------------------------------

def process_uploaded_documents(pdf_paths):

    if not pdf_paths:
        return "Please upload at least one PDF.", None

    try:
        pipeline = process_documents(pdf_paths)

        status = (
            f"Processing completed successfully!\n\n"
            f"Documents: {pipeline['document_count']}\n"
            f"Chunks created: {pipeline['chunk_count']}\n\n"
            f"You can now ask questions."
        )

        return status, pipeline

    except Exception as e:
        return f"Document processing failed: {str(e)}", None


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

    except Exception as e:

        history.append({
            "role": "user",
            "content": message
        })

        history.append({
            "role": "assistant",
            "content": f"Error generating answer: {str(e)}"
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

with gr.Blocks(title="Document RAG Application") as demo:

    gr.Markdown("# Document RAG Application")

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

demo.launch()


"""
from rag_pipeline import process_documents, ask_question

pdf_path = "C:/4. Engineering/7, Gen Ai/gen-ai-projects/document-rag/test/test_data/documents/iso27001.pdf"

pipeline = process_documents([pdf_path])

print("Documents:", pipeline["document_count"])
print("Chunks:", pipeline["chunk_count"])

result = ask_question(
    pipeline,
    "What are the requirements for access control?"
)

print("\nRETRIEVED CHUNKS:")

for i, item in enumerate(result["retrieved_chunks"], start=1):
    document = item["document"]

    print(f"\n--- Chunk {i} ---")
    print("Score:", item["score"])
    print("Pages:", document.metadata["start_page"],
          "-", document.metadata["end_page"])
    print(document.page_content)

print("\nANSWER:")
print(result["answer"])

print("\nSOURCES:")
for source in result["sources"]:
    print(source)
    
"""
