
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# Load model once
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)

model.eval()


def generate_answer(context, question):
    prompt = f"""
    You are a precise question-answering assistant for official documents.

    Your task is to answer the question using ONLY the supplied context.

    Follow this process:

    STEP 1 - IDENTIFY
    Break the question into individual information requirements.
    Find the context passages relevant to each requirement.
    Ignore passages that discuss unrelated subjects.

    STEP 2 - EXTRACT
    For every relevant passage, identify:
    - Rules and procedures
    - Eligibility criteria
    - Responsibilities of each role
    - Dates and time periods
    - Conditions and exceptions
    - Approval authorities and approval sequence

    Do not assume that a rule applies to employee categories
    unless the context explicitly says so.

    STEP 3 - ANSWER
    Write a complete, factual answer.
    - Cover every information requirement in the question.
    - Preserve the original meaning and terminology.
    - Keep separate rules separate.
    - Include important conditions and exceptions.
    - Do not invent missing information.
    - Mention the source page number for each point.
    - If information is unavailable, explicitly say so.

    STEP 4 - VERIFY
    Before responding, check that every part of the question
    has been addressed and that every factual statement is
    supported by the context.

    If the context does not contain the answer, say:
    "I could not find the answer in the provided document."

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """

    messages = [
        {"role": "user", "content": prompt}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=600,
            do_sample=False
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return answer.strip()
