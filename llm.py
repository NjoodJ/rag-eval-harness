import os

from dotenv import load_dotenv

from config import OPENAI_BASE_URL, OPENAI_MODEL
from metrics import normalize


load_dotenv(override=True)


def mock_answer(question: str, context: str) -> str:
    question_tokens = set(normalize(question).split())
    best, best_overlap = "", 0
    for sentence in context.split(". "):
        overlap = len(question_tokens & set(normalize(sentence).split()))
        if overlap > best_overlap:
            best, best_overlap = sentence, overlap
    return best.strip() if best_overlap >= 3 else "I don't know."


def run_text_llm(system_prompt: str, question: str, context: str) -> str:
    if os.getenv("MOCK_MODE", "false").lower() == "true":
        return mock_answer(question, context)

    from openai import OpenAI

    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
        base_url=os.getenv("OPENAI_BASE_URL", OPENAI_BASE_URL),
    )

    try:
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", OPENAI_MODEL),
            temperature=0.0,
            max_tokens=64,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"},
            ],
        )
    except Exception as exc:
        return f"ERROR: {exc}"

    return (response.choices[0].message.content or "").strip()
