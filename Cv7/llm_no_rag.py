import ollama

from instructions import LLM_MODEL, NO_CONTEXT_PROMPT
from retrieval import EXAMPLE_QUESTION


# Odoslanie otázky do rovnakého modelu bez úryvkov.
def generate_without_context(question):
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": NO_CONTEXT_PROMPT},
            {"role": "user", "content": question},
        ],
        options={"temperature": 0},
    )
    return response.message.content.strip()


if __name__ == "__main__":
    # Samostatná ukážka odpovede na pripravenú otázku.
    print("Model:", LLM_MODEL)
    print("Question:", EXAMPLE_QUESTION)
    print("Generating answer without context...", flush=True)
    print("LLM answer:", generate_without_context(EXAMPLE_QUESTION))
