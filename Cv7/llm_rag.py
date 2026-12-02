import json

import ollama

from instructions import LLM_MODEL, SYSTEM_PROMPT
from retrieval import EXAMPLE_QUESTION, INDEX_PATH, retrieve_chunks


def generate_answer(question, results):
    # Spojenie vyhľadaných úryvkov do kontextu.
    context = "\n\n".join(
        f"[{chunk['chunk_id']}] {chunk['title']}\n{chunk['text']}"
        for chunk, _score in results
    )
    # Odoslanie inštrukcie, kontextu a otázky do Ollamy.
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Úryvky:\n{context}\n\nOtázka: {question}"},
        ],
        options={"temperature": 0},
    )
    return response.message.content.strip()


if __name__ == "__main__":
    # Interaktívna otázka k článku Esperanto.
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    question = input("Question (Enter = example): ").strip() or EXAMPLE_QUESTION
    results = retrieve_chunks(question, index)

    print("Question:", question)
    print("Chunks sent to the model:")
    for chunk, score in results:
        print(f"{chunk['chunk_id']} | {score:.4f} | {chunk['url']}")

    print("Generating answer...", flush=True)
    print("RAG answer:", generate_answer(question, results))
