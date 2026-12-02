import json
from pathlib import Path

import numpy as np
import ollama

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
INDEX_PATH = OUTPUT_DIR / "esperanto_embeddings.json"
TOP_K = 3
EXAMPLE_QUESTION = "V ktorom roku zverejnil L. L. Zamenhof základy esperanta?"


# Príprava vektorov všetkých úryvkov v indexe.
def retrieve_chunks(question, index, k=TOP_K):
    chunks = index["chunks"]
    vectors = np.asarray([chunk["embedding"] for chunk in chunks], dtype=np.float32)

    # Prevod otázky na vektor tým istým modelom.
    response = ollama.embed(model=index["model"], input=question)
    query_vector = np.asarray(response.embeddings[0], dtype=np.float32)

    # Kosínusová podobnosť a výber najlepších výsledkov.
    chunk_norms = np.linalg.norm(vectors, axis=1)
    query_norm = np.linalg.norm(query_vector)
    scores = (vectors @ query_vector) / (chunk_norms * query_norm)
    top_indices = np.argsort(-scores, kind="stable")[:k]

    return [(chunks[i], float(scores[i])) for i in top_indices]


if __name__ == "__main__":
    # Vyhľadanie a výpis úryvkov z článku Esperanto.
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    question = input("Question (Enter = example): ").strip() or EXAMPLE_QUESTION
    print("Searching for:", question, flush=True)

    for rank, (chunk, score) in enumerate(retrieve_chunks(question, index), start=1):
        print()
        print(f"Result {rank} | Chunk {chunk['chunk_id']} | Similarity {score:.4f}")
        print("Article:", chunk["title"])
        print("Source:", chunk["url"])
        print("Text:", chunk["text"])
