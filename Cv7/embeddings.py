import json
from pathlib import Path

import ollama
from datasets import load_dataset

from chunking import CHUNK_SIZE, OVERLAP, split_article

EMBEDDING_MODEL = "bge-m3"
BATCH_SIZE = 8
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


# Overenie presnej verzie modelu použitej pri vyhodnotení.
def embedding_model_digest(model):
    tagged_name = model if ":" in model else f"{model}:latest"
    for installed in ollama.list().models:
        if installed.model == tagged_name and installed.digest:
            return installed.digest
    raise SystemExit(f"Embedding model {tagged_name} is unavailable in Ollama.")


# Prevod textov úryvkov na vektory po dávkach.
def embed_chunks(chunks):
    records = []
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        response = ollama.embed(
            model=EMBEDDING_MODEL,
            input=[chunk["text"] for chunk in batch],
            truncate=False,
        )

        # Vektor uložíme spolu s textom a jeho zdrojom.
        for chunk, vector in zip(batch, response.embeddings, strict=True):
            records.append({**chunk, "embedding": vector})

        print(f"Embedded: {len(records)}/{len(chunks)}", flush=True)

    return records


if __name__ == "__main__":
    # Vytvorenie ukážkového indexu pre článok Esperanto.
    articles = load_dataset(
        "wikimedia/wikipedia", "20231101.sk", split="train", streaming=True
    )
    article = next(row for row in articles if row["id"] == "603")
    chunks = split_article(article, CHUNK_SIZE, OVERLAP)
    print("Article:", article["title"], flush=True)

    records = embed_chunks(chunks)
    OUTPUT_DIR.mkdir(exist_ok=True)
    output = OUTPUT_DIR / "esperanto_embeddings.json"
    index = {"model": EMBEDDING_MODEL, "chunks": records}
    output.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")

    print("Dimensions:", len(records[0]["embedding"]))
    print("Saved:", output.name)
