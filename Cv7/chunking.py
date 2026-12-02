from datasets import load_dataset

# Veľkosť úryvku a prekrytie v slovách.
CHUNK_SIZE = 150
OVERLAP = 30


def split_article(article, chunk_size, overlap):
    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    # Rozdelenie textu jedného článku na slová.
    words = article["text"].split()
    chunks = []
    step = chunk_size - overlap

    # Zostavenie úryvkov so zdrojom a pozíciou v článku.
    for start in range(0, len(words), step):
        end = min(start + chunk_size, len(words))
        chunks.append({
            "chunk_id": f"{article['id']}:{len(chunks) + 1}",
            "document_id": article["id"],
            "title": article["title"],
            "url": article["url"],
            "first_word": start + 1,
            "last_word": end,
            "text": " ".join(words[start:end]),
        })
        if end == len(words):
            break

    return chunks


if __name__ == "__main__":
    # Ukážka rozdelenia jedného článku a kontrola prekrytia.
    articles = load_dataset(
        "wikimedia/wikipedia", "20231101.sk", split="train", streaming=True
    )
    article = next(
        row for row in articles
        if row["title"] != "Hlavná stránka"
        and not row["text"].lstrip().startswith(("<", "{|", "{{"))
        and len(row["text"].split()) > CHUNK_SIZE
    )
    chunks = split_article(article, CHUNK_SIZE, OVERLAP)

    print("Article:", article["title"])
    print("Source:", article["url"])
    print("Total chunks:", len(chunks))

    for chunk in chunks[:2]:
        print()
        print("Chunk:", chunk["chunk_id"])
        print(f"Words: {chunk['first_word']}-{chunk['last_word']}")
        print("Preview:", chunk["text"][:250])

    overlap_matches = (
        chunks[0]["text"].split()[-OVERLAP:]
        == chunks[1]["text"].split()[:OVERLAP]
    )
    print()
    print("Overlap matches:", overlap_matches)
