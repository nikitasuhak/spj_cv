import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset

CORPUS = "wikimedia/wikipedia"
CONFIG = "20231101.sk"
TOP_K = 3
K1 = 1.2
B = 0.75
WORD_PATTERN = re.compile(r"[^\W_]+")
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


# Príprava slov bez interpunkcie a rozdielov vo veľkosti písmen.
def tokenize(text):
    return WORD_PATTERN.findall(unicodedata.normalize("NFC", text).casefold())


def search_documents(documents, questions, top_k=TOP_K):
    # Zoznam hľadaných slov a počty ich výskytov v článkoch.
    question_terms = [set(tokenize(item["question"])) for item in questions]
    vocabulary = sorted(set().union(*question_terms))
    term_ids = {word: index for index, word in enumerate(vocabulary)}
    lengths = np.zeros(len(documents), dtype=np.int32)
    frequencies = np.zeros((len(vocabulary), len(documents)), dtype=np.int32)

    for row_number, document in enumerate(documents):
        if document["title"] != "Hlavná stránka":
            words = tokenize(document["text"])
            lengths[row_number] = len(words)
            matches = Counter(word for word in words if word in term_ids)
            for word, frequency in matches.items():
                frequencies[term_ids[word], row_number] = frequency

        if (row_number + 1) % 25_000 == 0:
            print(f"Scanned: {row_number + 1:,}/{len(documents):,}", flush=True)

    document_count = int(np.count_nonzero(lengths))
    if not document_count:
        raise ValueError("No searchable articles were found.")

    # Zriedkavé slová dostávajú vyššiu váhu, dlhé texty sa normalizujú.
    document_frequencies = np.count_nonzero(frequencies, axis=1)
    inverse_frequencies = np.log1p(
        (document_count - document_frequencies + 0.5)
        / (document_frequencies + 0.5)
    )
    average_length = lengths.sum() / document_count
    length_factor = K1 * (1 - B + B * lengths / average_length)

    # Výpočet BM25 skóre a výber najlepších článkov pre každú otázku.
    results = []
    for question, terms in zip(questions, question_terms, strict=True):
        scores = np.zeros(len(documents), dtype=np.float64)
        for word in sorted(terms):
            term_id = term_ids[word]
            counts = frequencies[term_id]
            scores += inverse_frequencies[term_id] * (
                counts * (K1 + 1) / (counts + length_factor)
            )

        ranked_rows = np.argsort(-scores, kind="stable")[:top_k]
        found = []
        for row_number in ranked_rows:
            if scores[row_number] <= 0:
                break
            document = documents[int(row_number)]
            found.append({
                "id": document["id"],
                "title": document["title"],
                "url": document["url"],
                "text": document["text"],
                "bm25_score": float(scores[row_number]),
            })

        results.append({
            "question_id": question["id"],
            "question": question["question"],
            "documents": found,
        })

    return results, document_count


if __name__ == "__main__":
    # Samostatný beh BM25 po pôvodnej kolekcii Wikimedia.
    questions = json.loads(
        (OUTPUT_DIR / "evaluation_questions.json").read_text(encoding="utf-8")
    )
    print("Loading the Slovak Wikipedia collection...", flush=True)
    documents = load_dataset(CORPUS, CONFIG, split="train")
    print(f"Rows to scan: {len(documents):,}", flush=True)
    results, document_count = search_documents(documents, questions)

    print(f"Searchable articles: {document_count:,}")
    for result in results:
        print(f"\nQuestion: {result['question']}")
        for rank, document in enumerate(result["documents"], start=1):
            print(f"  {rank}. {document['title']} | BM25 {document['bm25_score']:.4f}")
            print(f"     {document['url']}")

    # Uloženie celých nájdených článkov, skóre a odkazov.
    output = OUTPUT_DIR / "evaluation_documents.json"
    payload = {
        "corpus": CORPUS,
        "configuration": CONFIG,
        "method": "BM25",
        "article_count": document_count,
        "top_k": TOP_K,
        "results": results,
    }
    temporary_output = output.with_suffix(".json.tmp")
    temporary_output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary_output.replace(output)
    print(f"\nSaved: {output.name}")
