import json
import unicodedata
from pathlib import Path

from chunking import CHUNK_SIZE, OVERLAP, split_article
from document_search import search_documents
from embeddings import EMBEDDING_MODEL, embed_chunks, embedding_model_digest
from instructions import LLM_MODEL
from llm_no_rag import generate_without_context
from llm_rag import generate_answer
from retrieval import TOP_K, retrieve_chunks

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


# Porovnanie názvov článkov bez ohľadu na veľkosť písmen.
def title_key(title):
    return unicodedata.normalize("NFC", title).casefold()


def main():
    # Načítanie piatich otázok a pevnej kolekcie 17 článkov.
    questions = json.loads(
        (OUTPUT_DIR / "evaluation_questions.json").read_text(encoding="utf-8")
    )
    collection = json.loads((OUTPUT_DIR / "collection.json").read_text(encoding="utf-8"))
    articles = collection["articles"]

    # Rozdelenie každého článku samostatne a vytvorenie úryvkov.
    chunks = [
        chunk
        for article in articles
        for chunk in split_article(article, CHUNK_SIZE, OVERLAP)
    ]
    print(f"Fixed collection: {len(articles)} articles, {len(chunks)} chunks", flush=True)
    # BM25 pre celé články a vektory pre všetky úryvky tej istej kolekcie.
    queries = [{"id": row["id"], "question": row["question"]} for row in questions]
    document_results, article_count = search_documents(articles, queries, top_k=TOP_K)
    model_digest = embedding_model_digest(EMBEDDING_MODEL)
    index = {"model": EMBEDDING_MODEL, "chunks": embed_chunks(chunks)}

    results = []
    for number, (question, document_result) in enumerate(
        zip(questions, document_results, strict=True), start=1
    ):
        text = question["question"]
        print(f"\n{number}/{len(questions)}. {text}", flush=True)
        hits = retrieve_chunks(text, index, k=TOP_K)
        for chunk, score in hits:
            print(f"{chunk['chunk_id']} | {score:.4f} | {chunk['title']}")
            print(chunk["url"])
            print(chunk["text"])
        # Dve požiadavky na rovnaký jazykový model.
        rag_answer = generate_answer(text, hits)
        llm_answer = generate_without_context(text)

        reference_title = question["reference_title"]
        reference_rank = next(
            (
                rank
                for rank, article in enumerate(document_result["documents"], start=1)
                if title_key(article["title"]) == title_key(reference_title)
            ),
            None,
        )
        print("Reference:", " / ".join(question["reference_answers"]))
        print("BM25 reference title rank:", reference_rank or "outside top results")
        print("RAG answer:", rag_answer)
        print("LLM-only answer:", llm_answer, flush=True)

        results.append({
            "question_id": question["id"],
            "question": text,
            "reference_answers": question["reference_answers"],
            "reference_title": reference_title,
            "bm25_reference_title_rank": reference_rank,
            "bm25_documents": document_result["documents"],
            "rag_chunks": [
                {
                    **{key: value for key, value in chunk.items() if key != "embedding"},
                    "similarity": score,
                }
                for chunk, score in hits
            ],
            "rag_answer": rag_answer,
            "llm_only_answer": llm_answer,
        })

    # Uloženie zdrojov, referencií a odpovedí pre neskoršiu kontrolu.
    reference_keys = {title_key(row["reference_title"]) for row in questions}
    report = {
        "question_dataset": "TUKE-DeutscheTelekom/skquad",
        "question_split": "validation",
        "corpus": collection["corpus"],
        "corpus_configuration": collection["corpus_configuration"],
        "corpus_revision": collection["corpus_revision"],
        "collection_selection": collection["collection_selection"],
        "collection": [
            {
                "id": article["id"],
                "title": article["title"],
                "url": article["url"],
                "is_reference_article": title_key(article["title"]) in reference_keys,
            }
            for article in articles
        ],
        "bm25_article_count": article_count,
        "rag_candidate_scope": "All chunks in the fixed collection",
        "rag_chunk_count": len(chunks),
        "bm25_top_k": TOP_K,
        "rag_top_k": TOP_K,
        "chunk_size_words": CHUNK_SIZE,
        "overlap_words": OVERLAP,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_model_digest": model_digest,
        "generative_model": LLM_MODEL,
        "results": results,
    }
    path = OUTPUT_DIR / "fixed_evaluation_results.json"
    temporary_output = path.with_suffix(".json.tmp")
    temporary_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary_output.replace(path)
    print(f"\nSaved: {path}", flush=True)


if __name__ == "__main__":
    main()
