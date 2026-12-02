# Cvičenie 7: RAG

V tomto projekte vyhľadávam úryvky zo slovenskej Wikipédie a používam ich ako kontext pre jazykový model. Na piatich otázkach zo skquad porovnávam RAG, vyhľadávanie celých článkov cez BM25 a odpovede rovnakého modelu bez kontextu.

## Spustenie

Pri prvom spustení vytvorím prostredie s Pythonom 3.12 a v spustenej Ollame pripravím oba modely.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull bge-m3
ollama pull qwen2.5:3b
```

Z koreňového adresára projektu spustím `.\run.cmd eval` pre celé porovnanie, `.\run.cmd search` pre výpis troch úryvkov z článku Esperanto alebo `.\run.cmd answer` pre odpoveď RAG na otázku k tomuto článku. Výsledok porovnania sa uloží do `output/fixed_evaluation_results.json`.

## Súbory

| Súbor | Úloha |
| --- | --- |
| `RAG.py` | Spustí finálne porovnanie na pevnej kolekcii. |
| `chunking.py`, `embeddings.py`, `retrieval.py` | Rozdelia články na úryvky, vytvoria vektory a vyhľadajú najpodobnejšie úryvky. |
| `instructions.py` | Obsahuje spoločný model a systémové pokyny pre oba režimy. |
| `llm_rag.py`, `llm_no_rag.py` | Získajú odpoveď modelu s vyhľadaným kontextom a bez neho. |
| `questions.py`, `document_search.py` | Vyberú otázky zo skquad a vyhľadajú celé články metódou BM25. |
| `run.cmd`, `requirements.txt`, `.gitignore` | Krátke príkazy na spustenie, verzie knižníc a pravidlá pre Git. |
| `output/` | Uložená kolekcia, otázky, výsledky BM25, ukážkové vektory a výsledky oboch pokusov. |

V `output/` sú texty článkov v `collection.json`, otázky a referencie v `evaluation_questions.json` a pôvodný výber článkov BM25 v `evaluation_documents.json`. Súbor `esperanto_embeddings.json` je index pre ukážku. Výstupy staršieho a finálneho pokusu sú v `evaluation_results.json` a `fixed_evaluation_results.json`.

## Dáta a nastavenia

Zadaný [`PiotrSty/skwiki-slovak`](https://huggingface.co/datasets/PiotrSty/skwiki-slovak) sa mi nepodarilo načítať. Použil som preto slovenskú konfiguráciu [`wikimedia/wikipedia` (`20231101.sk`)](https://huggingface.co/datasets/wikimedia/wikipedia). Kolekcia obsahuje päť referenčných článkov a dvanásť ďalších článkov z výsledkov BM25. Zaradenie referenčných článkov vopred znamená, že výsledok opisuje túto výberovú kolekciu. Zdroje jednotlivých článkov sú uvedené pri ich záznamoch.

Každý článok som spracoval samostatne. Získal som 70 úryvkov s dĺžkou najviac 150 slov a prekrytím 30 slov. BM25 vyberá tri celé články podľa zhody slov. Model `bge-m3` vytvára vektory úryvkov a otázok. Pre každú otázku vyberám tri úryvky s najvyššou kosínusovou podobnosťou. Qwen2.5-3B-Instruct (`qwen2.5:3b`, 3,09 miliardy parametrov) odpovedá v oboch režimoch. V režime RAG dostane úryvky a pokyn priznať, keď v nich odpoveď chýba.

BM25 našiel článok s odpoveďou pri 4 z 5 otázok. RAG mal 3 plne správne odpovede podložené úryvkami a jednu čiastočne správnu odpoveď. Samostatný model bez kontextu nemal zhodu s referenčnou odpoveďou ani pri jednej z piatich otázok.
