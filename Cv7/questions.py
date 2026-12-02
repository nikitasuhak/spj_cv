import json
from pathlib import Path

from datasets import load_dataset

QUESTION_COUNT = 5
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT = OUTPUT_DIR / "evaluation_questions.json"


# Vyberieme zodpovedateľné otázky z rôznych článkov.
def select_questions(rows, count):
    questions = []
    used_titles = set()

    for row in rows:
        title = row["title"]
        references = [answer for answer in row["answers"]["text"] if answer.strip()]
        if not title or not references or title in used_titles:
            continue

        questions.append({
            "id": row["id"],
            "question": row["question"],
            "reference_answers": references,
            "reference_title": title,
        })
        used_titles.add(title)

        if len(questions) == count:
            return questions

    raise ValueError(f"Only {len(questions)} suitable questions found.")


if __name__ == "__main__":
    # Načítanie overovacej časti skquad s pevným semenom miešania.
    rows = load_dataset(
        "TUKE-DeutscheTelekom/skquad", split="validation", streaming=True
    ).shuffle(seed=42, buffer_size=1000)
    questions = select_questions(rows, QUESTION_COUNT)
    # Uloženie otázok a referenčných odpovedí do adresára output.
    OUTPUT_DIR.mkdir(exist_ok=True)
    OUTPUT.write_text(
        json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for number, item in enumerate(questions, start=1):
        print(f"{number}. {item['question']}")
        print("   Reference:", " / ".join(item["reference_answers"]))

    print("Saved:", OUTPUT.name)
