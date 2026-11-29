"""Free check: does the best passage show the deciding fact more often than the text's start?

For each of the 125 semantic test questions, the expected document's card text is built two
ways: the first 300 characters (today's cards) and the passage `BestPassages` picks for the
question (`field-agent-passages`). A card "shows the fact" when it contains a token of the
gold answer that has a digit (a number, date, version, amount), years left out. Questions
whose gold answer has no such token are skipped. Local GPU, no Gemini.

Usage: uv run python exploration/field_agent_review/passage_check.py
"""

import re

from sqlmodel import Session

from train_rag.data_loaders import EnterpriseRagBenchLoader
from train_rag.database import get_engine
from train_rag.embedder import FineTunedGteEmbedder
from train_rag.evaluation.field_agent.cards import snippet
from train_rag.evaluation.field_agent.passages import BestPassages
from train_rag.models import QuestionType
from train_rag.processing.normalize import normalize_content
from train_rag.progress.recorder import RunProgress
from train_rag.repository.document import ids_of_doc_ids, load_documents
from train_rag.repository.question import load_questions

YEARS = {"2024", "2025", "2026", "2027"}
FACT = re.compile(r"[A-Za-z0-9_.\-$%]*\d[A-Za-z0-9_.\-$%]*")


def facts_of(answer: str) -> list[str]:
    """Find the gold answer's tokens with a digit, years left out.

    Args:
        answer: The gold answer.

    Returns:
        The tokens, at least two characters long.
    """
    return [t.strip(".") for t in FACT.findall(answer) if len(t) >= 2 and t not in YEARS]


def main() -> None:
    """Compare the two card texts on every question and print the counts and examples."""
    dataset = EnterpriseRagBenchLoader.name
    with Session(get_engine()) as session:
        questions = load_questions(session, dataset, QuestionType.SEMANTIC, None)
        wanted = sorted({q.expected_doc_ids[0] for q in questions})
        ids = ids_of_doc_ids(session, dataset, wanted)
        documents = {d.doc_id: d for d in load_documents(session, sorted(ids))}

    picker = BestPassages(FineTunedGteEmbedder(batch_size=32))
    counted = start_shows = best_shows = 0
    gained, lost = [], []
    title = "passage check: best passage vs text start (125 test questions)"
    with RunProgress(get_engine(), title, len(questions), unit="questions") as progress:
        for question in questions:
            progress.advance("picking passages", 1)
            document = documents.get(question.expected_doc_ids[0])
            facts = facts_of(question.gold_answer)
            if document is None or not facts:
                continue
            text = f"{document.title}\n\n{normalize_content(document.content)}"
            start = snippet(text)
            best = picker.pick(question.text, [text])[0]
            in_start = any(fact in start for fact in facts)
            in_best = any(fact in best for fact in facts)
            counted += 1
            start_shows += in_start
            best_shows += in_best
            if in_best and not in_start:
                gained.append((question, facts, start, best))
            if in_start and not in_best:
                lost.append(question.id)

    print(f"questions with a fact in the gold answer: {counted} of {len(questions)}")
    print(f"card shows the fact: first 300 chars {start_shows} ({start_shows / counted:.0%})")
    print(f"                     best passage    {best_shows} ({best_shows / counted:.0%})")
    print(f"only the passage shows it: {len(gained)}; only the start shows it: {len(lost)}")
    for question, facts, start, best in gained[:3]:
        print(f"\n{question.id}: {question.text[:110]}\n  facts {facts[:3]}")
        print(f"  START: {start[:140]}\n  BEST:  {best}")


if __name__ == "__main__":
    main()
