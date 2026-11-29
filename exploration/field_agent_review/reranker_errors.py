"""A web page to review where each reranker goes wrong on the 125 semantic test questions.

Both rerankers read the same pool (gte top 50 ∪ BM25 top 50, the cross-encoder's planned
setting). For every question: whether search put the expected document in the pool, where the
cross-encoder and LateOn each ranked it, and both top 10s side by side with Gemini's "does this
document answer the question?" rating (cached; top 5 of each are rated). Notes are saved to
`reranker_errors_notes.json`.

Reads `data/test_pool.json`, `data/test_ranks.json` and the shared rating cache
(exploration/question_ambiguity). Nothing is paid for.

Usage: uv run python exploration/field_agent_review/reranker_errors.py [PORT]
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sqlmodel import Session

sys.path.insert(0, str(Path(__file__).parents[1] / "question_ambiguity"))
from answers import RatingCache  # noqa: E402

from train_rag.data_loaders import EnterpriseRagBenchLoader  # noqa: E402
from train_rag.database import get_engine  # noqa: E402
from train_rag.models import QuestionType  # noqa: E402
from train_rag.processing.normalize import normalize_content  # noqa: E402
from train_rag.repository.document import ids_of_doc_ids, load_documents  # noqa: E402
from train_rag.repository.question import load_questions  # noqa: E402

HERE = Path(__file__).parent
DATA = HERE / "data"
PAGE = HERE / "reranker_errors.html"
NOTES = HERE / "reranker_errors_notes.json"
POOL_DEPTH = 50  # per search: the cross-encoder's planned 50 + 50
TOP = 5  # a reranker is right when the expected document is in its top 5
SHOWN = 10

Record = dict[str, Any]


def rank_of(expected: list[str], ranking: list[str]) -> int | None:
    """Find the best rank (1-based) of any expected document in a ranking.

    Args:
        expected: The expected doc ids.
        ranking: Doc ids, best first.

    Returns:
        The rank, or None when none is there.
    """
    ranks = [ranking.index(doc_id) + 1 for doc_id in expected if doc_id in ranking]

    return min(ranks) if ranks else None


def group_of(in_pool: bool, ce_rank: int | None, late_rank: int | None) -> str:
    """Name the error group of one question.

    Args:
        in_pool: Whether search put an expected document in the pool.
        ce_rank: The cross-encoder's rank of it.
        late_rank: LateOn's rank of it.

    Returns:
        One of "not_in_pool", "both", "lateon", "ce", "none".
    """
    if not in_pool:
        return "not_in_pool"
    ce_ok = ce_rank is not None and ce_rank <= TOP
    late_ok = late_rank is not None and late_rank <= TOP
    if not ce_ok and not late_ok:
        return "both"
    if not late_ok:
        return "lateon"

    return "ce" if not ce_ok else "none"


def answered(order: list[str], expected: list[str], ratings: dict[str, Record]) -> bool:
    """Tell whether a top 5 holds the expected document or one Gemini rated "full".

    Args:
        order: Doc ids, best first.
        expected: The expected doc ids.
        ratings: Gemini's ratings by doc id.

    Returns:
        True when the top 5 answers the question.
    """
    return any(d in expected or ratings.get(d, {}).get("coverage") == "full" for d in order[:TOP])


LABELS = {
    "not_in_pool": "search missed it",
    "both": "both rerankers wrong",
    "lateon": "only LateOn wrong",
    "ce": "only the cross-encoder wrong",
    "none": "both right",
}


def load() -> tuple[list[Record], dict[str, Record], dict[str, str], dict[str, str]]:
    """Build every question's case and load the documents the page shows.

    Returns:
        Summaries, details, document names and document texts.
    """
    pools = json.loads((DATA / "test_pool.json").read_text())
    ranks = json.loads((DATA / "test_ranks.json").read_text())
    dataset = EnterpriseRagBenchLoader.name
    with Session(get_engine()) as session:
        questions = {q.id: q for q in load_questions(session, dataset, QuestionType.SEMANTIC, None)}
        orders: dict[str, tuple[list[str], list[str], set[str]]] = {}
        doc_ids: set[str] = set()
        for qid, entry in pools.items():
            pool = set(ranks[qid]["gte"][:POOL_DEPTH]) | set(ranks[qid]["bm25"][:POOL_DEPTH])
            # ties keep the pool's order, as in funnel.py (LateOn's fp16 scores tie a lot)
            in_order = [d for d in entry["pool"] if d in pool]
            ce = sorted(in_order, key=entry["ce"].get, reverse=True)
            late = sorted(in_order, key=entry["lateon"].get, reverse=True)
            orders[qid] = (ce, late, pool)
            doc_ids |= {*questions[qid].expected_doc_ids, *ce[:SHOWN], *late[:SHOWN]}
        ids = ids_of_doc_ids(session, dataset, sorted(doc_ids))
        documents = {d.doc_id: d for d in load_documents(session, sorted(ids))}

    cache = RatingCache()
    summaries, details = [], {}
    for qid, (ce, late, pool) in sorted(orders.items()):
        question = questions[qid]
        expected = question.expected_doc_ids
        ce_rank, late_rank = rank_of(expected, ce), rank_of(expected, late)
        in_pool = bool(set(expected) & pool)
        group = group_of(in_pool, ce_rank, late_rank)
        ratings = {}
        for doc_id in {*ce[:SHOWN], *late[:SHOWN], *expected}:
            if doc_id in documents:
                rating = cache.rating(question.text, documents[doc_id])
                if rating is not None:
                    ratings[doc_id] = rating.model_dump()

        summary = {
            "id": qid,
            "group": group,
            "label": LABELS[group],
            "ce_answered": answered(ce, expected, ratings),
            "late_answered": answered(late, expected, ratings),
            "source": question.source_types[0].value,
            "ce_rank": ce_rank,
            "late_rank": late_rank,
            "gte_rank": rank_of(expected, ranks[qid]["gte"]),
            "bm25_rank": rank_of(expected, ranks[qid]["bm25"]),
            "pool": len(pool),
        }
        summaries.append(summary)
        entry = pools[qid]
        details[qid] = {
            **summary,
            "question": question.text,
            "gold_answer": question.gold_answer,
            "expected": expected,
            "ce": [[d, entry["ce"][d]] for d in ce[:SHOWN]],
            "lateon": [[d, entry["lateon"][d]] for d in late[:SHOWN]],
            "ties": {
                name: {
                    d: sum(1 for x in pool if entry[name][x] == entry[name][d]) - 1
                    for d in order[:SHOWN]
                }
                for name, order in (("ce", ce), ("lateon", late))
            },
            "expected_scores": {
                d: {"ce": entry["ce"].get(d), "lateon": entry["lateon"].get(d)} for d in expected
            },
            "ratings": ratings,
        }

    names = {}
    for doc_id in doc_ids:
        doc = documents.get(doc_id)
        names[doc_id] = (
            f"[{doc.source_type}] {doc.title.splitlines()[0]}" if doc else "unknown document"
        )
    texts = {doc_id: normalize_content(doc.content) for doc_id, doc in documents.items()}

    return summaries, details, names, texts


class Note(BaseModel):
    """A review note on one question."""

    text: str


def load_notes() -> dict[str, dict[str, str]]:
    """Read every saved review note.

    Returns:
        Notes keyed by question id.
    """
    return json.loads(NOTES.read_text()) if NOTES.exists() else {}


SUMMARIES, DETAILS, NAMES, TEXTS = load()
app = FastAPI()


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Serve the page."""
    return PAGE.read_text()


@app.get("/api/cases")
def list_cases() -> list[Record]:
    """List every question, for the side list."""
    return SUMMARIES


@app.get("/api/case/{qid}")
def case(qid: str) -> Record:
    """Return everything about one question, with document names."""
    if qid not in DETAILS:
        raise HTTPException(404, f"no question {qid}")
    detail = DETAILS[qid]
    shown = {*detail["expected"], *(d for d, _ in detail["ce"]), *(d for d, _ in detail["lateon"])}

    return {**detail, "names": {d: NAMES.get(d, d) for d in shown}}


@app.get("/api/doc/{doc_id}")
def document(doc_id: str) -> dict[str, str]:
    """Return one document's full normalized text."""
    if doc_id not in TEXTS:
        raise HTTPException(404, f"no document {doc_id}")

    return {"text": TEXTS[doc_id]}


@app.get("/api/notes")
def notes() -> dict[str, dict[str, str]]:
    """Return every saved note."""
    return load_notes()


@app.put("/api/note/{qid}")
def save_note(qid: str, note: Note) -> dict[str, str]:
    """Save one question's note; an empty note removes it."""
    if qid not in DETAILS:
        raise HTTPException(404, f"no question {qid}")
    saved = load_notes()
    text = note.text.strip()
    if text:
        saved[qid] = {"text": text, "updated": datetime.now(UTC).isoformat(timespec="seconds")}
    else:
        saved.pop(qid, None)
    partial = NOTES.with_suffix(".json.tmp")
    partial.write_text(json.dumps(dict(sorted(saved.items())), indent=1, ensure_ascii=False))
    partial.replace(NOTES)

    return saved.get(qid, {"text": "", "updated": ""})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8769
    print(f"Reranker errors: http://localhost:{port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
