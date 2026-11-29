"""Cross-encoder gate, step 4: confirm the dev rule once on the 125 semantic test questions.

The rule was fixed on the dev reranking set before this run (analyse.py, 29 Nov): send a
question to the cross-encoder when **5 or more documents score within 2/64 of LateOn's
best** (the "crowd"); otherwise keep LateOn's top 5. Nothing is tuned here.

Inputs, all saved (no model runs): `field_agent_review/data/test_pool.json` (each question's
100+100 pool in fused order, LateOn's and the cross-encoder's score of every pool document)
and the shared Gemini rating cache (`question_ambiguity/rating_cache.json`). LateOn's ties
are broken in pool order, as production sorts. The cross-encoder route is "LateOn top 30 →
cross-encoder".

Printed: the outcome counts (both, fix, break, neither), never / always / perfect gate, the
rule's result, the anchors (LateOn strict R@5 43.2% and top 30 → cross-encoder 60.8%, the
26 Nov funnel), and the pairs without a rating (counted as not answering).

Run from the repo root:
    uv run python exploration/cross_encoder_gate/test_check.py
"""

import json
import sys
from pathlib import Path

from sqlmodel import Session

from train_rag.data_loaders import EnterpriseRagBenchLoader
from train_rag.database import get_engine
from train_rag.models import QuestionType
from train_rag.repository.document import ids_of_doc_ids, load_documents
from train_rag.repository.question import load_questions

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "question_ambiguity"))
from answers import RatingCache  # noqa: E402

POOLS = HERE.parent / "field_agent_review" / "data" / "test_pool.json"
TOP = 5
STEP = 1 / 64
CROWD = 5  # fixed on dev
DEPTH = 30


def crowd(scores: list[float]) -> int:
    """Count the documents within two LateOn steps of the best score (the best included).

    Args:
        scores: LateOn's scores, best first.

    Returns:
        The crowd size.
    """
    return sum(scores[0] - score <= 2 * STEP for score in scores)


def main() -> None:
    """Score never, always, the perfect gate and the rule on the test questions."""
    dataset = EnterpriseRagBenchLoader.name
    pools = json.loads(POOLS.read_text())
    with Session(get_engine()) as session:
        questions = {q.id: q for q in load_questions(session, dataset, QuestionType.SEMANTIC, None)}
        wanted = sorted({d for p in pools.values() for d in p["pool"]})
        records = {
            r.doc_id: r
            for r in load_documents(session, sorted(ids_of_doc_ids(session, dataset, wanted)))
        }
    cache = RatingCache()
    unrated: set[tuple[str, str]] = set()

    def right(qid: str, top: list[str], strict: bool) -> bool:
        """Check a top 5: the expected document, or (lenient) one Gemini rated "full"."""
        question = questions[qid]
        if any(d in question.expected_doc_ids for d in top):
            return True
        if strict:
            return False
        for d in top:
            rating = cache.rating(question.text, records[d]) if d in records else None
            if rating is None:
                unrated.add((qid, d))
            elif rating.coverage == "full":
                return True
        return False

    rows = []
    for qid, p in pools.items():
        late = sorted(p["pool"], key=lambda d: -p["lateon"][d])
        blend = sorted(late[:DEPTH], key=lambda d: -p["ce"][d])
        size = crowd([p["lateon"][d] for d in late])
        row = {"qid": qid, "crowd": size, "send": size >= CROWD}
        for name, strict in (("ans", False), ("strict", True)):
            row[f"late_{name}"] = right(qid, late[:TOP], strict)
            row[f"ce_{name}"] = right(qid, blend[:TOP], strict)
        rows.append(row)

    n = len(rows)
    sent = sum(r["send"] for r in rows)
    print(f"questions: {n}; sent by the rule (crowd >= {CROWD}): {sent} ({100 * sent / n:.0f}%)")
    print(f"pairs without a rating (counted as not answering): {len(unrated)}\n")
    print(
        "| Metric | Never (LateOn) | Always (top 30 → CE) | Perfect gate | Rule crowd ≥ 5 "
        "| Fixes | Breaks | Fixes sent | Breaks sent |"
    )
    print("|---|--:|--:|--:|--:|--:|--:|--:|--:|")
    for name, label in (("ans", "answered@5"), ("strict", "strict@5")):
        late = [r[f"late_{name}"] for r in rows]
        ce = [r[f"ce_{name}"] for r in rows]
        fix = [c and not o for o, c in zip(late, ce, strict=True)]
        brk = [o and not c for o, c in zip(late, ce, strict=True)]
        gate = [c if r["send"] else o for r, o, c in zip(rows, late, ce, strict=True)]
        best = [o or c for o, c in zip(late, ce, strict=True)]
        cells = [100 * sum(x) / n for x in (late, ce, best, gate)]
        caught = sum(f and r["send"] for f, r in zip(fix, rows, strict=True))
        broke = sum(b and r["send"] for b, r in zip(brk, rows, strict=True))
        print(
            f"| {label} | "
            + " | ".join(f"{c:.1f}%" for c in cells)
            + f" | {sum(fix)} | {sum(brk)} | {caught} | {broke} |"
        )

    print("\nanchors (26 Nov funnel): LateOn strict@5 43.2%, LateOn top 30 → CE strict@5 60.8%")
    print("\nby crowd size: questions, LateOn answered@5, fixes, breaks")
    for low, high in ((1, 1), (2, 4), (5, 9), (10, 999)):
        part = [r for r in rows if low <= r["crowd"] <= high]
        if part:
            fixes = sum(r["ce_ans"] and not r["late_ans"] for r in part)
            breaks = sum(r["late_ans"] and not r["ce_ans"] for r in part)
            ok = 100 * sum(r["late_ans"] for r in part) / len(part)
            print(f"  crowd {low}-{high}: {len(part)}, {ok:.0f}%, fixes {fixes}, breaks {breaks}")
    (HERE / "data" / "test_rows.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
