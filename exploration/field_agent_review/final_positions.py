"""Where does the right document end up after the whole agent run (125 semantic test questions)?

For each agent run on the test set, every question's full final order is rebuilt from its log:
the 20 ranked documents (the agent's final 5 first, then the reranker's order), then the rest
of its 100 candidates by reranker score. Two positions per question:

- **expected:** the first place of the benchmark's expected document (strict).
- **answering:** the first place of a document that answers it: the expected one, or one
  Gemini rated "full" (shared rating cache, the same method as funnel.py). Only places up to
  `--depth` are rated; deeper answering documents are not looked for.

A document outside the 100 candidates is "seen by a search, not a candidate" when one of the
agent's searches returned it, else "never found". The table shows how many questions land in
each band and the share found within each depth (what showing the answer step more documents
could reach).

Usage (from the repo root):
    uv run python exploration/field_agent_review/final_positions.py [--depth 20] --estimate
    uv run python exploration/field_agent_review/final_positions.py --rate 3   # cap in $
    uv run python exploration/field_agent_review/final_positions.py            # table
"""

import argparse
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from sqlmodel import Session

from train_rag.data_loaders import EnterpriseRagBenchLoader
from train_rag.database import get_engine
from train_rag.evaluation.usage import INPUT_PRICE, OUTPUT_PRICE, UsageMeter
from train_rag.gemini_client import gemini_client
from train_rag.models import QuestionType
from train_rag.progress.recorder import RunProgress
from train_rag.repository.document import ids_of_doc_ids, load_documents
from train_rag.repository.question import load_questions

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "question_ambiguity"))
from answers import CACHE, RatingCache, prompt_text, prompts, rate  # noqa: E402

RUNS = {
    "agent, LateOn 100+100 (25 Nov, today's pipeline)": HERE
    / "data"
    / "run-2026-11-25-lateon.jsonl",
    "agent, cross-encoder 50+50 (24 Nov)": HERE / "data" / "run-2026-11-24.jsonl",
}
BANDS = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 10), (11, 15), (16, 20), (21, 50), (51, 100))
DEPTHS = (5, 10, 15, 20, 50, 100)
SEEN, NEVER = "seen by a search, not a candidate", "never found"


def full_order(record: dict) -> list[str]:
    """Rebuild a question's final order: the 20 ranked, then the other candidates by score.

    Args:
        record: One question's agent log line.

    Returns:
        Document ids, best first (up to the 100 candidates).
    """
    ranked = list(record["ranking"])
    rest = sorted(
        (d for d in record["scores"] if d not in ranked), key=lambda d: -record["scores"][d]
    )

    return ranked + rest


def main() -> None:
    """Estimate or rate the missing pairs, or print the position table per run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=20, help="places rated for 'answering'")
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--rate", type=float, help="rate the missing pairs, stop past this $")
    parser.add_argument("--workflow")
    parser.add_argument("--step")
    args = parser.parse_args()

    dataset = EnterpriseRagBenchLoader.name
    runs = {
        name: [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for name, path in RUNS.items()
    }
    with Session(get_engine()) as session:
        by_text = {q.text: q for q in load_questions(session, dataset, QuestionType.SEMANTIC, None)}
        wanted = {
            d for records in runs.values() for r in records for d in full_order(r)[: args.depth]
        }
        records = {}
        for record in load_documents(
            session, sorted(ids_of_doc_ids(session, dataset, sorted(wanted)))
        ):
            records.setdefault(record.doc_id, record)
    cache = RatingCache()
    pairs = {
        (r["question"], d)
        for rs in runs.values()
        for r in rs
        for d in full_order(r)[: args.depth]
        if d in records and d not in by_text[r["question"]].expected_doc_ids
    }
    todo = sorted(p for p in pairs if cache.rating(p[0], records[p[1]]) is None)

    if args.estimate:
        cached = json.loads(CACHE.read_text()).values()
        fields = ("reasoning", "answer", "quote")
        out_tok = statistics.mean(sum(len(v.get(f, "")) for f in fields) / 4 for v in cached) + 10
        system = len(prompts()["document_answer_instructions"])
        in_tok = sum(system + len(prompt_text(q, records[d])) for q, d in todo) / 4
        cost = in_tok * INPUT_PRICE / 1e6 + len(todo) * out_tok * OUTPUT_PRICE / 1e6
        print(f"{len(pairs)} pairs to depth {args.depth}, {len(todo)} to rate ≈ ${cost:.2f}")
        return

    if args.rate is not None:
        load_dotenv(".env")
        client, usage = gemini_client(), UsageMeter()
        title = f"final positions: answers-it ratings to depth {args.depth} (Gemini)"
        try:
            with (
                RunProgress(
                    get_engine(),
                    title,
                    len(todo),
                    unit="pairs",
                    workflow=args.workflow,
                    step=args.step,
                ) as progress,
                ThreadPoolExecutor(8) as pool,
            ):
                for start in range(0, len(todo), 40):
                    if usage.cost() > args.rate:
                        print("stopped at the cap")
                        break
                    batch = todo[start : start + 40]
                    list(pool.map(lambda p: rate(client, usage, cache, p[0], records[p[1]]), batch))
                    cache.save()
                    progress.advance("rating", len(batch), note=f"Gemini: ${usage.cost():.2f}")
        finally:
            cache.save()
            print(usage.report())
        return

    print(f"pairs to depth {args.depth} without a rating: {len(todo)} (counted as not answering)\n")
    for name, rs in runs.items():
        n = len(rs)
        expected_at, answering_at = [], []
        for r in rs:
            question = by_text[r["question"]]
            order = full_order(r)
            seen = {d for hits in r["searches"].values() for d in hits}
            places = [order.index(d) + 1 for d in question.expected_doc_ids if d in order]
            if places:
                expected_at.append(min(places))
            elif seen & set(question.expected_doc_ids):
                expected_at.append(SEEN)
            else:
                expected_at.append(NEVER)
            answer = None
            for place, d in enumerate(order[: args.depth], start=1):
                rating = cache.rating(question.text, records[d]) if d in records else None
                if d in question.expected_doc_ids or (rating and rating.coverage == "full"):
                    answer = place
                    break
            if answer is None and isinstance(expected_at[-1], int):
                answer = expected_at[-1]
            answering_at.append(answer if answer is not None else expected_at[-1])

        print(f"### {name} ({n} questions)\n")
        print("| Place in the final order | Expected document | Any answering document |")
        print("|---|--:|--:|")
        for low, high in BANDS:
            label = str(low) if low == high else f"{low}–{high}"
            cells = [
                sum(isinstance(x, int) and low <= x <= high for x in column)
                for column in (expected_at, answering_at)
            ]
            print(f"| {label} | {cells[0]} | {cells[1]} |")
        for band in (SEEN, NEVER):
            print(f"| {band} | {expected_at.count(band)} | {answering_at.count(band)} |")
        print("\n| Within the top … | Expected document | Any answering document |")
        print("|---|--:|--:|")
        for depth in DEPTHS:
            cells = [
                100 * sum(isinstance(x, int) and x <= depth for x in column) / n
                for column in (expected_at, answering_at)
            ]
            note = (
                "" if depth <= args.depth else " (answering: expected only beyond the rated depth)"
            )
            print(f"| {depth}{note} | {cells[0]:.1f}% | {cells[1]:.1f}% |")
        print()


if __name__ == "__main__":
    main()
