"""Answer depth: does the answer model do better when it reads 10 documents instead of 5?

Dev reranking set (`exploration/reranker_dev`, semantic dev questions), production pool
(gte top 100 + BM25 top 100, fused, reranked by LateOn; ties in fused order, as production
sorts). The same answer step as production (`answer_from_hits`, Gemini 3.8 Flash, each
document cut to 12,000 characters) runs twice per question: on LateOn's top 5 and top 10.
Only the document count changes.

Questions (50, picked with a fixed seed):

- **gain group:** every question whose expected document is at LateOn places 6–10 (16 in
  the set): the top 10 holds it, the top 5 doesn't.
- **harm group:** the rest drawn at random from the questions whose expected document is in
  LateOn's top 5: do five more documents distract the model?

The dev questions have no gold answer, so the reference is what the expected document says:
its Gemini rating (shared rating cache, the same prompt as every answers-it rating), the
`answer` field. The production judge (`GeminiJudge`) grades each answer against it.

Measured per group and depth: answers judged correct, answers citing the expected document,
"not found" answers, input tokens per question; plus the flips (right at 5 and wrong at 10,
and the reverse).

Saved as it goes (resumable): `data/answers.jsonl` (one line per question and depth, with
the answer, the cited ids, tokens and the verdict).

Usage (from the repo root):
    uv run python exploration/answer_depth/top10_answers.py --estimate
    uv run python exploration/answer_depth/top10_answers.py --limit 3 --cap 0.5   # smoke test
    uv run python exploration/answer_depth/top10_answers.py --cap 5                # full run
    uv run python exploration/answer_depth/top10_answers.py --report
"""

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from sqlmodel import Session

from train_rag.data_loaders import EnterpriseRagBenchLoader
from train_rag.database import get_engine
from train_rag.evaluation.judge import GeminiJudge
from train_rag.evaluation.pipeline_answer import MAX_DOCUMENT_CHARS, answer_from_hits
from train_rag.evaluation.system import NOT_FOUND_ANSWER
from train_rag.evaluation.usage import INPUT_PRICE, OUTPUT_PRICE, UsageMeter
from train_rag.gemini_client import gemini_client
from train_rag.models import Question, QuestionType
from train_rag.models.retrieval import SearchHit
from train_rag.processing.normalize import normalize_content
from train_rag.progress.recorder import RunProgress
from train_rag.repository.document import ids_of_doc_ids, load_documents
from train_rag.tables.document import DocumentRecord

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "reranker_dev"))
sys.path.insert(0, str(ROOT / "question_ambiguity"))
from answers import RatingCache, rate  # noqa: E402
from orderings import DATA as DEV_DATA  # noqa: E402
from orderings import load_questions  # noqa: E402

SEARCHES = ROOT / "cross_encoder_gate" / "data" / "searches.json"
OUT = HERE / "data" / "answers.jsonl"
DEPTHS = (5, 10)
SIZE = 50
SEED = 0
WORKERS = 6


def lateon_order(fused: list[str], scores: dict[str, float]) -> list[str]:
    """Order the pool by LateOn's score, ties in fused order (as production sorts).

    Args:
        fused: The pool in fused order.
        scores: LateOn's score per document id.

    Returns:
        Document ids, best first.
    """
    return sorted(fused, key=lambda doc_id: -scores[doc_id])


def pick() -> list[dict]:
    """Pick the 50 questions: the whole gain group, the rest of the harm group at random.

    Returns:
        One dict per question: qid, question, expected id, group, LateOn's top 10.
    """
    searches = json.loads(SEARCHES.read_text())
    lateon = json.loads((DEV_DATA / "deep_scores_lateon.json").read_text())
    gain, harm = [], []
    for question in load_questions():
        qid = question["qid"]
        if qid not in searches:
            continue
        pool = [str(doc_id) for doc_id, _ in searches[qid]["fused"]]
        top = lateon_order(pool, lateon[qid])[:10]
        item = {
            "qid": qid,
            "question": question["question"],
            "expected": question["expected_doc_id"],
            "top": top,
        }
        if item["expected"] in top[5:]:
            gain.append({**item, "group": "gain"})
        elif item["expected"] in top[:5]:
            harm.append({**item, "group": "harm"})
    rest = random.Random(SEED).sample(harm, SIZE - len(gain))

    return gain + rest


def hit(record: DocumentRecord) -> SearchHit:
    """Turn a document into the hit the answer step reads (title, then the text).

    Args:
        record: The document.

    Returns:
        The hit.
    """
    return SearchHit(
        doc_id=record.doc_id,
        document_id=record.id or 0,
        source_type=record.source_type,
        field="document",
        text=f"{record.title}\n\n{normalize_content(record.content)}",
        distance=0.0,
    )


def merge(total: UsageMeter, part: UsageMeter) -> None:
    """Add one call's token counts to the run's meter (call it under a lock).

    Args:
        total: The run's meter.
        part: One answer's meter.
    """
    for name in ("calls", "input_tokens", "output_tokens", "thinking_tokens", "cached_tokens"):
        setattr(total, name, getattr(total, name) + getattr(part, name))


def load_done() -> dict[tuple[str, int], dict]:
    """Read the answers saved so far.

    Returns:
        Each saved line by (qid, depth).
    """
    if not OUT.exists():
        return {}
    lines = [json.loads(line) for line in OUT.read_text().splitlines() if line.strip()]

    return {(line["qid"], line["depth"]): line for line in lines}


def report(items: list[dict]) -> None:
    """Print the per-group table and the flips from the saved answers.

    Args:
        items: The picked questions.
    """
    saved = load_done()
    # The expected document doesn't answer its own question: no reference to judge against.
    unusable = sorted(
        {line["qid"] for line in saved.values() if line["reference_coverage"] == "none"}
    )
    done = {key: line for key, line in saved.items() if key[0] not in unusable}
    print(f"left out, expected doc rated 'none' (no reference): {len(unusable)} {unusable}\n")
    groups = {"gain": "gain group (expected doc at places 6–10)", "harm": "harm group (in top 5)"}
    print(
        "| Group | Questions | Depth | Judged correct | Cites expected doc | 'Not found' "
        "| Input tokens / question |"
    )
    print("|---|--:|--:|--:|--:|--:|--:|")
    for group, label in groups.items():
        part = [i for i in items if i["group"] == group]
        for depth in DEPTHS:
            lines = [done[(i["qid"], depth)] for i in part if (i["qid"], depth) in done]
            if not lines:
                continue
            n = len(lines)
            correct = sum(line["correct"] for line in lines)
            cites = sum(line["cites_expected"] for line in lines)
            missing = sum(line["not_found"] for line in lines)
            tokens = sum(line["input_tokens"] for line in lines) / n
            print(
                f"| {label} | {n} | {depth} | {correct} ({100 * correct / n:.0f}%) "
                f"| {cites} ({100 * cites / n:.0f}%) | {missing} | {tokens:,.0f} |"
            )
    print("\nflips (both depths done):")
    for group, label in groups.items():
        pairs = [
            (done[(i["qid"], 5)], done[(i["qid"], 10)])
            for i in items
            if i["group"] == group and (i["qid"], 5) in done and (i["qid"], 10) in done
        ]
        better = [a["qid"] for a, b in pairs if b["correct"] and not a["correct"]]
        worse = [a["qid"] for a, b in pairs if a["correct"] and not b["correct"]]
        print(f"  {label}: wrong→right {len(better)} {better}, right→wrong {len(worse)} {worse}")
    weak = [line["qid"] for line in done.values() if line["reference_coverage"] == "partial"]
    print(f"\nkept, expected doc rated 'partial' (weaker reference): {sorted(set(weak))}")


def main() -> None:
    """Estimate, run (answers, then judge) with a cap, or print the report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="first N questions only")
    parser.add_argument("--cap", type=float, default=0.0, help="stop past this many $")
    parser.add_argument("--workflow")
    parser.add_argument("--step")
    args = parser.parse_args()

    items = pick()
    items = items[: args.limit] if args.limit else items
    if args.report:
        report(items)
        return

    dataset = EnterpriseRagBenchLoader.name
    wanted = sorted({d for i in items for d in i["top"]} | {i["expected"] for i in items})
    with Session(get_engine()) as session:
        records: dict[str, DocumentRecord] = {}
        for record in load_documents(session, sorted(ids_of_doc_ids(session, dataset, wanted))):
            records.setdefault(record.doc_id, record)
    done = load_done()
    todo = [(i, d) for i in items for d in DEPTHS if (i["qid"], d) not in done]

    if args.estimate:
        chars = sum(
            sum(min(len(hit(records[d]).text), MAX_DOCUMENT_CHARS) for d in i["top"][:depth])
            for i, depth in todo
        )
        answer_in = chars / 4 + 600 * len(todo)
        judge_in = 1_200 * len(todo)
        refs = 6_000 * len(items)
        cost = (answer_in + judge_in + refs) * INPUT_PRICE / 1e6
        cost += (len(todo) * (700 + 300) + len(items) * 300) * OUTPUT_PRICE / 1e6
        print(f"{len(items)} questions, {len(todo)} answers to make ≈ ${cost:.2f}")
        return

    if args.cap <= 0:
        parser.error("pass --cap (dollars) to run, or --estimate / --report")
    load_dotenv(".env")
    client = gemini_client()
    usage = UsageMeter()
    judge = GeminiJudge(client, usage=usage)
    cache = RatingCache()
    lock = threading.Lock()
    OUT.parent.mkdir(exist_ok=True)

    def run_one(item: dict, depth: int) -> None:
        """Answer one question at one depth, judge it against the expected doc, save it."""
        reference = rate(client, usage, cache, item["question"], records[item["expected"]])
        assert reference is not None
        meter = UsageMeter()
        hits = [hit(records[d]) for d in item["top"][:depth]]
        answer = answer_from_hits(client, meter, item["question"], hits)
        question = Question(
            id=item["qid"],
            question_type=QuestionType.SEMANTIC,
            text=item["question"],
            gold_answer=reference.answer or reference.quote,
            answer_facts=[],
            expected_doc_ids=[item["expected"]],
        )
        grade = judge.grade(question, answer.answer)
        line = {
            "qid": item["qid"],
            "group": item["group"],
            "depth": depth,
            "answer": answer.answer,
            "cited": answer.cited_doc_ids,
            "cites_expected": item["expected"] in answer.cited_doc_ids,
            "not_found": answer.answer.strip() == NOT_FOUND_ANSWER,
            "input_tokens": meter.input_tokens,
            "reference": reference.answer,
            "reference_coverage": reference.coverage,
            "correct": grade.correct,
            "judge_reasoning": grade.reasoning,
        }
        with lock:
            merge(usage, meter)
            with OUT.open("a") as out:
                out.write(json.dumps(line) + "\n")
            cache.save()

    title = "answer depth: top 5 vs top 10 answers, judged (dev, Gemini)"
    try:
        with (
            RunProgress(
                get_engine(),
                title,
                len(todo),
                unit="answers",
                workflow=args.workflow,
                step=args.step,
            ) as progress,
            ThreadPoolExecutor(WORKERS) as pool,
        ):
            for start in range(0, len(todo), WORKERS):
                if usage.cost() > args.cap:
                    print("stopped at the cap")
                    break
                batch = todo[start : start + WORKERS]
                list(pool.map(lambda pair: run_one(*pair), batch))
                progress.advance("answering", len(batch), note=f"Gemini: ${usage.cost():.2f}")
    finally:
        cache.save()
        print(usage.report())
    report(items)


if __name__ == "__main__":
    main()
