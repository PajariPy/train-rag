"""Experiment (28 Nov): agent result cards with the best passage vs the start of the text.

Runs the field agent twice on each dev question, without asking and without an answer:
`field-agent` (cards show mined fields + the first 300 characters) and
`field-agent-passages` (the same, but the 300-character passage closest to the agent's
query). Both share one loaded pipeline and field index; only the cards differ.

Questions: the 118 semantic questions of `exploration/training_questions/data/dev_set.jsonl`
(all sources, one expected document each), the dev match of the 125 test questions.
Each question runs both variants back to back, so a stop at the cap still leaves a fair
comparison. Every run is logged per question (searches, picks, checks, scores, the whole
conversation) to `data/dev-cards-<variant>.jsonl`; a rerun skips questions already in both
logs. Paid: Gemini (agent turns, keyword rewrites); stops past `--cap` dollars.

Usage (from the repo root):
    uv run python exploration/field_agent_review/passage_cards_dev.py --limit 2   # smoke
    uv run python exploration/field_agent_review/passage_cards_dev.py \
        --cap 12 [--workflow K --step S]
    uv run python exploration/field_agent_review/passage_cards_dev.py --report
"""

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from train_rag.database import get_engine
from train_rag.evaluation.field_agent.passages import BestPassages
from train_rag.evaluation.field_agent.retriever import FieldAgentRetriever
from train_rag.evaluation.field_agent.system import FieldAgentSystem, PassageFieldAgent
from train_rag.evaluation.field_agent.tools import SHOWN
from train_rag.evaluation.hybrid import PipelineRetriever
from train_rag.evaluation.usage import UsageMeter
from train_rag.gemini_client import gemini_client
from train_rag.progress.recorder import RunProgress

HERE = Path(__file__).parent
DEV = HERE.parents[1] / "exploration" / "training_questions" / "data" / "dev_set.jsonl"
VARIANTS = ("field-agent", "field-agent-passages")
RANKED = 20
KS = (1, 5, 10, 20)


def log_path(variant: str) -> Path:
    """Name a variant's per-question log."""
    return HERE / "data" / f"dev-cards-{variant}.jsonl"


def dev_questions() -> list[dict[str, str]]:
    """Read the semantic dev questions: id, question and expected document."""
    rows = [json.loads(line) for line in DEV.read_text().splitlines() if line.strip()]

    return [row for row in rows if row["question_type"] == "semantic"]


def logged(variant: str) -> dict[str, dict]:
    """Read a variant's log, keyed by question text."""
    path = log_path(variant)
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    return {record["question"]: record for record in records}


def run(limit: int, cap: float, workflow: str | None, step: str | None) -> None:
    """Run both variants on every question not yet in both logs, within the cap.

    Args:
        limit: Questions to run at most; 0 runs all.
        cap: Dollars after which no new question starts.
        workflow: The progress page's workflow key, or None.
        step: The workflow step this run is, or None.
    """
    load_dotenv(".env")
    questions = dev_questions()
    done = [set(logged(variant)) for variant in VARIANTS]
    todo = [row for row in questions if not all(row["question"] in d for d in done)]
    todo = todo[:limit] if limit else todo

    client = gemini_client()
    usage = {variant: UsageMeter() for variant in VARIANTS}
    plain = FieldAgentSystem.load(client, usage["field-agent"])
    if not isinstance(plain.retriever, PipelineRetriever):
        raise TypeError("FieldAgentSystem.load must build a PipelineRetriever")
    passages = PassageFieldAgent(
        plain.retriever,
        plain.index,
        client,
        usage["field-agent-passages"],
        BestPassages(plain.retriever.pipeline.embedder),
    )
    retrievers = {
        "field-agent": FieldAgentRetriever(plain, plain.retriever),
        "field-agent-passages": FieldAgentRetriever(passages, plain.retriever),
    }
    for variant, retriever in retrievers.items():
        retriever.log_to(log_path(variant))

    title = "dev cards experiment: start vs best passage (field agent)"
    spent = 0.0
    with RunProgress(
        get_engine(), title, 2 * len(todo), unit="agent runs", workflow=workflow, step=step
    ) as progress:
        for row in todo:
            if spent > cap:
                print(f"stopped at the cap: ${spent:.2f}")
                break
            for variant, (retriever, finished) in zip(
                VARIANTS, zip(retrievers.values(), done, strict=True), strict=True
            ):
                if row["question"] not in finished:
                    started = time.monotonic()
                    retriever.retrieve(row["question"], RANKED)
                    seconds = time.monotonic() - started
                    print(f"{row['id']} {variant}: {seconds:.0f} s", flush=True)
                spent = sum(meter.cost() for meter in usage.values())
                progress.advance(variant, 1, note=f"Gemini: ${spent:.2f} of ${cap:.0f} cap")

    for variant, meter in usage.items():
        print(f"\n{variant}:\n{meter.report()}")


def report() -> None:
    """Compare both variants on the questions both logs hold."""
    expected = {row["question"]: row["positive"] for row in dev_questions()}
    logs = {variant: logged(variant) for variant in VARIANTS}
    common = sorted(set(logs[VARIANTS[0]]) & set(logs[VARIANTS[1]]) & set(expected))
    n = len(common)
    print(f"questions in both logs: {n} of {len(expected)}\n")
    print("| Cards | MRR | " + " | ".join(f"R@{k}" for k in KS) + " | shown | shown, not final |")
    print("|---|--:|" + "--:|" * len(KS) + "--:|--:|")
    for variant in VARIANTS:
        ranks, shown, missed = [], 0, 0
        for question in common:
            record, doc = logs[variant][question], expected[question]
            ranking = record["ranking"]
            ranks.append(ranking.index(doc) + 1 if doc in ranking else None)
            seen = any(doc in hits[:SHOWN] for hits in record["searches"].values())
            shown += seen
            missed += seen and doc not in record["final"]
        mrr = sum(1 / r for r in ranks if r) / n
        cells = [f"{100 * sum(1 for r in ranks if r and r <= k) / n:.1f}%" for k in KS]
        print(
            f"| {variant} | {mrr:.3f} | " + " | ".join(cells) + f" | {100 * shown / n:.1f}% "
            f"| {missed} |"
        )


def main() -> None:
    """Run the experiment or print its report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cap", type=float, default=12.0)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--workflow", help="progress page workflow key")
    parser.add_argument("--step", help="the workflow step this run is")
    args = parser.parse_args()
    if args.report:
        report()
    else:
        run(args.limit, args.cap, args.workflow, args.step)


if __name__ == "__main__":
    main()
