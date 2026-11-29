"""Cross-encoder gate, step 1: the raw search scores and the cross-encoder's outcome.

For each question of the dev reranking set (380 semantic, `exploration/reranker_dev`), on the
production pool (gte top 100 + BM25 top 100, fused with RRF, reranked by LateOn):

- **searches:** the first search again, keeping the raw scores the stored set lacks: BM25's
  score and gte's cosine similarity for each search's top 100, and the fused order with RRF.
  Free, local.
- **cross-encoder:** gte-reranker-modernbert (1,024 tokens, the old pipeline's) scores
  LateOn's top 30, the "LateOn top 30 → cross-encoder" route. LateOn's scores come from
  `reranker_dev/data/deep_scores_lateon.json` (1,024 tokens, as in production). Local GPU.

Output:
    data/searches.json: {qid: {"bm25" | "gte": [[doc_id, score]], "fused": [[doc_id, rrf]]}}
    ../reranker_dev/data/deep_ce_top30.json: {qid: {doc_id: cross-encoder score}}, read by
        orderings.py as "deep lateon top 30 + cross-encoder @100"

Both steps skip what their file already holds. Anchor printed at the end: the 100+100 pools
must equal the stored deep candidates within depth 100.

Run from the repo root:
    uv run python exploration/cross_encoder_gate/collect.py [--limit N] [--workflow K]
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import pandas as pd

from train_rag.database import get_engine
from train_rag.embedder import FineTunedGteEmbedder
from train_rag.fusion import reciprocal_rank_fusion
from train_rag.pipelines.retrieval import CANDIDATES, RetrievalPipeline
from train_rag.processing.normalize import normalize_text
from train_rag.progress.recorder import RunProgress
from train_rag.reranker import SHORT_TOKENS, GteModernBertReranker

HERE = Path(__file__).parent
DEV = HERE.parent / "reranker_dev"
sys.path.insert(0, str(DEV))

from orderings import (  # noqa: E402
    DATA as DEV_DATA,
)
from orderings import (  # noqa: E402
    Question,
    load_deep_found,
    load_questions,
    within,
)

SEARCHES = HERE / "data" / "searches.json"
CE_SCORES = DEV_DATA / "deep_ce_top30.json"
LATEON = DEV_DATA / "deep_scores_lateon.json"
CE_DEPTH = 30

Scored = list[list[str | float]]


async def collect_searches(
    questions: list[Question], saved: dict[str, dict[str, Scored]], progress: RunProgress
) -> None:
    """Run gte and BM25 for the questions not yet saved, keeping raw scores; save as it goes.

    Args:
        questions: Questions to run.
        saved: Results so far by question id; new ones are added.
        progress: Progress bar to advance.
    """
    pipeline = RetrievalPipeline.load(rerank=False, embedder=FineTunedGteEmbedder())
    try:
        for question in questions:
            if question["qid"] in saved:
                progress.advance("searches", 1)
                continue
            clean = normalize_text(question["question"])
            semantic, keyword = await asyncio.gather(
                pipeline.semantic_search(clean), pipeline.keyword_search(clean)
            )
            fused = reciprocal_rank_fusion({"gte": semantic, "bm25": keyword}, 2 * CANDIDATES)
            saved[question["qid"]] = {
                "bm25": [[hit.doc_id, -hit.distance] for hit in keyword],
                "gte": [[hit.doc_id, 1 - hit.distance] for hit in semantic],
                "fused": [[doc.doc_id, doc.score] for doc in fused],
            }
            progress.advance("searches", 1)
            if len(saved) % 20 == 0:
                SEARCHES.write_text(json.dumps(saved))
    finally:
        await pipeline.close()
        SEARCHES.write_text(json.dumps(saved))


def lateon_top(fused: list[str], scores: dict[str, float], depth: int) -> list[str]:
    """Order the pool by LateOn's score, ties in fused order (as production sorts).

    Args:
        fused: The pool in fused order.
        scores: LateOn's score per document id.
        depth: How many to keep.

    Returns:
        The top documents, best first.
    """
    return sorted(fused, key=lambda doc_id: -scores[doc_id])[:depth]


def collect_cross_encoder(
    questions: list[Question],
    searches: dict[str, dict[str, Scored]],
    saved: dict[str, dict[str, float]],
    progress: RunProgress,
) -> None:
    """Score LateOn's top 30 with the cross-encoder for the questions not yet saved.

    Args:
        questions: Questions to score.
        searches: The searches' results by question id (the pools).
        saved: Cross-encoder scores so far by question id; new ones are added.
        progress: Progress bar to advance.
    """
    lateon = json.loads(LATEON.read_text())
    names = ("documents.parquet", "deep_documents.parquet")
    frames = [pd.read_parquet(DEV_DATA / name) for name in names]
    docs = pd.concat(frames).drop_duplicates("doc_id").set_index("doc_id")
    reranker = GteModernBertReranker(max_tokens=SHORT_TOKENS)
    try:
        for question in questions:
            qid = question["qid"]
            if qid in saved:
                progress.advance("cross-encoder", 1)
                continue
            pool = [str(doc_id) for doc_id, _ in searches[qid]["fused"]]
            top = lateon_top(pool, lateon[qid], CE_DEPTH)
            texts = [f"{docs.at[doc_id, 'title']}\n{docs.at[doc_id, 'text']}" for doc_id in top]
            scores = reranker.score(normalize_text(question["question"]), texts)
            saved[qid] = dict(zip(top, scores, strict=True))
            progress.advance("cross-encoder", 1)
            if len(saved) % 50 == 0:
                CE_SCORES.write_text(json.dumps(saved))
    finally:
        CE_SCORES.write_text(json.dumps(saved))


def anchor(questions: list[Question], searches: dict[str, dict[str, Scored]]) -> None:
    """Compare the new 100+100 pools with the stored deep candidates within depth 100.

    Args:
        questions: The questions collected.
        searches: The searches' results by question id.
    """
    deep = load_deep_found()
    same = 0
    for question in questions:
        stored = {c["doc_id"] for c in deep[question["qid"]] if within(c, CANDIDATES)}
        new = {str(doc_id) for doc_id, _ in searches[question["qid"]]["fused"]}
        same += stored == new
    print(f"anchor: pool equals the stored deep pool @100 for {same} of {len(questions)} questions")


def main() -> None:
    """Collect the searches, then the cross-encoder scores, then print the anchor."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workflow")
    args = parser.parse_args()

    questions = load_questions()
    questions = questions[: args.limit] if args.limit else questions
    SEARCHES.parent.mkdir(exist_ok=True)
    searches = json.loads(SEARCHES.read_text()) if SEARCHES.exists() else {}
    ce = json.loads(CE_SCORES.read_text()) if CE_SCORES.exists() else {}

    with RunProgress(
        get_engine(),
        "cross-encoder gate: raw search scores (dev reranking set, 100+100)",
        len(questions),
        unit="questions",
        workflow=args.workflow,
        step="Collect raw search scores",
    ) as progress:
        asyncio.run(collect_searches(questions, searches, progress))
    with RunProgress(
        get_engine(),
        "cross-encoder gate: cross-encoder on LateOn's top 30",
        len(questions),
        unit="questions",
        workflow=args.workflow,
        step="Cross-encoder on LateOn top 30",
    ) as progress:
        collect_cross_encoder(questions, searches, ce, progress)

    anchor(questions, searches)


if __name__ == "__main__":
    main()
