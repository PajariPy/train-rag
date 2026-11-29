"""Rescore LateOn on the 125 test pools with MaxSim summed in float32.

`LateOnReranker` sums MaxSim on half-precision vectors, so scores near 30 come out in steps
of 1/64 and many documents of a pool tie. This script encodes exactly as the reranker does
(same model in fp16, 1,024-token cut, same batches) and keeps two scores per document from
one pass: the fp16 MaxSim (must reproduce `lateon` in test_pool.json, the sanity anchor)
and the same MaxSim with both vector sets cast to float32 first.

Text fed: the normalized question, and "title, line break, chunk text" of each document's chunk at
position 0 in the fine-tuned gte tables — what the pipeline passes to the reranker (every
pool document is one chunk; a document with more chunks is counted and uses position 0).

Writes data/test_pool_fp32.json: test_pool.json plus "lateon_fp16" (recomputed) and
"lateon_fp32" per question. Resumable; saves every few questions.

Usage (from the repo root):
    uv run python exploration/field_agent_review/rescore_lateon_fp32.py [--limit N]
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch
from sqlmodel import Session, col, select

from train_rag.data_loaders import EnterpriseRagBenchLoader
from train_rag.database import get_engine
from train_rag.models import QuestionType
from train_rag.processing.normalize import normalize_text
from train_rag.progress.recorder import RunProgress
from train_rag.repository.document import ids_of_doc_ids, load_documents
from train_rag.repository.question import load_questions
from train_rag.reranker import LateOnReranker, maxsim
from train_rag.tables.embedding import FINETUNED_TABLES

DATA = Path("exploration/field_agent_review/data")
SOURCE = DATA / "test_pool.json"
TARGET = DATA / "test_pool_fp32.json"
SAVE_EVERY = 5


def maxsim_fp32(query: torch.Tensor, document: torch.Tensor) -> float:
    """MaxSim with the vectors cast to float32 before the dot products and the sum.

    Args:
        query: Query token vectors (query tokens x dim).
        document: Document token vectors (document tokens x dim).

    Returns:
        The MaxSim score.
    """
    return float((query.float() @ document.float().T).max(dim=1).values.sum())


class DualLateOn(LateOnReranker):
    """LateOn that returns the fp16 and the fp32 MaxSim of one encoding pass."""

    def score_both(self, query: str, texts: Sequence[str]) -> tuple[list[float], list[float]]:
        """Score each text with MaxSim summed in fp16 and in fp32.

        Args:
            query: The normalized question.
            texts: Document texts.

        Returns:
            fp16 scores and fp32 scores, one per text, in order.
        """
        query_vectors = self.model.encode_query([query])[0]
        half = [0.0] * len(texts)
        full = [0.0] * len(texts)
        for batch in self.batches(texts):
            documents = self.model.encode_document(
                [texts[index] for index in batch], batch_size=len(batch)
            )
            for index, document in zip(batch, documents, strict=True):
                half[index] = maxsim(query_vectors, document)
                full[index] = maxsim_fp32(query_vectors, document)

        return half, full


def load_texts(doc_ids: list[str]) -> tuple[dict[str, str], int, int]:
    """Build the reranker text of each document: title, line break, chunk 0.

    Args:
        doc_ids: Dataset ids of the documents.

    Returns:
        Text by doc id, the number of doc ids with several rows (first row kept) and the
        number of documents with more than one chunk.
    """
    with Session(get_engine()) as session:
        ids = ids_of_doc_ids(session, EnterpriseRagBenchLoader.name, doc_ids)
        records = load_documents(session, sorted(ids))
        first = {}
        for record in records:
            first.setdefault(record.doc_id, record)
        row_ids = [record.id for record in first.values()]
        chunk0: dict[int, str] = {}
        chunks: dict[int, int] = {}
        for table in FINETUNED_TABLES.values():
            rows = session.exec(
                select(table.document_id, table.position, table.text).where(
                    table.field == "chunk", col(table.document_id).in_(row_ids)
                )
            ).all()
            for document_id, position, text in rows:
                chunks[document_id] = chunks.get(document_id, 0) + 1
                if position == 0:
                    chunk0[document_id] = text

    texts = {
        doc_id: f"{record.title}\n{chunk0.get(record.id or -1, '')}"
        for doc_id, record in first.items()
    }
    multi = sum(1 for count in chunks.values() if count > 1)

    return texts, len(records) - len(first), multi


def main() -> None:
    """Rescore every test pool and save the scores."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="score at most this many questions")
    args = parser.parse_args()

    pools = json.loads(SOURCE.read_text())
    done = json.loads(TARGET.read_text()) if TARGET.exists() else {}
    todo = [qid for qid in sorted(pools) if qid not in done][: args.limit]
    with Session(get_engine()) as session:
        questions = {
            question.id: question
            for question in load_questions(
                session, EnterpriseRagBenchLoader.name, QuestionType.SEMANTIC, None
            )
        }
    texts, duplicates, multi = load_texts(sorted({d for q in todo for d in pools[q]["pool"]}))
    print(f"{len(todo)} to score; duplicate doc ids {duplicates}; multi-chunk docs {multi}")

    reranker = DualLateOn()
    with RunProgress(
        get_engine(), "LateOn fp32 rescore (test pools)", len(pools), unit="questions"
    ) as progress:
        progress.advance("scoring", len(done))
        for count, qid in enumerate(todo, start=1):
            pool = pools[qid]
            half, full = reranker.score_both(
                normalize_text(questions[qid].text), [texts[d] for d in pool["pool"]]
            )
            done[qid] = {
                **pool,
                "lateon_fp16": dict(zip(pool["pool"], half, strict=True)),
                "lateon_fp32": dict(zip(pool["pool"], full, strict=True)),
            }
            progress.advance("scoring", 1)
            if count % SAVE_EVERY == 0:
                TARGET.write_text(json.dumps(done))
    TARGET.write_text(json.dumps(done))
    print(f"saved {len(done)} questions to {TARGET}")


if __name__ == "__main__":
    main()
