"""Why the fine-tuned gte misses the expected document on the 125 semantic test questions.

Retrieval only, plain question text. The script scores every question against every stored
vector exactly (no ANN index), for the fine-tuned gte (`_768_ft` tables) and the base gte
(`_768` tables), and prints:

1. where the expected document ranks (1, 2-10, 11-50, 51-100, 101-1000, >1000) and where
   BM25 has it when gte misses it, and the other way round;
2. length and dilution: characters, gte tokens and chunks of the expected document, whether
   it is cut at 8,192 tokens, and where in it the answer facts sit, for hits vs misses; and
   a passage test: the question's cosine to a ~1,000-character window around the answer
   (and, as a control, to the first 1,000 characters) vs to the whole-document vector;
3. look-alikes: cosine of the question to the expected document vs gte's #1, how many
   documents outrank it, how many of those are near-duplicates of it (document-document
   cosine), same source in gte's top 5, and the cached Gemini "does it answer?" ratings of
   gte's top 5 and of the expected document;
4. miss rate per source of the expected document;
5. base vs fine-tuned gte, exact ranks.

Question vectors are embedded on the CPU only (CUDA is hidden). Exact scores are computed
by streaming all ~512k vectors per model from Postgres once; the per-question results are
saved to `data/gte_miss_scores.json`, so later runs only print. `--dump` also writes
`data/gte_miss_cases.md`, one block per miss (question, facts, expected document start and
the passage the facts sit in, gte's top 3), for categorizing misses by hand.

Nothing is paid for: Gemini ratings come from the shared cache only.

Usage (from the repo root):
    uv run python exploration/field_agent_review/gte_miss_review.py            # report
    uv run python exploration/field_agent_review/gte_miss_review.py --rescore  # recompute
    uv run python exploration/field_agent_review/gte_miss_review.py --dump     # + cases.md
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the GPU is someone else's; queries are short

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pgvector.psycopg import register_vector
from sqlmodel import Session, text

sys.path.insert(0, str(Path(__file__).parents[1] / "question_ambiguity"))
from answers import RatingCache  # noqa: E402

from train_rag.data_loaders import EnterpriseRagBenchLoader  # noqa: E402
from train_rag.database import get_engine  # noqa: E402
from train_rag.embedder import GTE_MODERNBERT, finetuned_model_path  # noqa: E402
from train_rag.models import QuestionType, SourceType  # noqa: E402
from train_rag.processing.normalize import normalize_content  # noqa: E402
from train_rag.repository.document import ids_of_doc_ids, load_documents  # noqa: E402
from train_rag.repository.question import load_questions  # noqa: E402
from train_rag.tables import DocumentRecord  # noqa: E402

HERE = Path(__file__).parent
DATA = HERE / "data"
RANKS = DATA / "test_ranks.json"
SCORES = DATA / "gte_miss_scores.json"
CASES = DATA / "gte_miss_cases.md"
PASSAGES = DATA / "gte_miss_passages.json"
QVEC = DATA / "gte_miss_query_vectors.npz"
MODELS = {
    "ft": ("gte-modernbert-ft", "embeddings_768_ft"),
    "base": ("gte-modernbert-base", "embeddings_768"),
}
KEEP = 200  # documents kept per question and model
BATCH = 20_000
MAX_TOKENS = 8192
BUCKETS = ((1, 1), (2, 10), (11, 50), (51, 100), (101, 1000), (1001, 10**9))
NEAR_DUP = (0.8, 0.9)  # document-document cosine thresholds
STOP = set(
    "the and for with that this from what which when where were was are has have had into "
    "about after before their there they them then than also only over under been being "
    "will would could should does did not but its it's our your who whom how why per via "
    "each other such these those some more most many much any all one two can may might".split()
)

Results = dict[str, Any]


def rank_of(expected: Iterable[str], ranking: Sequence[str]) -> int | None:
    """Find the best 1-based rank of any expected document in a ranking.

    Args:
        expected: Expected doc ids.
        ranking: Doc ids, best first.

    Returns:
        The rank, or None when none is there.
    """
    found = [ranking.index(d) + 1 for d in expected if d in ranking]

    return min(found) if found else None


def bucket(rank: int | None) -> str:
    """Name the rank bucket of a rank.

    Args:
        rank: 1-based rank, or None.

    Returns:
        A label such as "2-10" or ">1000".
    """
    if rank is None:
        return "none"
    for low, high in BUCKETS:
        if low <= rank <= high:
            return str(low) if low == high else (f">{low - 1}" if high > 10**8 else f"{low}-{high}")

    return "none"


def embed_questions(texts: list[str]) -> dict[str, np.ndarray]:
    """Embed the questions with both models on the CPU.

    Args:
        texts: Question texts.

    Returns:
        Model key -> (questions, 768) unit vectors.
    """
    from sentence_transformers import SentenceTransformer

    out = {}
    for key, path in (("ft", finetuned_model_path()), ("base", GTE_MODERNBERT)):
        model = SentenceTransformer(path, device="cpu")
        out[key] = np.asarray(model.encode(texts, batch_size=16, normalize_embeddings=True))

    return out


def _vec(value: object) -> object:
    """A stored vector as something numpy reads (pgvector returns `Vector` in binary mode).

    Args:
        value: A numpy array or a pgvector `Vector`.

    Returns:
        An array-like.
    """
    return value.to_numpy() if hasattr(value, "to_numpy") else value


def stream_vectors(table: str, model: str) -> Iterable[tuple[list[str], list[int], np.ndarray]]:
    """Stream every stored vector of one model from one table.

    Args:
        table: Table name.
        model: Model name in the table.

    Yields:
        (doc ids, document row ids, vectors) per batch.
    """
    raw = get_engine().raw_connection()
    try:
        conn = raw.driver_connection
        register_vector(conn)
        with conn.cursor(name=f"stream_{table}") as cursor:
            cursor.itersize = BATCH
            cursor.execute(
                f"select doc_id, document_id, embedding from {table} where model = %s",  # noqa: S608
                (model,),
            )
            while rows := cursor.fetchmany(BATCH):
                yield (
                    [r[0] for r in rows],
                    [r[1] for r in rows],
                    np.stack([np.asarray(_vec(r[2]), dtype=np.float32) for r in rows]),
                )
    finally:
        raw.close()


def expected_vectors(
    session: Session, suffix: str, model: str, doc_ids: Sequence[str]
) -> dict[str, np.ndarray]:
    """Load the stored vectors of some documents (best... all chunks, keyed by doc id).

    Args:
        session: Database session.
        suffix: Table suffix of the model.
        model: Model name.
        doc_ids: Doc ids.

    Returns:
        Doc id -> (chunks, 768) vectors.
    """
    out: dict[str, list[np.ndarray]] = {}
    for source in SourceType:
        rows = session.connection().execute(
            text(
                f"select doc_id, embedding::text from {source.value}_{suffix} "  # noqa: S608
                "where model = :m and doc_id = any(:ids)"
            ),
            {"m": model, "ids": list(doc_ids)},
        )
        for doc_id, vector in rows:
            out.setdefault(doc_id, []).append(np.asarray(json.loads(vector), dtype=np.float32))

    return {d: np.stack(v) for d, v in out.items()}


def exact_scores(qs: list[Any], vectors: dict[str, np.ndarray]) -> Results:
    """Score every question against every stored vector, per model.

    Args:
        qs: The questions.
        vectors: Model key -> question vectors, in the order of `qs`.

    Returns:
        Model key -> qid -> {"top": [[doc id, score]...], "expected": {doc id: [score, rank]}}.
    """
    results: Results = {}
    with Session(get_engine()) as session:
        for key, (model, suffix) in MODELS.items():
            q = vectors[key]
            wanted = sorted({d for x in qs for d in x.expected_doc_ids})
            exp = expected_vectors(session, suffix, model, wanted)
            exp_score = np.array(
                [
                    max(
                        (float((exp[d] @ q[i]).max()) for d in x.expected_doc_ids if d in exp),
                        default=np.nan,
                    )
                    for i, x in enumerate(qs)
                ]
            )
            above = np.zeros(len(qs), dtype=np.int64)
            best: list[dict[str, float]] = [{} for _ in qs]
            expected_sets = [set(x.expected_doc_ids) for x in qs]
            all_expected = set(wanted)
            for source in SourceType:
                table = f"{source.value}_{suffix}"
                for doc_ids, _ids, batch in stream_vectors(table, model):
                    s = q @ batch.T  # (questions, batch)
                    exp_cols = [j for j, d in enumerate(doc_ids) if d in all_expected]
                    above += (s > exp_score[:, None]).sum(axis=1)
                    for i in range(len(qs)):
                        row = s[i]
                        above[i] -= sum(
                            1
                            for j in exp_cols
                            if doc_ids[j] in expected_sets[i] and row[j] > exp_score[i]
                        )
                        top = (
                            np.argpartition(-row, KEEP)[:KEEP]
                            if len(row) > KEEP
                            else range(len(row))
                        )
                        for j in top:
                            d, v = doc_ids[j], float(row[j])
                            if v > best[i].get(d, -2.0):
                                best[i][d] = v
                        if len(best[i]) > 4 * KEEP:
                            best[i] = dict(sorted(best[i].items(), key=lambda t: -t[1])[:KEEP])
                    print(f"  {key} {table}: {len(doc_ids)} rows", flush=True)
            results[key] = {
                x.id: {
                    "top": [
                        [d, round(v, 5)]
                        for d, v in sorted(best[i].items(), key=lambda t: -t[1])[:KEEP]
                    ],
                    "expected_score": float(exp_score[i]),
                    "expected_rank": int(above[i]) + 1,
                }
                for i, x in enumerate(qs)
            }

    return results


def fact_terms(fact: str) -> list[str]:
    """The distinctive terms of an answer fact: numbers and longer non-stop words.

    Args:
        fact: One answer fact.

    Returns:
        Lowercase terms.
    """
    words = re.findall(r"[a-z0-9][a-z0-9.%$/-]*[a-z0-9%]|[0-9]", fact.lower())

    return list(
        {w for w in words if (any(c.isdigit() for c in w) or len(w) >= 4) and w not in STOP}
    )


def locate(fact: str, doc: str, window: int = 400, stride: int = 100) -> tuple[int, float]:
    """Find the passage of a document that holds most of one fact's terms.

    Args:
        fact: An answer fact.
        doc: Document text.
        window: Passage length in characters.
        stride: Step between passages.

    Returns:
        (character offset of the best passage, share of the fact's terms in it).
    """
    terms = fact_terms(fact)
    if not terms:
        return 0, 0.0
    low = doc.lower()
    best = (0, 0.0)
    for start in range(0, max(1, len(low) - window // 2), stride):
        piece = low[start : start + window]
        share = sum(t in piece for t in terms) / len(terms)
        if share > best[1]:
            best = (start, share)

    return best


def table(rows: list[list[Any]], head: list[str]) -> None:
    """Print a markdown table.

    Args:
        rows: Table rows.
        head: Column names.
    """
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


def med(values: Sequence[float], fmt: str = "{:.0f}") -> str:
    """Median and quartiles as text.

    Args:
        values: Numbers.
        fmt: Number format.

    Returns:
        "median (q1-q3)" or "-".
    """
    if not values:
        return "-"
    q = statistics.quantiles(values, n=4) if len(values) > 1 else [values[0]] * 3

    return f"{fmt.format(statistics.median(values))} ({fmt.format(q[0])}-{fmt.format(q[2])})"


def group_rows(
    groups: dict[str, list[str]], metrics: dict[str, Callable[[list[str]], str]]
) -> list[list[Any]]:
    """One row per metric, one column per group.

    Args:
        groups: Group name -> qids.
        metrics: Metric name -> function of the qids.

    Returns:
        Rows.
    """
    return [[name] + [f(q) for q in groups.values()] for name, f in metrics.items()]


def main() -> None:
    """Compute and print the review."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", action="store_true", help="recompute the exact scores")
    ap.add_argument("--dump", action="store_true", help="write data/gte_miss_cases.md")
    args = ap.parse_args()

    ranks = json.loads(RANKS.read_text())
    with Session(get_engine()) as s:
        qs = [
            q
            for q in load_questions(s, EnterpriseRagBenchLoader.name, QuestionType.SEMANTIC, None)
            if q.id in ranks
        ]
    by_id = {q.id: q for q in qs}

    if args.rescore or not SCORES.exists():
        if QVEC.exists():
            loaded = np.load(QVEC)
            vectors = {k: loaded[k] for k in loaded.files}
        else:
            vectors = embed_questions([q.text for q in qs])
            np.savez(QVEC, **vectors)
        SCORES.write_text(json.dumps(exact_scores(qs, vectors)))
    scores: Results = json.loads(SCORES.read_text())
    ft, base = scores["ft"], scores["base"]

    def ft_rank(qid: str) -> int:
        top = [d for d, _ in ft[qid]["top"]]
        r = rank_of(by_id[qid].expected_doc_ids, top)
        return r if r is not None else ft[qid]["expected_rank"]

    def base_rank(qid: str) -> int:
        top = [d for d, _ in base[qid]["top"]]
        r = rank_of(by_id[qid].expected_doc_ids, top)
        return r if r is not None else base[qid]["expected_rank"]

    ann = {qid: rank_of(by_id[qid].expected_doc_ids, ranks[qid]["gte"]) for qid in ranks}
    bm = {qid: rank_of(by_id[qid].expected_doc_ids, ranks[qid]["bm25"]) for qid in ranks}
    exact = {qid: ft_rank(qid) for qid in ranks}
    n = len(qs)

    # Documents: the expected ones, gte's top 5 and BM25's top 1 of every question.
    want = {d for q in qs for d in q.expected_doc_ids}
    want |= {d for qid in ranks for d, _ in ft[qid]["top"][:5]}
    with Session(get_engine()) as s:
        recs: dict[str, DocumentRecord] = {}
        for rec in load_documents(
            s, sorted(ids_of_doc_ids(s, EnterpriseRagBenchLoader.name, sorted(want)))
        ):
            recs.setdefault(rec.doc_id, rec)
        chunks = dict(
            s.connection()
            .execute(
                text(
                    "select doc_id, count(*) from ("
                    + " union all ".join(
                        f"select doc_id from {src.value}_embeddings_768_ft where doc_id = any(:ids)"
                        for src in SourceType
                    )
                    + ") t group by doc_id"
                ),
                {"ids": sorted(want)},
            )
            .all()
        )

    def main_doc(qid: str) -> DocumentRecord | None:
        """The expected document gte ranks best (the first one when tied)."""
        q = by_id[qid]
        top = [d for d, _ in ft[qid]["top"]]
        present = [d for d in q.expected_doc_ids if d in recs]
        present.sort(key=lambda d: top.index(d) if d in top else 10**6)
        return recs[present[0]] if present else None

    print(
        f"# gte-modernbert-ft misses on {n} semantic test questions"
        " (plain question, exact scores)\n"
    )
    agree = sum(
        1 for qid in ranks if (ann[qid] or 999) == (exact[qid] if exact[qid] <= 100 else 999)
    )
    print(
        f"Exact top-100 rank vs the stored DiskANN run (test_ranks.json): "
        f"same rank for {agree}/{n}; "
        f"R@100 exact {sum(exact[q] <= 100 for q in ranks)} vs ANN "
        f"{sum(ann[q] is not None for q in ranks)}.\n"
    )
    multi = sum(len(q.expected_doc_ids) > 1 for q in qs)
    print(f"Questions with more than one expected document: {multi}.\n")

    # 1. Rank buckets.
    print("## 1. Rank of the expected document\n")
    order = ["1", "2-10", "11-50", "51-100", "101-1000", ">1000"]
    bm_b = Counter(bucket(bm[q]) if bm[q] else ">100" for q in ranks)
    ft_b = Counter(bucket(exact[q]) for q in ranks)
    base_b = Counter(bucket(base_rank(q)) for q in ranks)
    table(
        [
            [b, ft_b[b], base_b[b], bm_b.get(b, "-") if b not in ("101-1000", ">1000") else ""]
            for b in order
        ]
        + [["not in BM25 top 100", "", "", bm_b[">100"]]],
        ["rank", "gte-ft (exact)", "gte-base (exact)", "BM25"],
    )
    cross = Counter(
        (
            "gte@10" if exact[q] <= 10 else ("gte 11-100" if exact[q] <= 100 else "gte >100"),
            "bm25@10" if bm[q] and bm[q] <= 10 else ("bm25 11-100" if bm[q] else "bm25 >100"),
        )
        for q in ranks
    )
    rows_g = ["gte@10", "gte 11-100", "gte >100"]
    cols_b = ["bm25@10", "bm25 11-100", "bm25 >100"]
    table([[g] + [cross[(g, b)] for b in cols_b] for g in rows_g], ["", *cols_b])

    hit = [q for q in ranks if exact[q] <= 10]
    mid = [q for q in ranks if 10 < exact[q] <= 100]
    far = [q for q in ranks if exact[q] > 100]
    groups = {
        f"hit@10 (n={len(hit)})": hit,
        f"11-100 (n={len(mid)})": mid,
        f">100 (n={len(far)})": far,
    }

    # 2. Length and dilution.
    print("## 2. Length, truncation and where the answer sits\n")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(finetuned_model_path())
    info: dict[str, dict[str, Any]] = {}
    for qid in ranks:
        doc = main_doc(qid)
        if doc is None:
            continue
        body = normalize_content(doc.content)
        full = f"{doc.title}\n\n{body}"
        n_tok = len(tok(full, add_special_tokens=False)["input_ids"])
        q = by_id[qid]
        facts = q.answer_facts or [q.gold_answer]
        located = [locate(f, body) for f in facts]
        good = [off for off, share in located if share >= 0.5]
        first = min(good) if good else None
        best_off = max(located, key=lambda t: t[1])[0]
        title = doc.title.splitlines()[0] if doc.title else ""
        info[qid] = {
            "passage": f"{title}\n\n{body[max(0, best_off - 300) : best_off + 700]}",
            "start": f"{title}\n\n{body[:1000]}",
            "chars": len(full),
            "tokens": n_tok,
            "chunks": chunks.get(doc.doc_id, 0),
            "fact_offset": first,
            "fact_rel": first / max(1, len(body)) if first is not None else None,
            "fact_tok": first * n_tok / max(1, len(full)) if first is not None else None,
            "located": len(good) / len(facts),
            "title": doc.title.splitlines()[0][:90] if doc.title else "",
            "source": doc.source_type,
        }

    def vals(key: str) -> Callable[[list[str]], list[float]]:
        return lambda g: [info[q][key] for q in g if q in info and info[q][key] is not None]

    table(
        group_rows(
            groups,
            {
                "chars, median (q1-q3)": lambda g: med(vals("chars")(g)),
                "gte tokens, median (q1-q3)": lambda g: med(vals("tokens")(g)),
                "> 2,000 tokens": lambda g: f"{sum(t > 2000 for t in vals('tokens')(g))}/{len(g)}",
                "> 8,192 tokens (cut)": lambda g: (
                    f"{sum(t > MAX_TOKENS for t in vals('tokens')(g))}/{len(g)}"
                ),
                "more than one chunk": lambda g: (
                    f"{sum(c > 1 for c in vals('chunks')(g))}/{len(g)}"
                ),
                "facts located (>=50% terms)": lambda g: f"{len(vals('fact_offset')(g))}/{len(g)}",
                "first fact at char, median": lambda g: med(vals("fact_offset")(g)),
                "first fact at relative pos.": lambda g: med(vals("fact_rel")(g), "{:.2f}"),
                "first fact past 2,000 chars": lambda g: (
                    f"{sum(o > 2000 for o in vals('fact_offset')(g))}/{len(vals('fact_offset')(g))}"
                ),
                "first fact past token 8,192": lambda g: (
                    f"{sum(o > MAX_TOKENS for o in vals('fact_tok')(g))}/{len(vals('fact_tok')(g))}"
                ),
            },
        ),
        ["", *groups],
    )
    length_bins = ((0, 500), (500, 2000), (2000, 8192), (8192, 10**9))
    table(
        [
            [
                f"{lo}-{hi if hi < 10**8 else ''} tokens",
                n_b := sum(lo <= info[q]["tokens"] < hi for q in info),
                f"{sum(lo <= info[q]['tokens'] < hi and exact[q] <= 10 for q in info)}/{n_b}",
                f"{sum(lo <= info[q]['tokens'] < hi and exact[q] <= 100 for q in info)}/{n_b}",
            ]
            for lo, hi in length_bins
        ],
        ["expected doc length", "n", "gte R@10", "gte R@100"],
    )

    passage_test(groups, info, qs, ft)

    # 3. Look-alikes.
    print("## 3. Look-alikes: what outranks the expected document\n")
    with Session(get_engine()) as s:
        need = {d for q in ranks for d, _ in ft[q]["top"][:100]} | want
        dvec = expected_vectors(s, MODELS["ft"][1], MODELS["ft"][0], sorted(need))
    cache = RatingCache()

    def near_dups(qid: str, threshold: float) -> int:
        doc = main_doc(qid)
        if doc is None or doc.doc_id not in dvec:
            return 0
        e = dvec[doc.doc_id][0]
        exp_ids = set(by_id[qid].expected_doc_ids)
        above = [d for d, _ in ft[qid]["top"][: min(exact[qid] - 1, 100)] if d not in exp_ids]
        return sum(float((dvec[d] @ e).max()) >= threshold for d in above if d in dvec)

    def doc_sim_top1(qid: str) -> float | None:
        doc = main_doc(qid)
        top1 = ft[qid]["top"][0][0]
        if doc is None or doc.doc_id not in dvec or top1 in by_id[qid].expected_doc_ids:
            return None
        return float((dvec[top1] @ dvec[doc.doc_id][0]).max())

    def same_source_top5(qid: str) -> float:
        doc = main_doc(qid)
        top5 = [recs[d].source_type for d, _ in ft[qid]["top"][:5] if d in recs]
        return sum(t == (doc.source_type if doc else None) for t in top5) / max(1, len(top5))

    def ratings(qid: str, k: int = 5) -> list[str]:
        q = by_id[qid]
        out = []
        for d, _ in ft[qid]["top"][:k]:
            if d in q.expected_doc_ids or d not in recs:
                continue
            r = cache.rating(q.text, recs[d])
            out.append(r.coverage if r else "unrated")
        return out

    def exp_rating(qid: str) -> str:
        doc = main_doc(qid)
        if doc is None:
            return "unrated"
        r = cache.rating(by_id[qid].text, doc)
        return r.coverage if r else "unrated"

    def gap(qid: str) -> float:
        return ft[qid]["top"][0][1] - ft[qid]["expected_score"]

    def count_of(values: list[str], label: str) -> str:
        return str(sum(v == label for v in values))

    table(
        group_rows(
            groups,
            {
                "cos(q, expected), median": lambda g: med(
                    [ft[q]["expected_score"] for q in g], "{:.3f}"
                ),
                "cos(q, gte #1), median": lambda g: med([ft[q]["top"][0][1] for q in g], "{:.3f}"),
                "gap #1 - expected, median": lambda g: med([gap(q) for q in g], "{:.3f}"),
                "gap < 0.02": lambda g: f"{sum(gap(q) < 0.02 for q in g)}/{len(g)}",
                "docs above expected, median": lambda g: med([exact[q] - 1 for q in g]),
                "near-dups above (cos>=0.8), median": lambda g: med(
                    [near_dups(q, NEAR_DUP[0]) for q in g if exact[q] > 1], "{:.1f}"
                ),
                "  questions with >=1 (0.8)": lambda g: (
                    f"{sum(near_dups(q, NEAR_DUP[0]) > 0 for q in g)}/{len(g)}"
                ),
                "  questions with >=1 (0.9)": lambda g: (
                    f"{sum(near_dups(q, NEAR_DUP[1]) > 0 for q in g)}/{len(g)}"
                ),
                "doc cos(expected, gte #1), median": lambda g: med(
                    [v for q in g if (v := doc_sim_top1(q)) is not None], "{:.3f}"
                ),
                "same source in gte top 5": lambda g: (
                    f"{statistics.mean(same_source_top5(q) for q in g):.0%}"
                ),
            },
        ),
        ["", *groups],
    )
    print(
        "Gemini ratings (cache only) of gte's top 5 non-expected documents,"
        " and of the expected one:\n"
    )
    rows = []
    for name, g in groups.items():
        rs = [r for q in g for r in ratings(q)]
        rated = [r for r in rs if r != "unrated"]
        ex = [exp_rating(q) for q in g]
        rows.append(
            [
                name,
                f"{len(rated)}/{len(rs)}",
                count_of(rs, "full"),
                count_of(rs, "partial"),
                count_of(rs, "none"),
                f"{sum(any(r == 'full' for r in ratings(q)) for q in g)}/{len(g)}",
                f"full {count_of(ex, 'full')}, partial {count_of(ex, 'partial')}, none "
                f"{count_of(ex, 'none')}, unrated {count_of(ex, 'unrated')}",
            ]
        )
    table(
        rows,
        [
            "group",
            "top-5 rated",
            "full",
            "partial",
            "none",
            "q with a full look-alike",
            "expected doc",
        ],
    )

    # 4. Per source.
    print("## 4. Per source of the expected document\n")
    by_src: dict[str, list[str]] = {}
    for qid in info:
        by_src.setdefault(info[qid]["source"], []).append(qid)
    table(
        [
            [
                src,
                len(g),
                f"{sum(exact[q] <= 10 for q in g)}",
                f"{sum(exact[q] <= 100 for q in g)}",
                f"{sum(bool(bm[q] and bm[q] <= 10) for q in g)}",
                f"{sum(bm[q] is not None for q in g)}",
                med([info[q]["tokens"] for q in g]),
            ]
            for src, g in sorted(by_src.items(), key=lambda t: -len(t[1]))
        ],
        ["source", "n", "gte R@10", "gte R@100", "BM25 R@10", "BM25 R@100", "tokens, median"],
    )

    # 5. Base vs fine-tuned.
    print("## 5. Base vs fine-tuned gte (exact ranks)\n")
    br = {q: base_rank(q) for q in ranks}
    table(
        [
            [f"R@{k}", sum(br[q] <= k for q in ranks), sum(exact[q] <= k for q in ranks)]
            for k in (1, 5, 10, 50, 100, 1000)
        ]
        + [["median rank", statistics.median(br.values()), statistics.median(exact.values())]],
        ["", "base", "fine-tuned"],
    )
    better = sum(exact[q] < br[q] for q in ranks)
    worse = sum(exact[q] > br[q] for q in ranks)
    print(
        f"Fine-tuned ranks the expected document higher for {better}, lower for {worse}, "
        f"same {n - better - worse}.\n"
    )

    if args.dump:
        dump(qs, ranks, ft, exact, bm, info, recs, main_doc, ratings, exp_rating, gap, near_dups)


def passage_test(
    groups: dict[str, list[str]], info: dict[str, dict[str, Any]], qs: list[Any], ft: Results
) -> None:
    """Would a ~1,000-character chunk around the answer match the question better?

    Embeds, on the CPU, the passage around the answer facts and, as a control, the first
    1,000 characters of the expected document (both with the title on top), and compares
    their cosine to the question with the whole-document vector's and gte's #1.

    Args:
        groups: Group name -> qids.
        info: Per-qid document facts, with "passage" and "start".
        qs: Questions.
        ft: Exact fine-tuned scores.
    """
    if PASSAGES.exists():
        sims = json.loads(PASSAGES.read_text())
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(finetuned_model_path(), device="cpu")
        ids = [q.id for q in qs if q.id in info]
        text_of = {q.id: q.text for q in qs}
        enc = lambda xs: np.asarray(model.encode(xs, batch_size=8, normalize_embeddings=True))  # noqa: E731
        qv = enc([text_of[i] for i in ids])
        pv = enc([info[i]["passage"] for i in ids])
        sv = enc([info[i]["start"] for i in ids])
        sims = {
            i: {"passage": float(qv[k] @ pv[k]), "start": float(qv[k] @ sv[k])}
            for k, i in enumerate(ids)
        }
        PASSAGES.write_text(json.dumps(sims))
    print("Passage test: cosine of the question to a ~1,000-char window around the answer\n")

    def m(g: list[str], f: Callable[[str], float]) -> str:
        return med([f(q) for q in g if q in sims], "{:.3f}")

    table(
        group_rows(
            groups,
            {
                "whole document": lambda g: m(g, lambda q: ft[q]["expected_score"]),
                "first 1,000 chars (control)": lambda g: m(g, lambda q: sims[q]["start"]),
                "window around the answer": lambda g: m(g, lambda q: sims[q]["passage"]),
                "window - whole document": lambda g: m(
                    g, lambda q: sims[q]["passage"] - ft[q]["expected_score"]
                ),
                "window beats gte #1 doc score": lambda g: (
                    f"{sum(sims[q]['passage'] > ft[q]['top'][0][1] for q in g if q in sims)}"
                    f"/{len(g)}"
                ),
                "start beats gte #1 doc score": lambda g: (
                    f"{sum(sims[q]['start'] > ft[q]['top'][0][1] for q in g if q in sims)}/{len(g)}"
                ),
            },
        ),
        ["", *groups],
    )


def dump(
    qs: list[Any],
    ranks: Results,
    ft: Results,
    exact: dict[str, int],
    bm: dict[str, int | None],
    info: dict[str, dict[str, Any]],
    recs: dict[str, DocumentRecord],
    main_doc: Callable[[str], DocumentRecord | None],
    ratings: Callable[[str], list[str]],
    exp_rating: Callable[[str], str],
    gap: Callable[[str], float],
    near_dups: Callable[[str, float], int],
) -> None:
    """Write one block per gte miss (not in the top 10) for categorizing by hand.

    Args:
        qs: Questions.
        ranks: Stored ANN ranks (unused beyond BM25).
        ft: Exact fine-tuned scores.
        exact: Exact fine-tuned rank per qid.
        bm: BM25 rank per qid.
        info: Per-qid document facts.
        recs: Loaded documents.
        main_doc: The expected document of a question.
        ratings: Cached ratings of gte's top 5.
        exp_rating: Cached rating of the expected document.
        gap: Score gap #1 - expected.
        near_dups: Near-duplicates above the expected document.
    """
    out = []
    for q in qs:
        if exact[q.id] <= 10 or q.id not in info:
            continue
        doc = main_doc(q.id)
        assert doc is not None
        body = normalize_content(doc.content)
        i = info[q.id]
        facts = q.answer_facts or [q.gold_answer]
        off, share = max((locate(f, body) for f in facts), key=lambda t: t[1])
        out.append(
            f"## {q.id}  gte rank {exact[q.id]}, BM25 {bm[q.id]}, gap {gap(q.id):.3f}, "
            f"near-dups(0.8) {near_dups(q.id, 0.8)}, expected rated {exp_rating(q.id)}, "
            f"top5 rated {ratings(q.id)}\n"
            f"Q: {q.text}\nA: {q.gold_answer}\nFacts: {facts}\n"
            f"Expected [{doc.source_type}, {i['tokens']} tok, {i['chunks']} chunks]: {i['title']}\n"
            f"  start: {body[:400]!r}\n"
            f"  facts at char {off} ({share:.0%} terms): {body[max(0, off - 100) : off + 500]!r}\n"
            + "".join(
                f"  gte #{k + 1} ({v:.3f}) [{recs[d].source_type}] "
                f"{recs[d].title.splitlines()[0][:100]}"
                f" :: {normalize_content(recs[d].content)[:250]!r}\n"
                for k, (d, v) in enumerate(ft[q.id]["top"][:3])
                if d in recs
            )
        )
    CASES.write_text("\n".join(out))
    print(f"Wrote {len(out)} cases to {CASES}")


if __name__ == "__main__":
    main()
