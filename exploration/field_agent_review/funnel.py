"""Funnel on the 125 test semantic questions: pool → reranker → strict and answered.

Orderings: the first search at each reranker's planned pool (cross-encoder 50 + 50, LateOn
100 + 100), matched pools, LateOn top 30 reordered by the cross-encoder, and both agent runs.
Reads data/test_pool.json (pool + both rerankers' scores), data/test_ranks.json (gte and BM25
top 100) and the agent logs. Answered = the expected document or a document Gemini rated
"full" (shared cache of exploration/question_ambiguity/answers.py).

Usage (from the repo root):
    uv run python exploration/field_agent_review/funnel.py --estimate
    uv run python exploration/field_agent_review/funnel.py --rate 5 [--workflow KEY --step NAME]
    uv run python exploration/field_agent_review/funnel.py            # the report
"""

import argparse
import json
import random
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "exploration/question_ambiguity")
from answers import CACHE, RatingCache, prompt_text, prompts, rate  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from sqlmodel import Session  # noqa: E402

from train_rag.data_loaders import EnterpriseRagBenchLoader  # noqa: E402
from train_rag.database import get_engine  # noqa: E402
from train_rag.evaluation.usage import INPUT_PRICE, OUTPUT_PRICE, UsageMeter  # noqa: E402
from train_rag.gemini_client import gemini_client  # noqa: E402
from train_rag.models import QuestionType  # noqa: E402
from train_rag.progress.recorder import RunProgress  # noqa: E402
from train_rag.repository.document import ids_of_doc_ids, load_documents  # noqa: E402
from train_rag.repository.question import load_questions  # noqa: E402

D = Path("exploration/field_agent_review/data")
TOP, KS, SMALL, BLEND = 5, (1, 5, 10, 20), 50, 30

ap = argparse.ArgumentParser()
ap.add_argument("--estimate", action="store_true")
ap.add_argument("--rate", type=float, help="rate the missing pairs, stopping past this many $")
ap.add_argument("--workflow")
ap.add_argument("--step")
ap.add_argument("--doc", action="store_true", help="print the tables of the docs note")
args = ap.parse_args()

with Session(get_engine()) as s:
    qs = {
        q.id: q
        for q in load_questions(s, EnterpriseRagBenchLoader.name, QuestionType.SEMANTIC, None)
    }
by_text = {q.text: q for q in qs.values()}
pool = json.loads((D / "test_pool.json").read_text())
ranks = json.loads((D / "test_ranks.json").read_text())


def agent(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        q = by_text[r["question"]]
        seen = set(r["scores"]) | {d for hits in r["searches"].values() for d in hits}
        out[q.id] = {"order": r["ranking"], "pool": set(r["scores"]), "seen": seen}
    return out


def by_score(scores: dict, keep: set | None = None) -> list:
    return sorted([d for d in scores if keep is None or d in keep], key=scores.get, reverse=True)


def first(name: str) -> dict:
    out = {}
    for qid, p in pool.items():
        small = set(ranks[qid]["gte"][:SMALL]) | set(ranks[qid]["bm25"][:SMALL])
        big = set(p["pool"])
        if name == "no reranker, 100+100":
            order, kept = p["pool"], big
        elif name == "cross-encoder, 50+50 (planned)":
            order, kept = by_score(p["ce"], small), small
        elif name == "LateOn, 50+50":
            order, kept = by_score(p["lateon"], small), small
        elif name == "LateOn, 100+100 (deployed)":
            order, kept = by_score(p["lateon"]), big
        elif name == "cross-encoder, 100+100 (too slow)":
            order, kept = by_score(p["ce"]), big
        else:  # LateOn top 30, reordered by the cross-encoder
            late = by_score(p["lateon"])
            order = sorted(late[:BLEND], key=p["ce"].get, reverse=True) + late[BLEND:]
            kept = big
        out[qid] = {"order": order, "pool": kept, "seen": kept}
    return out


NAMES = (
    "no reranker, 100+100",
    "cross-encoder, 50+50 (planned)",
    "LateOn, 50+50",
    "LateOn, 100+100 (deployed)",
    "LateOn top 30 + cross-encoder, 100+100",
    "cross-encoder, 100+100 (too slow)",
)
systems = {f"first search, {n}": first(n) for n in NAMES}
agents = {
    "agent, cross-encoder 50+50 (24 Nov)": agent(D / "run-2026-11-24.jsonl"),
    "agent, LateOn 100+100 (25 Nov)": agent(D / "run-2026-11-25-lateon.jsonl"),
}
systems.update(agents)

pairs = {(qid, d) for runs in systems.values() for qid, r in runs.items() for d in r["order"][:TOP]}
pairs |= {(qid, d) for qid in pool for d in qs[qid].expected_doc_ids}
with Session(get_engine()) as s:
    ids = ids_of_doc_ids(s, EnterpriseRagBenchLoader.name, sorted({d for _, d in pairs}))
    recs: dict = {}
    for rec in load_documents(s, sorted(ids)):
        recs.setdefault(rec.doc_id, rec)
cache = RatingCache()
todo = [
    (qid, d)
    for qid, d in sorted(pairs)
    if d in recs and cache.rating(qs[qid].text, recs[d]) is None
]

if args.estimate:
    cached = json.loads(CACHE.read_text()).values()
    out_tok = (
        statistics.mean(
            sum(len(v.get(f, "")) for f in ("reasoning", "answer", "quote")) / 4 for v in cached
        )
        + 10
    )
    system = len(prompts()["document_answer_instructions"])
    in_tok = sum(system + len(prompt_text(qs[q].text, recs[d])) for q, d in todo) / 4
    cost = in_tok * INPUT_PRICE / 1e6 + len(todo) * out_tok * OUTPUT_PRICE / 1e6
    print(
        f"{len(pairs)} pairs, {len(pairs) - len(todo)} cached, {len(todo)} to rate: "
        f"{in_tok / 1e6:.2f}M input tokens ≈ ${cost:.2f}"
    )
    sys.exit()

if args.rate is not None:
    load_dotenv(".env")
    client, usage = gemini_client(), UsageMeter()
    try:
        with (
            RunProgress(
                get_engine(),
                "test funnel: answers-it ratings (Gemini)",
                len(todo),
                unit="pairs",
                workflow=args.workflow,
                step=args.step,
            ) as p,
            ThreadPoolExecutor(8) as ex,
        ):
            for i in range(0, len(todo), 40):
                if usage.cost() > args.rate:
                    print("stopped at the cap")
                    break
                batch = todo[i : i + 40]
                list(ex.map(lambda x: rate(client, usage, cache, qs[x[0]].text, recs[x[1]]), batch))
                cache.save()
                p.advance("rating", len(batch), note=f"Gemini: ${usage.cost():.2f}")
    finally:
        cache.save()
        print(usage.report())
    sys.exit()


def pct(n: int, total: int) -> str:
    return f"{100 * n / total:.1f}%" if total else "-"


if args.doc:
    from train_rag.fusion import RRF_K

    def rrf(lists: list[list[str]]) -> list[str]:
        score: dict[str, float] = {}
        for ranking in lists:
            for place, d in enumerate(ranking, start=1):
                score[d] = score.get(d, 0.0) + 1 / (RRF_K + place)
        return sorted(score, key=score.get, reverse=True)

    def row(name: str, orders: dict[str, list[str]]) -> str:
        found = []
        for qid, order in orders.items():
            places = [order.index(d) + 1 for d in qs[qid].expected_doc_ids if d in order]
            found.append(min(places) if places else None)
        n = len(found)
        mrr = sum(1 / r for r in found if r) / n
        recall = [pct(sum(1 for r in found if r and r <= k), n) for k in KS]
        return f"| {name} | {mrr:.3f} | " + " | ".join(recall) + f" | {pct(sum(1 for r in found if r), n)} |"

    head = "| {} | MRR | R@1 | R@5 | R@10 | R@20 | In pool |\n|---|--:|--:|--:|--:|--:|--:|"
    print("RETRIEVAL ONLY")
    print(head.format("Search"))
    for n in (SMALL, 100):
        print(row(f"gte top {n}", {q: ranks[q]["gte"][:n] for q in pool}))
        print(row(f"BM25 top {n}", {q: ranks[q]["bm25"][:n] for q in pool}))
        print(row(f"gte + BM25 fused, {n}+{n}", {q: rrf([ranks[q]["gte"][:n], ranks[q]["bm25"][:n]]) for q in pool}))
    for n in (SMALL, 100):
        print(f"\nRERANKERS ON {n}+{n}")
        print(head.format("Reranker"))
        def keep(q: str) -> set:
            return set(ranks[q]["gte"][:n]) | set(ranks[q]["bm25"][:n])
        fused = {q: rrf([ranks[q]["gte"][:n], ranks[q]["bm25"][:n]]) for q in pool}
        ce = {q: by_score(pool[q]["ce"], keep(q)) for q in pool}
        late = {q: by_score(pool[q]["lateon"], keep(q)) for q in pool}
        blend = {q: sorted(late[q][:BLEND], key=pool[q]["ce"].get, reverse=True) + late[q][BLEND:] for q in pool}
        print(row("none (fusion order)", fused))
        print(row("cross-encoder", ce))
        print(row("LateOn", late))
        print(row(f"LateOn top {BLEND} → cross-encoder", blend))
    sys.exit()

def answered(qid: str, docs: list) -> bool:
    q = qs[qid]
    for d in docs:
        if d in q.expected_doc_ids:
            return True
        r = cache.rating(q.text, recs[d]) if d in recs else None
        if r is not None and r.coverage == "full":
            return True
    return False


def pct(n: int, total: int) -> str:
    return f"{100 * n / total:.1f}%" if total else "-"


print(
    "| Ordering | In pool | R@1 | R@5 | R@10 | R@20 | In pool → top 5 | answered@1 | answered@5 "
    "| unrated |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
)
outcomes = {}
for name, runs in systems.items():
    qids = [q for q in runs if q in pool]
    n = len(qids)
    rank = {
        q: min(
            [runs[q]["order"].index(d) + 1 for d in qs[q].expected_doc_ids if d in runs[q]["order"]]
            or [999]
        )
        for q in qids
    }
    outcomes[name] = rank
    covered = [q for q in qids if set(qs[q].expected_doc_ids) & runs[q]["pool"]]
    unrated = sum(
        1
        for q in qids
        for d in runs[q]["order"][:TOP]
        if d in recs and cache.rating(qs[q].text, recs[d]) is None
    )
    cells = [pct(len(covered), n)] + [pct(sum(rank[q] <= k for q in qids), n) for k in KS]
    cells += [
        pct(sum(rank[q] <= TOP for q in covered), len(covered)),
        pct(sum(answered(q, runs[q]["order"][:1]) for q in qids), n),
        pct(sum(answered(q, runs[q]["order"][:TOP]) for q in qids), n),
        str(unrated),
    ]
    print(f"| {name} (n={n}) | " + " | ".join(cells) + " |")

print()
for name, runs in agents.items():
    qids = [q for q in runs if q in pool]
    seen = sum(1 for q in qids if set(qs[q].expected_doc_ids) & runs[q]["seen"])
    print(f"{name}: expected doc seen by any search (top 50 logged) or final 100: {pct(seen, len(qids))}")

random.seed(7)
print("\nSpot-check (expected document's rank per ordering, 999 = not in the ranking):")
for qid in random.sample(sorted(pool), 3):
    print(f"  {qid}: " + ", ".join(f"{n.split(',')[-1].strip()}={outcomes[n][qid]}" for n in list(systems)[1:5]))
