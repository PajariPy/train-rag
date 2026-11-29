import json, sys
from pathlib import Path
sys.path.insert(0, "exploration/question_ambiguity")
from answers import RatingCache  # noqa
from sqlmodel import Session
from train_rag.data_loaders import EnterpriseRagBenchLoader
from train_rag.database import get_engine
from train_rag.models import QuestionType
from train_rag.repository.document import ids_of_doc_ids, load_documents
from train_rag.repository.question import load_questions

D = Path("exploration/field_agent_review/data")
pool = json.loads((D / "test_pool_fp32.json").read_text())
ranks = json.loads((D / "test_ranks.json").read_text())
with Session(get_engine()) as s:
    qs = {q.id: q for q in load_questions(s, EnterpriseRagBenchLoader.name, QuestionType.SEMANTIC, None)}
print("questions", len(pool))

def by_score(scores, keep=None):
    return sorted([d for d in scores if keep is None or d in keep], key=scores.get, reverse=True)

def small(q):
    return set(ranks[q]["gte"][:50]) | set(ranks[q]["bm25"][:50])

def blend(late, ce):
    return sorted(late[:30], key=ce.get, reverse=True) + late[30:]

orders = {}
for size in ("50+50", "100+100"):
    for name, key in [("LateOn fp16 (stored)", "lateon"), ("LateOn fp16 (recomputed)", "lateon_fp16"), ("LateOn fp32", "lateon_fp32"), ("cross-encoder (stored)", "ce")]:
        orders[(size, name)] = {q: by_score(p[key], small(q) if size == "50+50" else None) for q, p in pool.items()}
    for name, key in [("LateOn fp16 top 30 → CE", "lateon"), ("LateOn fp32 top 30 → CE", "lateon_fp32")]:
        orders[(size, name)] = {q: blend(orders[(size, name.replace(" top 30 → CE", "").replace("fp16", "fp16 (stored)"))][q], p["ce"]) for q, p in pool.items()}

need = {d for o in orders.values() for q, l in o.items() for d in l[:5]}
with Session(get_engine()) as s:
    recs = {}
    for r in load_documents(s, sorted(ids_of_doc_ids(s, EnterpriseRagBenchLoader.name, sorted(need)))):
        recs.setdefault(r.doc_id, r)
cache = RatingCache()

def rank(q, order):
    pl = [order.index(d) + 1 for d in qs[q].expected_doc_ids if d in order]
    return min(pl) if pl else 999

print("| Pool | Reranker | MRR | R@1 | R@5 | R@10 | R@20 | answered@5 | unrated top-5 |")
print("|---|---|--:|--:|--:|--:|--:|--:|--:|")
R = {}
for (size, name), o in orders.items():
    rk = {q: rank(q, l) for q, l in o.items()}; R[(size, name)] = rk
    n = len(rk)
    mrr = sum(1 / r for r in rk.values() if r < 999) / n
    rec = [f"{100*sum(r <= k for r in rk.values())/n:.1f}%" for k in (1, 5, 10, 20)]
    ans = unr = 0
    for q, l in o.items():
        ok = rk[q] <= 5
        for d in l[:5]:
            rt = cache.rating(qs[q].text, recs[d]) if d in recs else None
            if rt is None: unr += 1
            elif rt.coverage == "full": ok = True
        ans += ok
    print(f"| {size} | {name} | {mrr:.3f} | " + " | ".join(rec) + f" | {100*ans/n:.1f}% | {unr} |")

a, b = R[("50+50", "LateOn fp16 (stored)")], R[("50+50", "LateOn fp32")]
print("into top5", sum(a[q] > 5 and b[q] <= 5 for q in a), "out of top5", sum(a[q] <= 5 and b[q] > 5 for q in a),
      "rank changed", sum(a[q] != b[q] for q in a), "better", sum(b[q] < a[q] for q in a), "worse", sum(b[q] > a[q] for q in a))
for size in ("50+50", "100+100"):
    for key in ("lateon", "lateon_fp32", "ce"):
        sh = [len({p[key][d] for d in p["pool"] if size == "100+100" or d in small(q)}) / len([d for d in p["pool"] if size == "100+100" or d in small(q)]) for q, p in pool.items()]
        print(size, key, "distinct share mean", round(sum(sh) / len(sh), 3), "min", round(min(sh), 3))
diffs = [abs(p["lateon_fp16"][d] - p["lateon"][d]) for p in pool.values() for d in p["pool"]]
print("fp16 reproduction max abs diff", max(diffs), "nonzero", sum(x > 0 for x in diffs), "of", len(diffs))
d32 = [abs(p["lateon_fp32"][d] - p["lateon"][d]) for p in pool.values() for d in p["pool"]]
print("fp32 - fp16 max abs", max(d32), "mean", sum(d32) / len(d32))
