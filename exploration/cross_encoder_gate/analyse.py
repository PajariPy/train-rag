"""Cross-encoder gate, step 2: can the search scores tell when the cross-encoder is needed?

Per question of the dev reranking set (380 semantic), on the production pool (100+100):

- **outcome:** LateOn's top 5 vs "LateOn top 30 → cross-encoder"'s top 5, answered@5 (the
  expected document or a document Gemini rated "full", `reranker_dev/data/labels.json`) and
  strict@5. `needs_ce` = LateOn misses and the cross-encoder answers (a fix).
- **features:** read only from what exists before the cross-encoder runs: BM25's and gte's
  raw scores, the RRF order and LateOn's scores (strength, lead, agreement).

A gate sends a share of the questions (the most uncertain by a feature) to the cross-encoder
and keeps LateOn's top 5 for the rest. Printed: the bounds (never, always, oracle, random),
each feature's curve and AUC for `needs_ce`, and a small logistic regression scored by
cross-validation. Every question's row goes to `data/gate_rows.csv`.

Run from the repo root (after collect.py):
    uv run python exploration/cross_encoder_gate/analyse.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "reranker_dev"))

from orderings import DATA as DEV_DATA  # noqa: E402
from orderings import Question, load_labels, load_questions  # noqa: E402

TOP = 5
STEP = 1 / 64  # LateOn's fp16 score step near 30
RATES = (0.1, 0.2, 0.3, 0.5)
# Features where a LOW value means uncertain; the gate sends the lowest first.
FEATURES = (
    "bm25_top1",
    "bm25_gap",
    "bm25_rel_gap",
    "gte_top1",
    "gte_gap",
    "rrf_top1",
    "rrf_gap",
    "same_top1",
    "overlap10",
    "lateon_top1",
    "lateon_gap",
    "lateon_vs_fused5",
    "neg_lateon_close",
)
MODEL_FEATURES = ("lateon_gap", "overlap10", "bm25_rel_gap")
FOLDS = 5
REPEATS = 20


def gap(scores: list[float]) -> float:
    """Measure the lead of the best score over the fifth.

    Args:
        scores: Scores, best first.

    Returns:
        Top 1 minus top 5 (or the last, for a shorter list).
    """
    return scores[0] - scores[min(TOP, len(scores)) - 1]


def answered(top: list[str], question: Question, rated: dict[str, str], strict: bool) -> bool:
    """Check whether a top 5 holds the expected document or (lenient) a fully answering one.

    Args:
        top: Document ids, best first.
        question: The question.
        rated: Gemini's label per document id.
        strict: Count only the expected document.

    Returns:
        True when the top counts as right.
    """
    if question["expected_doc_id"] in top:
        return True

    return not strict and any(rated.get(doc_id) == "full" for doc_id in top)


def row(
    question: Question,
    search: dict,
    lateon: dict[str, float],
    ce: dict[str, float],
    rated: dict[str, str],
) -> dict[str, float | str | bool]:
    """Build one question's features and outcomes.

    Args:
        question: The question.
        search: Its raw BM25 and gte scores and fused order (collect.py).
        lateon: LateOn's score per pool document.
        ce: The cross-encoder's score per document of LateOn's top 30.
        rated: Gemini's label per document id.

    Returns:
        The row.
    """
    bm25 = [float(score) for _, score in search["bm25"]]
    gte = [float(score) for _, score in search["gte"]]
    fused_ids = [str(doc_id) for doc_id, _ in search["fused"]]
    rrf = [float(score) for _, score in search["fused"]]
    late_order = sorted(fused_ids, key=lambda doc_id: -lateon[doc_id])
    late_scores = [lateon[doc_id] for doc_id in late_order]
    ce_order = sorted(ce, key=lambda doc_id: -ce[doc_id])
    late_top, ce_top = late_order[:TOP], ce_order[:TOP]
    bm25_ids = [str(doc_id) for doc_id, _ in search["bm25"]]
    gte_ids = [str(doc_id) for doc_id, _ in search["gte"]]

    result: dict[str, float | str | bool] = {
        "qid": question["qid"],
        "split": question["split"],
        "in_pool": question["expected_doc_id"] in fused_ids,
        "bm25_top1": bm25[0],
        "bm25_gap": gap(bm25),
        "bm25_rel_gap": gap(bm25) / bm25[0] if bm25[0] else 0.0,
        "gte_top1": gte[0],
        "gte_gap": gap(gte),
        "rrf_top1": rrf[0],
        "rrf_gap": gap(rrf),
        "same_top1": float(bm25_ids[0] == gte_ids[0]),
        "overlap10": float(len(set(bm25_ids[:10]) & set(gte_ids[:10]))),
        "lateon_top1": late_scores[0],
        "lateon_gap": gap(late_scores),
        "lateon_vs_fused5": float(len(set(late_top) & set(fused_ids[:TOP]))),
        "neg_lateon_close": -float(sum(late_scores[0] - s <= 2 * STEP for s in late_scores)),
        "unlabelled": sum(
            d not in rated and d != question["expected_doc_id"] for d in set(late_top + ce_top)
        ),
    }
    for name, strict in (("ans", False), ("strict", True)):
        late_ok = answered(late_top, question, rated, strict)
        ce_ok = answered(ce_top, question, rated, strict)
        result[f"late_{name}"] = late_ok
        result[f"ce_{name}"] = ce_ok
        result[f"fix_{name}"] = ce_ok and not late_ok
        result[f"break_{name}"] = late_ok and not ce_ok

    return result


def load_rows() -> pd.DataFrame:
    """Build every question's row from collect.py's files and the stored scores and labels.

    Returns:
        One row per question with all three inputs.
    """
    searches = json.loads((HERE / "data" / "searches.json").read_text())
    lateon = json.loads((DEV_DATA / "deep_scores_lateon.json").read_text())
    ce = json.loads((DEV_DATA / "deep_ce_top30.json").read_text())
    labels = load_labels()
    rows = [
        row(question, searches[q], lateon[q], ce[q], labels.get(q, {}))
        for question in load_questions()
        if (q := question["qid"]) in searches and q in ce
    ]

    return pd.DataFrame(rows)


def gated(rows: pd.DataFrame, send: np.ndarray, name: str) -> float:
    """Measure a gate: the cross-encoder's top 5 for sent questions, LateOn's for the rest.

    Args:
        rows: The questions.
        send: True for each question sent to the cross-encoder.
        name: "ans" or "strict".

    Returns:
        Recall@5 in percent.
    """
    right = np.where(send, rows[f"ce_{name}"], rows[f"late_{name}"])

    return 100 * float(np.mean(right))


def lowest(values: np.ndarray, rate: float) -> np.ndarray:
    """Pick the given share of questions with the lowest values (most uncertain).

    Args:
        values: One value per question; low means uncertain.
        rate: Share to send.

    Returns:
        A mask of the sent questions.
    """
    count = round(rate * len(values))
    order = np.argsort(values, kind="stable")
    send = np.zeros(len(values), dtype=bool)
    send[order[:count]] = True

    return send


def curve_line(rows: pd.DataFrame, label: str, uncertainty: np.ndarray) -> str:
    """Write one table line: AUC for fixes and answered@5 / strict@5 at each send rate.

    Args:
        rows: The questions.
        label: The line's name.
        uncertainty: One value per question; low means send first.

    Returns:
        The Markdown table line.
    """
    fixes = rows["fix_ans"].to_numpy()
    auc = roc_auc_score(fixes, -uncertainty) if 0 < fixes.sum() < len(fixes) else float("nan")
    cells = []
    for rate in RATES:
        send = lowest(uncertainty, rate)
        caught = int((send & fixes).sum())
        broke = int((send & rows["break_ans"].to_numpy()).sum())
        cells.append(
            f"{gated(rows, send, 'ans'):.1f} / {gated(rows, send, 'strict'):.1f} "
            f"({caught}+ {broke}−)"
        )

    return f"| {label} | {auc:.2f} | " + " | ".join(cells) + " |"


def cross_validated(rows: pd.DataFrame, features: tuple[str, ...]) -> np.ndarray:
    """Score every question by a logistic regression trained on the other folds.

    Repeated with reshuffled folds; the scores are averaged, so each question's score comes
    only from models that never saw it.

    Args:
        rows: The questions.
        features: Feature columns.

    Returns:
        One uncertainty per question (minus the predicted chance of a fix).
    """
    x = rows[list(features)].to_numpy(dtype=float)
    y = rows["fix_ans"].to_numpy(dtype=int)
    total = np.zeros(len(rows))
    for seed in range(REPEATS):
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
        for train, test in folds.split(x, y):
            model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
            model.fit(x[train], y[train])
            total[test] += model.predict_proba(x[test])[:, 1]

    return -total / REPEATS


def report(rows: pd.DataFrame) -> None:
    """Print the counts, the bounds, every feature's curve and the cross-validated model.

    Args:
        rows: The questions.
    """
    n = len(rows)
    print(f"questions: {n}; unlabelled docs in either top 5: {int(rows['unlabelled'].sum())}")
    print(f"expected document in the 100+100 pool: {100 * rows['in_pool'].mean():.1f}%\n")
    for name in ("ans", "strict"):
        late, ce = rows[f"late_{name}"], rows[f"ce_{name}"]
        both, fix = int((late & ce).sum()), int(rows[f"fix_{name}"].sum())
        broke, neither = int(rows[f"break_{name}"].sum()), int((~late & ~ce).sum())
        print(f"{name}@5: both {both}, CE fixes {fix}, CE breaks {broke}, neither {neither}")
        print(
            f"  never {100 * late.mean():.1f}%  always {100 * ce.mean():.1f}%  "
            f"oracle {100 * (late | ce).mean():.1f}%"
        )

    never, always = 100 * rows["late_ans"].mean(), 100 * rows["ce_ans"].mean()
    header = " | ".join(f"send {int(100 * r)}%" for r in RATES)
    print("\nanswered@5 / strict@5 (fixes caught+ breaks caught−) per send rate\n")
    print(f"| Gate | AUC (fix) | {header} |")
    print("|---|--:|" + "--:|" * len(RATES))
    random_cells = " | ".join(f"{never + r * (always - never):.1f}" for r in RATES)
    print(f"| random (answered@5, expected) | 0.50 | {random_cells} |")
    oracle = np.where(rows["fix_ans"], -2.0, np.where(rows["break_ans"], 1.0, 0.0))
    print(curve_line(rows, "oracle", oracle))
    for feature in FEATURES:
        print(curve_line(rows, feature, rows[feature].to_numpy(dtype=float)))
    model = cross_validated(rows, MODEL_FEATURES)
    print(curve_line(rows, f"logistic ({', '.join(MODEL_FEATURES)}), {FOLDS}-fold CV", model))

    rows.to_csv(HERE / "data" / "gate_rows.csv", index=False)


def main() -> None:
    """Build the rows and print the report."""
    report(load_rows())


if __name__ == "__main__":
    main()
