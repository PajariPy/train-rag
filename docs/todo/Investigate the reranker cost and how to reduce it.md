Find out what reranking really costs on AWS, and how to bring it down without losing the quality it adds. ^desc

## Result (29 Nov): closed, the pipeline keeps LateOn

- **Decision (29 Nov):** the reranker work is closed. The final pipeline keeps LateOn on 100+100 candidates, and the answer step reads the top 10 documents (29 Nov section below). The final evaluation measures accuracy on the user questions; only then do we decide whether accuracy needs more investment.
- **Not taken:** "LateOn top 30 → cross-encoder" (+15 points strict@5 on the test set, ~+1 on dev) and the cross-encoder gate (on test no better than random sending at the same cost). Reopen if the final evaluation shows retrieval as the main loss.
- **Kept from this work:** the cost projection (24 Nov), the dev reranking set, LateOn with 100 candidates (25 Nov), the funnel and the answer from 10 documents (29 Nov).

## Current state (26 Nov)

- **Pipeline today:** LateOn reranks the union of gte's and BM25's top 100 (decided 25 Nov on the dev set).
- **Open again:** on the 125 benchmark semantic questions LateOn ranks far below the cross-encoder (MRR 0.36 vs 0.54 on the same pool); "LateOn top 30 → cross-encoder" closes most of the gap at the top (MRR 0.533). Details in the 26 Nov section below.
- **29 Nov, decided:** the answer step reads the top 10 documents instead of 5 (dev test, 50 questions): 14 of 15 misses with the expected document at places 6–10 become correct, 1 of 34 right answers lost, input tokens ×2 (≈ $6 per 1,000 questions). Goes into the final pipeline. Details in "29 Nov: answer step reads 10 documents".
- **29 Nov:** cross-encoder gate tested on dev and test; numbers recorded, decision pending (29 Nov section).
- **28 Nov:** best-passage result cards for the agent gave no gain on dev (R@5 45.0% both, 60 questions); the loss is in the reranker's top, not the agent's choice. Details in the 28 Nov section.
- **Next:** decide whether 30 cross-encoder scores per search are affordable in prod; if yes, test it with the agent on the dev sets (paid, ~$2) before the final evaluation.

Sections below: newest first, then the history and the original plan.

## 29 Nov: answer step reads 10 documents (decided: use it)

**Question:** the agent's final order often has the right document just below the 5 the answer model reads. On the 125 test questions (25 Nov LateOn agent run) the expected document is within the top 5 / 10 / 20 for 44.0 / 52.0 / 60.8% of questions; an answering document (cached ratings only, a lower bound) for 58.4 / 69.6 / 77.6%. 28% have the expected document outside the 100 candidates (26 never found by any search). Does showing the answer model more documents turn those into right answers, or does it get distracted?

**Cost of 10 instead of 5** (measured document lengths, cut at 12,000 characters as production does): places 6–10 add ~31,000 characters ≈ 7,800 tokens per question, ≈ $0.006 at Gemini 3.8 Flash input prices, ≈ $6 per 1,000 questions; the answer step's input roughly doubles. Top 20 would add ≈ 23,000 tokens (≈ $17 per 1,000).

**Test (dev reranking set, 50 questions, $1.03):** the production answer step (`answer_from_hits`) twice per question on today's pool (100+100, LateOn order), top 5 vs top 10; only the document count changes. The dev questions have no gold answer, so the reference is what the expected document says (its Gemini rating, shared cache), graded by the production judge (`GeminiJudge`).
- **Gain group:** all 16 questions with the expected document at LateOn places 6–10 (≈ 4% of the dev set).
- **Harm group:** 34 random questions with the expected document in the top 5.
- dev-099 left out: its expected document doesn't answer its own question.

| Group | Questions | Documents shown | Judged correct | Cites the expected doc | Expected doc is the main (first) source | "Not found" | Input tokens / question |
|---|--:|--:|--:|--:|--:|--:|--:|
| Gain (expected at 6–10) | 15 | 5 | 0 (0%) | 0 | 0 | 1 | 6,700 |
| Gain (expected at 6–10) | 15 | 10 | 14 (93%) | 15 | 8 | 0 | 13,000 |
| Harm (expected in top 5) | 34 | 5 | 34 (100%) | 34 | 29 | 0 | 6,500 |
| Harm (expected in top 5) | 34 | 10 | 33 (97%) | 33 | 28 | 1 | 12,800 |

- At 5 documents the gain-group misses are confidently wrong (a look-alike case: another incident, another customer pilot), not "not found".
- At 10, the 93% is generous: the answers cite 6 documents on average and often lay out several cases; the judge accepts an answer when one listed case matches. The expected document is the main source in 8 of 15.
- One loss: dev-015 ("not found" at 10 after a partial answer at 5; its reference is itself rated only "partial").

**Decision (29 Nov):** success. The final pipeline's answer step reads the top 10 documents. Expected effect, estimated rather than measured: +2–4 points on dev, larger on the test set (8% of questions have the expected document at places 6–10), for ≈ $6 per 1,000 questions.

**Reproduce:** `uv run python exploration/answer_depth/top10_answers.py --report` (`--estimate`, `--limit N --cap $`); positions: `exploration/field_agent_review/final_positions.py`. Data: `exploration/answer_depth/data/answers.jsonl` (answer, cited docs, tokens, verdict and judge reasoning per question and depth).

## 29 Nov: cross-encoder gate (decision pending)

**Question:** can we send only the questions we're uncertain about to the cross-encoder ("LateOn top 30 → cross-encoder"), and keep LateOn's top 5 for the rest? The gate may use only what exists before the cross-encoder runs: BM25's and gte's raw scores, the RRF order, LateOn's scores.

**Labels (no hand labelling):** per question, compare LateOn's top 5 with the cross-encoder's top 5 (answered@5: the expected document or one Gemini rated "full"). **Fix** = LateOn wrong, cross-encoder right; **break** = LateOn right, cross-encoder wrong; otherwise sending changes nothing.

**Features (13):** BM25 and gte best score and lead (#1 − #5), BM25 relative lead, RRF best score and lead, gte and BM25 same #1, shared top 10, LateOn best score and lead, LateOn top 5 shared with the fused top 5, and the **LateOn crowd** (documents within 2/64 of LateOn's best score, the best included).

### Dev: reranking set, 380 semantic questions, 100+100 pool

18 fixes, 14 breaks. Never 82.1%, always 83.2%, perfect gate 86.8% (answered@5).

Send 30% (114 questions), cross-validated for the models (5-fold × 20):

| Gate | AUC (fix) | Fixes caught (of 18) | Breaks caught (of 14) | Net | answered@5 | strict@5 |
|---|--:|--:|--:|--:|--:|--:|
| LateOn crowd | 0.68 | 10 | 2 | +8 | 84.2% | 40.5% |
| LateOn lead | 0.68 | 8 | 1 | +7 | 83.9% | 40.5% |
| RRF best score / lead | 0.59 / 0.54 | 7 / 8 | 3 / 4 | +4 | 83.2% | 40.3% / 39.5% |
| gte best score / lead | 0.50 / 0.54 | 5 / 6 | 3 / 8 | +2 / −2 | 82.6% / 81.6% | 39.5% / 38.7% |
| BM25 best score / lead | 0.44 / 0.42 | 5 / 4 | 4 / 5 | +1 / −1 | 82.4% / 81.8% | 39.2% / 39.5% |
| Logistic, 3 features | 0.63 | 9 | 2 | +7 | 83.9% | 41.3% |
| Ridge on gain, all features | 0.61 | 9 | 4 | +5 | 83.4% | 40.3% |
| Random forest (fix / gain) | 0.47 / 0.49 | 5 / 4 | 5 / 2 | 0 / +2 | 82.1% / 82.6% | 39.7% / 40.0% |
| XGBoost (fix / gain) | 0.43 / 0.48 | 6 / 4 | 6 / 3 | 0 / +1 | 82.1% / 82.4% | 40.0% / 38.7% |
| Random (expected) | 0.50 | ~5 | ~4 | ~+1 | ~82.4% | |

Rule fixed on dev: send when the crowd is ≥ 5 → 136 sent (36%), 12 fixes and 2 breaks caught, 84.7% answered@5, 40.8% strict@5 (dev 85.0%, dev_slack 84.5%). Feature and threshold were chosen on dev.

### Test: 125 semantic questions, rule fixed (crowd ≥ 5)

22 fixes, 3 breaks.

| Gate | Sent | Fixes caught (of 22) | Breaks caught (of 3) | Net | answered@5 | strict@5 |
|---|--:|--:|--:|--:|--:|--:|
| Never | 0 | 0 | 0 | 0 | 58.4% | 43.2% |
| Always | 125 | 22 | 3 | +19 | 73.6% | 60.8% |
| Random 61 (expected) | 61 | ~11 | ~1.5 | ~+9 | ~65.8% | ~51.8% |
| Perfect gate | 22 | 22 | 0 | +22 | 76.0% | 61.6% |
| Rule crowd ≥ 5 | 61 (49%) | 11 | 3 | +8 | 64.8% | 52.0% |

By crowd size on test (questions, LateOn answered@5, fixes, breaks): 1: 20, 75%, 2, 0 · 2–4: 44, 68%, 9, 0 · 5–9: 39, 38%, 9, 2 · ≥10: 22, 59%, 2, 1.

**Open for decision:** what to do with the gate, and the dev-vs-test gap (the cross-encoder adds ~1 point on the dev reranking set, ~15 on test).

**Reproduce** (from the repo root; `exploration/cross_encoder_gate/`): `collect.py` (raw search scores and the cross-encoder on LateOn's top 30 for the 380 dev questions, local), `exploration/reranker_dev/label.py --ordering "deep lateon @100" --ordering "deep lateon top 30 + cross-encoder @100"` (314 new pairs, $0.61), `analyse.py` (single features, logistic), `models.py` (random forest, XGBoost, logistic, ridge; ~6 min), `test_check.py` (the test check from the saved pools, free). Anchors: BM25 lists identical 379/380; LateOn answered@5 82.1% equals the stored deep LateOn @100; test LateOn strict@5 43.2% and top 30 → CE 60.8% equal the 26 Nov funnel. Data: `exploration/cross_encoder_gate/data/` (`searches.json`, `gate_rows.csv`, `test_rows.json`), `exploration/reranker_dev/data/deep_ce_top30.json`.

## 28 Nov: agent result cards with the best passage, not the start (dev, no gain)

**Idea:** the agent picks documents from cards that show the first 300 characters; the details that tell look-alikes apart sit further down. `field-agent-passages` cuts each shown document into ~300-character passages and puts the one closest to the agent's query (fine-tuned gte) on the card, marked "…" when it isn't the start.

**Result:** 60 of the 118 semantic dev questions (`dev_set.jsonl`), both variants on the same questions, LateOn pipeline, no asking, no answer.

| Cards | MRR | R@1 | R@5 | R@10 | Shown to the agent | Shown, not in the final 5 |
|---|--:|--:|--:|--:|--:|--:|
| Start of the text (`field-agent`) | 0.419 | 38.3% | 45.0% | 50.0% | 51.7% | 4 |
| Best passage (`field-agent-passages`) | 0.416 | 38.3% | 45.0% | 46.7% | 53.3% | 5 |

- ✗ No difference: per question the passages won 2 and lost 2.
- Why: on dev the expected document was shown to the agent but not picked in only 4–5 of 60 questions. The searches found it (top 50) in 45 of 60, but it reached a search's top 10 in only ~31: the loss is in what reaches the top of each search (the reranker), not in the agent's choice.
- The test-set picture (shown but not picked for 12–17 points) didn't carry over to dev.
- Passages add ~10–20 s per question (embedding every shown document's passages).
- **Decision (28 Nov):** keep the code as a separate retriever (`field-agent-passages`), off by default; the pipeline doesn't change.

**Reproduce:** `uv run python exploration/field_agent_review/passage_cards_dev.py --report` (from the logs `exploration/field_agent_review/data/dev-cards-field-agent*.jsonl`); the run: `--limit 58 --cap 6` after a 2-question smoke. Gemini ≈ $4.1 in all. Caveat: 60 questions detect only large effects.

## 26 Nov: semantic retrieval and rerankers on the 125 benchmark questions

All numbers: the 125 semantic benchmark questions, the first search without query rewrites, the expected document counted (strict). Definitions and the rest at the bottom of this section.

### 1. Retrieval only (no reranker)


| Search                        | MRR       | R@1   | R@5   | R@10  | R@20  | In pool |
| ----------------------------- | ---------: | -----: | -----: | -----: | -----: | -------: |
| gte top 50                    | 0.123     | 5.6%  | 19.2% | 25.6% | 32.8% | 47.2%   |
| BM25 top 50                   | 0.304     | 22.4% | 37.6% | 45.6% | 52.0% | 62.4%   |
| **gte + BM25 fused, 50+50**   | **0.315** | 20.8% | 44.0% | 51.2% | 56.0% | 75.2%   |
| gte top 100                   | 0.124     | 5.6%  | 19.2% | 25.6% | 32.8% | 56.0%   |
| BM25 top 100                  | 0.305     | 22.4% | 37.6% | 45.6% | 52.0% | 65.6%   |
| **gte + BM25 fused, 100+100** | **0.312** | 20.8% | 41.6% | 51.2% | 56.8% | 80.8%   |


- Retrieval alone puts the expected document first for ~21% of questions and in the top 5 for 42–44%.
- It does find it far more often: 75% of questions within 50+50, 81% within 100+100. That is the ceiling any reranker works under.
- BM25 carries the semantic questions; gte adds the documents BM25 misses (the fused pool is 13–15 points above BM25 alone).

### 2. Rerankers side by side, same pool

The reranker reorders the same fused pool; *In pool* is therefore the same in each table.

**Pool 50+50 (~97 documents; the cross-encoder's planned setting)**


| Reranker                      | MRR       | R@1   | R@5   | R@10  | R@20  | In pool |
| ----------------------------- | ---------: | -----: | -----: | -----: | -----: | -------: |
| none (fusion order)           | 0.315     | 20.8% | 44.0% | 51.2% | 56.0% | 75.2%   |
| **cross-encoder**             | **0.542** | 47.2% | 62.4% | 68.8% | 71.2% | 75.2%   |
| LateOn                        | 0.369     | 29.6% | 44.0% | 56.0% | 62.4% | 75.2%   |
| LateOn top 30 → cross-encoder | 0.533     | 46.4% | 63.2% | 65.6% | 68.8% | 75.2%   |


**Pool 100+100 (~190 documents; LateOn's deployed setting)**


| Reranker                          | MRR       | R@1   | R@5   | R@10  | R@20  | In pool |
| --------------------------------- | ---------: | -----: | -----: | -----: | -----: | -------: |
| none (fusion order)               | 0.312     | 20.8% | 41.6% | 51.2% | 56.8% | 80.8%   |
| cross-encoder (too slow for prod) | **0.555** | 48.0% | 64.0% | 73.6% | 76.0% | 80.8%   |
| LateOn                            | 0.363     | 29.6% | 43.2% | 52.0% | 60.0% | 80.8%   |
| LateOn top 30 → cross-encoder     | 0.533     | 47.2% | 60.8% | 64.0% | 64.8% | 80.8%   |


- **The cross-encoder** lifts MRR from 0.31 to 0.54–0.56 and R@1 from 21% to 47–48%.
- **LateOn** lifts MRR only to 0.36–0.37; R@5 stays at the fusion order's level (43–44%). On these questions it adds little over no reranker.
- **LateOn top 30 → cross-encoder** (30 cross-encoder scores per search) matches the cross-encoder at the top (MRR 0.533, R@5 60.8–63.2%) but loses deeper (R@20 65–69%), because what LateOn ranks below 30 stays down.
- A bigger pool helps only a reranker that ranks well: the cross-encoder gains at R@10/R@20 from 100+100; LateOn doesn't.

### Details

**Definitions**

- **MRR** (mean reciprocal rank): the mean of 1 / (rank of the expected document), 0 when it isn't ranked. 1.0 = always first; 0.5 ≈ second on average.
- **R@k** (recall at k): share of questions whose expected document is in the top k.
- **Pool**: the documents the reranker reads, gte's top N ∪ BM25's top N (50+50 or 100+100).
- **In pool**: share of questions whose expected document is in the pool: what retrieval found at all. No reranker can exceed it.
- **Reranker alone** (below): of the questions whose expected document is in the pool, the share the reranker lifts into the top 5. Retrieval misses are left out. R@5 = in pool × reranker alone.
- **answered@k** (below): the top k holds the expected document or one Gemini rated as a full answer (lenient).

**Lenient numbers and the agent**


| Ordering                                                      | Pool    | Reranker alone | answered@1 | answered@5 |
| ------------------------------------------------------------- | ------- | --------------: | ----------: | ----------: |
| none (fusion order)                                           | 100+100 | 51.5%          | 30.4%      | 57.6%      |
| cross-encoder                                                 | 50+50   | 83.0%          | 54.4%      | 73.6%      |
| LateOn                                                        | 50+50   | 58.5%          | 36.0%      | 59.2%      |
| LateOn                                                        | 100+100 | 53.5%          | 36.0%      | 58.4%      |
| LateOn top 30 → cross-encoder                                 | 100+100 | 75.2%          | 52.8%      | 73.6%      |
| cross-encoder                                                 | 100+100 | 79.2%          | 52.8%      | 76.0%      |
| Field agent, cross-encoder (24 Nov; R@1/5/20 60.8/61.6/73.6%) | 50+50   | 79.4%          | 68.0%      | 72.0%      |
| Field agent, LateOn (25 Nov; R@1/5/20 44.0/44.0/60.8%)        | 100+100 | 61.1%          | 56.0%      | 58.4%      |


- Counting any answering document doesn't close LateOn's gap (answered@5 59% vs 74%), so the gap is in ranking, not in the strict metric.
- For the agents, the pool is the 100 candidates of the final rerank (in pool 77.6% and 72.0%); counting everything its searches saw, both reach ~80%.
- Dev showed the same direction but a smaller gap: reranker alone 71.8% (LateOn) vs 79.5% (cross-encoder); LateOn top 30 → cross-encoder 40.5% vs 40.8% strict@5 (`exploration/reranker_dev/score.py`).
- These are test questions: they explain, they don't decide. A change goes to the dev sets first.

**Next:** decide whether 30 cross-encoder scores per search are affordable in prod; if yes, run the agent with "LateOn top 30 → cross-encoder" on the dev sets (paid, ~$2) before the final evaluation.

**Reproduce:** `uv run python exploration/field_agent_review/funnel.py --doc` (sections 1–2), without `--doc` for the details table; `--estimate` / `--rate DOLLARS` for the Gemini ratings (shared cache `exploration/question_ambiguity/rating_cache.json`). Inputs in `exploration/field_agent_review/data/` (gitignored): `test_pool.json` (the 100+100 pool and both rerankers' scores), `test_ranks.json` (gte and BM25 top 100), the agent logs `run-2026-11-24.jsonl` and `run-2026-11-25-lateon.jsonl`. Anchors: fused 50+50, cross-encoder 50+50 and LateOn 100+100 reproduce the 24–25 Nov `evaluate-search` runs (`hybrid-ft`, `hybrid-ft-union`, `hybrid-ft-lateon`) exactly. Gemini ratings: ≈ $3.4.

## 25 Nov: deep test with whole documents

- **Plan:** [[2026-11-25-lateon-deep-full-context]]. LateOn scores gte + BM25 top 200 each (~383 candidates) at full document length (8,192 tokens), compared with today's cross-encoder on ~97.
- **Dataset:** the existing dev set is extended with deep files, not versioned. Same questions, labels shared by (question, document).
- **Result:** LateOn at 1,024 tokens, ans@5 by depth per search: 50 → 80.8%, 100 → 82.1%, 150 → 81.6%, 200 → 80.5% (cross-encoder today 83.7%). Whole documents are worse at every depth. Gemini labels cost $1.46.
- **Decided (25 Nov): 100 per search** for LateOn, applied when LateOn goes into the pipeline. The remaining gap is in ranking; the next lever is fine-tuning LateOn. On the research map, see the "Reranker price on AWS" problem, step 3.

## Status at end of 24 Nov

- **Decided:** LateOn alone replaces the cross-encoder. Reranker-only (rerank@5 on ~97 candidates): 71.8% vs the cross-encoder's 79.5%. End to end ans@5: 80.3% vs 83.7%. No reranker GPU cost.
- **Running overnight:** ColBERT-Zero (Apache 2.0) and Reason-ModernColBERT (CC-BY-NC, comparison only), the same rerank@5 test. Results go to `data/scores_<name>.json`; run `score.py` to compare.
- **Next, the deep test:** can LateOn find the right document when it has ~380 candidates?
  - The candidates are collected: `deep_found.json` and `deep_documents.parquet`. Deeper search raises coverage from 51.6% to 68.7%.
  - The LateOn scoring was paused partway. It isn't resumable, so the rerun takes ~1 h: `colbert.py --model lightonai/LateOn --name lateon --deep`.
  - Then report rerank@5 at each depth (top 50 / 100 / 150 / 200 per search) against 79.5%.
- **Later:** fine-tune LateOn on our training set (hard negatives ready); try smaller models (mxbai-edge-colbert 32M).

## Details to remember (24 Nov)

**Metrics on the dev reranking set:**

- **strict@k:** the source document (the one the question was written from) is in the top k.
- **answered@k:** the top k holds the source or a document Gemini rated "full", read alone. answered+partial@k also accepts "partial".
- answered@k measures the reranker, not answer correctness. A near-twin with other facts (another customer, another number) counts as answering. Choosing which case the person means is the agent's job (asking, the answer rule).

**The bar for any alternative:** answered@5 ≈ 84% and answered@1 ≈ 63% (1,024 tokens). Strict R@5 is 79.5% on the 195 questions with the source among the candidates.

**Scoring a new reranker:**

1. Score `data/candidates.jsonl` with the texts in `data/documents.parquet`. These are the same inputs the current reranker read: `title + text`, the question normalized.
2. Rate its unlabelled top-5 documents first, with `label.py` and the shared cache (~$0.002 each; only new pairs cost money).
3. Then run `score.py`, and report top-5 agreement with today's reranker as well.

**Keep in mind:**

- **dev_slack is the ambiguity dev set, ambiguous by design.** Hypotheses are tested there, not on the benchmark, to avoid overfitting the test set.
- **About half the right documents never reach the reranker** (51.3% are among the candidates). That is a first-search limit, so don't blame or credit the reranker for it.
- **The fused order's answered@k is a lower bound:** its top 5 is only partly labelled.
- **1,024 tokens is the setting to beat.** It matches 8,192 at rank 5 at 2.5× less time.
- **Cost so far:** labels $3.29 (Gemini). The dev set build and the benchmark check were free (local).
- **Files:**
  - `exploration/reranker_dev/`: build.py, existing_labels.py, estimate_labels.py, label.py, score.py;
  - committable: data/summary.json, data/answered_summary.json;
  - data files are gitignored.
- **Excalidraw format:** keep the maps as plain `.excalidraw` (compatibility mode) until the scripts support `.excalidraw.md` (Backlog card [[Support the excalidraw.md format in the map scripts]]).

## Progress (24 Nov)

**What the reranker reads:** 96.8 documents per question (median 99, range 71–100). gte and BM25 share only ~3 documents, so the union is nearly both top-50 lists. Each document is read up to 1,024 tokens, and 61% get cut.

**What it buys** (125 benchmark semantic questions, the same 50 candidates with and without the reranker):


|             | R@1   | R@5   | R@10  |
| ----------- | -----: | -----: | -----: |
| no reranker | 20.8% | 44.0% | 51.2% |
| reranker    | 46.4% | 57.6% | 59.2% |


That is about +13 points of semantic accuracy.

**Dev reranking set** (`exploration/reranker_dev/`, 380 semantic questions from dev and dev_slack, 36,798 pairs):


|                        | R@1   | R@5   | R@10  | s/question |
| ---------------------- | -----: | -----: | -----: | ----------: |
| fused order            | 10.0% | 22.4% | 29.2% | –          |
| reranker, 1,024 tokens | 26.3% | 40.8% | 46.1% | 2.44       |
| reranker, 8,192 tokens | 27.9% | 40.5% | 45.3% | 6.01       |


- On the 195 questions whose right document is among the candidates, R@5 is **79.5%** at 1,024 tokens. That is the bar for any alternative.
- 1,024 tokens loses nothing against 8,192 at rank 5, at 2.5× less time.
- Only 51.3% of right documents reach the reranker (44.0% for Slack). That is a first-search limit.

**Next:** score alternatives on the dev set: ColBERT, a smaller cross-encoder, 512 tokens, 50 documents.

## Why (task set 24 Nov)

GPU benchmarks on 24 Nov, projected to SageMaker L4 instances (article 011, `docs/articles/011_model_costs_on_aws.md` in the AWS-architecture-research workspace):

- **Today's field-agent setting** (100 documents × 1,024 tokens): ~1.1 s of GPU per question. At 25 questions/s that is ~25–30 L4s, ~$21–25k a month on SageMaker.
- **The lighter setting** (50 × 512): ~0.25–0.3 s per question, still ~~5–8 L4s (~~$4–6.5k a month).
- **Everything else is small by comparison:** the embedder fits on a fraction of one GPU, and ingestion costs ~$0.15–0.25 per 1,000 documents.

## How (plan, 24 Nov)

1. **Measure quality against cost:** recall and answer quality at 100 × 1,024, 50 × 1,024, 100 × 512 and 50 × 512 (fits into [[Run the final evaluation]], or a small separate run).
2. **Measure on a real instance:** one hour on an L4 (`ml.g6.xlarge` or plain EC2 `g6.xlarge`) to replace the 2–3× projection from the laptop GPU. Paid: ask first.
3. **Price the options to cut it:**
  - one GPU shared by the embedder and the reranker;
  - working hours only (scheduled scaling);
  - plain EC2 instead of SageMaker, and Savings Plans;
  - cheaper GPUs (T4);
  - a smaller or distilled reranker, or an ONNX / TensorRT build;
  - reranking only when the first ranking is unsure;
  - caching repeated questions.
4. **Get the expected traffic** (questions per day and the peak), which decides how many GPUs are needed at all.
5. **Write the result into article 011**, then merge the cost section into article 010.

