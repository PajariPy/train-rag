# train-rag on AWS (draft 1)

*23–24 Nov 2026, updated 29 Nov (LateOn reranker, GPU on EC2 in working hours, prices) · AWS architecture research*

> [!info] Changed 29 Nov
> Places changed on 29 Nov are marked "Changed 29 Nov" or *(changed 29 Nov)*; "Why stored vectors" and "Prices" are new.

Two parts share one database and two GPU model hosts: a SageMaker async endpoint for the SLM and one EC2 GPU instance for gte + LateOn. An early-morning Fargate task pulls only what changed in the nine sources, sends it to the SLM and to the GPU instance, writes to Postgres and stops. A query service behind a load balancer runs the pipeline, calls the GPU instance to embed the question and rerank the candidates, and streams the answer. The GPU instance runs 05:30–20:00 on weekdays. *(changed 29 Nov)*

**29 Nov: the reranker is LateOn with stored document vectors.** The cross-encoder endpoint is gone, and gte + LateOn moved from a SageMaker endpoint to plain EC2, working hours only ("Prices" below). LateOn (a late-interaction model) encodes every document once at ingestion; at query time only the question is encoded, and its token vectors are compared with the stored document vectors (MaxSim). That makes reranking ~20–30 ms of GPU per search instead of seconds, so it fits on the GPU the gte embedder already uses. Encoding the candidates on the fly instead would cost as much GPU as the cross-encoder (see "Why stored vectors" below).

![[aws_architecture.png]]

Icons: AWS Architecture Icons. The diagram only shows services and how they connect; an arrow with two heads is a request and its response. What each service does is in the table below. The same diagram as a vector file, `aws_architecture.svg`, and as an editable Excalidraw file, `aws_architecture.excalidraw`. All of them are generated from `aws_architecture.json` by the `doc-diagram` skill (`python ~/.claude/skills/doc-diagram/scripts/diagram.py aws_architecture.json --png`); edits made by hand in Excalidraw are lost if it runs again.

## Services

| Service | Role | What it does |
|---|---|---|
| EventBridge Scheduler | Ingestion, GPU hours | Starts the ingestion workflow at 05:30 on weekdays and stops the GPU instance at 20:00 (control calls, not drawn). *(changed 29 Nov)* |
| AWS Step Functions | Ingestion workflow | Starts the GPU instance and waits until it is healthy *(changed 29 Nov)*, runs the Fargate task, retries or alerts on failure, then restarts the query service so it loads the new BM25 index (a control call, not drawn). |
| AWS Fargate | Ingestion task | An ECS task on Fargate: Step Functions starts it, it runs once and stops. One CPU container: fetches what changed, sends new documents to the SLM and to the GPU instance, writes Postgres, rebuilds BM25 and the LateOn vectors into S3, moves the watermarks and stops. |
| NAT gateway | Outbound internet | Lets tasks in private subnets call the source APIs, and Gemini if we keep it. |
| Data sources | Jira, Slack, Fireflies … | The nine SaaS APIs. Only changes since the watermark are fetched (table below). |
| SageMaker async endpoint | SLM field extractor | Qwen3.5-2B + LoRA on a GPU instance. Scales to zero between runs and wakes up when ingestion sends work; requests queue meanwhile. |
| Amazon EC2 (L4 GPU) | gte + LateOn, working hours | One `g6.xlarge` in a private subnet, our own container (async server, PyLate) with two models. The fine-tuned gte: question vectors for every search, document vectors for ingestion. LateOn: document token vectors at ingestion (written to S3) and, per search, the question's token vectors compared with the stored vectors of the ~190 candidates, which it holds in GPU memory (~13 GB compressed). On 05:30–20:00 weekdays; a stopped instance pays only its disk. *(changed 29 Nov)* |
| Amazon S3 | Raw changes, indexes | Keeps each night's raw changes for replay, the BM25 index files that ingestion writes and the query tasks load at start, and the LateOn document vectors that the GPU instance loads at start. *(changed 29 Nov)* |
| PostgreSQL (RDS or EC2) | Index database | Documents, vectors, extracted fields, watermarks and content hashes. RDS or EC2 is still open (see below). |
| Application Load Balancer | Streaming endpoint | The HTTPS entry point. Streams answers as server-sent events and spreads requests over the query tasks; its request count drives scaling. |
| AWS Fargate | Query service | An ECS service on Fargate: always keeps N tasks running behind the ALB. The pipeline without the models: BM25 from the loaded index, vector search in Postgres, calls to the GPU instance (question vectors and reranking), the field agent, the cited answer from the top 10 documents. Outside GPU hours it replies that the assistant is back in the morning. CPU only. *(changed 29 Nov)* |
| Amazon Bedrock or Gemini | Answer LLM | The model behind the field agent and the answer. Bedrock stays inside AWS; Gemini goes out through the NAT gateway. |
| Amazon ECR | Container images | The ingestion and query images, the GPU instance's model server, and our own SLM container if the stock SageMaker one doesn't fit. *(changed 29 Nov)* |
| Amazon CloudWatch | Logs, metrics, alarms | Logs of every service, endpoint invocation metrics, the in-flight-requests metric for scaling, alarms on failed runs. |
| AWS Secrets Manager | API keys | Source API tokens, the Gemini key and the database password. |

## Ingestion, step by step

1. **EventBridge Scheduler** starts a Step Functions run at 05:30 on weekdays. Step Functions first starts the GPU instance and waits until it is healthy. Weekend changes arrive with Monday's run. *(changed 29 Nov)*
2. Step Functions runs **one Fargate task**. It reads each source's watermark and the content hashes from Postgres, asks the source APIs for what changed, and keeps the raw changes in S3.
3. Only new or changed documents go to the **SLM async endpoint** for fields and to the **GPU instance** for their gte vectors and their LateOn token vectors. The task waits for the SLM results.
4. It adds, updates and deletes rows in Postgres, rebuilds the BM25 index into S3, adds the new LateOn vectors to their store in S3, and moves the watermarks forward.
5. Step Functions then rolls the query service so it loads the new BM25 index, and tells the GPU instance to load the new LateOn vectors. *(changed 29 Nov)* On failure it alerts, the watermarks stay where they were, and the next run (or a replay from S3) retries.

The models now run on GPU, so the CPU worry is gone. The **first load** of 500k documents and **full re-runs** after an SLM retrain go through the same async endpoint, scaled out to several instances for that run (or as a SageMaker batch transform job). Before relying on this, measure documents changed per night (our dataset is a fixed snapshot, so there is no real number yet) and the endpoint's cold start, which adds minutes to each nightly run.

### Finding only new, changed and deleted data

Each source keeps a watermark: the time of the last good run, minus a small overlap. Most APIs can filter on "updated since"; deletions are the hard part.

| Source | Changed since | Deletions |
|---|---|---|
| Jira | JQL `updated >= "…"` | webhook or weekly id check |
| Confluence | CQL `lastmodified >= "…"` | weekly id check |
| Slack | `conversations.history` with `oldest`; replies via `conversations.replies` | edits and deletes need the Events API or a re-read window |
| Gmail | `history.list` from the last `historyId` | reported (messagesDeleted) |
| Google Drive | `changes.list` with a saved page token | reported (removed files) |
| GitHub | `since` on issues and comments | rare; weekly id check |
| Linear | GraphQL filter `updatedAt gt …` | archived items via `includeArchived` |
| HubSpot | CRM search on `hs_lastmodifieddate` | list with `archived=true` |
| Fireflies | GraphQL `transcripts(fromDate: …)` | weekly id check |

- A content hash per document skips anything that came back unchanged, so the SLM and the embedder only see real changes.
- The weekly id check lists every id at the source and deletes what's gone. It's cheap because it reads ids, not content.
- Check each API's exact filter before building; the table is a starting point.

## Query service and scaling

- **ECS service on Fargate, 1 vCPU and 2 GB per task,** behind an Application Load Balancer. The task holds no models, so it needs no GPU: it loads the BM25 index, searches Postgres, and calls the GPU instance and the LLM. *(changed 29 Nov)* The app is async (FastAPI), so one task answers many questions at once while it waits on the other services.
- **Load BM25 memory-mapped** (`bm25s.BM25.load(path, mmap=True)`). The task downloads the index from S3 to its own disk at start. In the load test this used 550 MiB idle and 1.37 GB at full load instead of the whole 2 GB, at the same speed.
- **Two tasks, for availability, not capacity.** One task handled ~25 questions/s in the load test (below). The second keeps the service up during restarts and deploys.
- **Two things scale separately.** ECS tasks scale on a custom "questions in flight per task" metric (requests per task says little for an async app). The GPU instance is one fixed instance on a schedule; a second one would go behind an internal load balancer. *(changed 29 Nov)*
- **One GPU instance, started before the day.** A GPU instance takes minutes to start, so it starts with the 05:30 ingestion run, not on demand. One L4 covers ~25 searches/s. Fargate query tasks start in under a minute. *(changed 29 Nov)*
- **Streaming** works through the ALB as server-sent events; raise the ALB idle timeout above the longest answer.
- **No Lambdas** on this path. Lambda runs one request per instance and bills the whole wait for the LLM and endpoints, while one async Fargate task serves ~100 questions at once. API Gateway HTTP APIs also can't stream.

### Load test (24 Nov)

Setup in `exploration/load_test/` (`bash exploration/load_test/run.sh`): an async FastAPI stand-in for the query service in Docker, limited to 1 CPU and 2 GB. BM25 is real (512k documents, called through a thread like the pipeline); the embedder (50 ms), Postgres (50 ms), reranker (300 ms), field-agent LLM call (1.5 s) and the streamed answer (first token after 0.8 s, then 3 s) are waits. Those waits are my assumptions, not measured. Real benchmark questions, closed loop, 30 s per step.

Total answer time in seconds, p50 / p95, in-memory index vs memory-mapped:

| Users at once | Questions/s | In memory | Memory-mapped | CPU (1 core) |
|---|---|---|---|---|
| 1 | 0.2 | 5.74 / 5.77 | 5.77 / 5.80 | 0.01 |
| 50 | 8.3 | 5.79 / 5.88 | 5.79 / 5.97 | 0.36 |
| 100 | 17.0 | 5.80 / 6.31 | 5.80 / 6.16 | 0.69 |
| 200 | 25 | 7.99 / 8.59 | 8.18 / 8.46 | 1.00 |
| 300 | 25 | 12.08 / 12.30 | 11.80 / 12.30 | 1.00 |

- The core runs out at ~25 questions/s (about 40 ms of CPU per question, mostly BM25). Up to ~100 questions at once the answer time doesn't move.
- BM25 searches run one at a time (a lock around the shared stemmer); past 100 users they queue, so that is the first thing to fix for more headroom.
- In memory, the container sat at its 2 GB limit (1,543 reclaim events, no crash). Memory-mapped: 550 MiB idle, 1.37 GB peak.
- With real traffic unknown, the open question is the time per question of the real pipeline, not the task size.

## What changed from the first sketch

- **RDS doesn't offer our index** (decide). We use pgvectorscale's StreamingDiskANN. RDS and Aurora support pgvector (HNSW, IVFFlat), but I found no sign of pgvectorscale; there is an open request on AWS re:Post. Options:
  - RDS with HNSW: managed, but re-check recall and give the instance RAM for the index.
  - Postgres on EC2 with the same `timescaledb-ha` image we run now: identical results, we run backups.
  - Timescale Cloud on AWS.
- **Our models go to SageMaker and EC2, not Bedrock.** Bedrock Custom Model Import doesn't accept embedding models, and LateOn isn't a text-generation model either. Its Qwen support lists Qwen2/2.5-VL and Qwen3, not Qwen3.5. SageMaker endpoints take any container. Checked 24 Nov: AWS's vLLM image `server-sagemaker-cuda-v2.8` runs vLLM 0.33.0, the same version we mine with, lists Qwen3.5-2B, and loads a model from S3; we serve the merged LoRA, which avoids an open vLLM bug where Qwen3.5 LoRA adapters are silently ignored. Hugging Face's TEI image (1.9.3) lists ModernBERT; loading our fine-tuned gte from S3 there is still to test. LateOn's stored-vector scoring isn't a stock TEI task, so gte + LateOn run in our own container (PyLate) on EC2 instead: the same L4 costs $0.805/h on EC2 vs $1.127/h on SageMaker, and a scheduled single instance needs little of what SageMaker adds. *(changed 29 Nov)*
- **GPU only where the models are.** Ingestion and the query service are plain CPU containers on Fargate. The SLM endpoint scales to zero between runs; the gte + LateOn instance runs in working hours. *(changed 29 Nov)*
- **BM25 lives in files, not in the database.** bm25s saves its index to disk. Ingestion rebuilds it into S3; the query tasks load it memory-mapped at start, so each ingestion ends with a rolling restart. A real BM25 inside Postgres (ParadeDB `pg_search`, Timescale `pg_textsearch`, VectorChord-BM25) isn't available on RDS; if we pick Postgres on EC2 or Timescale, BM25 could move into the database and the rebuild and restart would go away.
- **LLM: a Bedrock model or Gemini** (decide). Today the agent and the answer call Gemini 3.8 Flash. Keeping it needs outbound internet through the NAT gateway and the key in Secrets Manager. A Bedrock model keeps all traffic and billing in AWS, but needs a new evaluation run.
- **ECR for images.** Elastic Container Registry holds our images, including any custom model containers.

## Why stored vectors (29 Nov)

LateOn only looks cheap when the documents are encoded in advance. Encoding a document costs about as much as one cross-encoder score (32.5 documents/s for LateOn vs ~38 for the cross-encoder on the laptop GPU, both base-size models at 1,024 tokens). Per search, ~190 candidates; L4 assumed 2–3× faster than the laptop, as in article 011:

| | Encode candidates on the fly | Vectors stored at ingestion (chosen) |
|---|---|---|
| GPU work per search | ~5.8 s laptop → ~2–3 s on an L4 | question 3 ms + comparison 47 ms laptop → ~20–30 ms |
| L4s for 25 searches/s | ~50–75 (~$40–60k a month) | under one, shared with gte (~$820 a month for the instance gte needs anyway) |
| Latency per search | +2–3 s | +~0.05 s |
| Extra work | none | encode each document once (backfill of 512k documents ≈ 1.5–2 L4 hours, ≈ $2–3); store ~13 GB compressed |

The cross-encoder at 100 documents needed ~25–30 L4s (~$21–25k a month). Source: `exploration/reranker_dev/data/deep_colbert_lateon_stats.json` (25 Nov); the projections are not measured on an L4.

Taken 29 Nov: plain EC2 instead of SageMaker and working hours only ("Prices" below). Not taken: a T4 (16 GB is tight for 13 GB of vectors) and the no-GPU query path.

## Prices (29 Nov)

> [!info] New 29 Nov

US East on-demand list prices, 730 h a month; database single-AZ; ~5,000 changed documents a night.

| Part | Service and size | How it's priced | Per month |
|---|---|---|--:|
| gte + LateOn | EC2 `g6.xlarge` (L4), 05:30–20:00 weekdays ≈ 315 h | $0.8048/h × 315 + 100 GB gp3 ($8) | ~$262 |
| Index database | RDS PostgreSQL `db.r7g.xlarge` (32 GB) + 50 GB gp3 | ~$348 + 50 × $0.115 | ~$354 |
| Query service | Fargate, 2 × 1 vCPU / 2 GB, always on | 2 × ($0.04048 + 2 × $0.004445) × 730 | ~$72 |
| SLM | SageMaker async, scales to zero | ~$1–1.5 a night (article 011) | ~$40 |
| NAT gateway | 1 gateway + traffic | $0.045/h × 730 + $0.045/GB | ~$37 |
| Load balancer | ALB | $0.0225/h × 730 + ~1 LCU | ~$22 |
| Shared | CloudWatch, Secrets Manager, ECR, S3 (~30 GB) | ~$10 + $4 + $1 + $1 | ~$16 |
| Ingestion task | Fargate 2 vCPU / 8 GB, ~1 h a run | $0.117/h × ~30 | ~$4 |
| Scheduler, workflow | EventBridge, Step Functions | a few calls a day | ~$0 |
| **Fixed total** | | | **~$810** |

LLM (Gemini 3.8 Flash, agent + answer from 10 documents): ~$0.03 per question (smoke runs 32–34 measured ~$0.027 incl. the judge; +$0.006 for 10 documents). 100 / 1,000 / 10,000 questions a day → ~$900 / ~$1,710 / ~$9,810 a month in total.

For comparison: the same GPU on SageMaker, always on, is ~$823 a month (fixed total ~$1,370); the cross-encoder plan needed ~$21–25k a month of GPUs at 25 questions/s. Not included: Multi-AZ database (~+$350), a second GPU instance, reservations (~30–40% off GPU and database).

Sources: EC2 g6.xlarge $0.8048/h ([Holori](https://calculator.holori.com/aws/ec2/g6.xlarge/us-east-1), [Vantage](https://instances.vantage.sh/aws/ec2/g6.xlarge?region=us-east-1)); SageMaker ml.g6.xlarge $1.127/h ([Holori](https://calculator.holori.com/aws/sagemaker/ml.g6.xlarge)); RDS db.r7g.large $174/month ([Bytebase](https://www.bytebase.com/dbcost/rds/instance/db.r7g.large/)), xlarge assumed 2×; [Fargate](https://aws.amazon.com/fargate/pricing/), [NAT gateway](https://aws.amazon.com/vpc/pricing/), [ALB](https://aws.amazon.com/elasticloadbalancing/pricing/) from AWS. gp3, S3, CloudWatch, Secrets Manager and ECR are standard list prices, not re-checked.

## Open for the next round

- Database: RDS + HNSW, Postgres on EC2 with DiskANN, or Timescale Cloud.
- LLM: a Bedrock model or Gemini.
- GPU instance type from a real-instance test (an L4 is the working assumption; its 24 GB holds the compressed LateOn vectors).
- How much compressing the LateOn vectors (~100 GB → ~13 GB) costs in ranking quality; every quality number so far uses uncompressed vectors.
- A no-GPU query path: if gte and LateOn encode a question fast enough on CPU (optimised runtime, untested), the comparison runs on CPU and the GPU is needed only for nightly ingestion, scaling to zero.
- Fargate size for the ingestion task (the query task is 1 vCPU / 2 GB, from the load test).
- Time per question of the real pipeline, to replace the waits assumed in the load test.
- Where BM25 lives: files (today) or a BM25 extension in Postgres; depends on the database choice.
- Nightly or weekly ingestion, and how stale answers may be.
- Answers outside working hours: keep the GPU on longer, or encode the question on CPU (untested). *(changed 29 Nov)*

## Reference: the Lambda + pgvector article

[Building a Production RAG Pipeline on AWS Lambda and pgvector](https://harun.dev/blog/building-a-production-rag-pipeline-on-aws-lambda-pgvector) (Harun R. Rayhan, 4 Apr 2026). Small SaaS knowledge base: Lambda + API Gateway, RDS t3.micro with pgvector HNSW, RDS Proxy, Bedrock Titan V2 + Claude 3 Haiku, ~$54/month at ~10k queries/day. What carries over to us:
- Chunking mattered more than the embedding model (~30% vs ~5%).
- Put RDS Proxy (or a pool) in front of Postgres when many tasks connect.
- Throttle bulk embedding calls; log retrieval separately from generation.
- Not covered there: hybrid search, reranking, VPC/NAT cost, measured recall, corpus size (likely small).

## Sources

- [pgvectorscale request on AWS re:Post](https://repost.aws/questions/QUEgTTEzDeQdCoo5UJIEGAYw/add-pgvectorscale-extension-to-amazon-rds-aurora-postgresql-for-diskann-hnsw-hybrid-vector-search)
- [RDS for PostgreSQL supports pgvector 0.8.0](https://aws.amazon.com/about-aws/whats-new/2024/11/amazon-rds-for-postgresql-pgvector-080)
- [Bedrock Custom Model Import](https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-import-model.html)
