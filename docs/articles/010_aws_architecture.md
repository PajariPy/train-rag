# Running the pipeline on AWS

> [!note] Status
> Draft. A section of the main article, after the pipeline is built and evaluated.
> Architecture, one load test and prices. Working notes with every detail:
> `docs/architecture/001_aws_architecture.md`.
>
> **Changed 29 Nov:** the reranker is now LateOn with stored document vectors, it shares one
> GPU with the embedder, and that GPU runs on plain EC2 during working hours only. Every
> changed place is marked with a "Changed 29 Nov" box or *(changed 29 Nov)* in a table cell; the
> section "What it costs" is new.

In the sections above, everything ran on my machine and on rented GPUs: Postgres in Docker,
the models in Python, an evaluation script calling Gemini. This section moves the same pipeline
to AWS as a service: what goes where, why, and what one load test says about its size.

The service has two parts that share one database. A nightly job pulls only what changed in the
nine sources (Jira, Slack, Gmail, Fireflies and the rest), runs the SLM and the embedder on the
new documents, writes them to Postgres and stops. An always-on query service takes questions,
runs the pipeline and streams the answer back.

## The diagram

![train-rag on AWS: services and how they connect](../architecture/aws_architecture.png)

The architecture has two pipelines that share one database.

> [!info] Changed 29 Nov
> The two paragraphs below: ingestion now runs early on weekday mornings and starts the GPU;
> the embedder and the reranker share one GPU on EC2, on during working hours.

**The ingestion pipeline** runs once a day, early on weekday mornings. EventBridge Scheduler
starts a Step Functions workflow, which starts the GPU instance and runs the ingestion task on
Fargate. The task asks the data sources for what changed since the last run, sends the new
documents to the SLM on SageMaker and to the embedder and reranker on the GPU instance, writes
the results to Postgres, and puts the raw changes, a fresh BM25 index and the reranker's
document vectors in S3. Then it stops, so it costs nothing between runs.

**The inference pipeline** runs during working hours. A question comes in through the load
balancer to the query service on Fargate. The query service searches with BM25 and in
Postgres, calls the embedder and the reranker on the GPU instance, asks the LLM for the answer
and streams it back. In the evening EventBridge Scheduler stops the GPU instance; until it
starts again, the query service replies that the assistant is back in the morning.

Postgres links the two: ingestion writes to it, inference reads from it. The calls to the data
sources and to Gemini leave AWS through the NAT gateway. ECR, CloudWatch and Secrets Manager
serve both pipelines.

### All services

| Part | Service | Role | What it does |
|---|---|---|---|
| Ingestion | Amazon EventBridge Scheduler | Ingestion, GPU hours | Starts the ingestion workflow at 05:30 on weekdays, and stops the GPU instance at 20:00. *(changed 29 Nov)* |
| Ingestion | AWS Step Functions | Ingestion workflow | Starts the GPU instance, runs the ingestion task, retries or alerts on failure, then restarts the query service so it loads the new BM25 index. *(changed 29 Nov)* |
| Ingestion | AWS Fargate | Ingestion task | One CPU container: fetches what changed, sends new documents to the SLM and to the GPU instance, writes Postgres, rebuilds BM25 and the LateOn vectors into S3, moves the watermarks and stops. *(changed 29 Nov)* |
| Ingestion | NAT gateway | Outbound internet | Lets the tasks in the private network reach the source APIs, and Gemini if it stays the LLM. |
| Ingestion | Data sources (outside AWS) | Jira, Slack, Fireflies … | The nine company tools the documents come from, read through their APIs. |
| Models | Amazon SageMaker async endpoint | SLM field extractor | Qwen3.5-2B with the merged LoRA on a GPU. Scales to zero between runs; requests queue while it wakes up. |
| Models | Amazon EC2 (L4 GPU) | gte + LateOn, working hours | One `g6.xlarge` in the private network, my own container with two models. gte: question vectors for every search, document vectors for ingestion. LateOn, the reranker: document token vectors once at ingestion; per search it encodes the question and compares it with the stored vectors of the ~190 candidates, held in GPU memory. On from 05:30 to 20:00 on weekdays. *(changed 29 Nov: was a SageMaker real-time endpoint for gte and a second one for a cross-encoder)* |
| Storage | PostgreSQL (Amazon RDS or EC2) | Index database | Documents, vectors, extracted fields, watermarks and content hashes. Which Postgres is still open. |
| Storage | Amazon S3 | Raw changes, indexes | Each night's raw changes (for replay), the BM25 index files and the LateOn document vectors. *(changed 29 Nov)* |
| Inference | Application Load Balancer | Streaming endpoint | The HTTPS entry point; streams answers as server-sent events. |
| Inference | AWS Fargate | Query service | The pipeline without the models: BM25, vector search, calls to the GPU instance, the field agent, the cited answer from the top 10 documents. *(changed 29 Nov)* |
| Inference | Amazon Bedrock or Gemini | Answer LLM | The model behind the field agent and the answer. |
| Shared | Amazon ECR | Container images | The images of the ingestion task, the query service and the GPU instance's model server. *(changed 29 Nov)* |
| Shared | Amazon CloudWatch | Logs, metrics, alarms | Logs of every service, the metrics that drive scaling, alarms on failed runs. |
| Shared | AWS Secrets Manager | API keys | Source API tokens, the Gemini key and the database password. |

## Ingestion: only what changed

Re-reading 500k documents on every run would be slow and expensive, so each run should fetch
only what changed since the last good one. How to ask for that has to be worked out for each
source separately. Most APIs can filter by modification time, some keep a change log or a
cursor to continue from, and for the rest changes have to be found by comparison. A content
hash per document then skips anything that came back unchanged, so the SLM and the embedder
only see real changes.

Deletions are harder, and the way to detect them has to be worked out for each source
separately. Some APIs report deleted items directly. For the others, deletions have to be
inferred: for example by comparing the ids at the source with the ids in the database, by
comparing content hashes, or by another signal the source offers.

The whole run is one Fargate task, started by Step Functions. Fargate has no time limit, and it
bills only the minutes the task runs. If a run fails, the watermarks stay where they were and
the next run, or a replay from the raw changes in S3, picks it up.

## Where the models run

> [!info] Changed 29 Nov
> This section: the embedder and the reranker moved from SageMaker to one EC2 GPU instance,
> and the reranker is LateOn instead of a cross-encoder. Only the SLM stays on SageMaker.

The SLM runs on SageMaker; the embedder and the reranker share one GPU instance on plain EC2:

- **The SLM** on a SageMaker async endpoint with AWS's vLLM image. Its current version runs vLLM 0.33.0,
  the same version I mined the corpus with, and its changelog lists Qwen3.5-2B. I serve the
  merged LoRA rather than an adapter on top of the base model: vLLM has an open bug where
  Qwen3.5 LoRA adapters are silently ignored, so the base model would answer and nothing would
  fail. The async endpoint scales to zero between nights, and the first load of 500k documents
  goes through the same endpoint with more instances.
- **The embedder and the reranker** on one EC2 `g6.xlarge` (an L4 GPU) in the private network,
  with my own container: the fine-tuned gte and LateOn behind a small async server. The same
  instance on SageMaker would cost about 40% more per hour; on EC2, restarts, health checks and
  scaling are mine to set up, which for one instance on a schedule is a short list.

**Why the reranker fits on the embedder's GPU.** I first planned a cross-encoder, and it
would have decided the bill: it reads the question together with every candidate, so nothing
can be prepared in advance, and at 25 questions per second it needed 25–30 GPUs (article 011).
LateOn turns the question and each document into token vectors separately and compares them.
So I encode every document once, at ingestion, and store the vectors; per search only the
question is encoded, and the comparison with ~190 stored candidates takes about 20–30 ms of GPU
time. The stored vectors are about 13 GB compressed for the whole corpus, small enough for the
L4's 24 GB, with S3 keeping the copy.

Encoding the candidates for every search instead would throw that saving away: a LateOn
encoding costs about as much as a cross-encoder score, so on-the-fly reranking of ~190
candidates would need 50–75 GPUs at the same traffic.

**Why working hours only.** A GPU bills every hour it runs, busy or not, and company questions
come during the working day. So EventBridge Scheduler stops the instance at 20:00, and the
morning ingestion run starts it at 05:30 on weekdays: about 315 hours a month instead of 730.
The ingestion run needs the GPU anyway (new documents get their vectors), so the day starts
with fresh data. Changes made over the weekend arrive with Monday's run. The cost is that
nobody gets an answer at night or at the weekend; if that matters, the schedule is one rule to
change.

My own containers, the ingestion task and the query service, need no GPU, so they run on Fargate.

## How big the query service has to be

The query service mostly waits: for the embedder, Postgres, the reranker and two LLM calls. The
only real CPU work is BM25. The code is already async (FastAPI), so while one question waits,
the same process works on others.

To size it, I load-tested a stand-in on one CPU and 2 GB, the smallest sensible Fargate task.
BM25 was real: the full index of 512k documents, called the same way as in the pipeline. The
other services were waits of the lengths I expect (50 ms embedder, 50 ms Postgres, 300 ms
reranker, 1.5 s field agent, then a streamed answer), about 5.8 seconds per question in total.
Those waits are my assumptions; I haven't timed the real pipeline on AWS yet. Each step kept a
fixed number of users asking real benchmark questions for 30 seconds.

I ran it twice: once with the BM25 index loaded into memory, once memory-mapped (the index stays
in a file and the operating system reads in only the parts a search touches).

Total answer time in seconds, median / 95th percentile:

| Users at once | Questions/s | Index in memory | Index memory-mapped | CPU used |
|---|---|---|---|---|
| 1 | 0.2 | 5.74 / 5.77 | 5.77 / 5.80 | 0.01 |
| 50 | 8.3 | 5.79 / 5.88 | 5.79 / 5.97 | 0.36 |
| 100 | 17.0 | 5.80 / 6.31 | 5.80 / 6.16 | 0.69 |
| 200 | 25 | 7.99 / 8.59 | 8.18 / 8.46 | 1.00 |
| 300 | 25 | 12.08 / 12.30 | 11.80 / 12.30 | 1.00 |

What I take from it:

- **One core handles about 25 questions per second.** Up to about 100 questions at once, the
  answer time doesn't move at all. Past that, the core is full and new questions wait in line.
  Each question costs about 40 ms of CPU, mostly BM25.
- **The index has to be memory-mapped.** Loaded into memory, the BM25 index alone filled the
  2 GB task, and the container ran at its limit the whole time. Memory-mapped, it used 550 MB
  idle and 1.37 GB at full load, and the answer times were the same.
- **25 questions per second is a lot.** At about 6 seconds per answer, that is around 150
  people waiting for an answer at the same moment. So I'll run two tasks, and the second one is
  only there to keep the service up while the first restarts.

The first thing to break under more load is BM25: searches run one at a time behind a lock
around the shared stemmer, so past 100 users they queue. That's an easy fix if it's ever needed.

## Why not Lambda

Lambda looks cheaper because it costs nothing when nobody asks. But a Lambda instance handles
one request at a time, and it bills the whole time the request takes, including the seconds it
spends waiting for the reranker and the LLM. An async Fargate task does that waiting for about
100 questions at once and costs the same whether it waits or not. Lambda would also have to
load the BM25 index on every cold start, and it can't stream through an API Gateway HTTP API.
For a service that mostly waits, a small always-on task fits better.

## What it costs

> [!info] New 29 Nov
> This whole section is new.

US East list prices, on demand, for the setup above: the GPU on EC2 during working hours, the
database in one availability zone, about 5,000 changed documents a night.

| Part | Service and size | Per month |
|---|---|--:|
| Embedder and reranker | EC2 `g6.xlarge` (L4), ~315 h at $0.805, plus a 100 GB disk | ~$262 |
| Index database | RDS PostgreSQL `db.r7g.xlarge` (32 GB memory) and 50 GB of storage | ~$354 |
| Query service | Fargate, 2 tasks of 1 vCPU and 2 GB, always on | ~$72 |
| SLM | SageMaker async endpoint, ~$1–1.50 a night | ~$40 |
| NAT gateway | one gateway and its traffic | ~$37 |
| Load balancer | ALB | ~$22 |
| Logs, keys, images, files | CloudWatch, Secrets Manager, ECR, S3 | ~$16 |
| Ingestion task | Fargate, about an hour a night | ~$4 |
| **Fixed total** | | **~$810** |

On top of that comes the LLM. With Gemini 3.8 Flash the agent and the answer cost about
$0.03 per question, so $30 per 1,000 questions:

| Questions per day | LLM per month | Total per month | Per question |
|--:|--:|--:|--:|
| 100 | $90 | ~$900 | $0.30 |
| 1,000 | $900 | ~$1,710 | $0.057 |
| 10,000 | $9,000 | ~$9,810 | $0.033 |

- **At small scale the fixed part dominates;** from about a thousand questions a day the LLM does.
  So past that point, cheaper tokens matter more than cheaper machines.
- **The reranker went from the biggest line to almost nothing.** The cross-encoder would have
  needed $21–25k a month of GPUs at 25 questions per second. LateOn rides on the GPU the
  embedder needs anyway.
- **The two cuts:** plain EC2 instead of SageMaker and working hours only take the GPU line from
  ~$823 to ~$262. Always on, SageMaker would put the fixed total at ~$1,370.
- **Not included:** a standby database (Multi-AZ, about +$350) or a second GPU instance.
  One-year reservations would take roughly 30–40% off the GPU and the database.

The SageMaker and RDS prices come from third-party price lists; the GPU's on EC2 from
third-party lists too, cross-checked on two of them. The LLM cost per question comes from
smoke runs and will be replaced by the final evaluation's measurement.

## What's still open

- **Which Postgres.** My vector index is pgvectorscale's StreamingDiskANN, which I found no sign
  of on RDS or Aurora. The options are RDS with HNSW (managed, but recall needs re-checking),
  Postgres on EC2 with the same image I run today, or Timescale Cloud.
- **Where BM25 lives.** Today it's a file the nightly job rebuilds, followed by a restart of the
  query service. A real BM25 inside Postgres (ParadeDB's `pg_search`, Timescale's
  `pg_textsearch`) would remove both, but none of them runs on RDS. So this choice follows
  the database one.
- **Bedrock or Gemini for the LLM.** Gemini 3.8 Flash is what I evaluated with; a Bedrock model
  would keep all traffic and billing in AWS but needs a new evaluation run.
- **What compression costs.** Every quality number I have uses uncompressed LateOn vectors;
  compressing them to 13 GB changes the scores a little, and I haven't measured how much.
  *(changed 29 Nov: new item)*
- **Answers outside working hours.** If people need them, the GPU stays on longer, or the
  question is encoded on the CPU (untested). *(changed 29 Nov: replaces "the cost of the
  always-on endpoints" and "prices, in the next round")*
- **The real time per question,** to replace the waits I assumed in the load test.

## Sources

- EC2 `g6.xlarge` price: [Holori](https://calculator.holori.com/aws/ec2/g6.xlarge/us-east-1), [Vantage](https://instances.vantage.sh/aws/ec2/g6.xlarge?region=us-east-1) *(added 29 Nov)*
- SageMaker `ml.g6.xlarge` price: [Holori](https://calculator.holori.com/aws/sagemaker/ml.g6.xlarge) *(added 29 Nov)*
- [AWS Fargate pricing](https://aws.amazon.com/fargate/pricing/), [Amazon VPC pricing (NAT gateway)](https://aws.amazon.com/vpc/pricing/), [Elastic Load Balancing pricing](https://aws.amazon.com/elasticloadbalancing/pricing/) *(added 29 Nov)*
- RDS `db.r7g` price: [Bytebase](https://www.bytebase.com/dbcost/rds/instance/db.r7g.large/) *(added 29 Nov)*

- [Building a Production RAG Pipeline on AWS Lambda and pgvector](https://harun.dev/blog/building-a-production-rag-pipeline-on-aws-lambda-pgvector), the article I started from
- [pgvectorscale request on AWS re:Post](https://repost.aws/questions/QUEgTTEzDeQdCoo5UJIEGAYw/add-pgvectorscale-extension-to-amazon-rds-aurora-postgresql-for-diskann-hnsw-hybrid-vector-search)
- [AWS vLLM container for SageMaker](https://aws.github.io/deep-learning-containers/vllm/deployment/sagemaker/) and its [changelog](https://aws.github.io/deep-learning-containers/vllm/changelog/)
- [vLLM issue #49354: Qwen3.5 LoRA adapters ignored](https://github.com/vllm-project/vllm/issues/49354)
- [Text Embeddings Inference: supported models](https://huggingface.co/docs/text-embeddings-inference/supported_models)
- [SageMaker asynchronous inference](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference.html)
