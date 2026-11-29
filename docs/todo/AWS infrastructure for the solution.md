Describe in the article how the whole solution would run on AWS: services, data flow and a rough monthly cost. Not deployed. ^desc

## Result (29 Nov)
Done. Architecture: diagram `docs/architecture/aws_architecture.json` (+ PNG, SVG, Excalidraw) and the working note `docs/architecture/001_aws_architecture.md`; articles 010 (architecture, load test, "What it costs") and 011 (model costs). Final design: SLM on a SageMaker async endpoint; gte + LateOn (stored document vectors) on one EC2 L4, 05:30–20:00 weekdays; Fargate for ingestion and queries; RDS PostgreSQL. Fixed cost ≈ $810 a month plus ≈ $0.03 per question for Gemini. Open items stay listed in both docs (which Postgres, Bedrock or Gemini, vector compression, answers outside working hours).

## Why
Everything so far runs on a laptop plus rented Vast.ai GPUs. A reader who wants to take the
approach to production needs to see where each part would live and what it would cost; the
article should show that without me paying for a deployment.

## How
Article only, no build. Map each part of the pipeline to a service:
- **documents and ingestion:** connectors (Slack, Confluence, Jira, Gmail, Fireflies, …) →
  S3 raw store; EventBridge schedule + SQS queue + Lambda/ECS workers for new and changed
  documents;
- **database and vectors:** Postgres with pgvector on RDS / Aurora (documents, chunks,
  embeddings, mined fields, field vectors), as today;
- **embedder and reranker** (fine-tuned gte, LateOn): one shared GPU endpoint; LateOn's
  document vectors are encoded at ingestion and stored (decided 29 Nov, see below);
- **SLM field mining** (fine-tuned Qwen, vLLM): AWS Batch on spot GPUs, for the backfill and
  the daily new documents; the backfill cost from our run ($16 on 3 × RTX 4090) vs AWS prices;
- **agent and API:** ECS Fargate service (FastAPI, the agent loop, later LangGraph, see
  [[Port the prod path to LangGraph]]); the LLM through the Gemini API, or Bedrock as the
  AWS-native option;
- **secrets, access, monitoring:** Secrets Manager, IAM, per-user document access (ties to
  [[Add guardrails]] and [[Private and personal data questions]]), CloudWatch and traces
  ([[Add observability and RAG quality tracking]]);
- a diagram of the flow (ingest → mine → embed → search → answer);
- a rough monthly cost table per part, for the benchmark's corpus size (≈ 512k documents).

Free: writing only.

## Update (29 Nov): LateOn with stored vectors
The reranker work closed with LateOn ([[Investigate the reranker cost and how to reduce it]]). On AWS it runs on stored document vectors: documents are encoded once at ingestion (S3 keeps them, ~13 GB compressed), and per search only the question is encoded and compared with the candidates' vectors (~20–30 ms of GPU). The cross-encoder endpoint is gone; gte and LateOn share one always-on L4 (~$820 a month). Encoding on the fly instead would need ~50–75 L4s at 25 searches/s. Updated: the diagram (`docs/architecture/aws_architecture.json` and its renders), `docs/architecture/001_aws_architecture.md`, articles 010 and 011.

## Prices (29 Nov)
Two cuts to the GPU: gte + LateOn run on plain EC2 (`g6.xlarge`, $0.805/h) instead of SageMaker ($1.127/h), and only 05:30–20:00 on weekdays (the morning ingestion run starts the instance, EventBridge Scheduler stops it; outside those hours the assistant replies it is back in the morning). Fixed cost ≈ $810 a month (was ≈ $1,370 with SageMaker always on), plus ≈ $0.03 per question for Gemini. Details: `docs/architecture/001_aws_architecture.md` ("Prices"), article 010 ("What it costs"); changed places in both articles are marked "Changed 29 Nov".
