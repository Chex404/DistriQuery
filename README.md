# DistriQuery

A distributed, multi-tenant **retrieval-augmented generation (RAG)** platform with a **multimodal Video-RAG** pipeline and a fault-injection test suite for ingestion reliability.

Tenants upload documents or videos, then ask questions and get answers with citations. For video, citations carry timestamps, and a query can also return a CLIP visual match.

> **Status: working research prototype.** Evaluation corpora are small, a few defects are still open (see [Known issues](#known-issues)), and the semantic cache has a bug with a fix pending. Treat the numbers in this README as demonstrations, not benchmarks.

---

## Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Tech stack](#tech-stack)
4. [Quick start](#quick-start)
5. [Configuration](#configuration)
6. [API](#api)
7. [Video-RAG walkthrough](#video-rag-walkthrough)
8. [Reliability design](#reliability-design)
9. [Evaluation and experiments](#evaluation-and-experiments)
10. [Testing](#testing)
11. [Known issues](#known-issues)
12. [Project layout](#project-layout)
13. [Roadmap](#roadmap)
14. [Paper and authors](#paper-and-authors)

---

## Features

**Multi-tenant by construction**
- Each tenant has its own pipeline object and its own Qdrant collection, resolved from the API key.
- Isolation comes from *which collection is opened*, not from a `tenant_id` filter that could be forgotten.

**Asynchronous, fault-tolerant ingestion**
- Upload → Kafka → separate worker process.
- Idempotent: a ledger of processed event IDs plus deterministic chunk IDs make duplicate delivery harmless.
- Retries with exponential backoff, then a dead-letter topic with the real error attached.
- Re-ingestion writes new chunks before deleting stale ones, so a concurrent query never sees an empty corpus.
- Version-gated events skip stale uploads.

**Retrieval and answering**
- Hybrid retrieval: dense embeddings + BM25, merged by reciprocal rank fusion (k = 60).
- Reranking: term-overlap (tests) or cross-encoder `ms-marco-MiniLM-L-6-v2`, with a relevance floor so irrelevant chunks are not padded in.
- Optional `source` filter scopes a query to one document.
- Generation: local Ollama model, or an extractive fake for tests. An Anthropic client is also available.

**Agentic routing (opt-in)**
- Heuristic planner (regex/keywords) or LLM planner → calculator tool, date tool, two-hop retrieval, or direct retrieval.
- The LLM planner also extracts a normalised expression for the calculator (for example "five plus seven" → `5 + 7`).

**Query rewriting (opt-in, experimental)**
- Rewrites vague questions for retrieval and reranking only; generation still sees the original question.
- Refusals and empty rewrites fall back to the original question. The rewritten query is returned in the response for observability.
- Off by default. See [Known issues](#known-issues).

**Semantic cache (opt-in)**
- Caches generated answers by question-embedding similarity (default threshold 0.95).
- Invalidated using a fingerprint read from the shared vector store, so it works across the API and worker processes.

**Video-RAG (three modalities, one query)**
- **Speech:** Whisper transcription → timestamped segments → temporal chunking.
- **On-screen text:** ffmpeg frames → Tesseract OCR, merged into the transcript before chunking.
- **Visual:** CLIP frame embeddings; search by *describing* what is on screen.
- `POST /query` with `include_visual: true` returns text citations and a visual citation together, each with a time span.

**Evaluation tooling**
- Golden-set retrieval evaluation (Precision@k, Recall@k, MRR, nDCG).
- RAGAS-style faithfulness and answer-relevance scoring with a pluggable judge (word-overlap fake, or an LLM judge).
- Nine fault-injection experiments, runnable as scripts and locked in as regression tests.

---

## Architecture

The system has two paths that run in **separate processes**: the API handles queries, and the worker handles ingestion. They share state only through Kafka, MySQL and Qdrant.

### Ingestion path (worker process)

```mermaid
flowchart LR
    C[Client] -->|upload file| A[FastAPI]
    A -->|save file, version++| M[(MySQL)]
    A -->|publish event| K[[Kafka]]
    K --> W[Worker]
    W -->|check ledger and version| M
    W --> X{File type}
    X -->|text| T[Extract text]
    X -->|video| V[Whisper + OCR]
    T --> CH[Chunk]
    V --> CH
    CH --> E[Embed]
    E -->|upsert new chunks| Q[(Qdrant<br/>one collection per tenant)]
    Q -.->|then delete stale chunks| Q
    W -.->|3 failed attempts| D[[Dead-letter topic]]
```

### Query path (API process)

```mermaid
flowchart LR
    C[Client] -->|question + API key| A[FastAPI]
    A --> P[Tenant pipeline]
    P --> SC{Semantic cache<br/>opt-in}
    SC -->|hit| R[Answer + citations]
    SC -->|miss| PL[Planner / rewriter<br/>opt-in]
    PL --> H[Hybrid retrieval<br/>dense + BM25, RRF]
    H --> RR[Reranker +<br/>relevance floor]
    RR --> L[LLM]
    L --> R
    Q[(Qdrant)] --> H
    VI[Visual index<br/>CLIP, API memory] -.->|include_visual| R
```


The API and the worker are **separate processes**. They share state only through Kafka, MySQL and Qdrant. Anything held in a process's memory (the semantic cache, the visual index) is invisible to the other process, and this shaped several design decisions and bugs (see [Reliability design](#reliability-design)).

---

## Tech stack

| Layer | Technology |
|---|---|
| API | FastAPI |
| Queue | Apache Kafka |
| Vector store | Qdrant (in-memory store for tests) |
| Metadata DB | MySQL via SQLAlchemy (SQLite for tests) |
| Embeddings | Hashing embedder (tests/demo) or sentence-transformers |
| Reranking | Term-overlap or cross-encoder (sentence-transformers) |
| LLM | Ollama (default model `llama3.2:3b`), Anthropic client, or an extractive fake |
| Speech | OpenAI Whisper (`base`) + ffmpeg |
| OCR | Tesseract via pytesseract |
| Visual | CLIP `clip-ViT-B-32` via sentence-transformers |
| Infra | Docker Compose |
| Tests | pytest |

---

## Quick start

Tested on Windows with Python 3.13. The commands below use PowerShell; adapt the activation line on macOS/Linux.

### 1. Prerequisites
- Python 3.13 (earlier 3.x versions may work, but are untested)
- Docker Desktop (MySQL, Kafka, Qdrant)
- [ffmpeg](https://ffmpeg.org/) on your `PATH` (video features)
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) on your `PATH` (OCR feature, optional)
- [Ollama](https://ollama.com) with a pulled model, for example `ollama pull llama3.2:3b` (real generation, optional)

> After installing ffmpeg, Tesseract or Ollama, **fully restart your terminal/VS Code** so the updated `PATH` is picked up.

### 2. Install
```powershell
git clone https://github.com/Chex404/DistriQuery.git
cd DistriQuery
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Start the infrastructure
```powershell
cd docker
docker compose up -d      # MySQL (host port 3307), Kafka (9092), Qdrant (6333)
cd ..
```
Docker on a low-memory machine can hang; close background apps before starting.

### 4. Configure
Create a `.env` in the project root (see [Configuration](#configuration)). A minimal real-infrastructure setup:
```dotenv
EMBEDDING_BACKEND=hashing
VECTOR_STORE_BACKEND=qdrant
RERANKER_BACKEND=cross-encoder
LLM_BACKEND=ollama
```

### 5. Create a tenant
Create the database schema from the SQLAlchemy models in `distriquery/db/models.py`, then add a tenant and note its API key:
```powershell
python -c "import secrets; from distriquery.db.session import SessionLocal; from distriquery.db.models import Tenant; db=SessionLocal(); k=secrets.token_hex(16); db.add(Tenant(name='acme', api_key=k)); db.commit(); print('API key:', k)"
```

### 6. Run (two terminals, both from the project root)
```powershell
# Terminal 1: API
python -m uvicorn distriquery.api.main:app --reload

# Terminal 2: ingestion worker
python scripts/ingestion_worker.py
```
Open **http://127.0.0.1:8000/docs** (Swagger UI), click **Authorize**, and paste your API key.

> Run commands from the project root, not from inside `distriquery/`. Running from the wrong folder gives `ModuleNotFoundError: No module named 'distriquery'`.

### Handy commands
```powershell
python scripts/inspect_dlq.py       # print dead-lettered events and their errors

# list documents and their IDs
python -c "from distriquery.db.session import SessionLocal; from distriquery.db.models import Document; db = SessionLocal(); [print(d.id, '| tenant', d.tenant_id, '|', d.source, '|', d.status, '|', d.chunk_count) for d in db.query(Document).order_by(Document.id).all()]"
```

---

## Configuration

Settings are read from `.env`. All new features are **off by default**, so existing behaviour is unchanged unless you enable them. See `distriquery/config.py` for the full list.

| Variable | Values | Purpose |
|---|---|---|
| `EMBEDDING_BACKEND` | `hashing`, `sentence-transformers` | Dense embedder |
| `VECTOR_STORE_BACKEND` | `in-memory`, `qdrant` | Vector store (use `qdrant` for the API + worker, which are separate processes) |
| `RERANKER_BACKEND` | `overlap`, `cross-encoder` | Reranker |
| `LLM_BACKEND` | `fake`, `ollama`, `anthropic` | Generator |
| `OLLAMA_MODEL` | model name (default `llama3.2:3b`) | Ollama model |
| `TRANSCRIBER_BACKEND` | `fake` (default), `whisper` | Speech-to-text |
| `WHISPER_MODEL_SIZE` | default `base` | Whisper size |
| `VIDEO_CHUNK_DURATION` | seconds, default `45.0` | Max video chunk length (the demos use `15.0`) |
| `OCR_ENABLED` | `false` (default), `true` | Merge on-screen text into transcripts |
| `OCR_BACKEND` | `fake` (default), `tesseract` | OCR engine |
| `OCR_FRAME_INTERVAL` | seconds, default `10.0` | OCR frame sampling |
| `CLIP_BACKEND` | `fake` (default), `clip` | Visual search encoder |
| `CLIP_MODEL` | default `clip-ViT-B-32` | CLIP model |
| `CLIP_FRAME_INTERVAL` | seconds, default `10.0` | Visual frame sampling (the demos use `3.0`) |
| `CLIP_MIN_SCORE` | float, unset by default | Optional visual relevance floor (see [Known issues](#known-issues)) |
| `QUERY_PLANNER_BACKEND` | `heuristic` (default), `llm` | Query routing |
| `QUERY_REWRITING_ENABLED` | `false` (default), `true` | Query rewriting (experimental) |
| `QUERY_REWRITER_BACKEND` | `fake` (default), `llm` | Rewriter backend |
| `SEMANTIC_CACHE_ENABLED` | `false` (default), `true` | Answer cache |
| `SEMANTIC_CACHE_THRESHOLD` | default `0.95` | Cache similarity threshold |
| `JUDGE_BACKEND` | `fake` (default), `llm` | Evaluation judge |

---

## API

All endpoints except `/health` require the header `x-api-key: <tenant key>`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/documents` | Upload a file (multipart). Documents and videos use the same endpoint. Returns `document_id`, `version`, `status: pending` |
| GET | `/documents/{id}` | Ingestion status: `pending`, `ingested` or `failed`, plus `chunk_count` |
| POST | `/documents/{id}/visual-index` | Build the CLIP visual index for a video **inside the running API process** |
| POST | `/query` | Ask a question |

### `POST /query`

```json
{
  "question": "What happened with the weather forecast?",
  "source": "videoplayback",
  "include_visual": true,
  "visual_top_k": 1
}
```

| Field | Notes |
|---|---|
| `question` | Required |
| `top_k` | Optional. **Delete this line from Swagger's pre-filled body.** An explicit `0` is honoured and returns no chunks |
| `rerank`, `use_agent` | Optional overrides of the server defaults |
| `source` | Optional case-insensitive substring of the stored source path. Scopes retrieval to matching documents and bypasses the reranker's relevance floor |
| `include_visual` | Append CLIP visual matches as citations (requires a built visual index) |
| `visual_top_k` | Number of visual matches to append |

Response:
```json
{
  "answer": "...",
  "citations": [
    {"chunk_id": "...", "source": "uploads\\2\\videoplayback.mp4", "position": 2,
     "snippet": "...", "start_time": 26, "end_time": 34},
    {"chunk_id": "visual-...", "source": "uploads\\2\\videoplayback.mp4", "position": -1,
     "snippet": "[Visual match at 30.0s, similarity=0.260]", "start_time": 30, "end_time": 30}
  ],
  "retrieval": {"strategy": "hybrid", "reranked": true, "chunks_considered": 134,
                "chunks_used": 3, "cache_hit": false, "rewritten_query": null},
  "metrics": {"latency_ms": {"retrieval": 0, "rerank": 0, "generation": 0}}
}
```
- `retrieval.rewritten_query` is `null` unless rewriting changed the question.
- On a cache hit, `cache_hit` is `true` and the reported latencies are set to zero by the implementation. They are not measured wall-clock times.
- The `retrieval` latency bucket also includes planner and rewriter LLM calls.

---

## Video-RAG walkthrough

1. **Upload:** `POST /documents` with a `.mp4`. Wait for the worker log to say `OK -> processed successfully`, then check `GET /documents/{id}` shows `ingested`. The worker runs Whisper, optional OCR, temporal chunking, embedding and storage.
2. **Build the visual index:** `POST /documents/{id}/visual-index`. It lives in the API process's memory, so **re-run this after every API restart**.
3. **Query:** `POST /query` with `"source": "<part of the filename>"` and `"include_visual": true`.

You get text citations (transcript with merged on-screen text, each with `start_time`/`end_time`) plus a visual citation pointing at the best-matching frame.

Notes from testing on a 34-second news clip:
- A chunk-duration cap of 15 s split the clip into three topical chunks. The 45 s default gave one chunk that mixed topics.
- OCR reads slide-sized text well and garbles small or stylised broadcast graphics.
- CLIP scores for a correct match varied between 0.237 and 0.299 across phrasings, so one global `CLIP_MIN_SCORE` did not work. It is unset by default.

---

## Reliability design

| Concern | Mechanism |
|---|---|
| Duplicate delivery | `processed_event` ledger by event ID, plus deterministic `uuid5(source, position)` chunk IDs |
| Shrinking re-ingestion | Stale positions are deleted after the new chunks are written (`delete_by_source_except`) |
| Reads during re-ingestion | Add-then-cleanup ordering: a reader sees the old version, then a mix, then the new version, never an empty set |
| Worker failure | 3 attempts with exponential backoff, then `failed` status and a dead-letter event with the error |
| Out-of-order events | Event carries the document `version`; events older than the document's current version are skipped (needs a single worker, and assumes event content is bound to its version) |
| Cache staleness | Fingerprint is the chunk count read from the shared vector store, not a process-local counter |
| Tenant isolation | One pipeline and one Qdrant collection per tenant |

**Cross-process rule.** The API and the worker have separate memory. Never use an in-memory counter to coordinate them; read shared state (Qdrant, MySQL) instead. Two bugs came from breaking this rule.

---

## Evaluation and experiments

### Retrieval comparison
```powershell
python scripts/run_evaluation.py
```
Five golden queries over a four-chunk synthetic document (hashing embedder, overlap reranker):

| Strategy | P@4 | R@4 | MRR |
|---|---|---|---|
| Naive dense | 0.300 | 1.000 | 0.800 |
| Hybrid (dense + BM25, RRF) | 0.300 | 1.000 | 0.900 |
| Hybrid + rerank | 0.300 | 1.000 | 1.000 |
| Agentic (planner + rerank) | 0.300 | 1.000 | 1.000 |
| Agentic, rerank disabled | 0.300 | 1.000 | 0.900 |

P@4 and R@4 are flat by design because the corpus has four chunks. With five queries these numbers show the pipeline runs end to end, not that one strategy is better.

### Generation scoring
```powershell
python scripts/run_generation_evaluation.py
```
RAGAS-style faithfulness and relevance with a pluggable judge. In one run on five answers, a `llama3.1:8b` judge scored the same kind of answers much higher (mean 0.84 / 0.86) than a `llama3.2:3b` judge (0.60 / 0.42). Treat this as a demonstration that judge capacity matters. Answers were regenerated per run, so the comparison is partly confounded. The 8B run is slow on CPU.

### Fault-injection experiments
Run any of them with `python -m distriquery.experiments.<name>`.

| Experiment | Invariant | Result |
|---|---|---|
| `duplicate_events` | Idempotency (text) | No defect |
| `duplicate_video_events` | Idempotency (video) | No defect |
| `stale_versions` | Replacement (text) | Defect found, fixed |
| `stale_video_versions` | Replacement (video) | Fix generalises |
| `worker_crash_mid_ingestion` | Crash recovery | Recovers after retry; transient empty window characterised under the old ordering |
| `concurrent_query_during_ingestion` | Non-empty reads | Defect found (0 visible chunks), fixed (add-then-cleanup) |
| `out_of_order_ingestion_spike` | Order insensitivity | Defect if content is bound to the event, fixed with the version gate. See the caveat in [Known issues](#known-issues) |
| `cross_process_cache_staleness` | Derived-state coherence | Defect found (process-local counter), fixed (shared fingerprint) |
| `stale_visual_index_after_reupload` | Derived-state coherence | Defect confirmed in-process; the fix is process-local, so it is **open** across processes |

Most experiments run in-process with an in-memory vector store and SQLite, as single deterministic trials. They show that failure modes exist and that fixes address them, not how often they occur.

---

## Testing

```powershell
python -m pytest tests/ -v
```
267 tests passed at the last full run. Fast backends (hashing embedder, fake LLM, in-memory store, SQLite) are forced for every test.

**When you add a new `Settings` field, add a safe default in two places**, or your real `.env` will leak into tests:
1. `distriquery/test_support.py` → `test_settings()` (tests that build their own `Pipeline`)
2. `tests/conftest.py` → the autouse fixture (tests that go through the API layer and read the global settings)

---

## Known issues

Open defects and limitations, most important first:

1. **Semantic cache stale-entry shadowing.** After a corpus change, a stale entry for a question can keep winning the lookup scan, so that question stops hitting the cache. The cache also grows without a size limit and is lost on restart. A fix (skip and drop stale entries, cap the size) was verified in a scratch copy but is not yet applied here.
2. **Cache key is incomplete.** It ignores `use_agent`, `rerank` and `top_k`, so an answer computed under one set of options can be served to a request that asked for different ones. Cached requests with a `source` filter are skipped entirely.
3. **Visual index is not invalidated across processes.** Removing it inside `ingest_video` runs in the worker, but the index lives in the API process. After a re-upload, re-run `POST /documents/{id}/visual-index`, and restart the API if in doubt. It is also lost on API restart.
4. **Chunk-count fingerprint.** It catches added or removed content but not an edit that keeps the same number of chunks. A content hash would be stronger.
5. **Version gate limits.** It has a check-then-act race, so concurrent workers are untested. If a newer event is dead-lettered, the corpus stays at the older state. The out-of-order scenario requires event content bound to its version, which in-place file overwrite (the current upload behaviour) does not give you.
6. **`top_k: 0` is honoured**, and Swagger pre-fills it. A request with it returns no chunks. Delete the field or set a positive value.
7. **Query rewriting is experimental.** With a 3B local model it sometimes refuses or invents details. The refusal fallback handles refusals, not drift. A benefit to retrieval was not demonstrated, so it is off by default.
8. **BM25 is rebuilt on every query**, which is linear in corpus size.
9. **OCR is noisy on small or stylised text**, and CLIP score thresholds do not transfer across query phrasings.
10. **Local 3B generation is slow and often hedges.** Generation takes about 3 to 23 s on CPU in uncontrolled runs.
11. **Small evaluation corpora.** No statistical claims are made.

---

## Project layout

```
distriquery/
  api/                 FastAPI app (main.py) and tenant auth
  agents/              planner.py, query_rewriter.py, multi_hop.py, tools.py
  db/                  SQLAlchemy models (Tenant, Document, ProcessedEvent) and sessions
  evaluation/          golden_dataset, metrics, runner, strategies, judge, generation_runner
  experiments/         harness.py and the nine fault-injection experiments
  video/               transcriber.py, chunker.py, ocr.py, enrich.py
  chunker.py  embedder.py  generator.py  loader.py  reranker.py  retriever.py
  sparse_retrieval.py  vectorstore.py  semantic_cache.py  visual_index.py
  pipeline.py          ingest_document / ingest_video / answer
  ingestion_worker.py  process_event and retry/dead-letter handling
  tenancy.py           per-tenant pipeline registry
  content_type.py      one shared file-type check for API and worker
  config.py  test_support.py
scripts/               ingestion_worker.py, inspect_dlq.py, run_evaluation.py,
                       run_generation_evaluation.py, ask.py
tests/                 267 tests
docker/                Docker Compose (MySQL, Kafka, Qdrant)
sample_data/           synthetic four-chunk test document
paper/                 IEEE conference paper draft (main.tex, references.bib)
```

---

## Roadmap

- Apply the semantic-cache fix and add the request options to the cache key.
- Make visual-index invalidation work across processes with a shared content fingerprint.
- Reject `top_k < 1` at the API.
- Run the fault suite against live Kafka and Qdrant with process-kill injection and several workers, over randomised timings.
- Evaluate retrieval on a public benchmark subset with confidence intervals.
- Calibrate the LLM judge against human labels.
- Evaluate Video-RAG on annotated lecture recordings.
- Immutable, versioned upload storage.

---

