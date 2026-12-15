# fde-04-enterprise-rag: Dispute Ops Knowledge Assistant

> Part of **Priyesh Singh's Forward Deployed Engineer (FDE) learning portfolio**. This is **project 4 of 7**. Portfolio index: https://github.com/priyeshrk03/fde-portfolio

Scoped from the course: Production RAG with LangChain & Vector Databases – Full Course, freeCodeCamp (https://www.youtube.com/watch?v=mHxLXzYjQRE). I used the course only to decide the scope. None of its code is copied here, and this project does not use LangChain.

An internal knowledge assistant for **payment-dispute / chargeback operations** staff. It is a FastAPI service with:

- **Hybrid retrieval** (BM25 plus TF-IDF cosine, fused with reciprocal rank fusion). It runs locally with no model downloads and no API keys.
- **Access control at retrieval time.** Every document carries access groups. Chunks a user may not see are removed *before scoring*, so they are never retrieved, logged as hits, or sent to an LLM.
- **API-key auth** that maps each key to a user and groups. Keys are stored only as SHA-256 hashes.
- **Cited answers.** When nothing relevant is retrieved, the service abstains with "I don't know".
- **Prompt-injection awareness.** Instruction-like sentences inside retrieved text are flagged and stripped.
- **Observability:** JSON logs with request ids, per-stage latency, retrieved doc ids, token/cost placeholders, Prometheus `/metrics`, and a stored trace per query.
- **Pluggable LLM layer:** `LLM_PROVIDER=local|anthropic|gemini|openai`. The default is a deterministic extractive answerer, so no paid keys are needed.

> **ILLUSTRATIVE DATA.** Everything in `corpus/` and `config/api_keys.json` is fictional and was written for this portfolio. Thresholds, policies and users do not describe any real company.

## The problem

Dispute agents have to answer questions like "can I refund this?", "which evidence wins a 'product not received' case?" or "the payment landed on the wrong transaction, what now?". The answers are scattered across SOPs, reason-code guides, finance policy and legal runbooks, and not everyone may read all of them. A recurring real-world failure mode is that **one customer looks different across the payment, ticketing and comms systems**, so a payment gets pinned to the wrong transaction. The corpus includes a Customer Identity Matching Runbook for that case.

Requirements this MVP addresses:
1. Agents get a short answer **with citations** to the source section.
2. Support staff must **never** see finance-only, legal-only or admin-only content. That includes asking cleverly and pasting injected text.
3. If the documents don't cover the question, the assistant says so instead of guessing.
4. Ops can see what happened on every request: latency per stage, what was retrieved, and who asked.

## Architecture

```mermaid
flowchart LR
    U[Agent / client] -->|X-API-Key| MW[Request-ID middleware]
    MW --> AUTH[API-key auth<br/>key hash to user and groups]
    AUTH -->|401 if invalid| U
    AUTH --> Q["/query"]
    subgraph Ingestion [startup]
        MD[corpus/*.md<br/>front matter: doc_id, access_groups] --> CH[Section-aware chunker<br/>chunk metadata]
        CH --> IDX[BM25 stats + TF-IDF matrix<br/>numpy, in memory]
    end
    Q --> ACL[ACL filter<br/>drop chunks outside user groups]
    IDX --> ACL
    ACL --> RET[Hybrid scoring<br/>BM25 + cosine, RRF, thresholds]
    RET -->|no candidates| IDK[I don't know]
    RET --> GUARD[Injection guard<br/>flag and strip instruction-like text]
    GUARD --> LLM{LLM_PROVIDER}
    LLM --> LOCAL[local extractive<br/>default, deterministic]
    LLM --> CLAUDE[Anthropic]
    LLM --> GEM[Gemini]
    LLM --> OAI[OpenAI]
    LOCAL & CLAUDE & GEM & OAI --> CITE[Citation validation]
    CITE --> RESP[Answer + citations]
    Q -.-> OBS[(Observability<br/>JSON logs, /metrics,<br/>SQLite traces)]
```

## Project layout (for containerising; project 7 deploys this app)

| Item | Value |
|---|---|
| Entrypoint | `app.main:app` (FastAPI). `uvicorn app.main:app --host 0.0.0.0 --port 8000` |
| Port | 8000 (the Dockerfile honours `$PORT`) |
| Runtime deps | `requirements.txt` (fastapi, uvicorn, pydantic, numpy, httpx, all pinned) |
| Dev deps | `requirements-dev.txt` (adds pytest, ruff) |
| Data needed at runtime | `corpus/`, `config/api_keys.json` |
| Writable path | `data/` (SQLite trace DB, override with `TRACE_DB`) |
| Health check | `GET /health` (no auth) |
| Container | `Dockerfile` (python:3.12-slim, non-root user). CI builds it and smoke-tests it |

```
app/
  main.py           FastAPI app, routes, request-id middleware, auth dependency
  config.py         Settings from env vars
  auth.py           API-key (SHA-256) to user and groups
  ingest.py         front-matter parsing, section-aware chunking with metadata
  retrieval.py      ACL filter + BM25 + TF-IDF cosine + reciprocal rank fusion
  guard.py          prompt-injection heuristics for retrieved text
  llm.py            local extractive answerer + Anthropic / Gemini / OpenAI adapters
  rag.py            pipeline, traces, metrics, structured logs
  observability.py  JSON logger, Prometheus-text metrics, SQLite trace store
corpus/             ILLUSTRATIVE internal docs (SOPs, reason codes, refund, finance, legal, admin)
config/api_keys.json ILLUSTRATIVE demo users (hashed keys)
eval/retrieval_queries.jsonl + scripts/retrieval_check.py   small labelled retrieval check
tests/              pytest suite
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --port 8000
```

ILLUSTRATIVE demo keys (only their hashes are stored; replace them for any real use):

| Key | User | Groups |
|---|---|---|
| `demo-support-key` | alice.support | support |
| `demo-finance-key` | bob.finance | finance |
| `demo-legal-key` | carol.legal | legal |
| `demo-admin-key` | dana.admin | admin (sees everything) |
| `demo-support-finance-key` | erin.support-finance | support, finance |

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/query -H 'X-API-Key: demo-support-key' \
  -H 'Content-Type: application/json' -H 'X-Request-ID: demo-1' \
  -d '{"question":"Can I refund a transaction that has an open chargeback?"}'
curl -s localhost:8000/traces/demo-1 -H 'X-API-Key: demo-support-key'   # your own traces (admins: all, GET /traces)
curl -s localhost:8000/metrics
```

Actual response from a local run of the second command, with the default `local` provider:

```json
{"request_id":"demo-1","answer":"Do not issue a refund for a transaction that already has an open chargeback. [POL-003#2] Refunding an open chargeback can result in the customer being credited twice. [POL-003#2] Best evidence: refund confirmation with the refund transaction id and the date it was sent to the acquirer. [GUIDE-002#4]","abstained":false,"citations":[{"chunk_id":"POL-003#2","doc_id":"POL-003","title":"Refund and Goodwill Credit Policy","section":"Refunds during an open dispute"},{"chunk_id":"GUIDE-002#4","doc_id":"GUIDE-002","title":"Chargeback Reason Code Guide","section":"Credit not processed"}],"provider":"local","latency_ms":{"retrieve_ms":0.493,"guard_ms":0.329,"generate_ms":0.125,"total_ms":0.951}}
```

The same support user asking "What is the write-off threshold?" (finance-only content) gets `"abstained": true` and "I don't know…".

Docker (not run on the authoring machine, which has no Docker; CI builds and smoke-tests the image):

```bash
docker build -t fde-04-enterprise-rag .
docker run -p 8000:8000 fde-04-enterprise-rag
```

### Using a real LLM

Set `LLM_PROVIDER` to `anthropic`, `gemini` or `openai`, and set the matching key (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`). Optionally set `*_MODEL`; see `.env.example`. If the key is missing, the app logs a warning and uses the local answerer. If a provider call fails, that request falls back to local and the error goes into the trace. **The remote adapters are tested only against mocked HTTP responses. They have not been exercised against the live APIs, and the default model names may need updating.**

## Tests and measured results

```bash
pytest -q                              # 58 passed (local run, Python 3.13)
ruff check . && ruff format --check .  # clean
python scripts/retrieval_check.py      # labelled retrieval check
```

The tests cover: retrieval relevance on labelled queries; access control (support users can't retrieve finance/legal/admin chunks under 8 adversarial queries, at the retriever, the API answer, the trace, and a spy LLM that records every context it is given); auth rejection (missing or invalid key, private traces, admin-only trace listing); citations that point to retrieved chunks; abstention on off-topic questions; injection flagging; request-id propagation; the `/metrics` format; and provider adapters and fallbacks.

Output of `python scripts/retrieval_check.py` from a local run. The query set is 16 ILLUSTRATIVE queries that I labelled myself, so it is a smoke check and not a benchmark:

```
answerable queries: 13  hit@1: 12/13  hit@3: 13/13
should-abstain queries: 3  correctly retrieved nothing: 3/3
ACL leaks (chunks returned that the user may not see): 0
```

## Design decisions

- **Filter before scoring, not after.** Filtering the top-k after scoring risks leaking through logs, scores or a later bug. Here the candidate set is restricted to permitted chunks before any scoring, so a forbidden chunk can't reach the LLM prompt, the trace or the response.
- **Lexical hybrid first.** BM25 and TF-IDF need no downloads, are deterministic and testable, and run in CI in under a second. RRF fusion avoids tuning score scales. Dense embeddings would slot in as a third ranked list (see limitations).
- **Abstention via thresholds.** A chunk is a candidate only if BM25 > 0, cosine ≥ `MIN_SIMILARITY` (0.12) and it contains at least `MIN_TERM_COVERAGE` (50%) of the distinct query terms. Without the coverage rule, "best pizza recipe" retrieved "Best evidence…" passages, which a test caught.
- **Extractive default.** The local answerer only returns sentences that exist in permitted chunks, each with its chunk id. That makes it deterministic and incapable of inventing facts, but it is not fluent.
- **Citations are validated.** For remote LLMs, citations to passage ids that weren't provided are dropped.
- **Injection handling is defence in depth.** Untrusted text is flagged and stripped by heuristic, and the system prompt tells remote LLMs to treat passages as data. Access control still doesn't depend on either, because the forbidden text is never in the prompt.
- **Observability without a vendor.** JSON logs to stdout (ready for Cloud Logging), Prometheus text exposition and SQLite traces keep dependencies at five runtime packages.

## Limitations

- Lexical retrieval misses paraphrases with no shared terms. There is no dense embedding model, because a small local model would need a download and heavier deps. The retriever is one class, so it could be extended with a third ranked list.
- The index is built in memory at startup from Markdown. Fine for dozens of docs, not for large corpora (that would need a persistent vector store and incremental ingestion).
- Corpus-wide BM25/IDF statistics are computed over all documents, including restricted ones. Scores are never returned to clients, but in a strict environment you might build per-group indexes.
- API keys come from a JSON file. A real deployment would use SSO/JWT from an identity provider plus a secret manager. `/metrics` and `/health` are unauthenticated and should be network-restricted.
- Token counts for the local provider are estimates (about 4 chars per token). `cost_usd` is a placeholder (0 for local, null for remote) until pricing is configured.
- The prompt-injection guard is a short regex list and can be evaded. It is a tripwire, not a guarantee.
- The extractive answers can include a loosely related sentence (for example the third sentence in the demo response above).
- The retrieval check uses a tiny, self-labelled query set. The numbers show the pipeline works on these cases. They are not a quality claim.

## License

MIT, see [LICENSE](LICENSE).
