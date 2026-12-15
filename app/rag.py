"""The RAG pipeline: authorised retrieval -> injection guard -> generation -> trace + metrics."""

from __future__ import annotations

import time

import httpx

from .auth import User
from .config import Settings
from .guard import sanitize
from .ingest import load_corpus
from .llm import IDK, Context, LocalExtractiveProvider, estimate_tokens, get_provider
from .observability import Metrics, TraceStore, get_logger
from .retrieval import HybridRetriever

log = get_logger()


class RAGService:
    def __init__(self, settings: Settings, provider=None) -> None:
        self.settings = settings
        self.chunks = load_corpus(settings.corpus_dir, settings.max_chunk_chars)
        self.retriever = HybridRetriever(self.chunks)
        if provider is None:
            provider, note = get_provider(settings.llm_provider)
            if note:
                log.warning(note, extra={"fields": {"event": "provider_fallback"}})
        self.provider = provider
        self.fallback = LocalExtractiveProvider()
        self.metrics = Metrics()
        self.traces = TraceStore(settings.trace_db)

    def answer(self, question: str, user: User, request_id: str, top_k: int | None = None) -> dict:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        result = self.retriever.search(
            question,
            user.groups,
            top_k or self.settings.top_k,
            self.settings.min_similarity,
            self.settings.min_coverage,
        )
        timings["retrieve_ms"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        contexts, injection_flags = [], {}
        for hit in result.hits:
            clean, flags = sanitize(hit.chunk.text)
            if flags:
                injection_flags[hit.chunk.chunk_id] = flags
            if clean:
                contexts.append(Context(hit.chunk.chunk_id, hit.chunk.title, clean))
        timings["guard_ms"] = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        error = None
        if not contexts:
            gen = None
        else:
            try:
                gen = self.provider.generate(question, contexts)
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                log.error(
                    "provider call failed; using local fallback",
                    extra={"fields": {"request_id": request_id, "error": error}},
                )
                gen = self.fallback.generate(question, contexts)
        timings["generate_ms"] = (time.perf_counter() - t2) * 1000
        timings["total_ms"] = (time.perf_counter() - t0) * 1000

        abstained = gen is None or gen.abstained
        by_id = {h.chunk.chunk_id: h.chunk for h in result.hits}
        cited = [] if abstained else gen.cited_ids
        response = {
            "request_id": request_id,
            "answer": IDK if gen is None else gen.text,
            "abstained": abstained,
            "citations": [
                {"chunk_id": cid, "doc_id": by_id[cid].doc_id, "title": by_id[cid].title, "section": by_id[cid].section}
                for cid in cited
            ],
            "provider": gen.provider if gen else self.provider.name,
            "latency_ms": {k: round(v, 3) for k, v in timings.items()},
        }
        usage = {
            "prompt_tokens": gen.prompt_tokens if gen else 0,
            "completion_tokens": gen.completion_tokens if gen else estimate_tokens(IDK),
            "cost_usd": gen.cost_usd if gen else 0.0,
            "token_counts_are_estimates": gen is None or gen.provider == "local",
        }
        trace = {
            "request_id": request_id,
            "user_id": user.user_id,
            "groups": sorted(user.groups),
            "question": question,
            "retrieved": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "score": round(h.score, 5),
                    "bm25": round(h.bm25, 4),
                    "cosine": round(h.cosine, 4),
                }
                for h in result.hits
            ],
            "acl_excluded_chunks": result.acl_excluded,
            "injection_flags": injection_flags,
            "provider": response["provider"],
            "model": gen.model if gen else None,
            "provider_error": error,
            "usage": usage,
            "response": response,
        }
        self.traces.save(trace)

        for stage, ms in timings.items():
            self.metrics.observe("rag_stage_latency_ms", ms, stage=stage.removesuffix("_ms"))
        self.metrics.inc("rag_requests_total", outcome="abstained" if abstained else "answered")
        if abstained:
            self.metrics.inc("rag_abstentions_total")
        if injection_flags:
            self.metrics.inc("rag_injection_flags_total", len(injection_flags))
        self.metrics.inc("rag_llm_tokens_total", usage["prompt_tokens"], kind="prompt")
        self.metrics.inc("rag_llm_tokens_total", usage["completion_tokens"], kind="completion")
        log.info(
            "query",
            extra={
                "fields": {
                    "event": "query",
                    "request_id": request_id,
                    "user_id": user.user_id,
                    "retrieved_doc_ids": sorted({h.chunk.doc_id for h in result.hits}),
                    "retrieved_chunk_ids": [h.chunk.chunk_id for h in result.hits],
                    "acl_excluded_chunks": result.acl_excluded,
                    "abstained": abstained,
                    "provider": response["provider"],
                    "injection_flags": injection_flags,
                    **response["latency_ms"],
                    **usage,
                }
            },
        )
        return response
