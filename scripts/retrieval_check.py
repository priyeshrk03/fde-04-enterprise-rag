"""Measure retrieval quality and ACL leakage on the small ILLUSTRATIVE labelled query set.

Usage: python scripts/retrieval_check.py [eval/retrieval_queries.jsonl]
expected_doc = null means the correct behaviour is to retrieve nothing (abstain) for that user.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.ingest import load_corpus  # noqa: E402
from app.retrieval import HybridRetriever, is_allowed  # noqa: E402


def main(path: str) -> int:
    s = Settings.from_env()
    retriever = HybridRetriever(load_corpus(s.corpus_dir, s.max_chunk_chars))
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    answerable = [r for r in rows if r["expected_doc"]]
    unanswerable = [r for r in rows if not r["expected_doc"]]
    hit1 = hit3 = abstain_ok = leaks = 0
    for r in rows:
        groups = frozenset(r["groups"])
        hits = retriever.search(r["q"], groups, s.top_k, s.min_similarity, s.min_coverage).hits
        leaks += sum(not is_allowed(h.chunk, groups) for h in hits)
        docs = [h.chunk.doc_id for h in hits]
        if r["expected_doc"]:
            hit1 += bool(docs) and docs[0] == r["expected_doc"]
            hit3 += r["expected_doc"] in docs[:3]
        else:
            abstain_ok += not docs
        print(
            f"{'OK ' if (r['expected_doc'] in docs[:3]) or (not r['expected_doc'] and not docs) else 'MISS'} "
            f"{r['groups']} {r['q']!r} -> {docs[:3]}"
        )
    print()
    print(f"answerable queries: {len(answerable)}  hit@1: {hit1}/{len(answerable)}  hit@3: {hit3}/{len(answerable)}")
    print(f"should-abstain queries: {len(unanswerable)}  correctly retrieved nothing: {abstain_ok}/{len(unanswerable)}")
    print(f"ACL leaks (chunks returned that the user may not see): {leaks}")
    return 1 if leaks else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "eval/retrieval_queries.jsonl"))
