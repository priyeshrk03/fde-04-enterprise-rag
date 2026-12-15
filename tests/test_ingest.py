from pathlib import Path

import pytest

from app.ingest import chunk_text, load_corpus, parse_front_matter

CORPUS = Path(__file__).resolve().parent.parent / "corpus"


def test_front_matter_parsing():
    meta, body = parse_front_matter("---\ndoc_id: X-1\ntitle: T\naccess_groups: [support, finance]\n---\n# H\ntext")
    assert meta == {"doc_id": "X-1", "title": "T", "access_groups": ["support", "finance"]}
    assert body.startswith("# H")


def test_missing_front_matter_rejected():
    with pytest.raises(ValueError):
        parse_front_matter("# no front matter")


def test_chunks_carry_metadata(settings):
    chunks = load_corpus(settings.corpus_dir, settings.max_chunk_chars)
    assert len({c.doc_id for c in chunks}) == len(list(CORPUS.glob("*.md")))
    for c in chunks:
        assert c.chunk_id.startswith(c.doc_id + "#")
        assert c.access_groups, c.chunk_id
        assert c.section and c.text and c.source.endswith(".md")
        assert "ILLUSTRATIVE" not in c.text  # provenance banner is not indexed
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_every_document_is_marked_illustrative():
    for path in CORPUS.glob("*.md"):
        assert "ILLUSTRATIVE" in path.read_text(encoding="utf-8"), path.name


def test_chunk_text_respects_max_chars():
    text = "\n\n".join(["word " * 30] * 6)
    pieces = chunk_text(text, 400)
    assert len(pieces) > 1
    assert all(len(p) <= 400 for p in pieces)
