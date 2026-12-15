"""Load Markdown documents with front matter and split them into chunks with metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

REQUIRED_FIELDS = ("doc_id", "title", "access_groups")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    access_groups: tuple[str, ...]
    source: str

    @property
    def index_text(self) -> str:
        return f"{self.title}\n{self.section}\n{self.text}"


def parse_front_matter(raw: str) -> tuple[dict, str]:
    if not raw.startswith("---"):
        raise ValueError("document is missing front matter")
    end = raw.find("\n---", 3)
    if end == -1:
        raise ValueError("front matter is not terminated")
    meta: dict = {}
    for line in raw[3:end].strip().splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            meta[key.strip()] = [v.strip() for v in value[1:-1].split(",") if v.strip()]
        else:
            meta[key.strip()] = value
    return meta, raw[end + 4 :].lstrip("\n")


def split_sections(body: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current, buf = "Introduction", []
    for line in body.splitlines():
        if line.startswith("> ILLUSTRATIVE"):
            continue  # provenance banner, not knowledge
        heading = re.match(r"^#{1,6}\s+(.*)", line)
        if heading:
            if "\n".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            current, buf = heading.group(1).strip(), []
        else:
            buf.append(line)
    if "\n".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))
    return sections


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Greedy paragraph packing; a single paragraph longer than max_chars stays whole."""
    pieces, piece = [], ""
    for para in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not para:
            continue
        if piece and len(piece) + len(para) + 2 > max_chars:
            pieces.append(piece)
            piece = para
        else:
            piece = f"{piece}\n\n{para}" if piece else para
    if piece:
        pieces.append(piece)
    return pieces


def load_document(path: Path, max_chars: int) -> list[Chunk]:
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    missing = [f for f in REQUIRED_FIELDS if not meta.get(f)]
    if missing:
        raise ValueError(f"{path.name}: missing front matter fields {missing}")
    groups = tuple(sorted(g.lower() for g in meta["access_groups"]))
    chunks: list[Chunk] = []
    for section, text in split_sections(body):
        for piece in chunk_text(text, max_chars):
            chunks.append(
                Chunk(
                    chunk_id=f"{meta['doc_id']}#{len(chunks) + 1}",
                    doc_id=meta["doc_id"],
                    title=meta["title"],
                    section=section,
                    text=piece,
                    access_groups=groups,
                    source=path.name,
                )
            )
    return chunks


def load_corpus(corpus_dir: Path, max_chars: int = 700) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for path in sorted(corpus_dir.glob("*.md")):
        doc_chunks = load_document(path, max_chars)
        if doc_chunks and doc_chunks[0].doc_id in seen:
            raise ValueError(f"duplicate doc_id {doc_chunks[0].doc_id}")
        if doc_chunks:
            seen.add(doc_chunks[0].doc_id)
        chunks.extend(doc_chunks)
    if not chunks:
        raise ValueError(f"no documents found in {corpus_dir}")
    return chunks
