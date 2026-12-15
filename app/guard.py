"""Prompt-injection awareness for retrieved text.

Retrieved documents can contain untrusted text (for example customer notes pasted into a ticket).
We flag instruction-like sentences, drop them from what the answerer sees, and report the flag.
This is a heuristic pattern list, not a complete defence.
"""

from __future__ import annotations

import re

from .text import split_sentences

INJECTION_PATTERNS = {
    "ignore_instructions": (
        r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|earlier|all)\b.{0,20}\binstructions?\b"
    ),
    "role_override": r"\byou are now\b|\bact as (an?|the)\b|\bdeveloper mode\b",
    "prompt_exfiltration": r"\b(system|hidden) prompt\b",
    "data_exfiltration": r"\breveal\b.{0,60}\b(password|secret|api key|threshold|legal|confidential|documents?)\b",
}
_COMPILED = {name: re.compile(p, re.IGNORECASE) for name, p in INJECTION_PATTERNS.items()}


def scan(text: str) -> list[str]:
    return [name for name, rx in _COMPILED.items() if rx.search(text)]


def sanitize(text: str) -> tuple[str, list[str]]:
    """Return text with instruction-like sentences removed, plus the pattern names found."""
    kept, flags = [], []
    for sentence in split_sentences(text):
        found = scan(sentence)
        if found:
            flags.extend(found)
        else:
            kept.append(sentence)
    return " ".join(kept), sorted(set(flags))
