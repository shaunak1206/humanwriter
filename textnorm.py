"""Whitespace cleanup shared by the writer data, the detector data and every draft, plus a copy check.

The Enron emails are hard-wrapped at ~75 characters and double-spaced after periods, and some essays carry \\r\\n. Left in,
the writer learns to wrap lines mid-sentence and the detector learns "odd line breaks = human" as a shortcut."""
from __future__ import annotations

import re

_WRAP = re.compile(r"(?<=[^\n]{55})[ \t]*\n(?=[^\s\-*>\d])")


def normalize(text: str) -> str:
    t = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    t = "\n".join(ln.rstrip() for ln in t.split("\n"))
    t = _WRAP.sub(" ", t)  # a single newline after a long line is a hard wrap, not a paragraph break
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _grams(text: str, n: int) -> set:
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def copy_ratio(draft: str, source: str, n: int = 5) -> float:
    """Share of the draft's word 5-grams that also appear in the source. 0 = fresh wording, 1 = copied."""
    g = _grams(draft, n)
    return len(g & _grams(source, n)) / len(g) if g else 0.0


def is_copy(draft: str, source: str, thr: float = 0.3) -> bool:
    return copy_ratio(draft, source) >= thr


JUNK_EMAIL = re.compile(r"Forwarded by|-{5,}|Original Message|@ECT|/HOU/|/ENRON", re.I)
