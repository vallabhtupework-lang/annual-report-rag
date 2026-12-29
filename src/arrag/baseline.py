"""Rule-based baseline: regex for legal-entity names on pages that talk about subsidiaries.

It needs no API key, so it doubles as the offline fallback. Its weakness (it cannot tell a subsidiary
from a customer named on the same page) is exactly what the RAG + LLM approach is measured against.
"""

from __future__ import annotations

import re

from langchain_core.documents import Document

from .normalize import dedupe, normalize_name
from .schema import Entity

_SUFFIX = (
    r"(?:Private\s+Limited|Pvt\.?\s+Ltd\.?|Limited|Ltd\.?|Inc\.?|LLC|L\.L\.C\.|PLC|GmbH|B\.V\.|Pte\.?\s+Ltd\.?|"
    r"S\.A\.|AG|Corporation|Corp\.?|SAS|S\.r\.l\.)"
)
# 1-8 capitalised words followed by a legal suffix. A word may not itself be a suffix, so
# "Alpha Limited. Beta Limited" yields two names, not one.
_WORD = r"(?!(?:Limited|Ltd|LLC|GmbH|Inc)\b)[A-Z][A-Za-z0-9&\-']*\.?"
_NAME_RE = re.compile(rf"\b((?:{_WORD}\s+){{1,8}}{_SUFFIX})(?=[\s,;.)]|$)")
_ABBREV_END = re.compile(r"\b(?:Pvt|Ltd|Pte|Co|Inc|Corp|No|St)$")
_PAGE_KEYWORDS = re.compile(r"subsidiar|associate|joint venture|AOC-1|step-down", re.I)
_PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")


def _sentences(text: str) -> list[str]:
    """Join PDF line wraps, then split into sentences without breaking at 'Pvt.' or 'Ltd.'."""
    text = re.sub(r"\s+", " ", text)
    parts, buf = [], ""
    for piece in re.split(r"(?<=\.)\s+(?=[A-Z])", text):
        buf = f"{buf} {piece}".strip()
        if not _ABBREV_END.search(buf.rstrip(".")):
            parts.append(buf)
            buf = ""
    if buf:
        parts.append(buf)
    return parts


def _nearest_pct(sentence: str, start: int, end: int) -> float | None:
    best = None
    for m in _PCT_RE.finditer(sentence):
        dist = m.start() - end if m.start() >= end else start - m.end()
        if best is None or dist < best[0]:
            best = (dist, float(m.group(1)))
    return best[1] if best else None


_REL_KEYWORDS = [
    ("step_down_subsidiary", re.compile(r"step[- ]down", re.I)),
    ("joint_venture", re.compile(r"joint venture", re.I)),
    ("associate", re.compile(r"associate", re.I)),
    ("subsidiary", re.compile(r"subsidiar", re.I)),
]
# Table headers that pdf text extraction glues onto the first row's name.
_HEADER_WORDS = re.compile(r"^(?:(?:Name|Entity|Relationship|Country|Ownership|Holding|Subsidiary|Sr|No)\.?\s+)+")


def _keyword_relation(window: str, from_end: bool = False) -> str | None:
    """The relation keyword closest to the name wins."""
    hits = []
    for rel, rx in _REL_KEYWORDS:
        for m in rx.finditer(window):
            hits.append((len(window) - m.end() if from_end else m.start(), rel))
    return min(hits)[1] if hits else None


def _relation(sentence: str, start: int, end: int, reach: int = 60) -> str:
    """Look at the words right after the name (", an associate company"), then right before it."""
    return (_keyword_relation(sentence[end:end + reach])
            or _keyword_relation(sentence[max(0, start - reach):start], from_end=True)
            or "subsidiary")


def extract_baseline(pages: list[Document], company: str) -> list[Entity]:
    own = normalize_name(company)
    out: list[Entity] = []
    for page in pages:
        text = page.page_content
        if not _PAGE_KEYWORDS.search(text):
            continue
        for sentence in _sentences(text):
            for m in _NAME_RE.finditer(sentence):
                name = re.sub(r"\s+", " ", m.group(1)).strip()
                name = re.sub(r"^(?:The|Our|And|Of|M/s\.?)\s+", "", name)
                name = _HEADER_WORDS.sub("", name)
                if normalize_name(name) in ("", own):
                    continue
                pct = _nearest_pct(sentence, m.start(), m.end())
                out.append(Entity(
                    name=name,
                    relation=_relation(sentence, m.start(), m.end()),
                    ownership_pct=pct if pct is not None and pct <= 100 else None,
                    evidence=sentence,
                    page=page.metadata.get("page"),
                    review_notes=["regex match, not checked"],
                    method="baseline",
                ))
    return dedupe(out)
