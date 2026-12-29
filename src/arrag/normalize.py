"""Company-name normalization so 'ABC Pvt. Ltd.' and 'ABC Private Limited' compare equal."""

from __future__ import annotations

import re

_SUFFIXES = [
    (r"\bpvt\b\.?", "private"),
    (r"\bprivate\b", "private"),
    (r"\bltd\b\.?", "limited"),
    (r"\bco\b\.?", "company"),
    (r"\bcorp\b\.?", "corporation"),
    (r"\binc\b\.?", "incorporated"),
    (r"\bllc\b", "llc"),
    (r"\bplc\b", "plc"),
    (r"\bb\.\s?v\b\.?", "bv"),
    (r"\bpte\b\.?", "pte"),
    (r"\bgmbh\b", "gmbh"),
    (r"&", " and "),
]


def normalize_name(name: str) -> str:
    s = name.lower().strip()
    s = re.sub(r"\(formerly[^)]*\)", " ", s)  # drop "(formerly known as ...)"
    for pattern, repl in _SUFFIXES:
        s = re.sub(pattern, repl, s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\bthe\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def dedupe(entities, key=lambda e: normalize_name(e.name)):
    """Keep the first occurrence of each normalized name, filling missing fields from later duplicates."""
    seen: dict[str, object] = {}
    for e in entities:
        k = key(e)
        if not k:
            continue
        if k not in seen:
            seen[k] = e
            continue
        kept = seen[k]
        # Keep the first answer, but never hide that the report (or the model) said something else.
        for attr in ("relation", "ownership_pct", "parent"):
            old, new = getattr(kept, attr, None), getattr(e, attr, None)
            if old is not None and new is not None and old != new:
                if attr == "parent" and normalize_name(old) == normalize_name(new):
                    continue
                note = f"duplicate disagrees on {attr}: {new}"
                if note not in kept.review_notes:
                    kept.review_notes.append(note)
                kept.verified = False
        for attr in ("country", "ownership_pct", "page", "parent", "evidence"):
            if getattr(kept, attr, None) is None and getattr(e, attr, None) is not None:
                setattr(kept, attr, getattr(e, attr))
    return list(seen.values())
