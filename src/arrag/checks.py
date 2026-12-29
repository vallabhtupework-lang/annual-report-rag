"""Turn the model's answer into records, and check each record against the report text.

The model is treated as a source that can be wrong. A record that cannot be read or whose company
name is not in the report is rejected. A record that can be read but not fully backed by its quoted
line is kept, with the reasons in review_notes, so a person can check it.
"""

from __future__ import annotations

import json
import re

from langchain_core.documents import Document
from pydantic import ValidationError

from .normalize import normalize_name
from .schema import Entity, ModelEntity
from .sections import heading_relations


class MalformedAnswer(ValueError):
    """The model's reply is not the JSON we asked for."""


_RELATION_ALIASES = {
    "subsidiary": "subsidiary",
    "wholly_owned_subsidiary": "subsidiary",
    "direct_subsidiary": "subsidiary",
    "step_down_subsidiary": "step_down_subsidiary",
    "stepdown_subsidiary": "step_down_subsidiary",
    "associate": "associate",
    "associate_company": "associate",
    "joint_venture": "joint_venture",
    "jv": "joint_venture",
}

# Words in a quoted line that point to a relationship.
_RELATION_WORDS = {
    "step_down_subsidiary": re.compile(r"step[- ]?down", re.I),
    "subsidiary": re.compile(r"subsidiar", re.I),
    "associate": re.compile(r"\bassociate", re.I),
    "joint_venture": re.compile(r"joint(ly)?[- ](venture|controlled)|\bJV\b", re.I),
}

# A capitalised word just before a name usually means the name is cut from a longer one.
_HARMLESS_BEFORE = {"The", "And", "Our", "Of", "In", "A", "An", "Its", "With", "M/s"}


def read_answer(text: str) -> list[dict]:
    """Return the raw entity records from the model's reply."""
    cleaned = re.sub(r"^\s*```(?:json)?|```\s*$", "", text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise MalformedAnswer(f"The model did not return valid JSON ({exc.msg}).") from exc
    if not isinstance(data, dict) or not isinstance(data.get("entities"), list):
        raise MalformedAnswer('The model\'s JSON has no "entities" list.')
    return data["entities"]


def _to_percentage(value) -> tuple[float | None, str | None]:
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "null", "unknown", "n/a")):
        return None, None
    try:
        number = float(str(value).strip().rstrip("%").strip())
    except ValueError:
        return None, f"holding percentage {value!r} could not be read"
    if not 0 <= number <= 100:
        return None, f"holding percentage {number:g} is outside 0-100"
    return number, None


def parse_records(records: list) -> tuple[list[Entity], list[dict]]:
    """Validate one record at a time, so one bad value does not throw away the whole report."""
    entities, rejected = [], []
    for raw in records:
        if not isinstance(raw, dict):
            rejected.append({"name": str(raw), "reason": "not a record"})
            continue
        data = dict(raw)
        relation = re.sub(r"[\s\-]+", "_", str(data.get("relation", "")).strip().lower())
        data["relation"] = _RELATION_ALIASES.get(relation, relation)
        data["ownership_pct"], pct_note = _to_percentage(data.get("ownership_pct"))
        try:
            record = ModelEntity.model_validate(data)
        except ValidationError as exc:
            bad = ", ".join(str(e["loc"][0]) for e in exc.errors())
            rejected.append({"name": str(raw.get("name")), "reason": f"invalid {bad}"})
            continue
        if not normalize_name(record.name):
            rejected.append({"name": record.name, "reason": "empty name"})
            continue
        entities.append(Entity(**record.model_dump(), review_notes=[pct_note] if pct_note else []))
    return entities, rejected


def _contains(haystack: str, name: str) -> bool:
    """Whole-word match on two already normalised strings."""
    return f" {name} " in f" {haystack} "


def _only_part_of_longer_name(name: str, pages: list[Document]) -> bool:
    pattern = re.compile(r"[ \t\n]+".join(map(re.escape, name.split())))
    found = False
    for page in pages:
        for match in pattern.finditer(page.page_content):
            found = True
            before = re.search(r"([A-Z][A-Za-z&/]*)[ \t]+$", page.page_content[:match.start()])
            if not before or before.group(1) in _HARMLESS_BEFORE:
                return False
    return found


def _percentage_supported(pct: float, quote: str) -> bool:
    if pct == 100 and re.search(r"wholly[- ]owned", quote, re.I):
        return True
    numbers = (float(n) for n in re.findall(r"\d+(?:\.\d+)?", quote))
    return any(abs(n - pct) < 0.005 for n in numbers)


def check(entities: list[Entity], pages: list[Document], company: str,
          list_pages: list[list[Document]] | None = None) -> tuple[list[Entity], list[dict]]:
    """Set `verified` and `review_notes`, and reject names that are nowhere in the report."""
    by_page = {p.metadata["page"]: normalize_name(p.page_content) for p in pages}
    everything = " ".join(by_page.values())
    reporting = normalize_name(company)
    known = {normalize_name(e.name) for e in entities}
    kept, rejected = [], []

    for e in entities:
        name = normalize_name(e.name)
        if not _contains(everything, name):
            rejected.append({"name": e.name, "reason": "name is not in the report"})
            continue
        notes = list(e.review_notes)
        if _only_part_of_longer_name(e.name, pages):
            notes.append("name appears only as part of a longer name")

        quote = normalize_name(e.evidence or "")
        if not quote:
            notes.append("no supporting line was quoted")
        elif not _contains(everything, quote):
            notes.append("quoted line is not in the report")
        else:
            found_on = [number for number, text in by_page.items() if _contains(text, quote)]
            if found_on and e.page not in found_on:
                e.page = found_on[0]  # trust the text over the model's page number
            if not _contains(quote, name):
                notes.append("quoted line does not name the company")
            if e.ownership_pct is not None and not _percentage_supported(e.ownership_pct, e.evidence):
                notes.append("holding percentage is not in the quoted line")
            stated = [rel for rel, words in _RELATION_WORDS.items() if words.search(e.evidence)]
            if not stated:
                # A table row rarely says "subsidiary"; the heading above it does.
                stated = sorted(set().union(*(heading_relations(run, e.evidence) for run in list_pages or [])))
            if not stated:
                notes.append("quoted line does not say how the company is related")
            elif e.relation not in stated:
                notes.append(f"quoted line suggests {', '.join(stated)}, not {e.relation}")

        if e.parent:
            parent = normalize_name(e.parent)
            if parent == name:
                notes.append("company is listed as its own parent")
            elif parent != reporting and (parent not in known or not _contains(everything, parent)):
                notes.append("parent company is not among the extracted companies")

        e.review_notes = notes
        e.verified = not notes
        kept.append(e)
    return kept, rejected
