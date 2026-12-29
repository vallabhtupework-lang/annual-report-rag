import json
import sqlite3
import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arrag.checks import MalformedAnswer  # noqa: E402
from arrag.config import Settings  # noqa: E402
from arrag.extractor import RAGExtractor  # noqa: E402
from arrag.store import Store  # noqa: E402

LINE = "The Company has one wholly owned subsidiary, Beta Private Limited."
TEXT = LINE + " Bhoomi Hydro Power Limited is an associate in which it holds 26%."
GOOD = {"name": "Beta Private Limited", "relation": "subsidiary", "ownership_pct": 100, "page": 1,
        "evidence": LINE}


def extract(*answers):
    replies = [a if isinstance(a, str) else json.dumps({"entities": a}) for a in answers]
    ex = RAGExtractor(Settings(llm_provider="none"), llm=FakeListChatModel(responses=replies))
    pages = [Document(page_content=TEXT, metadata={"page": 1})]
    entities, _ = ex.extract_pages(pages, "Acme Limited")
    return entities, ex.rejected


def test_fully_supported_record_is_verified():
    entities, rejected = extract([GOOD])
    assert entities[0].verified and not entities[0].review_notes and not rejected


@pytest.mark.parametrize("change, reason", [
    ({"relation": "joint_venture"}, "suggests subsidiary"),
    ({"ownership_pct": 7}, "percentage is not in the quoted line"),
    ({"evidence": "Beta Private Limited is a subsidiary of Acme."}, "not in the report"),
    ({"evidence": None}, "no supporting line"),
    ({"ownership_pct": 250}, "outside 0-100"),
    ({"parent": "Nobody Limited"}, "parent company"),
])
def test_unsupported_details_are_flagged(change, reason):
    entities, _ = extract([{**GOOD, **change}])
    assert not entities[0].verified
    assert reason in "; ".join(entities[0].review_notes)


def test_wrong_page_number_is_corrected():
    entities, _ = extract([{**GOOD, "page": 99}])
    assert entities[0].page == 1


def test_part_of_a_longer_name_is_flagged():
    entities, _ = extract([{"name": "Power Limited", "relation": "associate", "evidence": "Power Limited is an associate"}])
    assert "part of a longer name" in "; ".join(entities[0].review_notes)


def test_one_bad_record_does_not_lose_the_others():
    entities, rejected = extract([{**GOOD, "ownership_pct": "100%"},
                                  {"name": "Gamma Limited", "relation": "customer"}])
    assert [e.ownership_pct for e in entities] == [100.0]
    assert rejected == [{"name": "Gamma Limited", "reason": "invalid relation"}]


def test_conflicting_duplicates_are_flagged():
    entities, _ = extract([GOOD, {**GOOD, "name": "Beta Pvt. Ltd.", "relation": "associate"}])
    assert len(entities) == 1 and not entities[0].verified
    assert "disagrees on relation" in entities[0].review_notes[0]


def test_bad_json_is_retried_once_then_reported():
    assert len(extract("not json", [GOOD])[0]) == 1
    with pytest.raises(MalformedAnswer):
        extract('{"entities": [{"name": "Beta', "still not json")


def test_empty_answer_is_valid():
    assert extract([]) == ([], [])


def test_api_failure_is_not_swallowed():
    class Down(FakeListChatModel):
        def _call(self, *args, **kwargs):
            raise ConnectionError("service unavailable")

    ex = RAGExtractor(Settings(llm_provider="none"), llm=Down(responses=[""]))
    with pytest.raises(ConnectionError):
        ex.extract_pages([Document(page_content=TEXT, metadata={"page": 1})], "Acme Limited")


def test_old_database_gets_new_columns(tmp_path):
    path = tmp_path / "old.db"
    sqlite3.connect(path).execute(
        "CREATE TABLE entities (run_id INTEGER, company TEXT, source_file TEXT, entity_name TEXT, "
        "relation TEXT, country TEXT, ownership_pct REAL, page INTEGER, verified INTEGER)")
    store = Store(path)
    store.add_entities(1, "Acme Limited", "a.pdf", extract([GOOD])[0])
    assert store.conn.execute("SELECT evidence FROM entities").fetchone() == (LINE,)
