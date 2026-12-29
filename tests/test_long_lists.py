"""Long group company lists: every row must reach the model, and gaps must be reported."""

import json
import re
import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arrag.config import Settings  # noqa: E402
from arrag.extractor import RAGExtractor  # noqa: E402
from arrag.sections import find_list_pages, heading_relations, names_in  # noqa: E402

ROW = re.compile(r"^\d+ (.+? Limited) India (\d+)$", re.M)


def report(rows=200, per_page=25, filler=60):
    """A made-up long report: filler pages that mention subsidiaries, then a multi-page table."""
    noise = "The Board reviewed each subsidiary and the share of profit of associates this year.\n" * 30
    texts = [noise] * filler
    for start in range(0, rows, per_page):
        head = "List of subsidiaries\nSl Name Country Holding\n" if start == 0 else ""
        texts.append(head + "\n".join(f"{i + 1} Acme Unit{i} Trading Limited India 100"
                                      for i in range(start, min(start + per_page, rows))))
    texts += [noise] * 5
    return [Document(page_content=t, metadata={"page": n}) for n, t in enumerate(texts, 1)]


def reader(skip=(), broken_on=None):
    """A stand-in model that returns exactly the table rows it is shown."""
    def answer(prompt):
        context = prompt.to_messages()[-1].content
        if broken_on and broken_on in context:
            return AIMessage(content="sorry")
        entities = [{"name": m[1], "relation": "subsidiary", "ownership_pct": int(m[2]), "page": 1, "evidence": m[0]}
                    for m in ROW.finditer(context) if m[1] not in skip]
        return AIMessage(content=json.dumps({"entities": entities}))
    return RunnableLambda(answer)


def run(llm, **settings):
    ex = RAGExtractor(Settings(llm_provider="none", **settings), llm=llm)
    entities, _ = ex.extract_pages(report(), "Parent Limited")
    return ex, entities


def test_every_row_of_a_long_table_is_extracted_and_verified():
    ex, entities = run(reader())
    assert len(entities) == 200 and all(e.verified for e in entities)
    assert not ex.possibly_missed and not ex.failed_pages


def test_top_k_search_alone_misses_rows():
    _, entities = run(reader(), full_lists=False)
    assert len(entities) < 200


def test_names_the_model_leaves_out_are_reported():
    ex, _ = run(reader(skip={"Acme Unit7 Trading Limited"}))
    assert [m["name"] for m in ex.possibly_missed] == ["Acme Unit7 Trading Limited"]


def test_one_bad_batch_keeps_the_rest_and_names_its_pages():
    ex, entities = run(reader(broken_on="Unit3 Trading"))
    assert 0 < len(entities) < 200 and ex.failed_pages
    assert len(entities) + len(ex.possibly_missed) == 200


def test_prose_is_not_treated_as_a_list():
    page = Document(page_content="The Board thanks Alpha Limited, Beta Limited and Gamma Limited.",
                    metadata={"page": 1})
    assert find_list_pages([page]) == []


def test_heading_gives_the_relationship_only_to_table_rows():
    text = ("Associate companies\n1 Delta Power Limited India 26\nJoint ventures\n2 Echo Rail Limited India 50\n"
            "We buy coal from Foxtrot Mines Limited.")
    pages = [Document(page_content=text, metadata={"page": 1})]
    assert heading_relations(pages, "1 Delta Power Limited India 26") == {"associate"}
    assert heading_relations(pages, "2 Echo Rail Limited India 50") == {"joint_venture"}
    assert heading_relations(pages, "We buy coal from Foxtrot Mines Limited.") == set()


def test_three_levels_of_ownership_keep_their_parents():
    lines = ["Alpha Europe Limited is a subsidiary of Alpha Limited.",
             "Alpha Germany Limited is a step-down subsidiary held by Alpha Europe Limited.",
             "Alpha Berlin Limited is a step-down subsidiary held by Alpha Germany Limited."]
    parents = ["Alpha Limited", "Alpha Europe Limited", "Alpha Germany Limited"]
    records = [{"name": line.split(" is ")[0], "relation": "subsidiary" if i == 0 else "step_down_subsidiary",
                "parent": parents[i], "page": 1, "evidence": line} for i, line in enumerate(lines)]
    llm = RunnableLambda(lambda _: AIMessage(content=json.dumps({"entities": records})))
    ex = RAGExtractor(Settings(llm_provider="none"), llm=llm)
    entities, _ = ex.extract_pages([Document(page_content="\n".join(lines), metadata={"page": 1})], "Alpha Limited")
    assert [e.parent for e in entities] == parents and all(e.verified for e in entities)


def _table(first, last):
    return "\n".join(f"{i} Acme Unit{i} Limited India 100" for i in range(first, last + 1))


@pytest.mark.parametrize("heading", [
    "Particulars of subsidiaries", "Our subsidiaries", "Principal subsidiaries", "Investment in subsidiaries",
    "Group companies", "FORM AOC-1",
])
def test_common_headings_are_recognised(heading):
    page = Document(page_content=f"{heading}\n{_table(1, 5)}", metadata={"page": 1})
    assert find_list_pages([page])


@pytest.mark.parametrize("last_row_count", [1, 2])
def test_short_last_page_of_a_table_is_read(last_row_count):
    pages = [Document(page_content=f"List of subsidiaries\n{_table(1, 29)}", metadata={"page": 1}),
             Document(page_content=_table(30, 29 + last_row_count), metadata={"page": 2}),
             Document(page_content="The Board met five times during the year.", metadata={"page": 3})]
    assert [d.metadata["page"] for run_ in find_list_pages(pages) for d in run_] == [1, 2]


@pytest.mark.parametrize("name", [
    "ACME STEEL LIMITED", "Acme Sdn. Bhd.", "Acme Pty Ltd", "Acme LLP", "Acme K.K.", "Acme Ltda.", "Acme Kft.",
    "Acme s.r.o.", "Acme SE", "Acme S.A. de C.V.", "PT Acme Indonesia", "Société Générale Acme SAS", "3i Acme Limited",
])
def test_company_name_styles_are_recognised(name):
    assert names_in(f"1 {name} India 100") == [name] or names_in(f"1 {name}") == [name]
