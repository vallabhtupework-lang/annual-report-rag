import json
import sys
from pathlib import Path

import pytest
from langchain_core.language_models import FakeListChatModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from arrag.baseline import extract_baseline  # noqa: E402
from arrag.cli import run  # noqa: E402
from arrag.config import Settings  # noqa: E402
from arrag.evaluate import load_ground_truth, score_company  # noqa: E402
from arrag.extractor import RAGExtractor  # noqa: E402
from arrag.loaders import chunk_documents, load_pdf  # noqa: E402
from arrag.normalize import normalize_name  # noqa: E402
from arrag.retrieval import Retriever  # noqa: E402

import make_sample_reports  # noqa: E402

KESTREL = "Kestrel Freightways Limited"


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    base = tmp_path_factory.mktemp("data")
    make_sample_reports.build(base / "reports", base / "truth.csv", base / "companies.csv")
    return base


def test_normalize_equates_suffix_variants():
    assert normalize_name("Kestrel Express Couriers Pvt. Ltd.") == normalize_name("Kestrel Express Couriers Private Limited")
    assert normalize_name("A & B Co.") == "a and b company"


def test_retriever_puts_board_report_page_first(data):
    pages = load_pdf(data / "reports" / "kestrel_freightways_2025.pdf", KESTREL)
    chunks = chunk_documents(pages, chunk_size=400, chunk_overlap=0)
    got = Retriever(chunks, Settings(retriever="bm25", top_k=3)).retrieve()
    assert 3 in {c.metadata["page"] for c in got}  # Board's report page


def test_baseline_finds_subsidiaries_but_also_customers(data):
    pages = load_pdf(data / "reports" / "kestrel_freightways_2025.pdf", KESTREL)
    names = {normalize_name(e.name) for e in extract_baseline(pages, KESTREL)}
    assert normalize_name("Kestrel Cold Chain Private Limited") in names
    assert normalize_name("Orion Retail Limited") in names  # the weakness the LLM should fix
    assert normalize_name(KESTREL) not in names


def test_scoring_counts_tp_fp_fn(data):
    truth = load_ground_truth(data / "truth.csv")[KESTREL]
    preds = [
        {"name": "Kestrel Cold Chain Pvt Ltd", "relation": "subsidiary"},
        {"name": "Bluewater Port Services Limited", "relation": "joint_venture"},
        {"name": "Orion Retail Limited", "relation": "subsidiary"},
    ]
    s = score_company(KESTREL, preds, truth)
    assert (s.tp, s.fp, s.fn) == (2, 1, 4)
    assert s.relation_accuracy == 0.5
    assert s.false_positives == ["Orion Retail Limited"]


def _fake_llm(entities):
    return FakeListChatModel(responses=[json.dumps({"entities": entities})])


def test_rag_extractor_parses_and_flags_hallucinations(data):
    llm = _fake_llm([
        {"name": "Kestrel Cold Chain Private Limited", "relation": "subsidiary", "page": 3,
         "evidence": "three wholly owned subsidiaries: Kestrel Cold Chain Private Limited"},
        {"name": "Kestrel Express Couriers Pvt. Ltd.", "relation": "subsidiary", "page": 3},
        {"name": "Made Up Holdings Limited", "relation": "subsidiary", "page": 3},  # not in the report
        {"name": KESTREL, "relation": "subsidiary", "page": 1},  # the company itself: dropped
    ])
    ex = RAGExtractor(Settings(llm_provider="none"), llm=llm)
    entities, retrieved = ex.extract_pdf(data / "reports" / "kestrel_freightways_2025.pdf", KESTREL)
    by_name = {e.name: e for e in entities}
    assert KESTREL not in by_name
    assert by_name["Kestrel Cold Chain Private Limited"].verified
    assert "Made Up Holdings Limited" not in by_name  # now rejected instead of kept with a flag
    assert [r["name"] for r in ex.rejected] == ["Made Up Holdings Limited"]
    assert retrieved


def test_cli_run_writes_csv_sqlite_and_scores(data, tmp_path):
    names = {"kestrel_freightways_2025.pdf": KESTREL}
    report = run([data / "reports" / "kestrel_freightways_2025.pdf"], "baseline", data / "truth.csv",
                 tmp_path, names)
    assert (tmp_path / "entities_baseline.csv").exists()
    assert (tmp_path / "results.db").exists()
    assert report["scores"][-1]["company"] == "ALL"


def test_every_sample_report_has_ground_truth(data):
    truth = load_ground_truth(data / "truth.csv")
    pdfs = sorted((data / "reports").glob("*.pdf"))
    assert len(pdfs) == len(make_sample_reports.REPORTS) == 6
    for r in make_sample_reports.REPORTS:
        assert len(truth[r["company"]]) == len(r["truth"])
        text = " ".join(p.page_content for p in load_pdf(data / "reports" / r["file"], r["company"]))
        for name, *_ in r["truth"]:
            assert normalize_name(name.split()[0]) in normalize_name(text)
