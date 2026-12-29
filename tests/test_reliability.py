import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arrag import cli  # noqa: E402
from arrag.config import Settings  # noqa: E402
from arrag.loaders import UnreadablePDF, load_pdf  # noqa: E402
from arrag.retrieval import Retriever  # noqa: E402

SAMPLE = ROOT / "data" / "reports" / "kestrel_freightways_2025.pdf"


@pytest.mark.parametrize("count", [1, 2])
def test_short_documents_are_sent_whole(count):
    chunks = [Document(page_content="Beta Limited is a subsidiary.", metadata={"page": i}) for i in range(count)]
    assert len(Retriever(chunks, Settings(retriever="bm25")).retrieve()) == count


def test_damaged_pdf_has_a_clear_error(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_text("not a pdf")
    with pytest.raises(UnreadablePDF, match="damaged"):
        load_pdf(bad)


def test_image_only_pdf_asks_for_ocr(tmp_path):
    path = tmp_path / "scan.pdf"
    page = canvas.Canvas(str(path))
    page.rect(50, 50, 200, 200, fill=1)
    page.save()
    with pytest.raises(UnreadablePDF, match="OCR"):
        load_pdf(path)


def test_one_bad_file_does_not_stop_the_batch(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_text("not a pdf")
    report = cli.run([bad, SAMPLE], "baseline", None, tmp_path / "out", {})
    assert list(report["failed"]) == ["bad.pdf"]
    assert "Kestrel" in (tmp_path / "out" / "entities_baseline.csv").read_text()


def test_cli_reads_env_file_from_current_folder(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("TOP_K=13\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TOP_K", "")
    monkeypatch.delenv("TOP_K")
    cli.main(["extract", str(SAMPLE), "--method", "baseline", "--out", str(tmp_path / "out")])
    assert Settings().top_k == 13


def test_blank_and_invalid_settings(monkeypatch):
    monkeypatch.setenv("TOP_K", "")
    assert Settings().top_k == 8
    monkeypatch.setenv("TOP_K", "0")
    with pytest.raises(ValueError, match="TOP_K"):
        Settings()
