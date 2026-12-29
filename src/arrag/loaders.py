"""Load an annual report PDF into page-level documents, then chunk it."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


class UnreadablePDF(ValueError):
    """The file cannot give us any text: damaged, password protected or a scan."""


def load_pdf(path: str | Path, company: str | None = None) -> list[Document]:
    path = Path(path)
    company = company or path.stem
    docs = []
    try:
        for i, page in enumerate(PdfReader(str(path)).pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(page_content=text, metadata={"source": path.name, "company": company, "page": i}))
    except Exception as exc:  # pypdf raises many different types for bad files
        raise UnreadablePDF(f"Could not read {path.name}. It may be damaged or password protected. ({exc})") from exc
    # Returning an empty list here would look like "this company has no subsidiaries".
    if not docs:
        raise UnreadablePDF(f"No text found in {path.name}. It is probably a scanned PDF and needs OCR first.")
    return docs


def chunk_documents(pages: list[Document], chunk_size: int = 1200, chunk_overlap: int = 150) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    return chunks
