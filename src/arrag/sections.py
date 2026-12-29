"""Find the pages that hold the report's list of group companies.

Keyword search returns only the best few chunks, so a list that runs over many pages gets cut off.
A list has to be read in full, so these pages are picked by their structure, not by rank.
"""

from __future__ import annotations

import re

from langchain_core.documents import Document

from .normalize import normalize_name

_SUFFIX = (
    r"(?:Private\s+Limited|PRIVATE\s+LIMITED|Pvt\.?\s+Ltd\.?|Pte\.?\s+Ltd\.?|Pty\.?\s+Ltd\.?|Co\.,?\s*Ltd\.?|"
    r"Sdn\.?\s+Bhd\.?|Limited|LIMITED|Ltd\.?|LTD\.?|Ltda\.?|Lda\.?|Inc\.?|INC\.?|LLC|L\.L\.C\.|LLP|PLC|GmbH|GMBH|"
    r"B\.V\.|N\.V\.|S\.A\.\s+de\s+C\.V\.|S\.A\.|S\.p\.A\.|S\.r\.l\.|s\.r\.o\.|Sp\.\s*z\s*o\.o\.|FZ-LLC|FZE|FZCO|"
    r"K\.K\.|Kft\.?|Tbk|A\.S\.|AG|AB|A/S|Oy|SE|SAS|Corporation|Corp\.?)"
)
_CAPITAL = r"[A-ZÀ-ÖØ-ÞŞİŁŚŻ]"
_LETTERS = r"[\w&\-']*\.?"  # \w covers accented letters
_WORD = rf"(?:(?!(?:Limited|Ltd|LLC|GmbH|Inc)\b){_CAPITAL}{_LETTERS}|\([A-Za-z .]+\)|&|and|of|de)"
_NAME = re.compile(
    rf"(?<![\w])((?:\d[a-zA-Z]+[ \t]+)?{_CAPITAL}{_LETTERS}(?:[ \t]+{_WORD}){{0,8}}[ \t]+{_SUFFIX})"
    r"(?=[\s,;:.)*#]|$)"
)
# Indonesian companies put the legal form first.
_PT_NAME = re.compile(rf"\b(PT\.?(?:[ \t]+{_CAPITAL}[\w&\-']*){{1,6}})")
_ONLY_SUFFIX = re.compile(rf"^(?:{_SUFFIX})$")
# A numbered table row, such as "31 Acme Trading ...".
_ROW = re.compile(r"^\s*\d{1,4}[.)]?\s+\S")

# A short line naming group companies. Broad on purpose: a page also needs company names to count.
_HEADING = re.compile(
    r"AOC[- ]?1\b|subsidiar|\bassociates\b|associate compan|joint[- ]ventures?|group compan"
    r"|entities (?:considered|consolidated|included)|interests? in other entities|related part(?:y|ies)",
    re.I,
)
# Names needed on a page before it counts as part of a list, so a passing mention is not enough.
_MIN_FIRST = 3
_MIN_MORE = 3

_RELATIONS = {
    "step_down_subsidiary": re.compile(r"step[- ]?down", re.I),
    "subsidiary": re.compile(r"subsidiar", re.I),
    "associate": re.compile(r"\bassociate", re.I),
    "joint_venture": re.compile(r"joint[- ]ventures?|\bJVs?\b", re.I),
}


def names_in(text: str) -> list[str]:
    """Company-like names, read line by line so that neighbouring table rows are not joined."""
    found = []
    for line in text.splitlines():
        matches = [m.group(1) for m in _PT_NAME.finditer(line)] or [m.group(1) for m in _NAME.finditer(line)]
        for match in matches:
            name = re.sub(r"^(?:The|Our|And|M/s\.?)\s+", "", re.sub(r"\s+", " ", match))
            if not _ONLY_SUFFIX.match(name):
                found.append(name)
    return found


def _is_heading(line: str) -> bool:
    line = line.strip()
    return 0 < len(line) <= 90 and not line.endswith(".") and bool(_HEADING.search(line))


def _continues(text: str, count: int) -> bool:
    """A following page belongs to the list if it names several companies, or carries on the numbered rows.

    The second test matters for the last page of a table, which may hold only a row or two.
    """
    return count >= _MIN_MORE or any(_ROW.match(line) and names_in(line) for line in text.splitlines())


def find_list_pages(pages: list[Document]) -> list[list[Document]]:
    """Return runs of pages: a heading about group companies, then pages that keep listing names."""
    counts = [len(names_in(p.page_content)) for p in pages]
    runs, i = [], 0
    while i < len(pages):
        has_heading = any(_is_heading(line) for line in pages[i].page_content.splitlines())
        # The heading can sit at the foot of one page with the table starting on the next.
        starts = has_heading and (counts[i] >= _MIN_FIRST or (i + 1 < len(pages) and counts[i + 1] >= _MIN_MORE))
        if not starts:
            i += 1
            continue
        end = i + 1
        while end < len(pages) and _continues(pages[end].page_content, counts[end]):
            end += 1
        runs.append(pages[i:end])
        i = end
    return runs


def table_header(run: list[Document]) -> str:
    """The heading and column titles, repeated on later batches so their rows can still be understood."""
    lines = run[0].page_content.splitlines()
    for i, line in enumerate(lines):
        if _is_heading(line):
            block = []
            for following in lines[i:i + 4]:
                if names_in(following):
                    break
                block.append(following)
            return "\n".join(block)
    return ""


def batches(run: list[Document], max_chars: int) -> list[list[Document]]:
    """Group whole pages up to max_chars. Small batches keep the model's answer from being cut off."""
    header = table_header(run)
    out, current, size = [], [], 0
    for page in run:
        if current and size + len(page.page_content) > max_chars:
            out.append(current)
            current, size = [], 0
        if not current and out and header:
            page = Document(page_content=f"(Table heading from page {run[0].metadata['page']})\n{header}\n\n"
                                         f"{page.page_content}", metadata=page.metadata)
        current.append(page)
        size += len(page.page_content)
    if current:
        out.append(current)
    return out


def heading_relations(run: list[Document], quote: str) -> set[str]:
    """For a table row, the relationship named by the closest sub-heading above it.

    Returns nothing for ordinary sentences, or when the heading covers several relationships.
    """
    wanted = normalize_name(quote)
    current: set[str] = set()
    for page in run:
        for line in page.page_content.splitlines():
            text = line.strip()
            if wanted and wanted in normalize_name(text):
                return set() if text.endswith(".") else current
            if len(text) <= 80 and not text.endswith(".") and not names_in(text):
                stated = {rel for rel, words in _RELATIONS.items() if words.search(text)}
                if "step_down_subsidiary" in stated:
                    stated.discard("subsidiary")
                if stated:
                    current = stated if len(stated) == 1 else set()
    return set()
