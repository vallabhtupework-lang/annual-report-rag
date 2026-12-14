"""RAG extraction: retrieve the right pages, ask the LLM for structured JSON, then verify every answer."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import Settings
from .loaders import chunk_documents, load_pdf
from .normalize import dedupe, normalize_name
from .retrieval import Retriever
from .schema import Entity, ExtractionResult

SYSTEM_PROMPT = """You are a financial analyst extracting a company's group structure from its annual report.

From the CONTEXT only, list every subsidiary, step-down subsidiary, associate company and joint venture
of the reporting company "{company}".

Rules:
- Use only names that appear in the context. Never guess or use outside knowledge.
- Do not include the reporting company itself, its customers, suppliers, auditors, banks or shareholders.
- Copy the legal name as written (keep "Private Limited", "Inc.", "GmbH" etc.).
- relation: "subsidiary" for direct/wholly owned subsidiaries, "step_down_subsidiary" when held through
  another subsidiary, "associate" for associate companies, "joint_venture" for JVs.
- page: the [page N] label of the context block where you found it.
- country and ownership_pct only when stated; otherwise null.
- If the context lists none, return an empty list.

{format_instructions}"""

HUMAN_PROMPT = "CONTEXT:\n{context}"


def format_context(chunks: list[Document]) -> str:
    return "\n\n".join(f"[page {c.metadata.get('page')}]\n{c.page_content}" for c in chunks)


def get_chat_model(settings: Settings):
    if settings.llm_provider == "vertex":
        from langchain_google_vertexai import ChatVertexAI

        return ChatVertexAI(model=settings.llm_model, temperature=settings.temperature,
                            project=settings.gcp_project or None, location=settings.gcp_location)
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=settings.llm_model, temperature=settings.temperature)
    raise ValueError(f"No chat model for LLM_PROVIDER={settings.llm_provider!r}; use the baseline extractor instead")


def verify(entities: list[Entity], pages: list[Document]) -> list[Entity]:
    """Hallucination guard: mark an entity verified only if its normalized name occurs in the report text.

    Checks the cited page first, then the whole report (the LLM sometimes cites a neighbouring page).
    """
    by_page = {p.metadata["page"]: normalize_name(p.page_content) for p in pages}
    full_text = " ".join(by_page.values())
    for e in entities:
        n = normalize_name(e.name)
        cited = by_page.get(e.page or -1, "")
        e.verified = bool(n) and (n in cited or n in full_text)
    return entities


class RAGExtractor:
    def __init__(self, settings: Settings | None = None, llm=None, embeddings=None):
        self.settings = settings or Settings()
        self.llm = llm or get_chat_model(self.settings)
        self.embeddings = embeddings
        self.parser = PydanticOutputParser(pydantic_object=ExtractionResult)
        self.prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])

    def extract_pages(self, pages: list[Document], company: str) -> tuple[list[Entity], list[Document]]:
        chunks = chunk_documents(pages, self.settings.chunk_size, self.settings.chunk_overlap)
        retrieved = Retriever(chunks, self.settings, embeddings=self.embeddings).retrieve()
        chain = self.prompt | self.llm | self.parser
        result: ExtractionResult = chain.invoke({
            "company": company,
            "context": format_context(retrieved),
            "format_instructions": self.parser.get_format_instructions(),
        })
        entities = [e for e in result.entities if normalize_name(e.name) != normalize_name(company)]
        for e in entities:
            e.method = "rag"
        entities = dedupe(verify(entities, pages))
        return entities, retrieved

    def extract_pdf(self, path, company: str | None = None):
        pages = load_pdf(path, company)
        company = company or (pages[0].metadata["company"] if pages else "")
        return self.extract_pages(pages, company)
