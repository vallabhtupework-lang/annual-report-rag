"""RAG extraction: retrieve the right pages, ask the LLM for structured JSON, then verify every answer."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .checks import MalformedAnswer, check, parse_records, read_answer
from .config import Settings, gemini_api_key
from .loaders import chunk_documents, load_pdf
from .normalize import dedupe, normalize_name
from .retrieval import Retriever
from .schema import Entity, ModelAnswer
from .sections import batches, find_list_pages, names_in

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
- evidence: copy, word for word, the shortest sentence or table row that shows the relationship. It must
  contain the company's name, and the percentage if you give one. Do not rewrite or join separate lines.
- country, ownership_pct and parent only when stated; otherwise null. Never estimate or calculate them.
  "Wholly owned" means 100.
- parent: the company that holds it directly. For a direct holding, the reporting company.
- Leave out companies that stopped being a subsidiary (sold, merged, struck off).
- If the context lists none, return an empty list.

{format_instructions}"""

HUMAN_PROMPT = "CONTEXT:\n{context}"


def format_context(chunks: list[Document]) -> str:
    return "\n\n".join(f"[page {c.metadata.get('page')}]\n{c.page_content}" for c in chunks)


def _not_extracted(list_pages: list[list[Document]], entities: list[Entity], company: str) -> list[dict]:
    """Company names printed in the group list that the results do not contain."""
    have = [f" {normalize_name(e.name)} " for e in entities]
    seen = {normalize_name(company)}
    missing = []
    for run in list_pages:
        for page in run:
            for name in names_in(page.page_content):
                key = normalize_name(name)
                if key and key not in seen and not any(f" {key} " in h or h in f" {key} " for h in have):
                    missing.append({"name": name, "page": page.metadata["page"]})
                seen.add(key)
    return missing


MISSING_KEY = ("Gemini API key is missing. Set GOOGLE_API_KEY in a .env file, "
               "or switch Method to Regex baseline.")


def get_chat_model(settings: Settings):
    if settings.llm_provider == "vertex":
        from langchain_google_vertexai import ChatVertexAI

        return ChatVertexAI(model=settings.llm_model, temperature=settings.temperature,
                            project=settings.gcp_project or None, location=settings.gcp_location)
    if settings.llm_provider == "gemini":
        key = gemini_api_key()
        if not key:
            raise ValueError(MISSING_KEY)
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=settings.llm_model, temperature=settings.temperature, api_key=key)
    raise ValueError(f"No chat model for LLM_PROVIDER={settings.llm_provider!r}; use the baseline extractor instead")


class RAGExtractor:
    def __init__(self, settings: Settings | None = None, llm=None, embeddings=None):
        self.settings = settings or Settings()
        self.llm = llm or get_chat_model(self.settings)
        self.embeddings = embeddings
        self.parser = PydanticOutputParser(pydantic_object=ModelAnswer)
        self.prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])

    def extract_pages(self, pages: list[Document], company: str) -> tuple[list[Entity], list[Document]]:
        """Return the checked records and the text the model read.

        Also sets: rejected (records thrown out), possibly_missed (names in the group list that are not
        in the results) and failed_pages (pages whose answer could not be read).
        """
        chunks = chunk_documents(pages, self.settings.chunk_size, self.settings.chunk_overlap)
        retrieved = Retriever(chunks, self.settings, embeddings=self.embeddings).retrieve()
        self.rejected, self.possibly_missed, self.failed_pages = [], [], []
        if not retrieved:
            # With no context the model can only guess, so do not call it.
            return [], []

        # A short report is sent whole, so there is nothing a list could be cut off from.
        use_lists = self.settings.full_lists and len(chunks) > self.settings.top_k
        list_pages = find_list_pages(pages) if use_lists else []
        groups = [group for run in list_pages for group in batches(run, self.settings.batch_chars)]
        covered = {page.metadata["page"] for run in list_pages for page in run}
        # Search still picks up companies mentioned outside the list, such as in the Board's report.
        others = [c for c in retrieved if c.metadata["page"] not in covered]
        if others:
            groups.append(others)

        records, read, errors = [], [], []
        for group in groups:
            try:
                records += self._ask({
                    "company": company,
                    "context": format_context(group),
                    "format_instructions": self.parser.get_format_instructions(),
                })
                read += group
            except MalformedAnswer as exc:
                # Keep what the other batches found and say which pages are missing.
                errors.append(exc)
                self.failed_pages += sorted({d.metadata["page"] for d in group})
        if errors and not read:
            raise errors[0]

        entities, unreadable = parse_records(records)
        entities = [e for e in entities if normalize_name(e.name) != normalize_name(company)]
        for e in entities:
            e.method = "rag"
        entities, unsupported = check(dedupe(entities), pages, company, list_pages)
        self.rejected = unreadable + unsupported
        self.possibly_missed = _not_extracted(list_pages, entities, company)
        return entities, read

    def _ask(self, inputs: dict) -> list:
        chain = self.prompt | self.llm | StrOutputParser()
        try:
            return read_answer(chain.invoke(inputs))
        except MalformedAnswer:
            # A cut-off or chatty reply is usually a one-off. A second failure is reported to the user.
            return read_answer(chain.invoke(inputs))

    def extract_pdf(self, path, company: str | None = None):
        pages = load_pdf(path, company)
        company = company or (pages[0].metadata["company"] if pages else "")
        return self.extract_pages(pages, company)
