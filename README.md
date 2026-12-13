# Annual Report RAG Extractor

Pulls a company's **subsidiaries, step-down subsidiaries, associates and joint ventures** out of its
annual report PDF using Retrieval-Augmented Generation (LangChain + Gemini / Vertex AI), then **measures
how accurate it is** against a hand-checked list and compares it with a rule-based baseline.

Annual reports run to 300+ pages and list group companies in several places (Board's report, Form AOC-1,
notes to the consolidated accounts), next to customers, vendors and auditors who are *not* group companies.
Finding them by hand is slow; finding them by keyword is noisy. This project shows how far an LLM with the
right retrieval and checks gets you, with numbers.

## How it works

```
PDF ──► page text (pypdf) ──► chunks ──► retriever ──► top-k chunks ──► LLM (Gemini/Vertex) ──► JSON
                                          BM25 or                       Pydantic schema
                                          BM25 + embeddings (RRF)                │
                                                                                 ▼
                       SQLite + CSV ◄── dedupe ◄── hallucination guard (name must appear in the report)
                            │
                            ▼
              precision / recall / F1 vs ground truth, RAG vs regex baseline (sql/analysis.sql)
```

| Step | File | What it does |
|---|---|---|
| Load and chunk | `src/arrag/loaders.py` | Page-level text with page numbers kept for citations |
| Retrieve | `src/arrag/retrieval.py` | Five subsidiary-focused queries, BM25 offline or hybrid with embeddings, fused with Reciprocal Rank Fusion |
| Extract | `src/arrag/extractor.py` | Prompted LLM returns name, relation, country, ownership %, page as validated JSON |
| Verify | `src/arrag/extractor.py` | Flags any name the LLM returns that is not in the report text |
| Baseline | `src/arrag/baseline.py` | Regex for legal-entity names near "subsidiary / associate / JV", no LLM |
| Evaluate | `src/arrag/evaluate.py` | Fuzzy name matching (rapidfuzz) after normalising "Pvt. Ltd." → "Private Limited" etc. |
| Store | `src/arrag/store.py`, `sql/analysis.sql` | Runs, entities and scores in SQLite, with SQL for comparison and data-quality checks |
| Demo | `app.py` | Streamlit app: upload a PDF, see the entities, their pages, the evidence and the score |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add GOOGLE_API_KEY (free key from Google AI Studio), or set LLM_PROVIDER=vertex

python scripts/make_sample_reports.py               # two small fictional reports + ground truth

# Rule-based baseline (no key needed)
PYTHONPATH=src python -m arrag extract data/reports/*.pdf --method baseline --truth data/ground_truth/subsidiaries.csv
# RAG with Gemini
PYTHONPATH=src python -m arrag extract data/reports/*.pdf --method rag --truth data/ground_truth/subsidiaries.csv

sqlite3 outputs/results.db < sql/analysis.sql       # compare runs
streamlit run app.py                                # demo app
pytest -q                                           # tests (no key needed: the LLM is faked)
```

On Windows PowerShell, set the path with `$env:PYTHONPATH="src"` first.

## Results

On the two fictional sample reports (11 group companies, plus customers, vendors and a divested company as traps):

| Method | Precision | Recall | F1 | Relation accuracy |
|---|---|---|---|---|
| Regex baseline | 0.60 | 0.82 | 0.69 | 1.00 |
| RAG (Gemini) | _run it_ | _run it_ | _run it_ | _run it_ |

The baseline picks up the customer, the vendor, the JV partner and the company sold during the year as
"subsidiaries", and misses names without a standard suffix like "Kestrel Logistics FZE". That is the gap
the LLM is there to close. Fill in the RAG row after your first run (`outputs/scores_rag.json`).

## Using real annual reports

1. Download 10 to 20 annual reports (PDF) from company investor pages or BSE/NSE into `data/reports/`.
2. Add a row per file to `data/companies.csv` (`file,company`), using the legal name.
3. For each, copy the subsidiary list from **Form AOC-1** (or the "group information" note) into
   `data/ground_truth/subsidiaries.csv` (`company,entity_name,relation,country,ownership_pct`).
4. Run both methods with `--truth` and compare with `sql/analysis.sql`.

Tip: for very long reports, raise `TOP_K` or switch `RETRIEVER=hybrid`; long AOC-1 tables span several chunks.

## Tech

Python · LangChain · Gemini / Vertex AI · BM25 + embeddings (hybrid retrieval) · Pydantic · rapidfuzz ·
SQLite / SQL · Streamlit · pytest
