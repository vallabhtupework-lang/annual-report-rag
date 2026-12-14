# Annual Report RAG Extractor

Pulls a company's **subsidiaries, step-down subsidiaries, associates and joint ventures** out of its
annual report PDF using Retrieval-Augmented Generation (LangChain + Gemini / Vertex AI), then **measures
how accurate it is** against a hand-checked list and compares it with a rule-based baseline.

Annual reports run to 300+ pages and list group companies in several places (Board's report, Form AOC-1,
notes to the consolidated accounts), next to customers, vendors and auditors who are *not* group companies.
Finding them by hand is slow; finding them by keyword is noisy. This project shows how far an LLM with the
right retrieval and checks gets you, with numbers.

![Extracted entities for a sample report](docs/screenshots/entities.png)

<table>
<tr>
<td><img src="docs/screenshots/group_structure.png" alt="Group structure diagram"></td>
<td><img src="docs/screenshots/accuracy.png" alt="Accuracy against the hand-checked list"></td>
</tr>
<tr>
<td align="center"><b>Group structure</b>: parent, subsidiaries, step-downs, associates and JVs</td>
<td align="center"><b>Accuracy</b>: correct, false positives and misses vs the ground truth</td>
</tr>
<tr>
<td><img src="docs/screenshots/evidence.png" alt="Evidence with highlighted names"></td>
<td><img src="docs/screenshots/benchmark.png" alt="Benchmark across all sample reports"></td>
</tr>
<tr>
<td align="center"><b>Evidence</b>: the source text, with every extracted name highlighted</td>
<td align="center"><b>Benchmark</b>: scores across all six sample reports</td>
</tr>
</table>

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
| Demo | `app.py` | Streamlit app: pick a sample or upload a PDF; entities, group-structure diagram, accuracy, evidence and a benchmark across all samples |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add GOOGLE_API_KEY (free key from Google AI Studio), or set LLM_PROVIDER=vertex

python scripts/make_sample_reports.py               # six small fictional reports + ground truth

# Rule-based baseline (no key needed)
PYTHONPATH=src python -m arrag extract data/reports/*.pdf --method baseline --truth data/ground_truth/subsidiaries.csv
# RAG with Gemini
PYTHONPATH=src python -m arrag extract data/reports/*.pdf --method rag --truth data/ground_truth/subsidiaries.csv

sqlite3 outputs/results.db < sql/analysis.sql       # compare runs
streamlit run app.py                                # demo app
pytest -q                                           # tests (no key needed: the LLM is faked)
```

On Windows PowerShell, set the path with `$env:PYTHONPATH="src"` first.

## Sample reports

Six fictional annual reports across sectors, each with a hand-checked list of its group companies
(35 in total) and traps that a keyword search falls for:

| Report | Sector | Group companies | Traps hidden in the text |
|---|---|---|---|
| Kestrel Freightways | Logistics | 6 | customer, vehicle lessor, JV partner, name without a standard suffix (FZE) |
| Nimbus Agro Foods | Food | 5 | two vendors, a subsidiary sold during the year, an Indonesian "PT" name |
| Aravalli Steel Works | Steel | 7 | promoter holding company, bankers, iron-ore supplier, a subsidiary merged into the parent |
| Saffron Health Sciences | Pharma | 6 | clinical research partner, licensor, distributor, JV partner |
| Coralbay Digital Solutions | IT services | 5 | clients, a cloud partner, a struck-off subsidiary, a Polish "Sp. z o.o." name |
| Monsoon Power & Infra | Renewables | 6 | EPC contractor, turbine supplier, lender, JV partner |

## Results

Regex baseline on all six reports (full output in [`examples/`](examples/)):

| Report | Precision | Recall | F1 |
|---|---|---|---|
| Kestrel Freightways | 0.62 | 0.83 | 0.71 |
| Nimbus Agro Foods | 0.57 | 0.80 | 0.67 |
| Aravalli Steel Works | 0.64 | 1.00 | 0.78 |
| Saffron Health Sciences | 0.67 | 1.00 | 0.80 |
| Coralbay Digital Solutions | 0.67 | 0.80 | 0.73 |
| Monsoon Power & Infra | 0.67 | 1.00 | 0.80 |
| **All** | **0.64** | **0.91** | **0.75** |

| Method | Precision | Recall | F1 | Relation accuracy |
|---|---|---|---|---|
| Regex baseline | 0.64 | 0.91 | 0.75 | 0.97 |
| RAG (Gemini) | _run it_ | _run it_ | _run it_ | _run it_ |

The baseline finds nearly every group company but also picks up the customers, vendors, lenders,
JV partners and divested companies named in the same sentences, and stray table headings. Its recall
is high and its precision is low. That is the gap the LLM is there to close. Fill in the RAG row after
your first run (`outputs/scores_rag.json`).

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
