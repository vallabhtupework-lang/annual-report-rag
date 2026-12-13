"""Streamlit demo: upload an annual report (or pick a sample), extract its group structure, check the evidence.

    streamlit run app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from arrag.baseline import extract_baseline  # noqa: E402
from arrag.config import Settings  # noqa: E402
from arrag.evaluate import load_ground_truth, score_company  # noqa: E402
from arrag.loaders import load_pdf  # noqa: E402

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DATA = Path(__file__).parent / "data"
TRUTH = DATA / "ground_truth" / "subsidiaries.csv"

st.set_page_config(page_title="Annual Report RAG Extractor", layout="wide")
st.title("Annual Report RAG Extractor")
st.caption("Find subsidiaries, step-down subsidiaries, associates and joint ventures in an annual report PDF, "
           "with the page each one came from.")

settings = Settings()
with st.sidebar:
    st.header("Settings")
    method = st.radio("Method", ["rag", "baseline"], index=0 if settings.llm_provider != "none" else 1,
                      help="rag needs LLM_PROVIDER=gemini (GOOGLE_API_KEY) or vertex (gcloud auth) in .env. "
                           "baseline is regex only, no key.")
    settings.retriever = st.selectbox("Retriever", ["bm25", "hybrid"], index=0)
    settings.top_k = st.slider("Chunks sent to the LLM", 3, 20, settings.top_k)

samples = {"(upload my own)": None}
companies = {}
if (DATA / "companies.csv").exists():
    companies = dict(pd.read_csv(DATA / "companies.csv")[["file", "company"]].values)
for p in sorted((DATA / "reports").glob("*.pdf")):
    samples[companies.get(p.name, p.stem)] = p

choice = st.selectbox("Report", list(samples))
pdf_path, company = samples[choice], choice
if pdf_path is None:
    up = st.file_uploader("Annual report PDF", type="pdf")
    company = st.text_input("Reporting company's legal name", placeholder="e.g. Kestrel Freightways Limited")
    if up:
        tmp = Path(tempfile.mkdtemp()) / up.name
        tmp.write_bytes(up.getvalue())
        pdf_path = tmp

if pdf_path and company and st.button("Extract", type="primary"):
    with st.spinner("Reading the report..."):
        pages = load_pdf(pdf_path, company)
        retrieved = []
        try:
            if method == "rag":
                from arrag.extractor import RAGExtractor

                entities, retrieved = RAGExtractor(settings).extract_pages(pages, company)
            else:
                entities = extract_baseline(pages, company)
        except Exception as exc:  # missing key, quota, network
            st.error(f"Extraction failed: {exc}")
            st.stop()

    df = pd.DataFrame([e.model_dump() for e in entities])
    st.subheader(f"{len(df)} related entities across {len(pages)} pages")
    if df.empty:
        st.info("Nothing found.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Subsidiaries", int(df.relation.isin(["subsidiary", "step_down_subsidiary"]).sum()))
        c2.metric("Associates / JVs", int(df.relation.isin(["associate", "joint_venture"]).sum()))
        c3.metric("Verified in text", f"{df.verified.mean():.0%}")
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Download CSV", df.to_csv(index=False), file_name=f"{Path(pdf_path).stem}_entities.csv")

    if TRUTH.exists():
        truth = load_ground_truth(TRUTH)
        if company in truth:
            s = score_company(company, df.to_dict("records") if not df.empty else [], truth[company])
            st.subheader("Accuracy against the hand-checked list")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Precision", f"{s.precision:.0%}")
            m2.metric("Recall", f"{s.recall:.0%}")
            m3.metric("F1", f"{s.f1:.0%}")
            m4.metric("Relation accuracy", f"{s.relation_accuracy:.0%}")
            if s.false_positives:
                st.warning("Not actually group companies: " + ", ".join(s.false_positives))
            if s.missed:
                st.warning("Missed: " + ", ".join(s.missed))

    if retrieved:
        with st.expander(f"Evidence: the {len(retrieved)} chunks the LLM read"):
            for c in retrieved:
                st.markdown(f"**Page {c.metadata['page']}**")
                st.text(c.page_content)
