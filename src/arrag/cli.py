"""Command line entry point.

    python -m arrag extract data/reports/*.pdf --method rag
    python -m arrag extract data/reports/*.pdf --method baseline --truth data/ground_truth/subsidiaries.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .baseline import extract_baseline
from .config import Settings
from .evaluate import load_ground_truth, overall, score_company
from .loaders import load_pdf
from .store import Store


def _company_name(pdf: Path, names: dict[str, str]) -> str:
    return names.get(pdf.name, pdf.stem.replace("_", " "))


def run(pdfs: list[Path], method: str, truth_path: Path | None, out_dir: Path, names: dict[str, str],
        settings: Settings | None = None, llm=None) -> dict:
    settings = settings or Settings()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = Store(out_dir / "results.db")
    run_id = store.start_run(method, settings.llm_model if method == "rag" else None)
    extractor = None
    if method == "rag":
        from .extractor import RAGExtractor

        extractor = RAGExtractor(settings, llm=llm)

    all_rows, per_company = [], {}
    for pdf in pdfs:
        company = _company_name(pdf, names)
        pages = load_pdf(pdf, company)
        if method == "rag":
            entities, _ = extractor.extract_pages(pages, company)
        else:
            entities = extract_baseline(pages, company)
        store.add_entities(run_id, company, pdf.name, entities)
        per_company[company] = entities
        for e in entities:
            all_rows.append({"company": company, "source_file": pdf.name, **e.model_dump()})
        print(f"{company}: {len(entities)} entities ({sum(e.verified for e in entities)} verified)")

    csv_path = out_dir / f"entities_{method}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fields = ["company", "source_file", "name", "relation", "country", "ownership_pct", "page", "verified", "method"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"Wrote {csv_path}")

    report = {"run_id": run_id, "method": method, "scores": []}
    if truth_path:
        truth = load_ground_truth(truth_path)
        scores = []
        for company, entities in per_company.items():
            if company not in truth:
                print(f"  (no ground truth for {company}, skipped in scoring)")
                continue
            preds = [e.model_dump() for e in entities]
            scores.append(score_company(company, preds, truth[company]))
        rows = [s.as_row() for s in scores] + ([overall(scores).as_row()] if scores else [])
        store.add_scores(run_id, rows)
        report["scores"] = rows
        report["errors"] = {s.company: {"false_positives": s.false_positives, "missed": s.missed} for s in scores}
        for r in rows:
            print(f"  {r['company']:<30} P={r['precision']:.2f} R={r['recall']:.2f} F1={r['f1']:.2f} "
                  f"relation_acc={r['relation_accuracy']:.2f}")
        (out_dir / f"scores_{method}.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="arrag", description="Extract subsidiaries from annual report PDFs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("pdfs", nargs="+", type=Path)
    ex.add_argument("--method", choices=["rag", "baseline"], default="rag")
    ex.add_argument("--truth", type=Path, help="ground truth CSV to score against")
    ex.add_argument("--out", type=Path, default=Path("outputs"))
    ex.add_argument("--companies", type=Path, default=Path("data/companies.csv"),
                    help="CSV mapping file -> company name (columns: file, company)")
    args = ap.parse_args(argv)

    names = {}
    if args.companies.exists():
        with open(args.companies, newline="", encoding="utf-8") as f:
            names = {r["file"]: r["company"] for r in csv.DictReader(f)}
    run(args.pdfs, args.method, args.truth, args.out, names)


if __name__ == "__main__":
    main()
