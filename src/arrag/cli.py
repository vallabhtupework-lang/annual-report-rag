"""Command line entry point.

    python -m arrag extract data/reports/*.pdf --method rag
    python -m arrag extract data/reports/*.pdf --method baseline --truth data/ground_truth/subsidiaries.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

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

    all_rows, per_company, failed, rejected = [], {}, {}, []
    missed = []
    for pdf in pdfs:
        company = _company_name(pdf, names)
        try:
            pages = load_pdf(pdf, company)
            if method == "rag":
                entities, _ = extractor.extract_pages(pages, company)
                rejected += [{"company": company, "source_file": pdf.name, **r} for r in extractor.rejected]
                missed += [{"company": company, "source_file": pdf.name, **m} for m in extractor.possibly_missed]
                if extractor.failed_pages:
                    print(f"  Warning: no readable answer for pages {extractor.failed_pages} of {pdf.name}",
                          file=sys.stderr)
            else:
                entities = extract_baseline(pages, company)
        except Exception as exc:  # one bad file or API error must not lose the other reports
            failed[pdf.name] = f"{type(exc).__name__}: {exc}"
            print(f"{company}: FAILED - {failed[pdf.name]}", file=sys.stderr)
            continue
        store.add_entities(run_id, company, pdf.name, entities)
        per_company[company] = entities
        for e in entities:
            all_rows.append({"company": company, "source_file": pdf.name, **e.model_dump(),
                             "review_notes": "; ".join(e.review_notes)})
        print(f"{company}: {len(entities)} entities ({sum(e.verified for e in entities)} verified)")

    csv_path = out_dir / f"entities_{method}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fields = ["company", "source_file", "name", "relation", "country", "ownership_pct", "page", "verified", "method",
                  "parent", "evidence", "review_notes"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"Wrote {csv_path}")
    if method == "rag":
        rejected_path = out_dir / "rejected_rag.csv"
        with open(rejected_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["company", "source_file", "name", "reason"])
            w.writeheader()
            w.writerows(rejected)
        print(f"Wrote {rejected_path} ({len(rejected)} rejected)")
        missed_path = out_dir / "possibly_missed_rag.csv"
        with open(missed_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["company", "source_file", "name", "page"])
            w.writeheader()
            w.writerows(missed)
        print(f"Wrote {missed_path} ({len(missed)} names to check)")

    report = {"run_id": run_id, "method": method, "scores": [], "failed": failed}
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
    if failed:
        print(f"{len(failed)} of {len(pdfs)} files failed: {', '.join(failed)}", file=sys.stderr)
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
    # Look for .env from the folder the command is run in, as the README describes.
    load_dotenv(find_dotenv(usecwd=True))

    names = {}
    if args.companies.exists():
        with open(args.companies, newline="", encoding="utf-8") as f:
            names = {r["file"]: r["company"] for r in csv.DictReader(f)}
    try:
        report = run(args.pdfs, args.method, args.truth, args.out, names)
    except ValueError as exc:  # settings problems, such as a missing API key
        sys.exit(f"Error: {exc}")
    if report["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
