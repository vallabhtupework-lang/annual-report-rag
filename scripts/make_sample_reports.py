"""Generate two small FICTIONAL annual reports (PDF) plus their ground truth, for demos and tests.

All companies here are invented. Each report hides its group structure the way real reports do:
a narrative in the Board's report, an AOC-1 style table, and distractors (customers, vendors, the
auditor) named on the same pages, which a keyword-only extractor picks up by mistake.

    python scripts/make_sample_reports.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table

ROOT = Path(__file__).resolve().parents[1]
FILLER = (
    "The year under review saw steady demand across our core markets. Revenue from operations grew on the back "
    "of higher volumes and better realisations, while input costs remained volatile. The Board continued to focus "
    "on working capital discipline, digital adoption and safety across all sites. "
)

REPORTS = [
    {
        "file": "kestrel_freightways_2025.pdf",
        "company": "Kestrel Freightways Limited",
        "pages": [
            ("Chairman's Message", FILLER * 4 + "We added two new hubs and our fleet utilisation improved."),
            ("Financial Highlights", FILLER * 3),
            ("Board's Report: Subsidiaries, Associates and Joint Ventures",
             "As on 31 March 2025, the Company has three wholly owned subsidiaries: Kestrel Cold Chain Private Limited, "
             "Kestrel Express Couriers Pvt. Ltd. and Kestrel Logistics FZE (UAE). Kestrel Logistics FZE in turn holds "
             "100% of Kestrel Gulf Transport LLC, a step-down subsidiary of the Company in Oman. "
             "During the year, our subsidiary Kestrel Cold Chain Private Limited signed a five-year contract with "
             "Orion Retail Limited, its largest customer, and leased vehicles from Tarmac Fleet Leasing Limited. "
             "The Company also holds 26% in Bluewater Port Services Limited, an associate company, and has a 50:50 "
             "joint venture, Kestrel-Hanse Rail Corridor Private Limited, with Hanse Rail GmbH. "
             "No company ceased to be a subsidiary during the year."),
            ("Form AOC-1 (Part A: Subsidiaries)", None),
            ("Independent Auditor's Report",
             "We, Mehta Rao & Associates, have audited the consolidated financial statements of Kestrel Freightways "
             "Limited and its subsidiaries. " + FILLER * 2),
        ],
        "aoc1": [
            ["Name of subsidiary", "Country", "% holding"],
            ["Kestrel Cold Chain Private Limited", "India", "100%"],
            ["Kestrel Express Couriers Private Limited", "India", "100%"],
            ["Kestrel Logistics FZE", "UAE", "100%"],
            ["Kestrel Gulf Transport LLC", "Oman", "100%"],
        ],
        "truth": [
            ("Kestrel Cold Chain Private Limited", "subsidiary", "India", 100),
            ("Kestrel Express Couriers Private Limited", "subsidiary", "India", 100),
            ("Kestrel Logistics FZE", "subsidiary", "UAE", 100),
            ("Kestrel Gulf Transport LLC", "step_down_subsidiary", "Oman", 100),
            ("Bluewater Port Services Limited", "associate", "India", 26),
            ("Kestrel-Hanse Rail Corridor Private Limited", "joint_venture", "India", 50),
        ],
    },
    {
        "file": "nimbus_agro_foods_2025.pdf",
        "company": "Nimbus Agro Foods Limited",
        "pages": [
            ("Letter to Shareholders", FILLER * 4),
            ("Management Discussion and Analysis", FILLER * 5 + "Exports to South-East Asia rose sharply."),
            ("Board's Report: Group Companies",
             "The Company's subsidiaries as on 31 March 2025 are Nimbus Dairy Private Limited (India, 100%), "
             "Nimbus Foods Singapore Pte. Ltd. (Singapore, 100%) and Nimbus Organic Farms Limited (India, 74%). "
             "Nimbus Foods Singapore Pte. Ltd. holds 60% of PT Nimbus Pangan Indonesia, a step-down subsidiary. "
             "The Company's associate, Deccan Cold Storage Limited, in which it holds 35%, provides warehousing "
             "to the group. Key vendors during the year included Sunrise Packaging Limited and "
             "Greenfield Seeds Private Limited. Nimbus Snacks Limited ceased to be a subsidiary on 1 October 2024 "
             "after the Company sold its entire stake."),
            ("Notes to Consolidated Financial Statements: Note 41 Group information", None),
        ],
        "aoc1": [
            ["Entity", "Relationship", "Country", "Ownership"],
            ["Nimbus Dairy Private Limited", "Subsidiary", "India", "100%"],
            ["Nimbus Foods Singapore Pte. Ltd.", "Subsidiary", "Singapore", "100%"],
            ["Nimbus Organic Farms Limited", "Subsidiary", "India", "74%"],
            ["PT Nimbus Pangan Indonesia", "Step-down subsidiary", "Indonesia", "60%"],
            ["Deccan Cold Storage Limited", "Associate", "India", "35%"],
        ],
        "truth": [
            ("Nimbus Dairy Private Limited", "subsidiary", "India", 100),
            ("Nimbus Foods Singapore Pte. Ltd.", "subsidiary", "Singapore", 100),
            ("Nimbus Organic Farms Limited", "subsidiary", "India", 74),
            ("PT Nimbus Pangan Indonesia", "step_down_subsidiary", "Indonesia", 60),
            ("Deccan Cold Storage Limited", "associate", "India", 35),
        ],
    },
]


def build(out_dir: Path, truth_path: Path, companies_path: Path) -> None:
    styles = getSampleStyleSheet()
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in REPORTS:
        story = [Paragraph(f"{r['company']}: Annual Report 2024-25 (FICTIONAL SAMPLE)", styles["Title"])]
        for i, (heading, body) in enumerate(r["pages"]):
            if i:
                story.append(PageBreak())
            story.append(Paragraph(heading, styles["Heading2"]))
            story.append(Spacer(1, 8))
            if body is None:
                story.append(Table(r["aoc1"]))
            else:
                story.append(Paragraph(body, styles["BodyText"]))
        SimpleDocTemplate(str(out_dir / r["file"]), pagesize=A4).build(story)

    truth_path.parent.mkdir(parents=True, exist_ok=True)
    with open(truth_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["company", "entity_name", "relation", "country", "ownership_pct"])
        for r in REPORTS:
            for name, rel, country, pct in r["truth"]:
                w.writerow([r["company"], name, rel, country, pct])
    with open(companies_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "company"])
        for r in REPORTS:
            w.writerow([r["file"], r["company"]])
    print(f"Wrote {len(REPORTS)} reports to {out_dir}, truth to {truth_path}")


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
    build(base / "reports", base / "ground_truth" / "subsidiaries.csv", base / "companies.csv")
