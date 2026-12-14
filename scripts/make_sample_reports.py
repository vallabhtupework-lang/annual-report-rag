"""Generate six small FICTIONAL annual reports (PDF) plus their ground truth, for demos and tests.

All companies here are invented. Each report hides its group structure the way real reports do:
a narrative in the Board's report, an AOC-1 style table, and distractors (customers, vendors, the
auditor) named on the same pages, which a keyword-only extractor picks up by mistake.

    python scripts/make_sample_reports.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from xml.sax.saxutils import escape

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
    {
        "file": "aravalli_steel_works_2025.pdf",
        "company": "Aravalli Steel Works Limited",
        "pages": [
            ("Chairman's Statement", FILLER * 4 + "Crude steel output crossed two million tonnes for the first time."),
            ("Corporate Information",
             "Promoter and holding company: Aravalli Holdings Private Limited, which holds 58% of the Company. "
             "Bankers: State Bank of India and Western Commercial Bank Limited. "
             "Registrar and share transfer agent: Linkwell Registry Services Private Limited."),
            ("Board's Report: Subsidiaries, Joint Ventures and Associate Companies",
             "The Company has four subsidiaries: Aravalli Wires Private Limited (100%), Aravalli Mining Limited (90%), "
             "Aravalli Steel Europe GmbH (Germany, 100%) and Aravalli Coke Private Limited (51%). "
             "Aravalli Steel Europe GmbH holds 100% of Aravalli Distribution B.V. in the Netherlands, which is "
             "therefore a step-down subsidiary. The Company has a 50% joint venture, Aravalli-Kobe Coatings "
             "Private Limited, with Kobe Surface Technologies Corporation of Japan, and holds 30% in Mewar Slag "
             "Recycling Limited, an associate. Pursuant to a scheme of amalgamation, Aravalli Pipes Limited, "
             "formerly a subsidiary, merged into the Company with effect from 1 April 2024. Iron ore was "
             "sourced mainly from Deccan Minerals Corporation under a long-term contract."),
            ("Form AOC-1", None),
            ("Independent Auditor's Report",
             "We, Kulkarni Shah & Co., Chartered Accountants, have audited the consolidated financial statements "
             "of Aravalli Steel Works Limited, its subsidiaries, joint venture and associate. " + FILLER * 2),
        ],
        "aoc1": [
            ["Name", "Nature", "Country", "Holding"],
            ["Aravalli Wires Private Limited", "Subsidiary", "India", "100%"],
            ["Aravalli Mining Limited", "Subsidiary", "India", "90%"],
            ["Aravalli Steel Europe GmbH", "Subsidiary", "Germany", "100%"],
            ["Aravalli Coke Private Limited", "Subsidiary", "India", "51%"],
            ["Aravalli Distribution B.V.", "Step-down subsidiary", "Netherlands", "100%"],
            ["Aravalli-Kobe Coatings Private Limited", "Joint venture", "India", "50%"],
            ["Mewar Slag Recycling Limited", "Associate", "India", "30%"],
        ],
        "truth": [
            ("Aravalli Wires Private Limited", "subsidiary", "India", 100),
            ("Aravalli Mining Limited", "subsidiary", "India", 90),
            ("Aravalli Steel Europe GmbH", "subsidiary", "Germany", 100),
            ("Aravalli Coke Private Limited", "subsidiary", "India", 51),
            ("Aravalli Distribution B.V.", "step_down_subsidiary", "Netherlands", 100),
            ("Aravalli-Kobe Coatings Private Limited", "joint_venture", "India", 50),
            ("Mewar Slag Recycling Limited", "associate", "India", 30),
        ],
    },
    {
        "file": "saffron_health_sciences_2025.pdf",
        "company": "Saffron Health Sciences Limited",
        "pages": [
            ("Managing Director's Review", FILLER * 4 + "Two new molecules entered Phase II trials."),
            ("Research and Development", FILLER * 3 +
             "Clinical trials were run with Veritas Clinical Research Private Limited, and the oncology portfolio "
             "is in-licensed from Helix Biologics Inc."),
            ("Board's Report: Group Companies",
             "Saffron Pharma Inc. (USA) and Saffron Life Sciences UK Ltd. (United Kingdom) are wholly owned "
             "subsidiaries of the Company. Saffron Pharma Inc. owns 100% of Saffron Generics LLC, a step-down "
             "subsidiary in the USA. In India, the Company holds 80% of Saffron Diagnostics Private Limited. "
             "The Company has a 40% stake in Sahyadri API Limited, an associate, and a 50:50 joint venture "
             "with Medinova Healthcare Limited named Saffron Medinova Biotech Private Limited. "
             "Lifeline Distributors Private Limited remained the Company's largest distribution partner."),
            ("Note 44: Interests in other entities", None),
        ],
        "aoc1": [
            ["Entity", "Relationship", "Country", "Ownership"],
            ["Saffron Pharma Inc.", "Subsidiary", "USA", "100%"],
            ["Saffron Life Sciences UK Ltd.", "Subsidiary", "United Kingdom", "100%"],
            ["Saffron Diagnostics Private Limited", "Subsidiary", "India", "80%"],
            ["Saffron Generics LLC", "Step-down subsidiary", "USA", "100%"],
            ["Sahyadri API Limited", "Associate", "India", "40%"],
            ["Saffron Medinova Biotech Private Limited", "Joint venture", "India", "50%"],
        ],
        "truth": [
            ("Saffron Pharma Inc.", "subsidiary", "USA", 100),
            ("Saffron Life Sciences UK Ltd.", "subsidiary", "United Kingdom", 100),
            ("Saffron Diagnostics Private Limited", "subsidiary", "India", 80),
            ("Saffron Generics LLC", "step_down_subsidiary", "USA", 100),
            ("Sahyadri API Limited", "associate", "India", 40),
            ("Saffron Medinova Biotech Private Limited", "joint_venture", "India", 50),
        ],
    },
    {
        "file": "coralbay_digital_2025.pdf",
        "company": "Coralbay Digital Solutions Limited",
        "pages": [
            ("CEO's Letter", FILLER * 3 + "Our cloud and data practice grew fastest this year."),
            ("Clients and Partnerships",
             "Large deals this year included programmes for Northwind Insurance Inc. and Altamira Bank PLC. "
             "We are a strategic partner of Stratus Cloud Corporation."),
            ("Board's Report: Subsidiaries",
             "Coralbay Digital Inc. (USA), Coralbay Technologies Pte. Ltd. (Singapore) and Coralbay Polska "
             "Sp. z o.o. (Poland) are wholly owned subsidiaries. Coralbay Digital Inc. acquired 100% of "
             "Brightlane Analytics LLC on 15 July 2024, which became a step-down subsidiary. The Company also "
             "holds 49% in Konkan Data Centres Limited, an associate. During the year Coralbay BPO Services "
             "Private Limited was struck off and ceased to be a subsidiary."),
            ("Form AOC-1", None),
        ],
        "aoc1": [
            ["Name of the entity", "Country", "% of shares held"],
            ["Coralbay Digital Inc.", "USA", "100%"],
            ["Coralbay Technologies Pte. Ltd.", "Singapore", "100%"],
            ["Coralbay Polska Sp. z o.o.", "Poland", "100%"],
            ["Brightlane Analytics LLC", "USA", "100%"],
        ],
        "truth": [
            ("Coralbay Digital Inc.", "subsidiary", "USA", 100),
            ("Coralbay Technologies Pte. Ltd.", "subsidiary", "Singapore", 100),
            ("Coralbay Polska Sp. z o.o.", "subsidiary", "Poland", 100),
            ("Brightlane Analytics LLC", "step_down_subsidiary", "USA", 100),
            ("Konkan Data Centres Limited", "associate", "India", 49),
        ],
    },
    {
        "file": "monsoon_power_infra_2025.pdf",
        "company": "Monsoon Power & Infra Limited",
        "pages": [
            ("Chairman's Message", FILLER * 4 + "We commissioned 450 MW of new solar capacity."),
            ("Projects Review", FILLER * 2 +
             "The EPC contract for the Bikaner solar park was awarded to Suryatej Engineering Limited. "
             "Turbines for the wind portfolio were supplied by Vayu Turbines Private Limited."),
            ("Board's Report: Subsidiaries, Associates and Joint Ventures",
             "The Company develops projects through special purpose vehicles. As on 31 March 2025 its "
             "subsidiaries were Monsoon Solar One Private Limited (100%), Monsoon Wind Energy Private Limited "
             "(100%) and Monsoon Transmission Limited (74%). Monsoon Transmission Limited holds 100% of "
             "Monsoon Green Grid Private Limited, a step-down subsidiary. The Company holds 26% in Bhoomi Hydro "
             "Power Limited, an associate, and 50% in Monsoon-Tidal Ports Private Limited, a joint venture with "
             "Tidal Marine Holdings PLC. Project finance was provided by Infrastructure Lending Corporation "
             "Limited."),
            ("Statement under Section 129(3): Form AOC-1", None),
        ],
        "aoc1": [
            ["Name", "Relationship", "Country", "Holding"],
            ["Monsoon Solar One Private Limited", "Subsidiary", "India", "100%"],
            ["Monsoon Wind Energy Private Limited", "Subsidiary", "India", "100%"],
            ["Monsoon Transmission Limited", "Subsidiary", "India", "74%"],
            ["Monsoon Green Grid Private Limited", "Step-down subsidiary", "India", "100%"],
            ["Bhoomi Hydro Power Limited", "Associate", "India", "26%"],
            ["Monsoon-Tidal Ports Private Limited", "Joint venture", "India", "50%"],
        ],
        "truth": [
            ("Monsoon Solar One Private Limited", "subsidiary", "India", 100),
            ("Monsoon Wind Energy Private Limited", "subsidiary", "India", 100),
            ("Monsoon Transmission Limited", "subsidiary", "India", 74),
            ("Monsoon Green Grid Private Limited", "step_down_subsidiary", "India", 100),
            ("Bhoomi Hydro Power Limited", "associate", "India", 26),
            ("Monsoon-Tidal Ports Private Limited", "joint_venture", "India", 50),
        ],
    },
]


def build(out_dir: Path, truth_path: Path, companies_path: Path) -> None:
    styles = getSampleStyleSheet()
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in REPORTS:
        story = [Paragraph(f"{escape(r['company'])}: Annual Report 2024-25 (FICTIONAL SAMPLE)", styles["Title"])]
        for i, (heading, body) in enumerate(r["pages"]):
            if i:
                story.append(PageBreak())
            story.append(Paragraph(escape(heading), styles["Heading2"]))
            story.append(Spacer(1, 8))
            if body is None:
                story.append(Table(r["aoc1"]))
            else:
                story.append(Paragraph(escape(body), styles["BodyText"]))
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
