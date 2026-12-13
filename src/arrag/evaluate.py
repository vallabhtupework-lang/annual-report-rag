"""Score extracted entities against a hand-checked ground truth list.

A prediction matches a truth row when the normalized names are fuzzy-equal (token_sort_ratio >= threshold).
Each truth row can be matched once, so duplicates count as false positives.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz

from .normalize import normalize_name


@dataclass
class Score:
    company: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    relation_correct: int = 0
    false_positives: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def relation_accuracy(self) -> float:
        return self.relation_correct / self.tp if self.tp else 0.0

    def as_row(self) -> dict:
        return {
            "company": self.company, "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "precision": round(self.precision, 3), "recall": round(self.recall, 3), "f1": round(self.f1, 3),
            "relation_accuracy": round(self.relation_accuracy, 3),
        }


def load_ground_truth(path: str | Path) -> dict[str, list[dict]]:
    """CSV columns: company, entity_name, relation[, country, ownership_pct]."""
    truth: dict[str, list[dict]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            truth.setdefault(row["company"].strip(), []).append(row)
    return truth


def score_company(company: str, predicted: list[dict], truth: list[dict], threshold: int = 90) -> Score:
    s = Score(company=company)
    unmatched = list(range(len(truth)))
    truth_norm = [normalize_name(t["entity_name"]) for t in truth]
    for p in predicted:
        pn = normalize_name(p["name"])
        best, best_score = None, 0.0
        for i in unmatched:
            sc = fuzz.token_sort_ratio(pn, truth_norm[i])
            if sc > best_score:
                best, best_score = i, sc
        if best is not None and best_score >= threshold:
            s.tp += 1
            unmatched.remove(best)
            if p.get("relation") == truth[best].get("relation"):
                s.relation_correct += 1
        else:
            s.fp += 1
            s.false_positives.append(p["name"])
    s.fn = len(unmatched)
    s.missed = [truth[i]["entity_name"] for i in unmatched]
    return s


def overall(scores: list[Score]) -> Score:
    total = Score(company="ALL")
    for s in scores:
        total.tp += s.tp
        total.fp += s.fp
        total.fn += s.fn
        total.relation_correct += s.relation_correct
    return total
