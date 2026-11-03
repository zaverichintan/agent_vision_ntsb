"""Evaluation of answers from the reports: damage photos and text questions.

Damage photos (eval/datasets/damage.jsonl):
- failure-mode accuracy, recall per mode (the main number: is the diagnosis right?)
- report hit: is the expected report among the cited sources?
- "none" cases: the agent must not invent a failure (mode none/unknown or not covered)
- citation validity: share of cited ids that were really retrieved (invalid ones are removed
  before the user sees them, but counted here)
- grounded actions: share of "what to do" actions backed by a cited passage, not "general"
Text questions (eval/datasets/report_qa.jsonl): cited-page hit and citation validity.
Free-text quality (is the explanation right?) is not scored automatically yet.
"""
from __future__ import annotations

from pathlib import Path

from ..registry import DIAGNOSERS

ANSWER_FIELDS = ("what_is_wrong", "what_to_do", "citations", "covered_by_reports")


def _cit(rows: list[dict]) -> float | None:
    total = sum(r.get("n_citations", 0) for r in rows)
    bad = sum(r.get("n_invalid", 0) for r in rows)
    return round(1 - bad / total, 3) if total else None


class DiagnosisEval:
    component = "diagnosis"
    dataset = Path("eval/datasets/damage.jsonl")

    def make(self, version: str):
        return DIAGNOSERS[version]()

    def run_case(self, impl, case: dict) -> dict:
        out, calls = impl.diagnose(Path(case["file"]))
        mode, exp = out["failure_mode"], case["expected_mode"]
        if exp == "none":
            correct = mode in ("none", "unknown") or not out["covered_by_reports"]
        else:
            correct = mode == exp
        actions = out.get("what_to_do", [])
        cited_reports = {c["report"] for c in out["citations"]}
        report_hit = None if case["report"] is None else case["report"] in cited_reports
        return {"correct": correct, "expected": exp, "predicted": mode,
                "look_mode": out["look"]["failure_mode"], "report_hit": report_hit,
                "n_citations": out["n_citations"], "n_invalid": len(out["invalid_citations"]),
                "grounded_actions": sum(not a["general"] for a in actions), "n_actions": len(actions),
                "model_seconds": round(sum(c["latency_s"] for c in calls if not c["cache_hit"]), 1),
                "answer": {k: out[k] for k in ANSWER_FIELDS}}

    def summarize(self, rows: list[dict]) -> dict:
        ok = [r for r in rows if "predicted" in r]
        modes = sorted({r["expected"] for r in ok})
        hits = [r["report_hit"] for r in ok if r["report_hit"] is not None]
        n_act = sum(r["n_actions"] for r in ok)
        recall = {m: round(sum(r["correct"] for r in ok if r["expected"] == m)
                           / sum(1 for r in ok if r["expected"] == m), 3) for m in modes}
        return {
            "macro_recall": round(sum(recall.values()) / len(recall), 3) if recall else 0.0,
            "accuracy": round(sum(r["correct"] for r in ok) / len(rows), 3) if rows else 0.0,
            "recall_by_mode": recall,
            "look_only_accuracy": round(
                sum(r["look_mode"] == r["expected"] for r in ok if r["expected"] != "none")
                / max(1, sum(r["expected"] != "none" for r in ok)), 3),
            "report_hit": round(sum(hits) / len(hits), 3) if hits else None,
            "citation_validity": _cit(ok),
            "grounded_action_share": (round(sum(r["grounded_actions"] for r in ok) / n_act, 3)
                                      if n_act else None),
            "errors": len(rows) - len(ok),
            "model_seconds": round(sum(r.get("model_seconds", 0) for r in ok), 1),
        }


class ReportQAEval:
    component = "report_qa"
    dataset = Path("eval/datasets/report_qa.jsonl")

    def make(self, version: str):
        return DIAGNOSERS[version]()

    def run_case(self, impl, case: dict) -> dict:
        out, calls = impl.answer_question(case["question"])
        hit = any(c["report"] == case["report"] and c["page"] in case["pages"]
                  for c in out["citations"])
        return {"correct": hit, "covered": out["covered_by_reports"], "answer": out["what_is_wrong"],
                "n_citations": out["n_citations"], "n_invalid": len(out["invalid_citations"]),
                "model_seconds": round(sum(c["latency_s"] for c in calls if not c["cache_hit"]), 1)}

    def summarize(self, rows: list[dict]) -> dict:
        ok = [r for r in rows if "covered" in r]
        return {"cited_page_hit": round(sum(r["correct"] for r in ok) / len(rows), 3) if rows else 0.0,
                "says_covered": round(sum(r["covered"] for r in ok) / len(ok), 3) if ok else None,
                "citation_validity": _cit(ok), "errors": len(rows) - len(ok),
                "model_seconds": round(sum(r.get("model_seconds", 0) for r in ok), 1)}
