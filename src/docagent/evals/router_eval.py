"""Router evaluation: accuracy, per-class precision/recall, confusion matrix, per-tag accuracy.

Per-tag accuracy shows where a version fails (e.g. radiographs, JPEG drawings), which a
single accuracy number hides.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from ..registry import ROUTERS
from ..router import Route

ROUTES = [r.value for r in Route]


class RouterEval:
    component = "router"
    dataset = Path("eval/datasets/router.jsonl")

    def make(self, version: str):
        return ROUTERS[version]()

    def run_case(self, impl, case: dict) -> dict:
        d = impl.route(case.get("text"), Path(case["file"]) if case.get("file") else None)
        return {"expected": case["expected"], "predicted": d.route.value,
                "correct": d.route.value == case["expected"], "confidence": d.confidence, "reason": d.reason}

    def summarize(self, rows: list[dict]) -> dict:
        n = len(rows)
        confusion = {e: {p: 0 for p in ROUTES + ["error"]} for e in ROUTES}
        for r in rows:
            confusion[r["expected"]][r.get("predicted", "error")] += 1
        per_class = {}
        for c in ROUTES:
            tp = confusion[c][c]
            pred = sum(confusion[e][c] for e in ROUTES)
            true = sum(confusion[c].values())
            p = tp / pred if pred else 0.0
            rec = tp / true if true else 0.0
            per_class[c] = {"precision": round(p, 3), "recall": round(rec, 3),
                            "f1": round(2 * p * rec / (p + rec), 3) if p + rec else 0.0, "support": true}
        present = [c for c in ROUTES if per_class[c]["support"]]
        by_tag: dict[str, list[bool]] = defaultdict(list)
        for r in rows:
            for t in r["tags"]:
                by_tag[t].append(r["correct"])
        lat = sorted(r["latency_ms"] for r in rows)
        return {
            "accuracy": round(sum(r["correct"] for r in rows) / n, 3) if n else 0.0,
            "macro_f1": round(sum(per_class[c]["f1"] for c in present) / len(present), 3) if present else 0.0,
            "per_class": per_class,
            "per_tag_accuracy": {t: round(sum(v) / len(v), 3) for t, v in sorted(by_tag.items())},
            "confusion": confusion,
            "errors": sum(1 for r in rows if "error" in r),
            "latency_ms": {"p50": lat[n // 2] if n else 0, "p95": lat[int(n * 0.95)] if n else 0},
            "expected_counts": dict(Counter(r["expected"] for r in rows)),
        }


class RouterHoldoutEval(RouterEval):
    """Same scoring on a set built after the v1 thresholds were chosen (scripts/build_router_holdout.py)."""
    component = "router_holdout"
    dataset = Path("eval/datasets/router_holdout.jsonl")
