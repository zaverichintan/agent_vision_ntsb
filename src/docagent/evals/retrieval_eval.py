"""Report search evaluation: is a correct page among the top k results?

A hit = a returned chunk from the right report on one of the correct pages.
hit@1/3/5, report-level hit@1 (right report at least), and MRR (1 / rank of the first hit).
"""
from __future__ import annotations

from pathlib import Path

from ..registry import REPORT_RETRIEVERS

K = 5


class RetrievalEval:
    component = "report_retriever"
    dataset = Path("eval/datasets/report_qa.jsonl")

    def make(self, version: str):
        return REPORT_RETRIEVERS[version]()

    def run_case(self, impl, case: dict) -> dict:
        results = impl.search(case["question"], k=K)
        hits = [c.report == case["report"] and c.page in case["pages"] for c, _ in results]
        rank = hits.index(True) + 1 if any(hits) else None
        return {"correct": rank is not None, "rank": rank,
                "report_hit1": bool(results) and results[0][0].report == case["report"],
                "returned": [f"{c.report} p{c.page} {c.kind}" for c, _ in results]}

    def summarize(self, rows: list[dict]) -> dict:
        n = len(rows)
        ranks = [r.get("rank") for r in rows]

        def hit(k):
            return round(sum(1 for x in ranks if x and x <= k) / n, 3) if n else 0.0

        by_tag = {}
        for t in sorted({t for r in rows for t in r["tags"]}):
            rs = [r for r in rows if t in r["tags"]]
            by_tag[t] = round(sum(1 for r in rs if r.get("rank") and r["rank"] <= 3) / len(rs), 3)
        return {"hit@1": hit(1), "hit@3": hit(3), "hit@5": hit(5),
                "report_hit@1": round(sum(bool(r.get("report_hit1")) for r in rows) / n, 3) if n else 0.0,
                "mrr": round(sum(1 / x for x in ranks if x) / n, 3) if n else 0.0,
                "hit@3_by_tag": by_tag}
