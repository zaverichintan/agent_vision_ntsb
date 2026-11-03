"""Drawing extraction scoring: does the extractor find every value, and read it right?

A predicted value matches an answer-key value when, on the same page:
- they are the same group of thing (size / frame / label / ratio / text), and
- the numbers that matter agree: limits for a toleranced size (so ±, +/- and limit pairs compare
  equal), tolerance + datum letters for a frame, the letter for a label, >= 80 % text similarity
  for notes and title blocks, and
- their positions are within MAX_DIST_PT (answer-key approx_xy vs predicted box centre), so two
  identical values in different places are not confused.
Pairs are matched one-to-one, nearest first.

Reported: precision / recall / F1 (all values, and annotations only = without notes and title
blocks), recall per group, misreads (an annotation found at the right spot but read wrong:
worse than a miss, because it looks like an answer), and, on matched pairs, how often kind,
characteristic, modifiers and count are right. belongs_to and meaning are free text and are not
scored automatically.
"""
from __future__ import annotations

import json
import math
import re
from difflib import SequenceMatcher
from pathlib import Path

from ..registry import DRAWING_EXTRACTORS

MAX_DIST_PT = 120
MISREAD_DIST_PT = 60

GROUP = {"diameter": "size", "linear_dimension": "size", "radius": "size", "angle": "size",
         "feature_control_frame": "frame",
         "datum_feature": "label", "datum_target": "label", "between_points_label": "label",
         "slope": "ratio", "conical_taper": "ratio",
         "note": "text", "title_block": "text"}


def _num_eq(a, b) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b))


def norm_text(s: str) -> str:
    s = s.lower()
    for a, b in (("φ", "ø"), ("⌀", "ø"), ("−", "-"), ("–", "-"), ("|", " ")):
        s = s.replace(a, b)
    s = re.sub(r"(?<![\d.])0(\.\d)", r"\1", s)  # 0.25 and .25 are the same number
    return re.sub(r"\s+", "", s)


def _letters(datums: list[str] | None) -> str:
    return re.sub(r"[^A-Z0-9]", "", "".join(datums or []).upper())


def content_match(p: dict, g: dict) -> bool:
    group = GROUP[g["kind"]]
    if GROUP.get(p["kind"]) != group:
        return False
    if group == "size":
        if g.get("lower") is not None and g.get("upper") is not None:
            return _num_eq(p.get("lower"), g["lower"]) and _num_eq(p.get("upper"), g["upper"])
        return _num_eq(p.get("nominal"), g.get("nominal"))
    if group == "frame":
        same_datums = _letters(p.get("datums")) == _letters(g.get("datums"))
        return _num_eq(p.get("tolerance"), g.get("tolerance")) and same_datums
    if group == "label":
        return (p.get("label") or p["raw"]).strip().upper() == (g.get("label") or g["raw"]).strip().upper()
    return SequenceMatcher(None, norm_text(p["raw"]), norm_text(g["raw"])).ratio() >= 0.8


def _centre(v: dict) -> tuple[float, float] | None:
    if v.get("approx_xy"):
        return tuple(v["approx_xy"])
    if v.get("bbox"):
        b = v["bbox"]
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return None


def _dist(p: dict, g: dict) -> float | None:
    a, b = _centre(p), _centre(g)
    return math.dist(a, b) if a and b else None


def _mods(v: dict) -> set[str]:
    return {m.strip().lower() for m in v.get("modifiers") or []}


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = round(2 * p * r / (p + r), 3) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def score(pred: dict, key: dict) -> dict:
    preds, golds = pred["values"], key["values"]
    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(golds):
            if p["page"] != g["page"] or not content_match(p, g):
                continue
            d = _dist(p, g)
            if d is None or d <= MAX_DIST_PT:
                pairs.append((d if d is not None else MAX_DIST_PT, i, j))
    matched_p, matched_g, matches = set(), set(), []
    for d, i, j in sorted(pairs):
        if i not in matched_p and j not in matched_g:
            matched_p.add(i)
            matched_g.add(j)
            matches.append((i, j, d))

    misreads = []
    for j, g in enumerate(golds):  # an unmatched annotation with an unmatched prediction right on top of it
        if j in matched_g:
            continue
        near = [(d, i) for i, p in enumerate(preds) if i not in matched_p and p["page"] == g["page"]
                and GROUP.get(p["kind"]) == GROUP[g["kind"]] and (d := _dist(p, g)) is not None
                and d <= MISREAD_DIST_PT]
        if near:
            i = min(near)[1]
            misreads.append({"key_id": g["id"], "key_raw": g["raw"], "read_as": preds[i]["raw"]})

    def subset(keep) -> dict:
        tp = sum(1 for i, j, _ in matches if keep(golds[j]))
        fn = sum(1 for j, g in enumerate(golds) if j not in matched_g and keep(g))
        fp = sum(1 for i, p in enumerate(preds) if i not in matched_p and keep(p))
        return _prf(tp, fp, fn)

    def field_acc(test, applies=lambda g: True) -> float | None:
        rel = [(preds[i], golds[j]) for i, j, _ in matches if applies(golds[j])]
        return round(sum(test(p, g) for p, g in rel) / len(rel), 3) if rel else None

    groups = sorted(set(GROUP.values()))
    return {
        "all": subset(lambda v: True),
        "annotations": subset(lambda v: GROUP.get(v["kind"]) != "text"),
        "recall_by_group": {gr: subset(lambda v, gr=gr: GROUP.get(v["kind"]) == gr)["recall"] for gr in groups
                            if any(GROUP[g["kind"]] == gr for g in golds)},
        "misreads": len(misreads),
        "field_accuracy": {
            "kind": field_acc(lambda p, g: p["kind"] == g["kind"]),
            "characteristic": field_acc(lambda p, g: p.get("characteristic") == g.get("characteristic"),
                                        lambda g: g["kind"] == "feature_control_frame"),
            "modifiers": field_acc(lambda p, g: _mods(p) == _mods(g)),
            "count": field_acc(lambda p, g: (p.get("count") or 1) == (g.get("count") or 1)),
        },
        "items": [{"id": g["id"], "correct": j in matched_g} for j, g in enumerate(golds)],
        "details": {
            "misread": misreads,
            "missed": [{"key_id": g["id"], "raw": g["raw"]} for j, g in enumerate(golds)
                       if j not in matched_g and g["id"] not in {m["key_id"] for m in misreads}],
            "extra": [{"id": p["id"], "raw": p["raw"], "kind": p["kind"]} for i, p in enumerate(preds)
                      if i not in matched_p],
        },
    }


class DrawingEval:
    component = "drawing_extractor"
    dataset = Path("eval/datasets/drawings.jsonl")

    def make(self, version: str):
        return DRAWING_EXTRACTORS[version]()

    def run_case(self, impl, case: dict) -> dict:
        extraction, calls = impl.extract(Path(case["file"]))
        key = json.loads(Path(case["key"]).read_text())
        s = score(extraction.model_dump(mode="json"), key)
        model_seconds = round(sum(c["latency_s"] for c in calls if not c["cache_hit"]), 1)
        return {
            "key_status": "verified" if key["status"].startswith("verified") else "unverified",
            "correct": s["annotations"]["f1"] >= 0.9,  # coarse; compare uses the per-value items
            "items": s.pop("items"),
            "scores": {k: v for k, v in s.items() if k != "details"},
            "details": s["details"],
            "model_calls": {"n": len(calls), "cache_hits": sum(c["cache_hit"] for c in calls),
                            "model_seconds": model_seconds,
                            "errors": [c["error"] for c in calls if c["error"]],
                            "truncated_tiles": sum(c.get("truncated", False) for c in calls)},
            "prediction": extraction.model_dump(mode="json"),
        }

    def summarize(self, rows: list[dict]) -> dict:
        """Pooled over drawings (micro-average), separately for human-verified and unverified keys."""
        out = {}
        for status in ("verified", "unverified"):
            rs = [r for r in rows if r.get("key_status") == status and "scores" in r]
            if not rs:
                continue
            pooled = {}
            for part in ("all", "annotations"):
                tp, fp, fn = (sum(r["scores"][part][k] for r in rs) for k in ("tp", "fp", "fn"))
                pooled[part] = _prf(tp, fp, fn)
            pooled["misreads"] = sum(r["scores"]["misreads"] for r in rs)
            pooled["per_drawing_f1"] = {r["id"]: r["scores"]["annotations"]["f1"] for r in rs}
            out[status] = pooled
        out["model_seconds"] = round(sum(r.get("model_calls", {}).get("model_seconds", 0) for r in rows), 1)
        out["errors"] = sum(1 for r in rows if "error" in r)
        return out
