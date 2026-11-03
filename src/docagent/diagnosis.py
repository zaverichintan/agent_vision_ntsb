"""Answer from the reports: diagnose a damage photo, or answer a text question.

Damage photo, three steps:
1. look:    the vision model describes what it sees and names a failure mode
            (fatigue / overstress / heat_damage / corrosion / none / unknown) and a search query
2. search:  hybrid search over the reports with that description
3. answer:  the model writes what is wrong and what to do, using ONLY the retrieved passages.
            Every statement cites passage ids; an action the reports do not support must be
            marked "general" (the reports describe findings, not repairs). Citations that were
            not in the retrieved set are removed and counted, so a made-up source never reaches
            the user and the evaluation sees it.
Text question: steps 2 and 3 only.
"""
from __future__ import annotations

import json
from pathlib import Path

from .llm import OllamaClient
from .registry import REPORT_RETRIEVERS

MODES = ["fatigue", "overstress", "heat_damage", "corrosion", "none", "unknown"]
PROMPT_VERSION = "d1"  # d1: capped list/string lengths

LOOK_PROMPT = """You are a failure analyst. Look at this photo of an aircraft or machine part.
Describe only what is visible: the component, the material appearance, and any damage features
(e.g. beach marks, striations, ratchet marks, crack origins at holes, smooth vs rough fracture zones,
plastic deformation, bending, necking, discoloration, oxidation, melted or flowed metal, corrosion).
Then name the most likely failure mode: one of fatigue, overstress, heat_damage, corrosion,
none (no damage visible), unknown (cannot tell). Write a short search query of key terms."""

LOOK_SCHEMA = {"type": "object", "properties": {
    "component": {"type": "string", "maxLength": 200},
    "observations": {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 200}},
    "failure_mode": {"type": "string", "enum": MODES},
    "search_query": {"type": "string", "maxLength": 200}},
    "required": ["component", "observations", "failure_mode", "search_query"]}

ANSWER_PROMPT = """Answer using ONLY the report passages below. Each passage starts with its id in brackets.
{task}

Rules:
- what_is_wrong: 1-3 sentences, citing passage ids that support them.
- what_to_do: concrete actions. Cite the passage ids an action is based on. If the passages do not
  support an action, you may still give it only with source "general" (common engineering practice).
- If the passages do not cover this case, set covered_by_reports to false and say so.
- failure_mode: one of {modes}.

Passages:
{passages}"""

ANSWER_SCHEMA = {"type": "object", "properties": {
    "failure_mode": {"type": "string", "enum": MODES},
    "what_is_wrong": {"type": "string", "maxLength": 800},
    "what_is_wrong_sources": {"type": "array", "maxItems": 6, "items": {"type": "string", "maxLength": 40}},
    "what_to_do": {"type": "array", "maxItems": 6, "items": {"type": "object", "properties": {
        "action": {"type": "string", "maxLength": 300},
        "sources": {"type": "array", "maxItems": 6, "items": {"type": "string", "maxLength": 40}},
        "general": {"type": "boolean"}}, "required": ["action", "sources", "general"]}},
    "covered_by_reports": {"type": "boolean"}},
    "required": ["failure_mode", "what_is_wrong", "what_is_wrong_sources", "what_to_do",
                 "covered_by_reports"]}


class ReportAnswerer:
    component = "diagnosis"

    def __init__(self, version: str, model: str, retriever: str = "v0_hybrid", k: int = 6,
                 client: OllamaClient | None = None):
        self.version, self.model, self.k = version, model, k
        self.retriever = REPORT_RETRIEVERS[retriever]()
        self.client = client or OllamaClient()

    def describe(self) -> dict:
        return {"version": self.version, "prompt_version": PROMPT_VERSION, "k": self.k,
                "retriever": self.retriever.describe(), **self.client.describe(self.model)}

    def _answer(self, task: str, query: str, calls: list) -> dict:
        hits = self.retriever.search(query, k=self.k)
        ids = {c.id: c for c, _ in hits}
        passages = "\n\n".join(
            f"[{c.id}] ({c.report} page {c.page}{', figure ' + str(c.figure) if c.figure else ''}) {c.text}"
            for c, _ in hits)
        prompt = ANSWER_PROMPT.format(task=task, modes=", ".join(MODES), passages=passages)
        res = self.client.generate(self.model, prompt, schema=ANSWER_SCHEMA)
        calls.append({"step": "answer", "latency_s": res.latency_s, "cache_hit": res.cache_hit})
        ans = json.loads(res.text)
        cited, invalid = 0, []

        def keep(sources):  # drop citations that were not retrieved: they cannot be shown as sources
            nonlocal cited
            ok = [s for s in sources if s in ids]
            invalid.extend(s for s in sources if s not in ids)
            cited += len(sources)
            return ok

        ans["what_is_wrong_sources"] = keep(ans.get("what_is_wrong_sources", []))
        for a in ans.get("what_to_do", []):
            a["sources"] = keep(a.get("sources", []))
            a["general"] = a.get("general", False) or not a["sources"]
        ans["citations"] = [{"id": i, "report": ids[i].report, "page": ids[i].page, "figure": ids[i].figure}
                            for i in dict.fromkeys(ans["what_is_wrong_sources"] +
                                                   [s for a in ans["what_to_do"] for s in a["sources"]])]
        ans["retrieved"] = [{"id": c.id, "report": c.report, "page": c.page, "score": s} for c, s in hits]
        ans["invalid_citations"] = invalid
        ans["n_citations"] = cited
        return ans

    def diagnose(self, image: Path, text: str | None = None) -> tuple[dict, list[dict]]:
        calls: list[dict] = []
        res = self.client.generate(self.model, LOOK_PROMPT + (f"\nThe user says: {text}" if text else ""),
                                   images=[image.read_bytes()], schema=LOOK_SCHEMA)
        calls.append({"step": "look", "latency_s": res.latency_s, "cache_hit": res.cache_hit})
        look = json.loads(res.text)
        task = (f"A user sent a photo. The vision step saw: component = {look['component']}; "
                f"observations = {'; '.join(look['observations'])}; first guess = {look['failure_mode']}.\n"
                "Say what is wrong with the part and what to do.")
        ans = self._answer(task, f"{look['search_query']} {' '.join(look['observations'])}", calls)
        return {"look": look, **ans}, calls

    def answer_question(self, question: str) -> tuple[dict, list[dict]]:
        calls: list[dict] = []
        return self._answer(f"Question: {question}", question, calls), calls
