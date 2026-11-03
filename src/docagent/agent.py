"""The agent: route each attachment, run the matching pipeline, trace every step.

Drawing extraction is real; question answering and damage diagnosis are still stubs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from .registry import DEFAULT_DRAWING_EXTRACTOR, DEFAULT_ROUTER, DRAWING_EXTRACTORS, ROUTERS
from .router import Route
from .tracing import Tracer

Pipeline = Callable[[str | None, Path | None], dict]


def _not_built(name: str) -> Pipeline:
    return lambda text, file: {"status": "not_built", "pipeline": name}


def _out_of_scope(text: str | None, file: Path | None) -> dict:
    return {"status": "out_of_scope",
            "message": "I can read technical drawings and diagnose damage photos using the NTSB reports. "
                       "This input is neither."}


class Agent:
    version = "agent-v0"

    def __init__(self, tracer: Tracer, router_version: str = DEFAULT_ROUTER,
                 drawing_version: str = DEFAULT_DRAWING_EXTRACTOR,
                 pipelines: dict[Route, Pipeline] | None = None):
        self.tracer = tracer
        self.router = ROUTERS[router_version]()
        self.drawing_version = drawing_version
        self._extractor = None  # built on first use, so routing works without a model server
        self.pipelines = {
            Route.QUESTION: _not_built("report_qa"),
            Route.DAMAGE_PHOTO: _not_built("damage_diagnosis"),
            Route.DRAWING: self._extract_drawing,
            Route.OUT_OF_SCOPE: _out_of_scope,
        } | (pipelines or {})

    def _extract_drawing(self, text: str | None, file: Path | None) -> dict:
        if file is None or file.suffix.lower() != ".pdf":
            return {"status": "not_supported", "message": "drawing extraction reads PDF drawings for now"}
        if self._extractor is None:
            self._extractor = DRAWING_EXTRACTORS[self.drawing_version]()
        extraction, calls = self._extractor.extract(file)
        return {"status": "ok", "extractor": self._extractor.describe(), "n_values": len(extraction.values),
                "drawing": extraction.model_dump(mode="json"), "model_calls": calls}

    def handle(self, text: str | None, files: list[Path] | None = None) -> dict:
        files = files or []
        with self.tracer.request(self.version, text, files) as req:
            results = []
            for file in files or [None]:  # each attachment is routed on its own
                with req.step("route", "router", self.router.version,
                              {"text": text, "file": file.name if file else None}) as s:
                    decision = self.router.route(text, file)
                    s.outputs = decision.model_dump(mode="json")
                req.routes.append(decision.route.value)
                with req.step(decision.route.value, "pipeline", self.version,
                              {"file": file.name if file else None}) as s:
                    out = self.pipelines[decision.route](text, file)
                    s.outputs = out
                results.append({"file": file.name if file else None, "route": decision.route.value, **out})
            req.output = results
            return {"trace_id": req.trace_id, "results": results}
