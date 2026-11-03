"""The agent: route each attachment, run the matching pipeline, trace every step.

Pipelines are stubs until they are built; the routing and tracing around them are real.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from .registry import DEFAULT_ROUTER, ROUTERS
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
                 pipelines: dict[Route, Pipeline] | None = None):
        self.tracer = tracer
        self.router = ROUTERS[router_version]()
        self.pipelines = {
            Route.QUESTION: _not_built("report_qa"),
            Route.DAMAGE_PHOTO: _not_built("damage_diagnosis"),
            Route.DRAWING: _not_built("drawing_extraction"),
            Route.OUT_OF_SCOPE: _out_of_scope,
        } | (pipelines or {})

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
