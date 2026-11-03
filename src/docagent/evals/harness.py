"""Incremental evaluation: run one version of one component on N test cases, save, compare.

    run("router", "v0_rules", n=50, seed=0)  -> eval/results/router/v0_rules/<timestamp>.json
    compare("router", "v0_rules_coarse", "v0_rules")

The same n and seed always pick the same cases, so two versions are compared on identical
inputs. Each result file stores every case's prediction, so a comparison can list exactly
which cases a new version fixed and which it broke, not only the change in the averages.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

RESULTS_DIR = Path("eval/results")


class ComponentEval(Protocol):
    component: str
    dataset: Path

    def make(self, version: str): ...
    def run_case(self, impl, case: dict) -> dict: ...  # must include "correct": bool
    def summarize(self, rows: list[dict]) -> dict: ...


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select_cases(cases: list[dict], n: int | None, seed: int) -> list[dict]:
    if n is None or n >= len(cases):
        return cases
    return sorted(random.Random(seed).sample(cases, n), key=lambda c: c["id"])


def _evaluators() -> dict[str, ComponentEval]:
    from .router_eval import RouterEval  # each component's evaluator registers here
    return {e.component: e for e in (RouterEval(),)}


def run(component: str, version: str, n: int | None = None, seed: int = 0,
        results_dir: Path = RESULTS_DIR) -> tuple[Path, dict]:
    ev = _evaluators()[component]
    cases = select_cases(load_cases(ev.dataset), n, seed)
    impl = ev.make(version)
    rows = []
    for case in cases:
        t0 = time.perf_counter()
        try:
            out = ev.run_case(impl, case)
        except Exception as e:  # a crash is a wrong answer, not a reason to stop the run
            out = {"correct": False, "error": repr(e)}
        rows.append({"id": case["id"], "tags": case.get("tags", []),
                     "latency_ms": round((time.perf_counter() - t0) * 1000, 1), **out})

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result = {
        "component": component, "version": version, "created_at": stamp,
        "dataset": str(ev.dataset),
        "dataset_sha256": hashlib.sha256(ev.dataset.read_bytes()).hexdigest()[:16],
        "n": len(rows), "seed": seed, "metrics": ev.summarize(rows), "cases": rows,
    }
    path = results_dir / component / version / f"{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return path, result


def latest(component: str, version: str, results_dir: Path = RESULTS_DIR,
           like: dict | None = None) -> dict:
    """Newest result of a version; with `like`, the newest one run on the same dataset, n and seed."""
    results = [json.loads(f.read_text()) for f in sorted((results_dir / component / version).glob("*.json"))]
    if not results:
        raise FileNotFoundError(f"no results for {component}/{version}: run it first")
    if like:
        key = (like["dataset_sha256"], like["n"], like["seed"])
        same = [r for r in results if (r["dataset_sha256"], r["n"], r["seed"]) == key]
        if same:
            return same[-1]
    return results[-1]


def _flat(d: dict, prefix: str = "") -> dict[str, float]:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _flat(v, f"{prefix}{k}.")
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[prefix + k] = v
    return out


def compare(component: str, version_a: str, version_b: str, results_dir: Path = RESULTS_DIR) -> dict:
    b = latest(component, version_b, results_dir)
    a = latest(component, version_a, results_dir, like=b)  # pair with a run on the same cases
    warnings = []
    if a["dataset_sha256"] != b["dataset_sha256"]:
        warnings.append("datasets differ: rerun both versions on the same dataset")
    ca, cb = {c["id"]: c for c in a["cases"]}, {c["id"]: c for c in b["cases"]}
    shared = sorted(ca.keys() & cb.keys())
    if len(shared) < max(len(ca), len(cb)):
        warnings.append(f"only {len(shared)} cases in common: use the same n and seed")
    fa, fb = _flat(a["metrics"]), _flat(b["metrics"])
    deltas = {k: {"a": fa[k], "b": fb[k], "delta": round(fb[k] - fa[k], 4)} for k in fa if k in fb}
    return {
        "a": f"{version_a} ({a['created_at']})", "b": f"{version_b} ({b['created_at']})",
        "warnings": warnings, "metrics": deltas,
        "fixed": [i for i in shared if not ca[i]["correct"] and cb[i]["correct"]],
        "broken": [i for i in shared if ca[i]["correct"] and not cb[i]["correct"]],
    }
