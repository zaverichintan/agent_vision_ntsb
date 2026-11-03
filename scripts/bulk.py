"""Bulk upload: send many files to the agent at once.

    python scripts/bulk.py data/drawings/ [more files or folders] [--workers 2] [--out outputs]

Each file is its own traced request; the agent decides per file what to do. Drawing JSON goes
to <out>/<drawing>.json, other answers to <out>/<file>.answer.json. A manifest
(<out>/manifest.json) maps each file's sha256 to its result, so re-running skips files that
were already processed, even under another name: the same idempotency a million-file
ingestion needs. Workers run in parallel threads; throughput is bound by the model server,
so set --workers to what it can serve at once (Ollama: OLLAMA_NUM_PARALLEL).
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docagent import netguard  # noqa: E402
from docagent.agent import Agent  # noqa: E402
from docagent.parsing import sha256_of  # noqa: E402
from docagent.router import IMAGE_EXTENSIONS  # noqa: E402
from docagent.tracing import Tracer  # noqa: E402

SUPPORTED = IMAGE_EXTENSIONS | {".pdf"}


def collect(paths: list[Path]) -> list[Path]:
    files = []
    for p in paths:
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED) if p.is_dir() else [p]
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    netguard.install()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    todo = []
    for f in collect(args.paths):
        h = sha256_of(f)
        if h in manifest and manifest[h]["status"] != "error":  # done (any answer); retry errors only
            print(f"skip (already done) {f}")
        else:
            todo.append((f, h))
    agent = Agent(Tracer())

    def work(f: Path) -> dict:
        res = agent.handle(None, [f])
        r = res["results"][0]
        if r["route"] == "drawing" and r.get("status") == "ok":
            out = args.out / f"{r['drawing']['drawing_id']}.json"
            out.write_text(json.dumps(r["drawing"], indent=1, ensure_ascii=False))
        else:
            out = args.out / f"{f.name}.answer.json"
            out.write_text(json.dumps(r, indent=1, ensure_ascii=False, default=str))
        return {"file": str(f), "route": r["route"], "status": r.get("status"), "output": str(out),
                "trace_id": res["trace_id"], "n_values": r.get("n_values")}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, f): (f, h) for f, h in todo}
        for fut in as_completed(futures):
            f, h = futures[fut]
            try:
                rec = fut.result()
            except Exception as e:  # one bad file must not stop the batch
                rec = {"file": str(f), "status": "error", "error": repr(e)}
            manifest[h] = rec
            manifest_path.write_text(json.dumps(manifest, indent=1))
            print(f"{rec['status']:6} {rec.get('route', '-'):13} {f}  {rec.get('n_values') or ''} "
                  f"(trace {rec.get('trace_id', '-')})")
    print(f"{len(todo)} files in {time.time() - t0:.0f}s, manifest: {manifest_path}")


if __name__ == "__main__":
    main()
