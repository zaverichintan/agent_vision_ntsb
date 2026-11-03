"""Look up what the agent did, for the technical person (not the user).

    python scripts/trace.py list [--limit 20]
    python scripts/trace.py show <trace_id or prefix>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docagent.tracing import Tracer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="traces/traces.db")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").add_argument("--limit", type=int, default=20)
    sub.add_parser("show").add_argument("trace_id")
    args = ap.parse_args()
    tracer = Tracer(args.db)

    if args.cmd == "list":
        for r in tracer.list_requests(args.limit):
            text = (r["user_text"] or "")[:40]
            print(f"{r['trace_id']}  {r['started_at']}  {r['status']:7} {str(r['round(latency_ms)']):>7}ms  "
                  f"{r['routes']}  {text!r}")
    else:
        t = tracer.get(args.trace_id)
        if t is None:
            sys.exit(f"no trace {args.trace_id}")
        for k in ("inputs", "outputs"):
            for s in t["steps"]:
                s[k] = json.loads(s[k]) if s[k] else None
        for k in ("files", "routes", "output"):
            t[k] = json.loads(t[k]) if t[k] else None
        print(json.dumps(t, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
