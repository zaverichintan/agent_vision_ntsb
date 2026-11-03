"""Chat with the agent. Type a message; file paths in it are sent as attachments.

    python scripts/chat.py
    > why did the wing spar crack?
    > data/drawings/nist_ctc_01_asme1_rd.pdf
    > what happened here? artifacts/eval/damage/ntsb_24-013_fig04.jpg

The agent decides what to do. Drawing JSON is written to outputs/<drawing>.json.
Every reply shows its trace id: python scripts/trace.py show <id>.
Model server: OLLAMA_URL (default this machine). All other network access is blocked.
"""
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docagent import netguard  # noqa: E402
from docagent.agent import Agent  # noqa: E402
from docagent.tracing import Tracer  # noqa: E402

OUT = Path("outputs")


def split_message(line: str) -> tuple[str | None, list[Path]]:
    try:
        parts = shlex.split(line)
    except ValueError:
        parts = line.split()
    files = [Path(p) for p in parts if Path(p).is_file()]
    text = " ".join(p for p in parts if not Path(p).is_file()).strip()
    return text or None, files


def show(result: dict) -> None:
    r = result["route"]
    if r == "drawing" and result.get("status") == "ok":
        OUT.mkdir(exist_ok=True)
        d = result["drawing"]
        path = OUT / f"{d['drawing_id']}.json"
        path.write_text(json.dumps(d, indent=1, ensure_ascii=False))
        print(f"  [{r}] {result['file']}: {result['n_values']} values -> {path}")
    elif r == "damage_photo" and result.get("status") == "ok":
        dg = result["diagnosis"]
        print(f"  [{r}] {result['file']}: {dg['failure_mode']}")
        print(f"  What is wrong: {dg['what_is_wrong']}")
        for a in dg["what_to_do"]:
            print(f"   - {a['action']}  ({'general practice' if a['general'] else ', '.join(a['sources'])})")
        _sources(dg)
    elif r == "question" and result.get("status") == "ok":
        a = result["answer"]
        print(f"  {a['what_is_wrong']}")
        _sources(a)
    else:
        print(f"  [{r}] {result.get('message') or result.get('status')}")


def _sources(ans: dict) -> None:
    if not ans.get("covered_by_reports", True):
        print("  (the reports do not cover this case)")
    for c in ans.get("citations", []):
        fig = f", figure {c['figure']}" if c.get("figure") else ""
        print(f"   source: {c['report']} page {c['page']}{fig}")


def main() -> None:
    netguard.install()
    agent = Agent(Tracer())
    print("docagent chat. Paths in your message are attachments. Ctrl-D to quit.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            print()
            return
        if not line:
            continue
        text, files = split_message(line)
        try:
            out = agent.handle(text, files)
        except Exception as e:  # the trace has the details
            print(f"  error: {e!r}")
            continue
        for r in out["results"]:
            show(r)
        print(f"  (trace {out['trace_id']})")


if __name__ == "__main__":
    main()
