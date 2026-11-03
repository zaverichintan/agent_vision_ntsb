"""Local web UI: chat with the agent, and an admin view of evaluations and request traces.

    python scripts/app.py            # http://127.0.0.1:7860
    OLLAMA_URL=http://<gpu-host>:11434 python scripts/app.py

Tabs:
- Chat:        text and/or files (several at once); the agent decides what to do
- Evaluation:  latest results of every component version, compare two versions, per-case details
- Traces:      every request, its steps as a timeline, and each step's inputs/outputs

Runs on this machine only (127.0.0.1, no share link). Gradio analytics are switched off and
the network guard blocks every connection except to the model server(s).
"""
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # before gradio is imported

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docagent import netguard  # noqa: E402
from docagent.agent import Agent  # noqa: E402
from docagent.evals import harness  # noqa: E402
from docagent.tracing import Tracer  # noqa: E402

OUT = Path("outputs")
RESULTS = Path("eval/results")
tracer = Tracer()
agent = Agent(tracer)


# ------------------------------------------------------------------ chat
def _cites(ans: dict) -> str:
    lines = [f"- {c['report']} page {c['page']}" + (f", figure {c['figure']}" if c.get("figure") else "")
             for c in ans.get("citations", [])]
    note = "" if ans.get("covered_by_reports", True) else "\n\n_The reports do not cover this case._"
    return (("\n\n**Sources**\n" + "\n".join(lines)) if lines else "\n\n_No report source._") + note


def _format(r: dict) -> tuple[str, str | None]:
    route, name = r["route"], r.get("file") or "your message"
    if r.get("status") != "ok":
        return f"**{name}** → `{route}`: {r.get('message') or r.get('status')}", None
    if route == "drawing":
        d = r["drawing"]
        OUT.mkdir(exist_ok=True)
        path = OUT / f"{d['drawing_id']}.json"
        path.write_text(json.dumps(d, indent=1, ensure_ascii=False))
        kinds = pd.Series([v["kind"] for v in d["values"]]).value_counts().to_dict()
        return (f"**{name}** → technical drawing: **{r['n_values']} values** read "
                f"({', '.join(f'{n} {k}' for k, n in kinds.items())}). JSON: `{path}`"), str(path)
    if route == "damage_photo":
        dg = r["diagnosis"]
        general = " _(general practice, not from the reports)_"
        todo = "\n".join(f"- {a['action']}" + (general if a["general"] else "") for a in dg["what_to_do"])
        return (f"**{name}** → damage photo. Likely failure: **{dg['failure_mode'].replace('_', ' ')}**\n\n"
                f"**What is wrong.** {dg['what_is_wrong']}\n\n**What to do**\n{todo}" + _cites(dg)), None
    a = r["answer"]
    return a["what_is_wrong"] + _cites(a), None


def chat(message: dict, history: list):
    text = (message.get("text") or "").strip() or None
    files = [Path(f) for f in message.get("files", [])]
    shown = (text or "") + "".join(f"\n📎 {f.name}" for f in files)
    history = history + [{"role": "user", "content": shown.strip() or "(empty)"}]
    try:
        out = agent.handle(text, files)
        parts, downloads = zip(*[_format(r) for r in out["results"]])
        reply = "\n\n---\n\n".join(parts) + f"\n\n<sub>trace `{out['trace_id']}`</sub>"
        files_out = [d for d in downloads if d]
    except Exception as e:
        reply, files_out = f"Error: `{e!r}` (see the Traces tab)", []
    history.append({"role": "assistant", "content": reply})
    return history, gr.MultimodalTextbox(value=None), files_out or None


# ------------------------------------------------------------------ evaluation
HEADLINE = {  # the numbers worth a column, per component
    "router": ["accuracy", "macro_f1"],
    "router_holdout": ["accuracy", "macro_f1"],
    "drawing_extractor": ["verified.annotations.f1", "verified.annotations.precision",
                          "verified.annotations.recall", "verified.misreads", "model_seconds"],
    "report_retriever": ["hit@1", "hit@3", "mrr"],
    "diagnosis": ["accuracy", "look_only_accuracy", "report_hit", "citation_validity",
                  "grounded_action_share"],
    "report_qa": ["cited_page_hit", "citation_validity"],
}


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _flat(v, f"{prefix}{k}.")
        else:
            out[prefix + k] = v
    return out


def eval_table() -> pd.DataFrame:
    rows = []
    for f in sorted(RESULTS.glob("*/*/*.json")):
        r = json.loads(f.read_text())
        m = _flat(r["metrics"])
        rows.append({"component": r["component"], "version": r["version"], "run": r["created_at"],
                     "n": r["n"],
                     **{k: m.get(k) for k in HEADLINE.get(r["component"], [])},
                     "model": (r.get("impl") or {}).get("model", ""), "file": str(f)})
    return pd.DataFrame(rows)


def versions(component: str):
    v = sorted({p.name for p in (RESULTS / component).glob("*") if p.is_dir()})
    first, last = (v[0], v[-1]) if v else (None, None)
    return gr.Dropdown(choices=v, value=first), gr.Dropdown(choices=v, value=last)


def compare(component: str, a: str, b: str) -> str:
    if not (component and a and b):
        return "Pick a component and two versions."
    try:
        c = harness.compare(component, a, b)
    except FileNotFoundError as e:
        return str(e)
    lines = [f"**A** = {c['a']}  \n**B** = {c['b']}", *[f"⚠️ {w}" for w in c["warnings"]],
             "", "| metric | A | B | change |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['a']} | {v['b']} | {v['delta']:+} |" for k, v in c["metrics"].items()
              if not k.startswith("confusion") and v["delta"] != 0]
    lines += ["", f"**Fixed by B ({len(c['fixed'])})**: " + (", ".join(c["fixed"][:40]) or "none"),
              f"**Broken by B ({len(c['broken'])})**: " + (", ".join(c["broken"][:40]) or "none")]
    return "\n".join(lines)


def cases(evt: gr.SelectData, table: pd.DataFrame):
    f = Path(table.iloc[evt.index[0]]["file"])
    r = json.loads(f.read_text())
    rows = []
    for c in r["cases"]:
        row = {"id": c["id"], "correct": c.get("correct"),
               **{k: c.get(k) for k in ("expected", "predicted", "rank", "reason", "error") if k in c}}
        if "scores" in c:  # drawing extractor
            row |= {"annotations_f1": c["scores"]["annotations"]["f1"], "misreads": c["scores"]["misreads"]}
        rows.append(row)
    return pd.DataFrame(rows), {"impl": r.get("impl"), "metrics": r["metrics"]}


# ------------------------------------------------------------------ traces
def trace_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.DataFrame(tracer.list_requests(500))
    if df.empty:
        return df, pd.DataFrame({"route": [], "requests": []})
    routes = df["routes"].dropna().map(json.loads).explode().value_counts().rename_axis("route")
    return df, routes.reset_index(name="requests")


def trace_detail(evt: gr.SelectData, table: pd.DataFrame):
    t = tracer.get(table.iloc[evt.index[0]]["trace_id"])
    steps = pd.DataFrame([{"step": f"{s['step_no']}. {s['name']}", "component": s["component"],
                           "version": s["version"], "ms": round(s["latency_ms"] or 0, 1),
                           "error": s["error"]} for s in t["steps"]])
    full = {**t, "steps": [{**s, "inputs": json.loads(s["inputs"] or "null"),
                            "outputs": json.loads(s["outputs"] or "null")} for s in t["steps"]],
            "files": json.loads(t["files"] or "[]"), "output": json.loads(t["output"] or "null")}
    return steps, steps, full


# ------------------------------------------------------------------ layout
with gr.Blocks(title="docagent", analytics_enabled=False) as app:
    gr.Markdown("## docagent: technical drawings and failure reports, run in-house")
    with gr.Tab("Chat"):
        chatbot = gr.Chatbot(type="messages", height=520)
        box = gr.MultimodalTextbox(file_count="multiple", file_types=[".pdf", "image"],
                                   placeholder="Ask, or attach drawings / photos ...")
        downloads = gr.File(label="Drawing JSON", file_count="multiple")
        box.submit(chat, [box, chatbot], [chatbot, box, downloads])
    with gr.Tab("Evaluation"):
        refresh_e = gr.Button("Refresh")
        etable = gr.Dataframe(eval_table, interactive=False, wrap=True)
        gr.Markdown("Click a row to see its cases.")
        with gr.Row():
            ecases = gr.Dataframe(interactive=False, wrap=True)
            emeta = gr.JSON(label="what ran, all metrics")
        gr.Markdown("### Compare two versions")
        with gr.Row():
            comp = gr.Dropdown(choices=list(HEADLINE), label="component")
            va, vb = gr.Dropdown(label="A (old)"), gr.Dropdown(label="B (new)")
            go = gr.Button("Compare")
        cmp_out = gr.Markdown()
        refresh_e.click(eval_table, None, etable)
        etable.select(cases, etable, [ecases, emeta])
        comp.change(versions, comp, [va, vb])
        go.click(compare, [comp, va, vb], cmp_out)
    with gr.Tab("Traces"):
        refresh_t = gr.Button("Refresh")
        with gr.Row():
            ttable = gr.Dataframe(interactive=False, wrap=True, scale=3)
            tchart = gr.BarPlot(x="route", y="requests", title="requests by route", scale=1)
        gr.Markdown("Click a request to see its steps.")
        with gr.Row():
            tsteps = gr.Dataframe(interactive=False, scale=2)
            ttimeline = gr.BarPlot(x="step", y="ms", title="time per step (ms)", scale=2)
        tjson = gr.JSON(label="full trace: inputs and outputs of every step")
        app.load(trace_table, None, [ttable, tchart])
        refresh_t.click(trace_table, None, [ttable, tchart])
        ttable.select(trace_detail, ttable, [tsteps, ttimeline, tjson])

if __name__ == "__main__":
    print("network guard allows:", sorted(netguard.install()))
    # DOCAGENT_HOST=0.0.0.0 only inside a container, whose port is published on the host's 127.0.0.1
    app.launch(server_name=os.environ.get("DOCAGENT_HOST", "127.0.0.1"), share=False, show_api=False,
               allowed_paths=[str(OUT.resolve())])
