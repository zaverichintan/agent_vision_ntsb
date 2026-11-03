"""Export the AI-assistant session logs into ai_logs/, cleaned for sharing.

    python scripts/export_ai_logs.py [--src ~/.claude/projects/<this project>] [--out ai_logs]

For each session file (*.jsonl) it writes:
- ai_logs/<session>.jsonl  the conversation records (user, assistant, system) as logged, with
                           embedded images replaced by a placeholder and private details redacted
- ai_logs/<session>.md     a readable transcript: my messages and the assistant's replies and tool
                           calls (tool outputs shortened)
Left out: the assistant tool's internal records (raw API requests, file snapshots, queue state).
Redacted:
- every e-mail address except the ones in KEEP_EMAILS (the repo's author address and the no-reply address)
- private-network IP addresses (192.168.x.x, 10.x.x.x)
- the terms in .redact.local (not committed, so the terms themselves are not shared): one regular
  expression per line, optionally followed by " => <replacement>"; default replacement [redacted]
"""
import argparse
import json
import re
from pathlib import Path

KEEP = {"user", "assistant", "system"}
KEEP_EMAILS = {"zaverichintan5@gmail.com", "noreply@anthropic.com"}
EMAIL = re.compile(r"[\w.+-]+@(?:[\w-]+\.)+[A-Za-z]{2,}\b")
PRIVATE_IP = re.compile(r"\b(?:192\.168|10\.\d{1,3})\.\d{1,3}\.\d{1,3}\b")
LOCAL_TERMS = Path(__file__).resolve().parents[1] / ".redact.local"


def _local_terms() -> list[tuple[re.Pattern, str]]:
    if not LOCAL_TERMS.exists():
        return []
    out = []
    for line in LOCAL_TERMS.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            pat, _, repl = line.partition(" => ")
            out.append((re.compile(pat.strip(), re.I), repl.strip() or "[redacted]"))
    return out


TERMS = _local_terms()
# blocks the tool injects into user turns (instructions, reminders): not something I typed
INJECTED = re.compile(r"<(browser_instruction|system-reminder)>.*?</\1>", re.S)
DEFAULT_SRC = Path.home() / ".claude/projects" / (
    "-" + str(Path(__file__).resolve().parents[1]).strip("/").replace("/", "-").replace("_", "-"))


def redact(s: str) -> str:
    s = EMAIL.sub(lambda m: m.group(0) if m.group(0).lower() in KEEP_EMAILS else "[email]", s)
    for pat, repl in TERMS:
        s = pat.sub(repl, s)
    return PRIVATE_IP.sub("[internal-ip]", s)


def redact_all(obj):
    """Redact every string in a decoded record (not the JSON text, which would break escapes)."""
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {redact(k): redact_all(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_all(v) for v in obj]
    return obj


def strip_images(obj):
    """Replace base64 image/document data with a short placeholder, recursively."""
    if isinstance(obj, dict):
        src = obj.get("source")
        if obj.get("type") in ("image", "document") and isinstance(src, dict) and "data" in src:
            kb = len(src["data"]) * 3 // 4 // 1024
            return {"type": "text", "text": f"[{obj['type']} removed: {src.get('media_type', '?')}, {kb} KB]"}
        return {k: strip_images(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [strip_images(v) for v in obj]
    return obj


def _content(msg) -> list:
    c = (msg or {}).get("content", [])
    return [{"type": "text", "text": c}] if isinstance(c, str) else c


def _short(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n] + f" … [{len(s) - n} more characters]"


def to_markdown(records: list[dict], name: str) -> str:
    out = [f"# AI session log: {name}\n",
           "My messages, the assistant's replies, and its tool calls. Tool outputs are shortened; "
           "the full records are in the .jsonl file next to this one.\n"]
    for r in records:
        when = (r.get("timestamp") or "")[:19].replace("T", " ")
        if r["type"] == "user":
            parts = _content(r.get("message"))
            texts = [t for t in (INJECTED.sub("", p["text"]).strip() for p in parts
                                 if p.get("type") == "text") if t]
            results = [p for p in parts if p.get("type") == "tool_result"]
            if texts and not results and not r.get("isMeta"):
                out.append(f"\n---\n\n## User · {when}\n\n" + "\n\n".join(texts) + "\n")
            for p in results:
                c = p.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                c = INJECTED.sub("", str(c))
                out.append("\n<details><summary>tool output</summary>\n\n```\n"
                           + _short(c, 1500).replace("```", "'''") + "\n```\n</details>\n")
        elif r["type"] == "assistant":
            for p in _content(r.get("message")):
                if p.get("type") == "text" and p["text"].strip():
                    out.append(f"\n**Assistant · {when}**\n\n{p['text']}\n")
                elif p.get("type") == "tool_use":
                    inp = json.dumps(p.get("input", {}), ensure_ascii=False, indent=1)
                    out.append(f"\n`{p.get('name')}`\n\n```json\n" + _short(inp, 2500).replace("```", "'''")
                               + "\n```\n")
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=Path("ai_logs"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    print(f"redacting e-mails, private IPs and {len(TERMS)} local terms ({LOCAL_TERMS.name})")
    for f in sorted(args.src.glob("*.jsonl")):
        records = []
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("type") in KEEP:
                records.append(redact_all(strip_images(r)))
        (args.out / f.name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
        md = args.out / (f.stem + ".md")
        md.write_text(to_markdown(records, f.stem))
        print(f"{f.name}: {len(records)} records -> {args.out / f.name} "
              f"({(args.out / f.name).stat().st_size / 1e6:.1f} MB), {md} ({md.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
