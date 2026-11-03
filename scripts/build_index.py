"""Build the report search index from parsed reports: artifacts/index/ (run scripts/parse_data.py first).

    python scripts/build_index.py      # embeddings from OLLAMA_EMBED_URL (default: this machine)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docagent.reports import ReportIndex  # noqa: E402

if __name__ == "__main__":
    idx = ReportIndex.build()
    idx.save()
    print(f"{len(idx.chunks)} chunks -> artifacts/index/")
