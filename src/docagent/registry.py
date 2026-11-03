"""Every version of every component, by name. Adding a version = one class + one line here.

The eval harness and the agent both build components from this registry, so a version that
was evaluated is exactly the version that runs.
"""
from .drawing_extractor import TileExtractor
from .reports import Retriever
from .router import RulesRouter

ROUTERS = {
    # 64 levels/channel, top-4 colours: drawings >= 0.91, figures <= 0.72 on our data (margin 0.19)
    "v0_rules": lambda: RulesRouter(version="v0_rules", levels=64, k=4, threshold=0.81),
    # first feature I tried, kept for comparison: 16 levels, top-8 (margin only 0.008)
    "v0_rules_coarse": lambda: RulesRouter(version="v0_rules_coarse", levels=16, k=8, threshold=0.965),
    # v1: + grey flatness for drawings saved as JPEG, + ink pieces per 100 px for images of text pages
    "v1_rules": lambda: RulesRouter(version="v1_rules", levels=64, k=4, threshold=0.81,
                                    grey_threshold=0.85, grey_min_share=0.5, text_pieces=10),
}

DEFAULT_ROUTER = "v1_rules"  # v1: 100% on the router set, 98.6% held out (v0: 86.8%, 71.9%)

# Ollama host from OLLAMA_URL (default localhost). 400 pt tiles at 1000 px, >= 150 pt overlap.
DRAWING_EXTRACTORS = {
    # 9.7B: most complete reading in the one-tile test, fits a 24 GB GPU
    "v0_qwen35": lambda: TileExtractor(version="v0_qwen35", model="qwen3.5:latest"),
    # 3.8B: small baseline that also runs (slowly) on the 4 GB laptop GPU
    "v0_qwen25vl3b": lambda: TileExtractor(version="v0_qwen25vl3b", model="qwen2.5vl:3b"),
    # v1: notes/title block from the PDF text layer + merge fragments/duplicates + GD&T symbol guide
    "v1_qwen35": lambda: TileExtractor(version="v1_qwen35", model="qwen3.5:latest", text_layer=True,
                                       merge=True, symbol_guide=True),
}

DEFAULT_DRAWING_EXTRACTOR = "v0_qwen35"

# Report search over artifacts/index (build: scripts/build_index.py)
REPORT_RETRIEVERS = {
    "v0_bm25": lambda: Retriever("v0_bm25", "bm25"),
    "v0_dense": lambda: Retriever("v0_dense", "dense"),
    "v0_hybrid": lambda: Retriever("v0_hybrid", "hybrid"),
}

DEFAULT_RETRIEVER = "v0_hybrid"


def _answerer(version: str, model: str, **kw):
    from .diagnosis import ReportAnswerer  # imported late: diagnosis itself uses this registry
    return ReportAnswerer(version=version, model=model, **kw)


# Damage diagnosis and text questions: look (vision) -> hybrid search -> cited answer
DIAGNOSERS = {
    "v0_qwen35": lambda: _answerer("v0_qwen35", "qwen3.5:latest"),
    "v0_qwen25vl3b": lambda: _answerer("v0_qwen25vl3b", "qwen2.5vl:3b"),
    # v1: balanced search per report + failure-mode guide + an intact part stays intact
    "v1_qwen35": lambda: _answerer("v1_qwen35", "qwen3.5:latest", balanced=True, mode_guide=True,
                                   keep_none=True),
}

DEFAULT_DIAGNOSER = "v0_qwen35"
